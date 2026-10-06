import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class DepthwiseSeparableConv(nn.Module):
    """Depthwise 7x7 followed by Pointwise 1x1 to minimize FLOPs."""
    def __init__(self, in_channels, out_channels, kernel_size=7, padding=3):
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=padding, groups=in_channels, bias=True
        )
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x):
        return self.pw(self.dw(x))


class SimpleGate(nn.Module):
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class DualInversionBlockLite(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Direct branch: 7x7 DW-Conv -> 1x1 expand -> Gate -> 1x1 contract
        self.dir_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.dir_gate = SimpleGate()
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1)

        # Inverted branch
        self.inv_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.inv_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.inv_gate = SimpleGate()
        self.inv_proj2 = nn.Conv2d(channels, channels, kernel_size=1)

        # Bilateral cross-domain modulation
        self.cross_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, f_dir, f_inv):
        d_feat = self.dir_proj2(self.dir_gate(self.dir_proj1(self.dir_spatial(f_dir)))) + f_dir
        i_feat = self.inv_proj2(self.inv_gate(self.inv_proj1(self.inv_spatial(f_inv)))) + f_inv

        # Cross-domain channel modulation
        gates = self.cross_gate(torch.cat([d_feat, i_feat], dim=1))
        g_dir, g_inv = gates.chunk(2, dim=1)

        return d_feat + d_feat * g_dir, i_feat + i_feat * g_inv


@ARCH_REGISTRY.register()
class DIFIENet(nn.Module):
    """
    DIFIE-Net (Scaled):
    - Dual Inversion Domain (I and 1 - I)
    - Hybrid Retinex-Residual (I * A + Delta)
    - Multi-scale Stem Skip Connections (Adjustment B)
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=26, num_blocks=3):
        super().__init__()
        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            DualInversionBlockLite(base_channels) for _ in range(num_blocks)
        ])

        # Dual Lightweight Reconstruction Heads with Stem Skip Projection (Adjustment B)
        # Deep features (2*C) + Shallow stem skips (2*C) = 4*C input
        self.illum_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Sigmoid()
        )

        self.residual_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Tanh()
        )

        self.max_gain = nn.Parameter(torch.tensor([5.0]))

    def forward(self, x):
        x_inv = 1.0 - x

        # 1. Shallow stems
        f_dir_0 = self.stem_dir(x)
        f_inv_0 = self.stem_inv(x_inv)

        # 2. Deep dual-domain processing
        f_dir, f_inv = f_dir_0, f_inv_0
        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        # 3. Concatenate Deep Features + Shallow Stem Skips (Adjustment B)
        f_fused = torch.cat([f_dir, f_inv, f_dir_0, f_inv_0], dim=1)

        # 4. Multiplicative Illumination Map (A) & Additive Residual (Delta)
        illum_map = self.illum_head(f_fused) * self.max_gain + 1.0
        residual = self.residual_head(f_fused) * 0.5

        return torch.clamp(x * illum_map + residual, 0.0, 1.0)