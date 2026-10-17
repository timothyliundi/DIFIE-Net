import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class DepthwiseSeparableConv(nn.Module):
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
        # Direct branch
        self.dir_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.dir_gate = SimpleGate()
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1)

        # Inverted branch (Dual Atmospheric Transmission Prior)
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

        gates = self.cross_gate(torch.cat([d_feat, i_feat], dim=1))
        g_dir, g_inv = gates.chunk(2, dim=1)

        return d_feat + d_feat * g_dir, i_feat + i_feat * g_inv


@ARCH_REGISTRY.register()
class DIFIENet(nn.Module):
    """
    DIFIE-Net with Additive Retinex Enhancement Delta (Strategy 2):
    - Input: [RGB (3) + Luminance Prior Y (1)] = 4 channels
    - Dual Domain: Direct [I, Y] and Inverted [1 - I, 1 - Y]
    - Stem multi-scale skip projections to output heads
    - Additive Retinex Output: Out = I + Delta_L (1-ch) * Delta_R (3-ch)
    """
    def __init__(self, in_channels=4, out_channels=3, base_channels=26, num_blocks=3):
        super().__init__()
        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            DualInversionBlockLite(base_channels) for _ in range(num_blocks)
        ])

        # Luminance Correction Delta Head: Delta_L (1 channel)
        self.luma_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # Reflectance / Chroma Correction Delta Head: Delta_R (3 channels)
        self.chroma_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, x):
        # 1. Analytical Luminance Prior Y (BT.601)
        y = 0.299 * x[:, 0:1, :, :] + 0.587 * x[:, 1:2, :, :] + 0.114 * x[:, 2:3, :, :]

        # 2. Dual inputs: Direct [I, Y] and Inverted [1 - I, 1 - Y]
        x_dir = torch.cat([x, y], dim=1)
        x_inv = torch.cat([1.0 - x, 1.0 - y], dim=1)

        # 3. Stem projections
        f_dir_0 = self.stem_dir(x_dir)
        f_inv_0 = self.stem_inv(x_inv)

        # 4. Deep Dual Inversion Blocks
        f_dir, f_inv = f_dir_0, f_inv_0
        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        # 5. Multi-scale Stem Skip Concatenation
        f_fused = torch.cat([f_dir, f_inv, f_dir_0, f_inv_0], dim=1)

        # 6. Additive Retinex Enhancement Delta (Strategy 2)
        delta_l = self.luma_head(f_fused)      # [B, 1, H, W] in [0, 1]
        delta_r = self.chroma_head(f_fused)    # [B, 3, H, W] in [-1, 1]

        delta_i = delta_l * delta_r            # Retinex-factored additive correction
        return torch.clamp(x + delta_i, 0.0, 1.0)