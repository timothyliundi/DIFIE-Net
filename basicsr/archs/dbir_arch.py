import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, bias=True):
        super().__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=padding, groups=in_channels, bias=bias
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=bias)

    def forward(self, x):
        return self.pointwise(self.depthwise(x))


class SimpleGate(nn.Module):
    """Element-wise gating mechanism (splits channels in half, multiplies)."""
    def forward(self, x):
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class DualBranchBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # Direct branch (enhances contrast & local details)
        self.direct_conv = nn.Sequential(
            DepthwiseSeparableConv(channels, channels * 2),
            SimpleGate(),
            nn.Conv2d(channels, channels, kernel_size=1)
        )
        
        # Inverted branch (dehazing/global atmospheric representation)
        self.inv_conv = nn.Sequential(
            DepthwiseSeparableConv(channels, channels * 2),
            SimpleGate(),
            nn.Conv2d(channels, channels, kernel_size=1)
        )
        
        # Cross-branch spatial-channel fusion
        self.fusion = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.GELU(),
            DepthwiseSeparableConv(channels, channels)
        )

    def forward(self, f_dir, f_inv):
        f_dir_out = self.direct_conv(f_dir) + f_dir
        f_inv_out = self.inv_conv(f_inv) + f_inv
        
        cat = torch.cat([f_dir_out, f_inv_out], dim=1)
        fused = self.fusion(cat)
        return f_dir_out + fused, f_inv_out + fused


@ARCH_REGISTRY.register()
class DBIRNet(nn.Module):
    """Dual-Branch Inverted Residual Network for Lightweight LLIE."""
    def __init__(self, in_channels=3, out_channels=3, base_channels=24, num_blocks=4):
        super().__init__()
        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            DualBranchBlock(base_channels) for _ in range(num_blocks)
        ])

        # Global context injection (ultra-lightweight spatial pooling)
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_fc = nn.Sequential(
            nn.Linear(base_channels * 2, base_channels),
            nn.GELU(),
            nn.Linear(base_channels, base_channels * 2),
            nn.Sigmoid()
        )

        # Output head predicting additive residual Delta I
        self.out_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 2, base_channels),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1),
            nn.Tanh()  # Bounds the residual adjustment between -1 and 1
        )

    def forward(self, x):
        # Inverted domain representation
        x_inv = 1.0 - x

        f_dir = self.stem_dir(x)
        f_inv = self.stem_inv(x_inv)

        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        # Merge representations
        f_combined = torch.cat([f_dir, f_inv], dim=1)
        
        # Apply channel-wise global tone adjustment
        b, c, _, _ = f_combined.shape
        gamma = self.global_pool(f_combined).view(b, c)
        gamma = self.global_fc(gamma).view(b, c, 1, 1)
        f_combined = f_combined * gamma

        delta = self.out_head(f_combined)
        
        # Residual addition bounded to valid pixel dynamic range [0, 1]
        out = torch.clamp(x + delta, 0.0, 1.0)
        return out