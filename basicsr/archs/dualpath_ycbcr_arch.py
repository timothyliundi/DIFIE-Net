import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


def rgb_to_ycbcr(x):
    """
    Differentiable RGB to YCbCr conversion (ITU-R BT.601).
    Input x: Tensor [B, 3, H, W] in [0, 1]
    Output: Tensor [B, 3, H, W] with Y, Cb, Cr in [0, 1]
    """
    r = x[:, 0:1, :, :]
    g = x[:, 1:2, :, :]
    b = x[:, 2:3, :, :]
    
    y  =  0.2990 * r + 0.5870 * g + 0.1140 * b
    cb = -0.1687 * r - 0.3313 * g + 0.5000 * b + 0.5
    cr =  0.5000 * r - 0.4187 * g - 0.0813 * b + 0.5
    return torch.cat([y, cb, cr], dim=1)


def ycbcr_to_rgb(x):
    """
    Differentiable YCbCr to RGB conversion (ITU-R BT.601).
    Input x: Tensor [B, 3, H, W] with Y, Cb, Cr in [0, 1]
    Output: Tensor [B, 3, H, W] in [0, 1]
    """
    y  = x[:, 0:1, :, :]
    cb = x[:, 1:2, :, :] - 0.5
    cr = x[:, 2:3, :, :] - 0.5
    
    r = y + 1.4020 * cr
    g = y - 0.3441 * cb - 0.7141 * cr
    b = y + 1.7720 * cb
    return torch.clamp(torch.cat([r, g, b], dim=1), 0.0, 1.0)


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


class CoreEnhanceBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.gate = SimpleGate()
        self.proj2 = nn.Conv2d(channels, channels, kernel_size=1)

        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channels, channels // 2, kernel_size=1),
            nn.GELU(),
            nn.Conv2d(channels // 2, channels, kernel_size=1),
            nn.Sigmoid()
        )

    def forward(self, x):
        res = self.proj2(self.gate(self.proj1(self.spatial(x))))
        x = x + res
        return x + x * self.ca(x)


class SingleEnhanceModule(nn.Module):
    """
    Shared submodule: takes 3-channel input (either RGB or (1-Y)CbCr)
    and predicts an additive delta.
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=28, num_blocks=3):
        super().__init__()
        self.stem = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.blocks = nn.ModuleList([
            CoreEnhanceBlock(base_channels) for _ in range(num_blocks)
        ])
        self.head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 2, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Tanh()
        )

    def forward(self, x):
        f0 = self.stem(x)
        feat = f0
        for block in self.blocks:
            feat = block(feat)
        # Multi-scale stem skip
        delta = self.head(torch.cat([feat, f0], dim=1)) * 0.5
        return torch.clamp(x + delta, 0.0, 1.0)


@ARCH_REGISTRY.register()
class DualPathYCbCrNet(nn.Module):
    """
    Professor's Proposed Siamese Dual-Path Model:
    - Path 1: RGB -> Shared Module -> P1 (RGB)
    - Path 2: RGB -> YCbCr -> Invert Y [1-Y, Cb, Cr] -> Shared Module ->
              Re-invert Y [1-Y', Cb', Cr'] -> YCbCr-to-RGB -> P2 (RGB)
    - Ensemble: P_final = (P1 + P2) / 2
    """
    def __init__(self, in_channels=3, out_channels=3, base_channels=28, num_blocks=3):
        super().__init__()
        self.enhance_net = SingleEnhanceModule(
            in_channels=in_channels,
            out_channels=out_channels,
            base_channels=base_channels,
            num_blocks=num_blocks
        )

    def forward(self, x_rgb):
        # Path 1: Direct RGB Enhancement
        p1 = self.enhance_net(x_rgb)

        # Path 2: Photometric Inverted Luma Domain ((1-Y)CbCr)
        ycbcr = rgb_to_ycbcr(x_rgb)
        y_inv_cbcr = torch.cat([1.0 - ycbcr[:, 0:1, :, :], ycbcr[:, 1:3, :, :]], dim=1)

        # Shared enhancement pass
        enhanced_ycbcr_inv = self.enhance_net(y_inv_cbcr)

        # Re-invert Y back to natural orientation
        enhanced_ycbcr = torch.cat([1.0 - enhanced_ycbcr_inv[:, 0:1, :, :], enhanced_ycbcr_inv[:, 1:3, :, :]], dim=1)
        p2 = ycbcr_to_rgb(enhanced_ycbcr)

        # Ensemble average of both branches
        return (p1 + p2) * 0.5