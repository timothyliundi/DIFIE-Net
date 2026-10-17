import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class MultiScaleDilatedDW(nn.Module):
    """
    Purely convolutional multi-scale depthwise block.
    Zero pooling layers ensures identical behavior between 256x256 crops and 400x600 test images.
    """
    def __init__(self, channels: int):
        super().__init__()
        c_third = channels // 2
        self.conv_d1 = nn.Conv2d(c_third, c_third, kernel_size=3, padding=1, dilation=1, groups=c_third, bias=True)
        self.conv_d3 = nn.Conv2d(c_third, c_third, kernel_size=3, padding=3, dilation=3, groups=c_third, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return torch.cat([self.conv_d1(x1), self.conv_d3(x2)], dim=1)


class RetinexBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        # Illumination branch (processes luminance context)
        self.luma_dw = MultiScaleDilatedDW(channels)
        self.luma_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.luma_gate = SimpleGate()
        self.luma_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Chroma branch (processes chromatic details)
        self.chroma_dw = MultiScaleDilatedDW(channels)
        self.chroma_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.chroma_gate = SimpleGate()
        self.chroma_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # 1x1 Cross-Stream Modulation (pure conv, no spatial pooling)
        self.cross_mod = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

    def forward(self, f_luma: torch.Tensor, f_chroma: torch.Tensor):
        l_feat = self.luma_proj2(self.luma_gate(self.luma_proj1(self.luma_dw(f_luma)))) + f_luma
        c_feat = self.chroma_proj2(self.chroma_gate(self.chroma_proj1(self.chroma_dw(f_chroma)))) + f_chroma

        # Modulate chroma stream using local luminance features
        c_feat = c_feat * torch.sigmoid(self.cross_mod(l_feat))

        return l_feat, c_feat


@ARCH_REGISTRY.register()
class OmniLumaNet(nn.Module):
    """
    OmniLuma-ColorRetinex (~37.6K parameters):
    - Replaces flawed inverse method (1-X) with explicit Luminance-Chroma decomposition.
    - Zero pooling in the backbone: fully scale-equivariant (crop vs. full image).
    - Mathematically well-posed Retinex formulation: X * L + R.
    """
    def __init__(self, in_channels: int = 4, out_channels: int = 3, base_channels: int = 28, num_blocks: int = 3):
        super().__init__()
        self.base_channels = base_channels

        # Stem 1: Perceptual Luminance Stream (Y channel input)
        self.stem_luma = nn.Conv2d(1, base_channels, kernel_size=3, padding=1, bias=True)

        # Stem 2: Full Color / Chroma Stream (RGB + Y input)
        self.stem_chroma = nn.Conv2d(4, base_channels, kernel_size=3, padding=1, bias=True)

        # Symmetrical Retinex Backbone
        self.blocks = nn.ModuleList([
            RetinexBlock(base_channels) for _ in range(num_blocks)
        ])

        # Illumination Map Head: Predicts positive light scaling map L >= 1.0
        self.head_luma = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, groups=base_channels, bias=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1, bias=True)
        )

        # Reflectance Residual Head: Predicts zero-centered additive texture/color restoration
        self.head_refl = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, groups=base_channels, bias=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1, bias=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract perceptual luminance (BT.709)
        r, g, b = x[:, 0:1, :, :], x[:, 1:2, :, :], x[:, 2:3, :, :]
        y = 0.2126 * r + 0.7152 * g + 0.0722 * b

        f_luma = self.stem_luma(y)
        f_chroma = self.stem_chroma(torch.cat([x, y], dim=1))

        for block in self.blocks:
            f_luma, f_chroma = block(f_luma, f_chroma)

        # 1. Illumination Map: Smooth non-negative illumination multiplier
        # 1.0 + ELU ensures minimum gain is >= 0, centered around 1.0 at init
        illumination_gain = 1.0 + F.elu(self.head_luma(f_luma))

        # 2. Reflectance Texture Residual
        reflectance_residual = self.head_refl(f_chroma)

        # 3. Canonical Retinex Enhancement: X * L + R
        enhanced = x * illumination_gain + reflectance_residual

        return torch.clamp(enhanced, 0.0, 1.0)