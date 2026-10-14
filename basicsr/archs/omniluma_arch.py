import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Channel Attention with Sigmoid gating.
    Recalibrates channel importance after non-linear activation.
    """
    def __init__(self, channels: int, reduction_ratio: int = 8):
        super().__init__()
        hidden_dim = max(8, channels // reduction_ratio)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class MultiScaleSpatialDW(nn.Module):
    """
    Dual-Receptive Field Depthwise Convolution:
    - Path A: 7x7 Depthwise Conv (dilation=1, RF=7)
    - Path B: 5x5 Dilated Depthwise Conv (dilation=2, RF=9)
    Captures localized edge transitions and broad illumination spread.
    """
    def __init__(self, channels: int):
        super().__init__()
        c_half = channels // 2
        self.dw1 = nn.Conv2d(c_half, c_half, kernel_size=7, padding=3, groups=c_half, bias=True)
        self.dw2 = nn.Conv2d(channels - c_half, channels - c_half, kernel_size=5, padding=4, dilation=2, groups=channels - c_half, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return torch.cat([self.dw1(x1), self.dw2(x2)], dim=1)


class BilateralDualBlockMS(nn.Module):
    """
    Bilateral Dual Block with Multi-Scale Spatial Convolutions & Post-Gate SE Attention.
    """
    def __init__(self, channels: int):
        super().__init__()
        # Direct RGB branch
        self.dir_spatial = MultiScaleSpatialDW(channels)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.dir_gate = SimpleGate()
        self.dir_se = SEBlock(channels)
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Inverted Luma branch
        self.inv_spatial = MultiScaleSpatialDW(channels)
        self.inv_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.inv_gate = SimpleGate()
        self.inv_se = SEBlock(channels)
        self.inv_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Bilateral Cross-Attention Gate
        self.cross_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, f_dir: torch.Tensor, f_inv: torch.Tensor):
        d_feat = self.dir_spatial(f_dir)
        d_feat = self.dir_proj2(self.dir_se(self.dir_gate(self.dir_proj1(d_feat)))) + f_dir

        i_feat = self.inv_spatial(f_inv)
        i_feat = self.inv_proj2(self.inv_se(self.inv_gate(self.inv_proj1(i_feat)))) + f_inv

        gates = self.cross_gate(torch.cat([d_feat, i_feat], dim=1))
        g_dir, g_inv = gates.chunk(2, dim=1)

        return d_feat + d_feat * g_dir, i_feat + i_feat * g_inv


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, padding: int = 1):
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=padding, groups=in_channels, bias=True
        )
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


@ARCH_REGISTRY.register()
class OmniLumaNet(nn.Module):
    """
    OmniLumaNet-v5:
    - Non-constricting PixelUnshuffle downsampling (c1*4 -> c2=48).
    - Multi-Scale Spatial Convolutions with dilated depthwise branches.
    - Full-context Illumination and Reflectance Decoupled Retinex heads.
    - Stabilized Residual Tone Context.
    """
    def __init__(self, in_channels: int = 7, out_channels: int = 3, c1: int = 24, c2: int = 48):
        super().__init__()
        self.in_channels = in_channels
        self.c1 = c1
        self.c2 = c2

        # Stems
        self.stem_dir = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=True)
        self.stem_inv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=True)

        # Level 1 Block (Full Resolution)
        self.block_lvl1 = BilateralDualBlockMS(c1)

        # Lossless Invertible Downsampling: (c1 -> c1 * 4 = 96 -> c2 = 48)
        self.unshuffle = nn.PixelUnshuffle(downscale_factor=2)
        self.down_proj_dir = nn.Sequential(
            nn.Conv2d(c1 * 4, c2, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True)
        )
        self.down_proj_inv = nn.Sequential(
            nn.Conv2d(c1 * 4, c2, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # Level 2 Context Trunk (Half Resolution)
        self.block_lvl2_1 = BilateralDualBlockMS(c2)
        self.block_lvl2_2 = BilateralDualBlockMS(c2)

        # Lossless Upsampling: (c2 = 48 -> c1 * 4 = 96 -> c1 = 24 via PixelShuffle)
        self.up_proj_dir = nn.Conv2d(c2, c1 * 4, kernel_size=1, bias=True)
        self.up_proj_inv = nn.Conv2d(c2, c1 * 4, kernel_size=1, bias=True)
        self.shuffle = nn.PixelShuffle(upscale_factor=2)

        # Level 1 Refinement Fusion Block
        self.block_refine = BilateralDualBlockMS(c1)

        # Global Tone Context Residual Modulation
        self.tone_pool = nn.AdaptiveAvgPool2d(1)
        self.tone_mlp = nn.Sequential(
            nn.Conv2d(c1 * 2, c1, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(c1, c1 * 2, kernel_size=1, bias=True),
            nn.Tanh()
        )

        # Decoupled Additive Retinex Heads
        # Illumination Head receives full fused representation (c1*2)
        self.luma_head = nn.Sequential(
            DepthwiseSeparableConv(c1 * 2, c1, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # Chroma / Reflectance Head receives full fused representation (c1*2)
        self.chroma_head = nn.Sequential(
            DepthwiseSeparableConv(c1 * 2, c1, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, out_channels, kernel_size=1, bias=True),
            nn.Tanh()
        )

    def extract_priors(self, x: torch.Tensor):
        eps = 1e-6
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # 1. Luminance & Chrominance (ITU-R BT.601)[cite: 7]
        y  =  0.2990 * r + 0.5870 * g + 0.1140 * b
        cb = -0.1687 * r - 0.3313 * g + 0.5000 * b + 0.5
        cr =  0.5000 * r - 0.4187 * g - 0.0813 * b + 0.5

        # 2. Illumination-Invariant Chromaticity & Saturation
        rgb_sum = (r + g + b).clamp_min(eps)
        r_norm = r / rgb_sum
        g_norm = g / rgb_sum
        max_c, _ = torch.max(x, dim=1, keepdim=True)
        min_c, _ = torch.min(x, dim=1, keepdim=True)
        sat = (max_c - min_c) / (max_c.clamp_min(eps))

        # Path A: Direct Stack (7 channels)
        priors_dir = torch.cat([x, y, r_norm, g_norm, sat], dim=1)

        # Path B: Inverted Luma Stack (7 channels)
        y_inv = 1.0 - y
        priors_inv = torch.cat([y_inv, cb, cr, y_inv, 1.0 - r_norm, 1.0 - g_norm, 1.0 - sat], dim=1)

        return priors_dir, priors_inv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p_dir, p_inv = self.extract_priors(x)

        # 1. Dual Stem Projections
        d0 = self.stem_dir(p_dir)
        i0 = self.stem_inv(p_inv)

        # 2. Level 1 Full-Resolution Bilateral Block
        d1, i1 = self.block_lvl1(d0, i0)

        # 3. Lossless Invertible PixelUnshuffle to Level 2
        d2 = self.down_proj_dir(self.unshuffle(d1))
        i2 = self.down_proj_inv(self.unshuffle(i1))

        # 4. Level 2 Global Context Processing
        d2, i2 = self.block_lvl2_1(d2, i2)
        d2, i2 = self.block_lvl2_2(d2, i2)

        # 5. Lossless PixelShuffle Reconstruction & Skip Connection
        d_up = self.shuffle(self.up_proj_dir(d2)) + d1
        i_up = self.shuffle(self.up_proj_inv(i2)) + i1

        # 6. Level 1 Multi-Scale Refinement
        d_out, i_out = self.block_refine(d_up, i_up)

        # 7. Global Tone Context Residual Modulation
        fused = torch.cat([d_out, i_out], dim=1)
        tone_delta = self.tone_mlp(self.tone_pool(fused))
        fused = fused + fused * tone_delta

        # 8. Decoupled Additive Retinex Heads (both fed by full multi-domain fused features)
        delta_l = self.luma_head(fused)
        delta_r = self.chroma_head(fused)

        return torch.clamp(x + delta_l * delta_r, 0.0, 1.0)