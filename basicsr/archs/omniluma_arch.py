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
    Recalibrates channel importance after non-linear gating.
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


class BilateralDualBlockMS(nn.Module):
    """
    Enhanced Bilateral Dual Block:
    - 7x7 Depthwise Conv for spatial light spread
    - SimpleGate non-linearity
    - Post-gating SE channel attention (fixes gradient dampening)
    - Bilateral Cross-Modulation gate
    """
    def __init__(self, channels: int):
        super().__init__()
        # Direct RGB branch
        self.dir_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.dir_gate = SimpleGate()
        self.dir_se = SEBlock(channels)
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Inverted Luma branch
        self.inv_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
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
        # Direct path: 7x7 DW -> 1x1 expand -> SimpleGate -> SE -> 1x1 project + Skip
        d_feat = self.dir_spatial(f_dir)
        d_feat = self.dir_proj2(self.dir_se(self.dir_gate(self.dir_proj1(d_feat)))) + f_dir

        # Inverted path: 7x7 DW -> 1x1 expand -> SimpleGate -> SE -> 1x1 project + Skip
        i_feat = self.inv_spatial(f_inv)
        i_feat = self.inv_proj2(self.inv_se(self.inv_gate(self.inv_proj1(i_feat)))) + f_inv

        # Cross Modulation
        gates = self.cross_gate(torch.cat([d_feat, i_feat], dim=1))
        g_dir, g_inv = gates.chunk(2, dim=1)

        return d_feat + d_feat * g_dir, i_feat + i_feat * g_inv


@ARCH_REGISTRY.register()
class OmniLumaNet(nn.Module):
    """
    OmniLumaNet-MS (Multi-Scale Hierarchical Pyramid):
    - Level 1: Full-resolution feature extraction (c=24)
    - Level 2: Downsampled 0.5x resolution contextual trunk (c=36)
      Captures wide-area lighting and dissolves low-frequency sensor noise.
    - Decoupled Additive Retinex Heads (I + Delta_L * Delta_R)
    - Parameter count: ~48.5K (ultra-lightweight)
    """
    def __init__(self, in_channels: int = 7, out_channels: int = 3, c1: int = 20, c2: int = 32):
        super().__init__()
        self.in_channels = in_channels

        # Stems
        self.stem_dir = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=True)
        self.stem_inv = nn.Conv2d(in_channels, c1, kernel_size=3, padding=1, bias=True)

        # Level 1: Full Resolution Block
        self.block_lvl1 = BilateralDualBlockMS(c1)

        # Downsample to Level 2 (stride=2 conv)
        self.down_dir = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=True)
        self.down_inv = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1, bias=True)

        # Level 2: Low-Resolution Global Lighting Trunk (2 blocks)
        self.block_lvl2_1 = BilateralDualBlockMS(c2)
        self.block_lvl2_2 = BilateralDualBlockMS(c2)

        # Upsample back to Level 1
        self.up_dir = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=1, bias=True)
        )
        self.up_inv = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(c2, c1, kernel_size=1, bias=True)
        )

        # Level 1 Refinement Block (Fuses multi-scale context)
        self.block_refine = BilateralDualBlockMS(c1)

        # Fusion Bottleneck (c1 * 2 -> c1 * 2)
        total_fuse = c1 * 2
        self.fuse_conv = nn.Sequential(
            nn.Conv2d(total_fuse, total_fuse, kernel_size=3, padding=1, groups=total_fuse, bias=True),
            nn.Conv2d(total_fuse, total_fuse, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # Stabilized Residual Tone Context (replaces unstable multiplicative gamma)
        self.tone_pool = nn.AdaptiveAvgPool2d(1)
        self.tone_mlp = nn.Sequential(
            nn.Conv2d(total_fuse, total_fuse // 2, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(total_fuse // 2, total_fuse, kernel_size=1, bias=True),
            nn.Tanh()  # Residual scalar in [-1, +1]
        )

        # Decoupled Additive Retinex Heads
        self.luma_head = nn.Sequential(
            DepthwiseSeparableConv(total_fuse, c1, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        self.chroma_head = nn.Sequential(
            DepthwiseSeparableConv(total_fuse, c1, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c1, out_channels, kernel_size=1, bias=True),
            nn.Tanh()
        )

    def extract_priors(self, x: torch.Tensor):
        eps = 1e-6
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # 1. Luminance & Chrominance (ITU-R BT.601)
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

        # Stems
        d0 = self.stem_dir(p_dir)
        i0 = self.stem_inv(p_inv)

        # Level 1 (Full res)
        d1, i1 = self.block_lvl1(d0, i0)

        # Downsample to Level 2 (0.5x res)
        d2 = self.down_dir(d1)
        i2 = self.down_inv(i1)

        # Level 2 Global Lighting Processing
        d2, i2 = self.block_lvl2_1(d2, i2)
        d2, i2 = self.block_lvl2_2(d2, i2)

        # Upsample and Skip-Connect with Level 1
        d_up = self.up_dir(d2) + d1
        i_up = self.up_inv(i2) + i1

        # Level 1 Refinement
        d_out, i_out = self.block_refine(d_up, i_up)

        # Multi-Branch Feature Fusion
        feat = self.fuse_conv(torch.cat([d_out, i_out], dim=1))

        # Residual Tone Context: feat * (1 + delta_gamma)
        tone_delta = self.tone_mlp(self.tone_pool(feat))
        feat = feat + feat * tone_delta

        # Decoupled Additive Retinex Delta
        delta_l = self.luma_head(feat)
        delta_r = self.chroma_head(feat)

        return torch.clamp(x + delta_l * delta_r, 0.0, 1.0)