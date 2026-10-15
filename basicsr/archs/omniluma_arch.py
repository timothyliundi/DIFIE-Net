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
    Lightweight Channel Attention with Sigmoid gating.
    """
    def __init__(self, channels: int, reduction_ratio: int = 4):
        super().__init__()
        hidden_dim = max(4, channels // reduction_ratio)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class BilateralBlock(nn.Module):
    """
    Clean, flat bilateral block:
    - 7x7 Depthwise Conv for spatial light diffusion
    - SimpleGate MLP
    - Sigmoid SE Channel Attention
    - Mutual Cross-Domain Gating
    """
    def __init__(self, channels: int):
        super().__init__()
        # Direct path
        self.dir_dw = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.dir_gate = SimpleGate()
        self.dir_se = SEBlock(channels)
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Inverted (1-Y) path
        self.inv_dw = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.inv_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.inv_gate = SimpleGate()
        self.inv_se = SEBlock(channels)
        self.inv_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Bilateral Cross-Domain Gate
        self.cross_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, f_dir: torch.Tensor, f_inv: torch.Tensor):
        d_feat = self.dir_proj2(self.dir_se(self.dir_gate(self.dir_proj1(self.dir_dw(f_dir))))) + f_dir
        i_feat = self.inv_proj2(self.inv_se(self.inv_gate(self.inv_proj1(self.inv_dw(f_inv))))) + f_inv

        gates = self.cross_gate(torch.cat([d_feat, i_feat], dim=1))
        g_dir, g_inv = gates.chunk(2, dim=1)

        return d_feat + d_feat * g_dir, i_feat + i_feat * g_inv


@ARCH_REGISTRY.register()
class OmniLumaNet(nn.Module):
    """
    OmniLumaNet-Lite with Global Exposure Calibration (~33K parameters):
    - Aligned Dual-Domain Priors (7-ch Direct, 7-ch Inverted Luma)
    - Flat 3-block Bilateral Trunk
    - Learnable Global Exposure Gain (solves global brightness drift)
    - Direct Additive Residual Reconstruction
    """
    def __init__(self, in_channels: int = 7, out_channels: int = 3, base_channels: int = 24, num_blocks: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        # Dual domain stems
        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)

        # Flat Bilateral Trunk
        self.blocks = nn.ModuleList([
            BilateralBlock(base_channels) for _ in range(num_blocks)
        ])

        # Dual-branch fusion projection
        self.fusion = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # Global Exposure Gain Module (Analytical luminance -> Global scalar adjustment)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_gain = nn.Sequential(
            nn.Conv2d(base_channels, base_channels // 2, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(base_channels // 2, 1, kernel_size=1, bias=True),
            nn.Tanh()  # Residual gain centered at 0 in [-0.5, +0.5]
        )

        # Single direct residual head
        self.head = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, groups=base_channels, bias=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1, bias=True)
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

        f_dir = self.stem_dir(p_dir)
        f_inv = self.stem_inv(p_inv)

        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        fused = self.fusion(torch.cat([f_dir, f_inv], dim=1))
        
        # Compute global scene exposure multiplier (1.0 + gain)
        gain = 1.0 + 0.5 * self.global_gain(self.global_pool(fused))
        
        # Direct local residual delta
        residual = self.head(fused)

        return torch.clamp(gain * x + residual, 0.0, 1.0)