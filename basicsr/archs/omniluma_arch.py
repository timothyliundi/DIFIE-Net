import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class SEBlock(nn.Module):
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
    def __init__(self, channels: int):
        super().__init__()
        # Direct branch
        self.dir_dw = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.dir_gate = SimpleGate()
        self.dir_se = SEBlock(channels)
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Inverted branch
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
    OmniLumaNet-RetinexDelta v2 (~42.1K parameters):
    - Direct [RGB, Y] & Inverted [1-RGB, 1-Y] bilateral priors
    - 3 Symmetrical Bilateral Blocks
    - Unified Bilateral Fusion trunk feeding dual Retinex Heads
    - Unconstrained Retinex Delta: X + (Delta_L * Delta_R)
    """
    def __init__(self, in_channels: int = 4, out_channels: int = 3, base_channels: int = 28, num_blocks: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)

        self.blocks = nn.ModuleList([
            BilateralBlock(base_channels) for _ in range(num_blocks)
        ])

        # Unified Fusion: blends direct and inverted features before decomposition
        self.fusion = nn.Sequential(
            nn.Conv2d(base_channels * 2, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True)
        )

        # Luminance head: extracts spatial light modulation from unified bilateral features
        self.luma_head = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, groups=base_channels, bias=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=3, padding=1, bias=True)
        )

        # Reflectance head: extracts chromatic texture from unified bilateral features
        self.refl_head = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, kernel_size=3, padding=1, groups=base_channels, bias=True),
            nn.Conv2d(base_channels, base_channels, kernel_size=1, bias=True),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=3, padding=1, bias=True)
        )

    def extract_priors(self, x: torch.Tensor):
        r, g, b = x[:, 0:1, :, :], x[:, 1:2, :, :], x[:, 2:3, :, :]
        y = 0.2990 * r + 0.5870 * g + 0.1140 * b

        priors_dir = torch.cat([x, y], dim=1)
        priors_inv = 1.0 - priors_dir
        return priors_dir, priors_inv

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p_dir, p_inv = self.extract_priors(x)
        f_dir, f_inv = self.stem_dir(p_dir), self.stem_inv(p_inv)

        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        # Unified bilateral fusion
        fused = self.fusion(torch.cat([f_dir, f_inv], dim=1))

        # Both Retinex factors now have access to complete scene context
        delta_l = self.luma_head(fused)
        delta_r = self.refl_head(fused)

        # Multinex-style Unconstrained Enhancement Delta
        delta_i = delta_l * delta_r

        return torch.clamp(x + delta_i, 0.0, 1.0)