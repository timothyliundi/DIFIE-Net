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


class BilateralDualBlock(nn.Module):
    """
    Bilateral Cross-Modulation Block:
    Processes the Direct RGB representation and the Inverted-Luma (1-Y, Cb, Cr)
    representation with simple gates and mutual attention.
    """
    def __init__(self, channels):
        super().__init__()
        # Direct RGB branch
        self.dir_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.dir_gate = SimpleGate()
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1)

        # Inverted Luma branch
        self.inv_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels)
        self.inv_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1)
        self.inv_gate = SimpleGate()
        self.inv_proj2 = nn.Conv2d(channels, channels, kernel_size=1)

        # Mutual Cross-Modulation Gate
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
class OmniLumaNet(nn.Module):
    """
    OmniLumaNet (Unified SOTA Candidate):
    - Path A (Direct Domain, 7 channels):
        * 3-ch Color: [R, G, B]
        * 1-ch Grayscale: [Y]
        * 3-ch Chroma: [r_norm, g_norm, sat]
    - Path B (Professor's Inverted-Luma Domain, 7 channels):
        * 3-ch Color: [1-Y, Cb, Cr]
        * 1-ch Grayscale: [1-Y]
        * 3-ch Chroma: [1-r_norm, 1-g_norm, 1-sat]
    - Decoupled Additive Retinex Delta: I + Delta_L * Delta_R
    """
    def __init__(self, in_channels=7, out_channels=3, base_channels=26, num_blocks=3):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)

        self.blocks = nn.ModuleList([
            BilateralDualBlock(base_channels) for _ in range(num_blocks)
        ])

        # Global Tone Context Module
        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.global_mlp = nn.Sequential(
            nn.Linear(base_channels * 4, base_channels),
            nn.GELU(),
            nn.Linear(base_channels, base_channels * 4),
            nn.Sigmoid()
        )

        # Decoupled Additive Retinex Delta Heads
        # 1-channel Grayscale Illumination Delta
        self.luma_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )

        # 3-channel Colored Reflectance Delta
        self.chroma_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1),
            nn.Tanh()
        )

    def extract_priors(self, x):
        eps = 1e-6
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # -------------------------------------------------------------
        # 1. Luminance (1-ch Grayscale) & Chrominance (BT.601)
        # -------------------------------------------------------------
        y  =  0.2990 * r + 0.5870 * g + 0.1140 * b
        cb = -0.1687 * r - 0.3313 * g + 0.5000 * b + 0.5
        cr =  0.5000 * r - 0.4187 * g - 0.0813 * b + 0.5

        # -------------------------------------------------------------
        # 2. Illumination-Invariant Chromaticity & Saturation (3-ch Color)
        # -------------------------------------------------------------
        rgb_sum = (r + g + b).clamp_min(eps)
        r_norm = r / rgb_sum
        g_norm = g / rgb_sum
        max_c, _ = torch.max(x, dim=1, keepdim=True)
        min_c, _ = torch.min(x, dim=1, keepdim=True)
        sat = (max_c - min_c) / (max_c.clamp_min(eps))

        # -------------------------------------------------------------
        # 3. Path A: Direct Domain Stack (7 channels)
        #    - 3-ch Colored Image: [R, G, B]
        #    - 1-ch Grayscale Luminance: [Y]
        #    - 3-ch Chroma Feature Stack: [r_norm, g_norm, sat]
        # -------------------------------------------------------------
        color_3ch_dir = x
        luma_1ch_dir  = y
        chroma_3ch_dir = torch.cat([r_norm, g_norm, sat], dim=1)
        priors_dir = torch.cat([color_3ch_dir, luma_1ch_dir, chroma_3ch_dir], dim=1)

        # -------------------------------------------------------------
        # 4. Path B: Inverted Luma Domain Stack (7 channels)
        #    - 3-ch Colored Image in Inverted Luma: [1-Y, Cb, Cr]
        #    - 1-ch Grayscale Inverted Luminance: [1-Y]
        #    - 3-ch Chroma Inverted Feature Stack: [1-r_norm, 1-g_norm, 1-sat]
        # -------------------------------------------------------------
        y_inv = 1.0 - y
        color_3ch_inv  = torch.cat([y_inv, cb, cr], dim=1)
        luma_1ch_inv   = y_inv
        chroma_3ch_inv = torch.cat([1.0 - r_norm, 1.0 - g_norm, 1.0 - sat], dim=1)
        priors_inv = torch.cat([color_3ch_inv, luma_1ch_inv, chroma_3ch_inv], dim=1)

        return priors_dir, priors_inv

    def forward(self, x):
        # 1. Feature extraction
        p_dir, p_inv = self.extract_priors(x)

        # 2. Dual stem projections
        f_dir_0 = self.stem_dir(p_dir)
        f_inv_0 = self.stem_inv(p_inv)

        # 3. Bilateral dual inversion blocks
        f_dir, f_inv = f_dir_0, f_inv_0
        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        # 4. Multi-scale stem skip concatenation (26 * 4 = 104 channels)
        f_fused = torch.cat([f_dir, f_inv, f_dir_0, f_inv_0], dim=1)

        # 5. Global context scaling
        b, c, _, _ = f_fused.shape
        gamma = self.global_pool(f_fused).view(b, c)
        gamma = self.global_mlp(gamma).view(b, c, 1, 1)
        f_fused = f_fused * gamma

        # 6. Decoupled Additive Retinex Delta
        delta_l = self.luma_head(f_fused)      # [B, 1, H, W] Grayscale illumination mask
        delta_r = self.chroma_head(f_fused)    # [B, 3, H, W] Colored reflectance delta

        delta_i = delta_l * delta_r
        return torch.clamp(x + delta_i, 0.0, 1.0)