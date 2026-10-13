import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import ARCH_REGISTRY


class LayerNormChannel(nn.Module):
    """
    Channel-wise Layer Normalization for 4D Image Tensors [B, C, H, W].
    Operates without batch dependency to preserve absolute low-light illumination.
    """
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1, 1))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        x_norm = (x - mean) / torch.sqrt(var + self.eps)
        return self.gamma * x_norm + self.beta


class SEBlock(nn.Module):
    """
    Squeeze-and-Excitation Channel Attention (adapted from Multinex MSEFBlock).
    Uses a 16:1 parameter reduction ratio with ReLU and Tanh gating.
    """
    def __init__(self, channels: int, reduction_ratio: int = 16):
        super().__init__()
        hidden_dim = max(4, channels // reduction_ratio)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden_dim, kernel_size=1, bias=True)
        self.fc2 = nn.Conv2d(hidden_dim, channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.pool(x)
        w = F.relu(self.fc1(w), inplace=True)
        w = torch.tanh(self.fc2(w))
        return x * w


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 7, padding: int = 3):
        super().__init__()
        self.dw = nn.Conv2d(
            in_channels, in_channels, kernel_size=kernel_size,
            padding=padding, groups=in_channels, bias=True
        )
        self.pw = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pw(self.dw(x))


class SimpleGate(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        return x1 * x2


class BilateralDualBlockMSEF(nn.Module):
    """
    Enhanced Bilateral Cross-Modulation Block with Multinex-style MSEF gating:
    - LayerNormChannel normalizes channel variance per pixel without cross-batch pollution.
    - Squeeze-and-Excitation (SEBlock) dynamically suppresses noise channels.
    - Large-kernel 7x7 Depthwise Spatial Conv + SimpleGate captures ambient lighting.
    - Bilateral Mutual Attention exchanges tone context between direct and inverted paths.
    """
    def __init__(self, channels: int, reduction_ratio: int = 16):
        super().__init__()
        # Direct RGB branch components
        self.dir_norm = LayerNormChannel(channels)
        self.dir_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.dir_se = SEBlock(channels, reduction_ratio=reduction_ratio)
        self.dir_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.dir_gate = SimpleGate()
        self.dir_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Inverted Luma (1-Y) branch components
        self.inv_norm = LayerNormChannel(channels)
        self.inv_spatial = nn.Conv2d(channels, channels, kernel_size=7, padding=3, groups=channels, bias=True)
        self.inv_se = SEBlock(channels, reduction_ratio=reduction_ratio)
        self.inv_proj1 = nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True)
        self.inv_gate = SimpleGate()
        self.inv_proj2 = nn.Conv2d(channels, channels, kernel_size=1, bias=True)

        # Bilateral Cross-Domain Modulation Gate
        self.cross_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=True),
            nn.GELU(),
            nn.Conv2d(channels, channels * 2, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

    def forward(self, f_dir: torch.Tensor, f_inv: torch.Tensor):
        # Direct Branch: LayerNorm -> DW Conv * SE Attention -> Gated 1x1 MLP -> Skip
        d_norm = self.dir_norm(f_dir)
        d_fused = self.dir_spatial(d_norm) * self.dir_se(d_norm)
        d_feat = self.dir_proj2(self.dir_gate(self.dir_proj1(d_fused))) + f_dir

        # Inverted Branch: LayerNorm -> DW Conv * SE Attention -> Gated 1x1 MLP -> Skip
        i_norm = self.inv_norm(f_inv)
        i_fused = self.inv_spatial(i_norm) * self.inv_se(i_norm)
        i_feat = self.inv_proj2(self.inv_gate(self.inv_proj1(i_fused))) + f_inv

        # Cross-Domain Bilateral Gating
        gates = self.cross_gate(torch.cat([d_feat, i_feat], dim=1))
        g_dir, g_inv = gates.chunk(2, dim=1)

        return d_feat + d_feat * g_dir, i_feat + i_feat * g_inv


@ARCH_REGISTRY.register()
class OmniLumaNet(nn.Module):
    """
    OmniLumaNet v2 (Enhanced with Multinex MSEF & LayerNormChannel):
    - Path A (Direct Domain, 7 channels):
        * 3-ch Color: [R, G, B]
        * 1-ch Grayscale: [Y]
        * 3-ch Chroma: [r_norm, g_norm, sat]
    - Path B (Professor's Inverted-Luma Domain, 7 channels):
        * 3-ch Color: [1-Y, Cb, Cr]
        * 1-ch Grayscale: [1-Y]
        * 3-ch Chroma: [1-r_norm, 1-g_norm, 1-sat]
    - BilateralDualBlockMSEF with per-channel LayerNorm and SE gating.
    - Global Dynamic Context Modulation (GTC).
    - Decoupled Additive Retinex Delta: I + Delta_L * Delta_R.
    """
    def __init__(self, in_channels: int = 7, out_channels: int = 3, base_channels: int = 26, num_blocks: int = 3):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels

        self.stem_dir = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)
        self.stem_inv = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1, bias=True)

        self.blocks = nn.ModuleList([
            BilateralDualBlockMSEF(base_channels, reduction_ratio=16) for _ in range(num_blocks)
        ])

        # Global Tone Context Module (Dynamic gamma re-scaling)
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
            nn.Conv2d(base_channels, 1, kernel_size=1, bias=True),
            nn.Sigmoid()
        )

        # 3-channel Colored Reflectance Delta
        self.chroma_head = nn.Sequential(
            DepthwiseSeparableConv(base_channels * 4, base_channels, kernel_size=3, padding=1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(base_channels, out_channels, kernel_size=1, bias=True),
            nn.Tanh()
        )

    def extract_priors(self, x: torch.Tensor):
        eps = 1e-6
        r = x[:, 0:1, :, :]
        g = x[:, 1:2, :, :]
        b = x[:, 2:3, :, :]

        # -------------------------------------------------------------
        # 1. Luminance (1-ch Grayscale) & Chrominance (ITU-R BT.601)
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

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 1. Analytical Prior Extraction
        p_dir, p_inv = self.extract_priors(x)

        # 2. Dual Stem Projections
        f_dir_0 = self.stem_dir(p_dir)
        f_inv_0 = self.stem_inv(p_inv)

        # 3. Bilateral Dual Inversion Blocks with LayerNorm + SE
        f_dir, f_inv = f_dir_0, f_inv_0
        for block in self.blocks:
            f_dir, f_inv = block(f_dir, f_inv)

        # 4. Multi-scale Stem Skip Concatenation (26 * 4 = 104 channels)
        f_fused = torch.cat([f_dir, f_inv, f_dir_0, f_inv_0], dim=1)

        # 5. Global Tone Context Scaling
        b, c, _, _ = f_fused.shape
        gamma = self.global_pool(f_fused).view(b, c)
        gamma = self.global_mlp(gamma).view(b, c, 1, 1)
        f_fused = f_fused * gamma

        # 6. Decoupled Additive Retinex Delta
        delta_l = self.luma_head(f_fused)      # [B, 1, H, W] Grayscale illumination mask
        delta_r = self.chroma_head(f_fused)    # [B, 3, H, W] Colored reflectance delta

        delta_i = delta_l * delta_r
        return torch.clamp(x + delta_i, 0.0, 1.0)