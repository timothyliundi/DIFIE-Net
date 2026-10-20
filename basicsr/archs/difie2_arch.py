"""
DIFIE-Net v2 — Dual-Inversion Fusion Image Enhancement (prior-guided version)

Core idea (professor's suggestion, made physical):
    Invert a low-light image  H = 1 - I  and it looks hazy (Dong et al., 2011).
    Haze model:     H = J*t + A*(1 - t)
    Dehaze:         J = (H - A)/t + A
    Invert back:    E = 1 - J = 1 - A - (1 - I - A)/t
    With A = 1:     E = I / t                      <-- this is exactly Retinex, I / L
    Dark-channel prior on the inverted image:
        DC(H) = minpool_k( min_c H ) = 1 - maxpool_k( max_c I )
        t     = 1 - w * DC(H)  =  (1 - w) + w * maxpool_k(Vmax)
    So "filters on the inverted image" (dark channel / transmission) give an
    illumination estimate, and "filters on the original image" (chroma, structure)
    give reflectance/colour cues.  The network fuses both and ADDS the result to I:

        I_hat = I + dL (*) dR
          dL : 1-ch luminance correction, predicted by the INVERTED branch
          dR : 3-ch colour correction,     predicted by the DIRECT branch

    All priors are analytic (zero parameters).  A tiny exposure-statistics MLP
    (global mean / log-mean luminance, per-channel means) FiLM-modulates both
    branches, giving image-level exposure awareness that behaves the same on
    256x256 crops and on full 400x600 test images.

Default config (base_channels=24, num_blocks=4) ~ 30K parameters.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.utils.registry import ARCH_REGISTRY
    _register = ARCH_REGISTRY.register()
except Exception:  # allows running this file standalone for the self-test
    def _register(cls):
        return cls


# --------------------------------------------------------------------------- #
#  Analytic prior stacks (no learnable parameters)
# --------------------------------------------------------------------------- #
def _smooth_local_max(v, k):
    """Local max (dark channel of the inverted image) followed by a box blur
    to remove blocky artefacts — a cheap stand-in for guided-filter refinement."""
    p = k // 2
    m = F.max_pool2d(v, k, stride=1, padding=p)
    return F.avg_pool2d(m, k, stride=1, padding=p, count_include_pad=False)


def direct_prior_stack(x, eps=1e-6):
    """Filters on the ORIGINAL image -> colour / structure cues (9 ch)."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    vmax = x.max(dim=1, keepdim=True)[0]
    vmin = x.min(dim=1, keepdim=True)[0]
    y = 0.2126 * r + 0.7152 * g + 0.0722 * b
    cb = (-0.168736 * r - 0.331264 * g + 0.5 * b) + 0.5
    cr = (0.5 * r - 0.418688 * g - 0.081312 * b) + 0.5
    s = r + g + b + eps
    rn, gn = r / s, g / s                      # illumination-invariant chromaticity
    sat = (vmax - vmin) / (vmax + eps)
    return torch.cat([x, y, cb, cr, rn, gn, sat], dim=1)


def inverted_prior_stack(x, omega=0.95, k_small=3, k_large=15, t_min=0.05):
    """Filters on the INVERTED image -> illumination / transmission cues (7 ch)."""
    h = 1.0 - x
    h_min = h.min(dim=1, keepdim=True)[0]          # pixel dark channel of H (= 1 - Vmax)
    h_y = 1.0 - (0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3])
    vmax = 1.0 - h_min
    t_s = (1.0 - omega) + omega * _smooth_local_max(vmax, k_small)   # fine transmission
    t_l = (1.0 - omega) + omega * _smooth_local_max(vmax, k_large)   # coarse transmission
    e = torch.clamp(x / torch.clamp(t_l, min=t_min), 0.0, 1.0)      # inverted-dehaze result
    return torch.cat([h_min, h_y, t_s, t_l, e], dim=1), e


def exposure_stats(x, eps=1e-4):
    """Resolution-independent global statistics (8 values per image)."""
    y = 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]
    mean_y = y.mean(dim=(2, 3))
    logmean_y = torch.exp(torch.log(y + eps).mean(dim=(2, 3)))       # Reinhard "key"
    std_y = y.std(dim=(2, 3))
    mean_rgb = x.mean(dim=(2, 3))                                     # white-balance cue
    mean_vmax = x.max(dim=1, keepdim=True)[0].mean(dim=(2, 3))
    dark_frac = (y < 0.02).float().mean(dim=(2, 3))                   # share of near-black pixels
    # 1 + 1 + 1 + 3 + 1 + 1 = 8 values
    return torch.cat([mean_y, logmean_y, std_y, mean_rgb, mean_vmax, dark_frac], dim=1)  # [B, 8]


# --------------------------------------------------------------------------- #
#  Building blocks
# --------------------------------------------------------------------------- #
class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class MultiScaleDW(nn.Module):
    """Half channels: 3x3 dw (local); half: 3x3 dw dilation 3 (wider context)."""
    def __init__(self, c):
        super().__init__()
        self.h = c // 2
        self.local = nn.Conv2d(self.h, self.h, 3, padding=1, groups=self.h)
        self.wide = nn.Conv2d(c - self.h, c - self.h, 3, padding=3, dilation=3, groups=c - self.h)

    def forward(self, x):
        a, b = x[:, :self.h], x[:, self.h:]
        return torch.cat([self.local(a), self.wide(b)], dim=1)


class BranchUnit(nn.Module):
    """NAFNet-style gated unit: x + W2 * SG( W1 * DW(x) )."""
    def __init__(self, c):
        super().__init__()
        self.dw = MultiScaleDW(c)
        self.pw1 = nn.Conv2d(c, 2 * c, 1)
        self.sg = SimpleGate()
        self.pw2 = nn.Conv2d(c, c, 1)
        self.beta = nn.Parameter(torch.zeros(1, c, 1, 1))   # residual starts at identity

    def forward(self, x):
        return x + self.beta * self.pw2(self.sg(self.pw1(self.dw(x))))


class DualInversionBlock(nn.Module):
    """Process both domains, then exchange information with a spatial cross-gate."""
    def __init__(self, c):
        super().__init__()
        self.dir_unit = BranchUnit(c)
        self.inv_unit = BranchUnit(c)
        self.cross = nn.Conv2d(2 * c, 2 * c, 1)

    def forward(self, f_dir, f_inv):
        f_dir = self.dir_unit(f_dir)
        f_inv = self.inv_unit(f_inv)
        g_dir, g_inv = torch.sigmoid(self.cross(torch.cat([f_dir, f_inv], dim=1))).chunk(2, dim=1)
        # each domain is re-weighted by a gate computed from BOTH domains
        return f_dir * (1.0 + g_dir), f_inv * (1.0 + g_inv)


class Head(nn.Module):
    def __init__(self, c, out_c):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(c, c, 3, padding=1, groups=c),
            nn.Conv2d(c, c // 2, 1),
            nn.LeakyReLU(0.1, inplace=True),
            nn.Conv2d(c // 2, out_c, 1),
        )

    def forward(self, x):
        return self.body(x)


# --------------------------------------------------------------------------- #
#  Network
# --------------------------------------------------------------------------- #
@_register
class DIFIENetV2(nn.Module):
    def __init__(self, base_channels=24, num_blocks=4, stats_hidden=16,
                 omega=0.95, k_large=15, clamp_in_train=False):
        super().__init__()
        c = base_channels
        self.omega, self.k_large = omega, k_large
        self.clamp_in_train = clamp_in_train

        self.stem_dir = nn.Sequential(nn.Conv2d(9, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.stem_inv = nn.Sequential(nn.Conv2d(7, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))

        # exposure-statistics FiLM: 8 stats -> (gamma, beta) for both branches
        self.stats_mlp = nn.Sequential(nn.Linear(8, stats_hidden), nn.GELU(),
                                       nn.Linear(stats_hidden, 4 * c))
        nn.init.zeros_(self.stats_mlp[-1].weight)   # FiLM starts as identity
        nn.init.zeros_(self.stats_mlp[-1].bias)

        self.blocks = nn.ModuleList([DualInversionBlock(c) for _ in range(num_blocks)])

        self.head_l = Head(c, 1)   # luminance delta  <- inverted (illumination) branch
        self.head_r = Head(c, 3)   # colour delta     <- direct (reflectance) branch

    def forward(self, x):
        s_dir = direct_prior_stack(x)
        s_inv, _ = inverted_prior_stack(x, omega=self.omega, k_large=self.k_large)

        f_dir = self.stem_dir(s_dir)
        f_inv = self.stem_inv(s_inv)

        gb = self.stats_mlp(exposure_stats(x))[:, :, None, None]
        g_d, b_d, g_i, b_i = gb.chunk(4, dim=1)
        f_dir = f_dir * (1.0 + g_d) + b_d
        f_inv = f_inv * (1.0 + g_i) + b_i

        for blk in self.blocks:
            f_dir, f_inv = blk(f_dir, f_inv)

        d_l = self.head_l(f_inv)          # [B,1,H,W]  unbounded (as in Multinex)
        d_r = self.head_r(f_dir)          # [B,3,H,W]
        out = x + d_l * d_r

        # Clamping during training kills gradients for overshooting pixels;
        # clamp only at inference so saved images / metrics stay in range.
        if self.training and not self.clamp_in_train:
            return out
        return torch.clamp(out, 0.0, 1.0)


# --------------------------------------------------------------------------- #
#  Self-test:  python difie2_arch.py
# --------------------------------------------------------------------------- #
if __name__ == '__main__':
    net = DIFIENetV2()
    n = sum(p.numel() for p in net.parameters())
    print(f'params: {n:,}')
    net.eval()
    with torch.no_grad():
        for h, w in [(256, 256), (400, 600)]:
            x = torch.rand(1, 3, h, w) * 0.15
            y = net(x)
            assert y.shape == x.shape, y.shape
            print(f'{h}x{w} -> {tuple(y.shape)}  out range [{y.min():.3f}, {y.max():.3f}]')
    try:
        from thop import profile
        macs, _ = profile(net, inputs=(torch.rand(1, 3, 256, 256),), verbose=False)
        print(f'GMACs @256x256: {macs / 1e9:.3f}')
    except ImportError:
        print('pip install thop to report FLOPs')