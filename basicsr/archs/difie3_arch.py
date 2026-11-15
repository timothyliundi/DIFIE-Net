"""
DIFIE-Net v3 - Dual-Inversion Fusion Image Enhancement

Changes vs v2 (v2: 29.7K params, 19.71 dB on LOLv2-Real, train L1 ~= val error -> UNDERFITTING):

1. Inverted (illumination) branch runs at 1/inv_scale resolution.
   Illumination is smooth, so it does not need full resolution. At 1/4 resolution,
   the same dilated 3x3 convs see 4x farther (receptive field ~29 px -> ~120 px),
   and that branch costs ~16x fewer FLOPs. dL is upsampled bilinearly at the end.
   inv_scale=1 reproduces the v2 layout (use it as an ablation row).

2. Simplified Channel Attention (NAFNet SCA) in every unit.
   Multinex puts global pooling (MSEF) in every fusion block; v2 only had global
   context once (the stats FiLM). SCA = x * Conv1x1(GAP(x)), c*c params per unit.

3. Wider gated expansion in the units (pw1: c -> 2c is kept, plus a 1x1 FFN
   with SimpleGate after SCA), i.e. NAFBlock-lite. More capacity per parameter.

4. Global exposure gain on the output:
       I_hat = I * g + dL (*) dR,   g = 1 + softplus-ish scalar per image & channel
   predicted from exposure statistics + pooled deep features (after the backbone). Captures the global brightness /
   white balance correction directly, leaving dL (*) dR for the local part.

Params: c=22,B=4 -> 42,737 (default, < Multinex 44.6K) | c=20,B=4 -> 35,963 | c=24,B=3 -> 38,767
Options: extra_priors=True -> +44 (42,781) | hvi_priors=True -> +45 (42,782) | curve_iters=4 -> +153 (42,890)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.utils.registry import ARCH_REGISTRY

    def _register(cls):
        # skip if already registered (happens when this file is run directly as a
        # self-test, because importing basicsr has already imported it once)
        if cls.__name__ not in ARCH_REGISTRY:
            ARCH_REGISTRY.register()(cls)
        return cls
except Exception:
    def _register(cls):
        return cls


# --------------------------------------------------------------------------- #
#  Analytic priors (identical to v2, zero parameters)
# --------------------------------------------------------------------------- #
def _smooth_local_max(v, k):
    p = k // 2
    m = F.max_pool2d(v, k, stride=1, padding=p)
    return F.avg_pool2d(m, k, stride=1, padding=p, count_include_pad=False)


def _luma(x):
    return 0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3]


def direct_prior_stack(x, eps=1e-6):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    vmax = x.max(dim=1, keepdim=True)[0]
    vmin = x.min(dim=1, keepdim=True)[0]
    y = _luma(x)
    cb = (-0.168736 * r - 0.331264 * g + 0.5 * b) + 0.5
    cr = (0.5 * r - 0.418688 * g - 0.081312 * b) + 0.5
    s = r + g + b + eps
    sat = (vmax - vmin) / (vmax + eps)
    return torch.cat([x, y, cb, cr, r / s, g / s, sat], dim=1)          # 9 ch


def inverted_prior_stack(x, omega=0.95, k_small=3, k_large=15, t_min=0.05):
    h = 1.0 - x
    h_min = h.min(dim=1, keepdim=True)[0]
    h_y = 1.0 - _luma(x)
    vmax = 1.0 - h_min
    t_s = (1.0 - omega) + omega * _smooth_local_max(vmax, k_small)
    t_l = (1.0 - omega) + omega * _smooth_local_max(vmax, k_large)
    e = torch.clamp(x / torch.clamp(t_l, min=t_min), 0.0, 1.0)
    return torch.cat([h_min, h_y, t_s, t_l, e], dim=1)                  # 7 ch


def hvi_priors(x, k, eps=1e-8):
    """H and V maps of the HVI colour space (Yan et al., "HVI: A New Color Space for
    Low-light Image Enhancement", CVPR 2025; HVI-CIDNet code, HVIT transform).
    I (= max RGB) is not returned: the inverted branch already has 1 - max RGB.
        hue in [0,1) from HSV, S = (max - min) / max,
        C_k = sin(pi/2 * max)^k   (k learnable, init 0.2, as in HVI-CIDNet)
        H = C_k * S * cos(2 pi hue),  V = C_k * S * sin(2 pi hue)
    C_k shrinks the colour plane for very dark pixels, where hue is mostly noise."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    vmax = x.max(dim=1, keepdim=True)[0]
    vmin = x.min(dim=1, keepdim=True)[0]
    d = vmax - vmin + eps
    h_r = torch.remainder((g - b) / d, 6.0)
    h_g = 2.0 + (b - r) / d
    h_b = 4.0 + (r - g) / d
    hue = torch.where(r == vmax, h_r, torch.where(g == vmax, h_g, h_b))   # red > green > blue priority, as in HVIT
    hue = torch.where(vmin == vmax, torch.zeros_like(hue), hue) / 6.0
    sat = torch.where(vmax == 0, torch.zeros_like(vmax), (vmax - vmin) / (vmax + eps))
    c_k = (torch.sin(vmax * 0.5 * torch.pi) + eps).pow(k)
    ang = 2.0 * torch.pi * hue
    return torch.cat([c_k * sat * torch.cos(ang), c_k * sat * torch.sin(ang)], dim=1)


def extra_luma_priors(x, eps=1e-6):
    """Two extra luminance descriptors from Multinex (Brateanu et al., arXiv:2604.10359,
    Eq. 7-8): HSL lightness and the RGB L2 norm (scaled to [0, 1]). 2 ch, no parameters."""
    vmax = x.max(dim=1, keepdim=True)[0]
    vmin = x.min(dim=1, keepdim=True)[0]
    light = 0.5 * (vmax + vmin)
    l2 = torch.sqrt((x * x).sum(dim=1, keepdim=True) + eps) / (3.0 ** 0.5)
    return torch.cat([light, l2], dim=1)


# Mean ground-truth brightness of each TRAINING set (RGB mean over all pixels, gt_mean_stats.py).
# Use these as gamma targets; the test-set means (LOLv1 0.4506, LOLv2-Real 0.3688,
# LOLv2-Synthetic 0.4815) must not be used, they would leak test statistics.
GAMMA_TARGETS = {
    'lolv1': 0.4551,
    'lolv2_real': 0.4430,
    'lolv2_syn': 0.4993,
}


def resolve_gamma_target(v):
    """None, a number, or a dataset key from GAMMA_TARGETS ('lolv1', 'lolv2_real', 'lolv2_syn')."""
    if v is None or isinstance(v, (int, float)):
        return v
    key = str(v).lower().replace('-', '_')
    if key not in GAMMA_TARGETS:
        raise ValueError(f'unknown gamma_target {v!r}; use a number or one of {sorted(GAMMA_TARGETS)}')
    return GAMMA_TARGETS[key]


def gamma_match(x, target, g_min=0.1, g_max=1.0, iters=20):
    """Per-image gamma so that mean(x ** gamma) ~= target (RGB mean over all pixels).
    Same search as the gamma-matching step in the modified Multinex_arch.py
    (bisection on gamma in [0.1, 1]; gamma < 1 brightens, so images already brighter than
    the target are left unchanged). Fixed iteration count, no data-dependent break.
    target: float or tensor [B]. If target is a tensor that requires grad (gamma_learnable), gamma
    gets the exact implicit-function gradient d(gamma)/d(target) = 1 / mean(x^gamma * ln x),
    so the target can be trained; otherwise gamma is a fixed pre-processing without gradient."""
    B = x.shape[0]
    t_in = torch.as_tensor(target, dtype=x.dtype, device=x.device).reshape(-1).expand(B)
    with torch.no_grad():
        t = t_in.detach()
        xc = x.clamp(min=1e-6)
        lo = torch.full((B,), g_min, dtype=x.dtype, device=x.device)
        hi = torch.full((B,), g_max, dtype=x.dtype, device=x.device)
        for _ in range(iters):
            mid = 0.5 * (lo + hi)
            m = xc.pow(mid[:, None, None, None]).mean(dim=(1, 2, 3))
            brighter = m > t
            lo = torch.where(brighter, mid, lo)
            hi = torch.where(brighter, hi, mid)
        g = (0.5 * (lo + hi))[:, None, None, None]
    if t_in.requires_grad:
        with torch.no_grad():
            xg = xc.pow(g)
            dm_dg = (xg * torch.log(xc)).mean(dim=(1, 2, 3))[:, None, None, None]   # < 0
            dm_dg = torch.where(dm_dg.abs() < 1e-6, torch.full_like(dm_dg, -1e-6), dm_dg)
        # value stays g; gradient w.r.t. the target follows the implicit function theorem
        g = g + (t_in - t_in.detach())[:, None, None, None] / dm_dg
    return x.clamp(min=0.0).pow(g)


def exposure_stats(x, eps=1e-4):
    y = _luma(x)
    mean_y = y.mean(dim=(2, 3))
    logmean_y = torch.exp(torch.log(y + eps).mean(dim=(2, 3)))
    std_y = y.std(dim=(2, 3))
    mean_rgb = x.mean(dim=(2, 3))
    mean_vmax = x.max(dim=1, keepdim=True)[0].mean(dim=(2, 3))
    dark_frac = (y < 0.02).float().mean(dim=(2, 3))
    return torch.cat([mean_y, logmean_y, std_y, mean_rgb, mean_vmax, dark_frac], dim=1)  # [B, 8]


# --------------------------------------------------------------------------- #
#  Blocks
# --------------------------------------------------------------------------- #
class SimpleGate(nn.Module):
    clip = None    # set by DIFIENetV3(act_clip=...); limits both factors so a * b stays finite

    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        if self.clip is not None:
            a, b = a.clamp(-self.clip, self.clip), b.clamp(-self.clip, self.clip)
        return a * b


# --------------------------------------------------------------------------- #
#  Structural re-parameterisation (RepVGG, Ding et al. CVPR 2021; linear
#  over-parameterisation as in ExpandNets / ECBSR). Extra *linear* branches are
#  used only during training; reparameterize() merges each block into one plain
#  conv, so the deployed model has exactly the same parameters and FLOPs.
#  No BatchNorm, so the merge is exact (up to float rounding).
# --------------------------------------------------------------------------- #
class RepDWConv(nn.Module):
    """Training: dw3x3(dilated) + dw1x1 + alpha * identity. Deploy: one dw3x3."""
    def __init__(self, c, dilation=1):
        super().__init__()
        self.c, self.dil = c, dilation
        self.k3 = nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, groups=c)
        self.k1 = nn.Conv2d(c, c, 1, groups=c)
        self.alpha = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        return self.k3(x) + self.k1(x) + self.alpha * x

    @torch.no_grad()
    def merged(self):
        w = self.k3.weight.detach().clone()                         # [c, 1, 3, 3]
        w[:, :, 1, 1] += self.k1.weight[:, :, 0, 0] + self.alpha.view(-1, 1)
        conv = nn.Conv2d(self.c, self.c, 3, padding=self.dil, dilation=self.dil, groups=self.c)
        conv = conv.to(device=w.device, dtype=w.dtype)
        conv.weight.copy_(w)
        conv.bias.copy_(self.k3.bias + self.k1.bias)
        return conv


class RepPWConv(nn.Module):
    """Training: 1x1 + (1x1 expand -> 1x1 project) [+ alpha * identity]. Deploy: one 1x1."""
    def __init__(self, cin, cout, expand=2):
        super().__init__()
        e = expand * max(cin, cout)
        self.cin, self.cout = cin, cout
        self.direct = nn.Conv2d(cin, cout, 1)
        self.exp1 = nn.Conv2d(cin, e, 1)
        self.exp2 = nn.Conv2d(e, cout, 1)
        nn.init.zeros_(self.exp2.weight)       # expansion branch starts at zero
        nn.init.zeros_(self.exp2.bias)
        self.has_id = cin == cout
        if self.has_id:
            self.alpha = nn.Parameter(torch.zeros(1, cout, 1, 1))

    def forward(self, x):
        y = self.direct(x) + self.exp2(self.exp1(x))
        if self.has_id:
            y = y + self.alpha * x
        return y

    @torch.no_grad()
    def merged(self):
        w1 = self.exp1.weight.detach()[:, :, 0, 0]                  # [e, cin]
        w2 = self.exp2.weight.detach()[:, :, 0, 0]                  # [cout, e]
        w = self.direct.weight.detach()[:, :, 0, 0] + w2 @ w1       # [cout, cin]
        b = self.direct.bias.detach() + w2 @ self.exp1.bias.detach() + self.exp2.bias.detach()
        if self.has_id:
            w = w + torch.diag(self.alpha.detach().view(-1))
        conv = nn.Conv2d(self.cin, self.cout, 1).to(device=w.device, dtype=w.dtype)
        conv.weight.copy_(w[:, :, None, None])
        conv.bias.copy_(b)
        return conv


def _dw(c, dilation, rep):
    if rep:
        return RepDWConv(c, dilation)
    return nn.Conv2d(c, c, 3, padding=dilation, dilation=dilation, groups=c)


def _pw(cin, cout, rep):
    return RepPWConv(cin, cout) if rep else nn.Conv2d(cin, cout, 1)


class MultiScaleDW(nn.Module):
    def __init__(self, c, rep=False):
        super().__init__()
        self.h = c // 2
        self.local = _dw(self.h, 1, rep)
        self.wide = _dw(c - self.h, 3, rep)

    def forward(self, x):
        return torch.cat([self.local(x[:, :self.h]), self.wide(x[:, self.h:])], dim=1)


def _box_mean(t, k):
    """Local mean over a k x k window (integral image, O(HW)). The window is shifted
    to stay inside the image, so every pixel averages exactly k*k values - the same
    statistics a k x k training crop produces (TLC, Chu et al. ECCV 2022)."""
    H, W = t.shape[-2:]
    kh, kw = min(k, H), min(k, W)
    if kh == H and kw == W:
        return t.mean(dim=(2, 3), keepdim=True)
    dt = t.dtype
    s = F.pad(t.double(), (1, 0, 1, 0)).cumsum(2).cumsum(3)        # [B,C,H+1,W+1]
    h0 = (torch.arange(H, device=t.device) - kh // 2).clamp(0, H - kh)
    w0 = (torch.arange(W, device=t.device) - kw // 2).clamp(0, W - kw)
    h1, w1 = h0 + kh, w0 + kw
    a = s.index_select(2, h1).index_select(3, w1)
    b = s.index_select(2, h0).index_select(3, w1)
    c = s.index_select(2, h1).index_select(3, w0)
    d = s.index_select(2, h0).index_select(3, w0)
    return ((a - b - c + d) / (kh * kw)).to(dt)


class _LayerNormFunction(torch.autograd.Function):
    """Channel LayerNorm with a hand-written backward (as in NAFNet). Works in the normal
    NCHW layout and saves only y, var and weight, so training uses less memory than
    autograd through the plain formula, without changing the memory layout."""
    @staticmethod
    @torch.amp.custom_fwd(device_type='cuda', cast_inputs=torch.float32)
    def forward(ctx, x, weight, bias, eps):
        ctx.eps = eps
        mu = x.mean(1, keepdim=True)
        var = (x - mu).pow(2).mean(1, keepdim=True)
        y = (x - mu) / (var + eps).sqrt()
        ctx.save_for_backward(y, var, weight)
        return weight * y + bias

    @staticmethod
    @torch.amp.custom_bwd(device_type='cuda')
    def backward(ctx, grad_output):
        y, var, weight = ctx.saved_tensors
        g = grad_output * weight
        mean_g = g.mean(dim=1, keepdim=True)
        mean_gy = (g * y).mean(dim=1, keepdim=True)
        gx = (g - y * mean_gy - mean_g) / (var + ctx.eps).sqrt()
        gw = (grad_output * y).sum(dim=(0, 2, 3), keepdim=True)
        gb = grad_output.sum(dim=(0, 2, 3), keepdim=True)
        return gx, gw, gb, None


class LayerNorm2d(nn.Module):
    """Per-pixel LayerNorm over channels (as in NAFNet, Chen et al. ECCV 2022). 2c params.
    Training: custom memory-saving backward. Inference / export: the plain formula.
    Both compute (x - mean_c) / sqrt(var_c + eps) * w + b, so checkpoints are unaffected."""
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(1, c, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.eps = eps

    def forward(self, x):
        if torch.is_grad_enabled() and not torch.jit.is_tracing():
            return _LayerNormFunction.apply(x, self.weight, self.bias, self.eps)
        mu = x.mean(dim=1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=1, keepdim=True)
        return (x - mu) / torch.sqrt(var + self.eps) * self.weight + self.bias


class NAFUnitLite(nn.Module):
    """x -> x + b1 * pw2( SCA( SG( pw1( DW(x) ) ) ) ) -> y + b2 * ffn2( SG( ffn1(y) ) )"""
    def __init__(self, c, ffn_ratio=1, rep=False, norm=False):
        super().__init__()
        # norm=True: NAFNet-style LayerNorm before the spatial mixer and before the FFN
        self.n1 = LayerNorm2d(c) if norm else nn.Identity()
        self.n2 = LayerNorm2d(c) if norm else nn.Identity()
        self.sca_window = None    # set at test time only (see DIFIENetV3.sca_window)
        self.dw = MultiScaleDW(c, rep)
        self.pw1 = _pw(c, 2 * c, rep)
        self.sg = SimpleGate()
        self.sca = nn.Conv2d(c, c, 1)                # applied to GAP(x): global channel attention
        self.pw2 = _pw(c, c, rep)
        self.ffn1 = _pw(c, 2 * c * ffn_ratio, rep)
        self.ffn2 = _pw(c * ffn_ratio, c, rep)
        self.b1 = nn.Parameter(torch.zeros(1, c, 1, 1))
        self.b2 = nn.Parameter(torch.zeros(1, c, 1, 1))

    def forward(self, x):
        t = self.sg(self.pw1(self.dw(self.n1(x))))
        if self.training or self.sca_window is None:
            m = t.mean(dim=(2, 3), keepdim=True)            # global (as trained on crops)
        else:
            m = _box_mean(t, self.sca_window)                 # local window = training crop size
        t = t * self.sca(m)
        y = x + self.b1 * self.pw2(t)
        return y + self.b2 * self.ffn2(self.sg(self.ffn1(self.n2(y))))


def _down(t, size):
    return t if t.shape[-2:] == size else F.adaptive_avg_pool2d(t, size)


def _up(t, size):
    return t if t.shape[-2:] == size else F.interpolate(t, size=size, mode='bilinear', align_corners=False)


class DualInversionBlock(nn.Module):
    """Direct branch at full res, inverted branch at low res; cross-gate at low res."""
    def __init__(self, c, rep=False, norm=False):
        super().__init__()
        self.dir_unit = NAFUnitLite(c, rep=rep, norm=norm)
        self.inv_unit = NAFUnitLite(c, rep=rep, norm=norm)
        self.cross = nn.Conv2d(2 * c, 2 * c, 1)

    def forward(self, f_dir, f_inv):
        f_dir = self.dir_unit(f_dir)
        f_inv = self.inv_unit(f_inv)
        lo, hi = f_inv.shape[-2:], f_dir.shape[-2:]
        g = torch.sigmoid(self.cross(torch.cat([_down(f_dir, lo), f_inv], dim=1)))
        g_dir, g_inv = g.chunk(2, dim=1)
        return f_dir * (1.0 + _up(g_dir, hi)), f_inv * (1.0 + g_inv)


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
class DIFIENetV3(nn.Module):
    def __init__(self, base_channels=22, num_blocks=4, inv_scale=4, stats_hidden=16,
                 omega=0.95, k_large=15, use_global_gain=True, clamp_in_train=False,
                 sca_window=None, extra_priors=False, hvi_priors=False, rep_branches=False,
                 curve_iters=0, act_clip=1e4, gain_clip=6.0, norm=False, prior_set='full',
                 gamma_target=None, gamma_learnable=False):
        # gamma_learnable: the gamma target becomes gamma_target + a trainable offset (init 0),
        #   learned from the TRAINING loss only. Use it with gamma_gt_in_train: false (otherwise the
        #   target is never used in training and cannot learn). +1 parameter.
        # gamma_target: if set (a number, or 'lolv1' / 'lolv2_real' / 'lolv2_syn' = the TRAINING-set
        #   mean GT brightness from GAMMA_TARGETS), the input is first
        #   gamma-corrected so its mean matches the target (gamma_match); everything after
        #   (priors, output skip) works on the corrected image. forward(x, gt_mean=...) can
        #   override the target per image (used in training with gamma_gt_in_train).
        # prior_set: 'full' = 9 direct + 7 inverted maps (default, all earlier runs).
        #   'minimal' = 3 direct (Y, Cb, Cr: a lossless linear re-coding of RGB) +
        #   4 inverted (t at 15x15 and E = x / t, 3 ch): the prior-count ablation.
        # norm: NAFNet-style LayerNorm in every unit (+2c params per norm, 16 norms with 4 blocks)
        # act_clip / gain_clip: zero-parameter numerical safeguards (None = off).
        # Block outputs are limited to +-act_clip and the gain logit to +-gain_clip
        # (exp(6) = 403x). Normal activations are far inside both limits, so trained
        # checkpoints behave identically; they only stop the SimpleGate products
        # overflowing fp32 on extremely dark images (LOLv2-Real 00698/00699, seen when
        # training without EMA at lr 3e-4 in the Multinex/Restormer pipeline).
        # curve_iters: if > 0 (needs use_global_gain), replace the linear gain x * g with a
        # global light-enhancement curve applied curve_iters times per RGB channel
        # (Zero-DCE, Guo et al. CVPR 2020; LiteIE, Bai et al. 2025):
        #     y <- y + a_i * y * (1 - y),   a_i = tanh(.) in [-1, 1], one a_i per channel
        # It lifts dark pixels much more than bright ones, keeps [0, 1] and is monotonic.
        # a_i = 0 at init -> identity. Adds 51 * (curve_iters - 1) params (+153 for 4).
        # rep_branches: structural re-parameterisation of every depthwise and pointwise
        # conv in the dual-inversion units (training-time branches only). Call
        # reparameterize() after training (reparam_convert.py) to merge them; the merged
        # model has exactly the parameters of rep_branches=False.
        # hvi_priors: add the H and V maps of the HVI colour space (HVI-CIDNet) to the
        # direct (colour) branch input: 9 -> 11 channels, +2*base_channels + 1 params
        # (the +1 is the learnable density k, initialised to 0.2 as in HVI-CIDNet).
        # extra_priors: add Multinex's HSL-lightness and L2-norm luminance priors to the
        # inverted (illumination) branch input: 7 -> 9 channels, +2*base_channels params.
        # sca_window: TEST-TIME ONLY, no parameters. If set (e.g. 256 = training gt_size),
        # SCA averages over a local window matching the training crop instead of the
        # whole image, removing the crop-vs-full-image mismatch of global pooling.
        # Same checkpoint works with or without it.
        super().__init__()
        c = base_channels
        self.inv_scale = inv_scale
        self.omega, self.k_large = omega, k_large
        self.use_global_gain = use_global_gain
        self.clamp_in_train = clamp_in_train
        self.act_clip, self.gain_clip = act_clip, gain_clip
        self.gamma_target = resolve_gamma_target(gamma_target)
        if gamma_learnable:
            assert self.gamma_target is not None, 'gamma_learnable needs gamma_target'
            self.gamma_delta = nn.Parameter(torch.zeros(1))
        else:
            self.gamma_delta = None

        self.use_hvi = hvi_priors
        if hvi_priors:
            self.hvi_k = nn.Parameter(torch.full([1], 0.2))
        assert prior_set in ('full', 'minimal'), prior_set
        self.prior_set = prior_set
        k_dir = 3 if prior_set == 'minimal' else 9
        k_dir += 2 if hvi_priors else 0
        self.stem_dir = nn.Sequential(nn.Conv2d(k_dir, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))
        self.extra_priors = extra_priors
        k_inv = 4 if prior_set == 'minimal' else 7
        k_inv += 2 if extra_priors else 0
        self.stem_inv = nn.Sequential(nn.Conv2d(k_inv, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))

        # stats -> FiLM for both branches (4c)
        self.stats_mlp = nn.Sequential(nn.Linear(8, stats_hidden), nn.GELU(),
                                       nn.Linear(stats_hidden, 4 * c))
        nn.init.zeros_(self.stats_mlp[-1].weight)
        nn.init.zeros_(self.stats_mlp[-1].bias)

        self.blocks = nn.ModuleList([DualInversionBlock(c, rep=rep_branches, norm=norm) for _ in range(num_blocks)])
        for m in self.blocks.modules():
            if isinstance(m, SimpleGate):
                m.clip = act_clip
        if sca_window:
            for blk in self.blocks:
                blk.dir_unit.sca_window = sca_window
                blk.inv_unit.sca_window = max(1, sca_window // inv_scale)
        self.head_l = Head(c, 1)
        self.head_r = Head(c, 3)

        # Global exposure gain predicted AFTER the backbone, from input statistics
        # plus pooled deep features of both branches. v2's diagnosis showed input
        # statistics alone cannot tell the target exposure (brightness regressed to
        # the mean: train ratio median 0.985 but 27% of images off by >20%), so
        # the gain needs scene content, not just how dark the input is.
        self.curve_iters = int(curve_iters) if use_global_gain else 0
        if use_global_gain:
            n_out = 3 * self.curve_iters if self.curve_iters > 0 else 3
            self.gain_mlp = nn.Sequential(nn.Linear(8 + 2 * c, stats_hidden), nn.GELU(),
                                          nn.Linear(stats_hidden, n_out))
            nn.init.zeros_(self.gain_mlp[-1].weight)
            nn.init.zeros_(self.gain_mlp[-1].bias)

    def current_gamma_target(self):
        if self.gamma_delta is None:
            return self.gamma_target
        return (self.gamma_target + self.gamma_delta).clamp(0.05, 0.95)

    def forward(self, x, gt_mean=None):
        if self.gamma_target is not None:
            x = gamma_match(x, self.current_gamma_target() if gt_mean is None else gt_mean)
        H, W = x.shape[-2:]
        s = self.inv_scale
        lo = (max(1, -(-H // s)), max(1, -(-W // s)))   # ceil division

        # priors computed at full res (dark channel needs it), then pooled for the inv branch
        s_dir = direct_prior_stack(x)
        if self.prior_set == 'minimal':
            s_dir = s_dir[:, 3:6]                       # Y, Cb, Cr
        if self.use_hvi:
            s_dir = torch.cat([s_dir, hvi_priors(x, self.hvi_k)], dim=1)
        f_dir = self.stem_dir(s_dir)
        s_inv = inverted_prior_stack(x, omega=self.omega, k_large=self.k_large)
        if self.prior_set == 'minimal':
            s_inv = s_inv[:, 3:7]                       # t (15x15), E = x / t (RGB)
        if self.extra_priors:
            s_inv = torch.cat([s_inv, extra_luma_priors(x)], dim=1)
        f_inv = self.stem_inv(_down(s_inv, lo))

        stats = exposure_stats(x)
        film = self.stats_mlp(stats)[:, :, None, None]
        g_d, b_d, g_i, b_i = film.chunk(4, dim=1)
        f_dir = f_dir * (1.0 + g_d) + b_d
        f_inv = f_inv * (1.0 + g_i) + b_i

        for blk in self.blocks:
            f_dir, f_inv = blk(f_dir, f_inv)
            if self.act_clip is not None:
                f_dir = f_dir.clamp(-self.act_clip, self.act_clip)
                f_inv = f_inv.clamp(-self.act_clip, self.act_clip)

        d_l = _up(self.head_l(f_inv), (H, W))      # smooth luminance delta
        d_r = self.head_r(f_dir)                    # full-res colour delta

        if self.use_global_gain:
            # exp(0) = 1 at init -> identity; range is free but positive
            ctx = torch.cat([stats, f_dir.mean(dim=(2, 3)), f_inv.mean(dim=(2, 3))], dim=1)
            if self.curve_iters > 0:
                a = torch.tanh(self.gain_mlp(ctx)).view(-1, self.curve_iters, 3, 1, 1)
                y = x
                for i in range(self.curve_iters):
                    y = y + a[:, i] * y * (1.0 - y)
                out = y + d_l * d_r
            else:
                logit = self.gain_mlp(ctx)
                if self.gain_clip is not None:
                    logit = logit.clamp(-self.gain_clip, self.gain_clip)
                gain = torch.exp(logit)[:, :, None, None]   # [B,3,1,1]
                out = x * gain + d_l * d_r
        else:
            out = x + d_l * d_r

        if self.training and not self.clamp_in_train:
            return out
        return torch.clamp(out, 0.0, 1.0)

    @torch.no_grad()
    def reparameterize(self):
        """Merge all RepDWConv / RepPWConv branches into plain convs, in place.
        Afterwards the state_dict matches a model built with rep_branches=False."""
        targets = [(name, m) for name, m in self.named_modules() if isinstance(m, (RepDWConv, RepPWConv))]
        for name, m in targets:
            parent_name, _, attr = name.rpartition('.')
            parent = self.get_submodule(parent_name) if parent_name else self
            setattr(parent, attr, m.merged())
        return self


if __name__ == '__main__':
    # re-parameterisation check: merged model must give the same output and the plain param count
    torch.manual_seed(0)
    rep = DIFIENetV3(inv_scale=1, rep_branches=True)
    for n_, p_ in rep.named_parameters():                 # perturb so every branch is non-trivial
        p_.data.add_(0.05 * torch.randn_like(p_))
    rep.eval()
    x = torch.rand(1, 3, 128, 192) * 0.2
    with torch.no_grad():
        y_rep = rep(x)
        n_train = sum(p.numel() for p in rep.parameters())
        rep.reparameterize()
        y_dep = rep(x)
    n_dep = sum(p.numel() for p in rep.parameters())
    plain = DIFIENetV3(inv_scale=1)
    plain.load_state_dict(rep.state_dict(), strict=True)
    with torch.no_grad():
        y_plain = plain.eval()(x)
    print(f'rep_branches: training params {n_train:,} -> deployed {n_dep:,} '
          f'(plain model {sum(p.numel() for p in plain.parameters()):,})')
    print(f'  max |merged - branches| = {(y_rep - y_dep).abs().max().item():.2e}, '
          f'max |plain - merged| = {(y_plain - y_dep).abs().max().item():.2e}')
    for cfg in [dict(), dict(inv_scale=1), dict(inv_scale=1, extra_priors=True), dict(inv_scale=1, hvi_priors=True),
                dict(inv_scale=1, curve_iters=4), dict(inv_scale=1, norm=True),
                dict(inv_scale=1, norm=True, base_channels=19), dict(inv_scale=1, norm=True, base_channels=18),
                dict(inv_scale=1, norm=True, base_channels=19, prior_set='minimal')]:
        net = DIFIENetV3(**cfg)
        n = sum(p.numel() for p in net.parameters())
        print(f'{cfg or "default"}: params {n:,}')
        net.eval()
        with torch.no_grad():
            for h, w in [(256, 256), (400, 600), (397, 601)]:
                x = torch.rand(1, 3, h, w) * 0.15
                y = net(x)
                assert y.shape == x.shape, (y.shape, x.shape)
        print('  shapes OK for 256x256, 400x600, 397x601')
    net = DIFIENetV3().train()
    y = net(torch.rand(2, 3, 128, 128) * 0.2)
    y.mean().backward()
    print('backward OK')
    # LayerNorm: custom backward must match autograd through the plain formula
    ln = LayerNorm2d(5).double()
    with torch.no_grad():
        ln.weight.uniform_(0.5, 1.5)
        ln.bias.uniform_(-0.5, 0.5)
    xa = torch.randn(2, 5, 7, 9, dtype=torch.double, requires_grad=True)
    xb = xa.detach().clone().requires_grad_(True)
    gout = torch.randn(2, 5, 7, 9, dtype=torch.double)
    ya = ln(xa)                                            # custom function
    ya.backward(gout)
    ga, gwa, gba = xa.grad, ln.weight.grad.clone(), ln.bias.grad.clone()
    ln.weight.grad = None
    ln.bias.grad = None
    mu = xb.mean(1, keepdim=True)
    var = (xb - mu).pow(2).mean(1, keepdim=True)
    yb = (xb - mu) / torch.sqrt(var + ln.eps) * ln.weight + ln.bias   # plain formula
    yb.backward(gout)
    err = max((ya - yb).abs().max().item(), (ga - xb.grad).abs().max().item(),
              (gwa - ln.weight.grad).abs().max().item(), (gba - ln.bias.grad).abs().max().item())
    print(f'LayerNorm custom backward vs autograd: max difference {err:.1e} (should be < 1e-10)')
    assert err < 1e-8
    # gamma matching: output mean must hit the target (images darker than the target)
    xg = torch.rand(3, 3, 64, 96) * torch.tensor([0.05, 0.1, 0.2]).view(3, 1, 1, 1)
    tg = [GAMMA_TARGETS['lolv1'], GAMMA_TARGETS['lolv2_real'], GAMMA_TARGETS['lolv2_syn']]
    yg = gamma_match(xg, torch.tensor(tg))
    print(f'gamma_match means (targets {tg}):', [round(v, 4) for v in yg.mean(dim=(1, 2, 3)).tolist()])
    net = DIFIENetV3(inv_scale=1, norm=True, base_channels=19, gamma_target='lolv2_real').eval()
    assert net.gamma_target == GAMMA_TARGETS['lolv2_real']
    with torch.no_grad():
        assert net(xg).shape == xg.shape
    print('gamma_target model OK')
    # learnable target: gradient must reach gamma_delta and match a finite-difference estimate
    net = DIFIENetV3(inv_scale=1, norm=True, base_channels=19, gamma_target='lolv2_real', gamma_learnable=True).double()
    xl = (torch.rand(2, 3, 32, 48, dtype=torch.double) * 0.15)
    f = lambda d: gamma_match(xl, torch.tensor([0.443 + d], dtype=torch.double)).sum()
    tt = torch.tensor([0.443], dtype=torch.double, requires_grad=True)
    gamma_match(xl, tt).sum().backward()
    fd = (f(1e-4) - f(-1e-4)) / 2e-4
    print(f'learnable gamma target: autograd {tt.grad.item():.4f} vs finite difference {fd.item():.4f}')
    net.train()(xl.float().double()).mean().backward()
    assert net.gamma_delta.grad is not None and torch.isfinite(net.gamma_delta.grad).all()
    print(f'gamma_learnable OK: params {sum(p.numel() for p in net.parameters()):,} (+1), grad {net.gamma_delta.grad.item():.3e}')
    try:
        from thop import profile
        macs, _ = profile(DIFIENetV3().eval(), inputs=(torch.rand(1, 3, 256, 256),), verbose=False)
        print(f'GMACs @256x256: {macs / 1e9:.3f}')
    except ImportError:
        pass
