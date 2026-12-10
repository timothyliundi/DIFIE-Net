"""
DIFIE-Unfold - DIFIE-Net turned into a weight-shared, multi-stage deep-unfolding network.

Idea (credit: deep unfolding as in URetinex-Net, Wu et al. CVPR 2022, and UnfoldIR, He et al.
arXiv:2505.06683; the blocks, priors and output head are DIFIE-Net's own):

Retinex model  x = R * L   (R: reflectance = enhanced image, 3 ch; L: illumination, 1 ch)

  init (0 params):  L0 = t(x)  (inverted dark-channel transmission, 15x15, as in DIFIE's inverted priors)
                    R0 = E = x / max(L0, 0.05)

  for stage k = 1..K   (the dual-inversion blocks and heads are SHARED by all stages)
    1. data step: closed-form minimiser, per pixel, of
           1/2 ||x - R L||^2 + lam/2 ||L - L_prev||^2 + mu/2 ||R - R_prev||^2
       alternating L then R (lam_k, mu_k: 2 learnable positive scalars per stage):
           L_hat = (sum_c R_c x_c + lam L) / (sum_c R_c^2 + lam)
           R_hat = (L_hat x + mu R) / (L_hat^2 + mu)
    2. prior step (learned, replaces the proximal operator):
           zero-param prior maps computed from the CURRENT estimates (see below) -> per-stage stems
           -> + features of the previous stage (feature memory) -> FiLM (exposure stats + stage embedding)
           -> shared dual-inversion blocks -> shared heads:
           L_k = max(L_hat + dL, 0.05)          (inverted / illumination branch)
           R_k = R_hat + dR                     (direct / colour branch)
  output: y = R_K * g,   g = exp(gain_mlp([stats, pooled features]))  (global exposure, as in DIFIE)

Prior maps per stage (progressive_priors=True: "few maps first, more later"):
  stage 1  (chroma of a dark image is mostly noise):
     direct   : R_hat (3), Y(R_hat)                                       -> 4 ch
     inverted : L_hat, 1 - Y(x), t3(x)                                    -> 3 ch
  stage >= 2 (computed from the brighter current estimate, so chroma is meaningful):
     direct   : direct_prior_stack(R_hat)  (RGB, Y, Cb, Cr, r/s, g/s, sat)  -> 9 ch
     inverted : L_hat, inverted_prior_stack(x)  (7 ch)                     -> 8 ch
  progressive_priors=False uses the stage >= 2 sets in every stage (ablation).

Weight sharing: num_stages * blocks_per_stage block passes for the parameters of blocks_per_stage blocks.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as _ckpt

try:
    from basicsr.archs.difie3_arch import (DualInversionBlock, Head, SimpleGate, exposure_stats, _luma, gamma_match,
                                           resolve_gamma_target, _smooth_local_max, direct_prior_stack, inverted_prior_stack)
except ImportError:                                    # standalone use / self-test next to difie3_arch.py
    from difie3_arch import (DualInversionBlock, Head, SimpleGate, exposure_stats, _luma, gamma_match,
                             resolve_gamma_target, _smooth_local_max, direct_prior_stack, inverted_prior_stack)

try:
    from basicsr.utils.registry import ARCH_REGISTRY

    def _register(cls):
        if cls.__name__ not in ARCH_REGISTRY:
            ARCH_REGISTRY.register()(cls)
        return cls
except Exception:
    def _register(cls):
        return cls


def _inv_softplus(v):
    return float(torch.log(torch.expm1(torch.tensor(float(v)))))


def _transmission(x, k, omega=0.95):
    vmax = x.max(dim=1, keepdim=True)[0]
    return (1.0 - omega) + omega * _smooth_local_max(vmax, k)


def _stem(cin, c):
    return nn.Sequential(nn.Conv2d(cin, c, 1), nn.Conv2d(c, c, 3, padding=1, groups=c))


def _zero_last(head):
    nn.init.zeros_(head.body[-1].weight)
    nn.init.zeros_(head.body[-1].bias)
    return head


@_register
class DIFIEUnfold(nn.Module):
    def __init__(self, base_channels=19, num_stages=3, blocks_per_stage=2, norm=True,
                 progressive_priors=True, stats_hidden=16, omega=0.95, k_large=15,
                 l_min=0.05, lam_init=0.1, mu_init=0.1, act_clip=1e4, gain_clip=6.0,
                 gamma_target=None, gamma_learnable=False, grad_checkpoint=False):
        # gamma_learnable: trainable offset on gamma_target (see difie3_arch); use gamma_gt_in_train: false
        # gamma_target: optional brightness matching of the input (see difie3_arch.gamma_match):
        #   a number or 'lolv1' / 'lolv2_real' / 'lolv2_syn' (TRAINING-set GT means, GAMMA_TARGETS)
        super().__init__()
        c = base_channels
        self.K, self.c = num_stages, c
        self.grad_checkpoint = grad_checkpoint
        self.progressive = progressive_priors
        self.omega, self.k_large, self.l_min = omega, k_large, l_min
        self.act_clip, self.gain_clip = act_clip, gain_clip
        self.gamma_target = resolve_gamma_target(gamma_target)
        if gamma_learnable:
            assert self.gamma_target is not None, 'gamma_learnable needs gamma_target'
            self.gamma_delta = nn.Parameter(torch.zeros(1))
        else:
            self.gamma_delta = None

        # per-stage data-step weights (positive through softplus)
        self.lam = nn.Parameter(torch.full([num_stages], _inv_softplus(lam_init)))
        self.mu = nn.Parameter(torch.full([num_stages], _inv_softplus(mu_init)))

        # per-stage stems (cheap 1x1 + 3x3 depthwise), sized for that stage's prior maps
        def n_dir(k):
            return 4 if (self.progressive and k == 0) else 9

        def n_inv(k):
            return 3 if (self.progressive and k == 0) else 8
        self.stem_dir = nn.ModuleList([_stem(n_dir(k), c) for k in range(num_stages)])
        self.stem_inv = nn.ModuleList([_stem(n_inv(k), c) for k in range(num_stages)])

        # FiLM from exposure stats (shared) + a learned per-stage offset
        self.stats_mlp = nn.Sequential(nn.Linear(8, stats_hidden), nn.GELU(), nn.Linear(stats_hidden, 4 * c))
        nn.init.zeros_(self.stats_mlp[-1].weight)
        nn.init.zeros_(self.stats_mlp[-1].bias)
        self.stage_film = nn.Parameter(torch.zeros(num_stages, 4 * c))

        # SHARED backbone and heads
        self.blocks = nn.ModuleList([DualInversionBlock(c, norm=norm) for _ in range(blocks_per_stage)])
        for m in self.blocks.modules():
            if isinstance(m, SimpleGate):
                m.clip = act_clip
        self.head_l = _zero_last(Head(c, 1))   # zero-init: each stage starts as its pure data step
        self.head_r = _zero_last(Head(c, 3))

        self.gain_mlp = nn.Sequential(nn.Linear(8 + 2 * c, stats_hidden), nn.GELU(), nn.Linear(stats_hidden, 3))
        nn.init.zeros_(self.gain_mlp[-1].weight)
        nn.init.zeros_(self.gain_mlp[-1].bias)

    # ---------------------------------------------------------------- priors
    def _priors(self, k, x_maps, r_hat, l_hat):
        # x_maps: maps of the input x, computed once per forward (they do not change between stages)
        r = r_hat.clamp(0.0, 1.0)
        if self.progressive and k == 0:
            s_dir = torch.cat([r, _luma(r)], dim=1)                                        # 4
            s_inv = torch.cat([l_hat, x_maps['inv_lum']], dim=1)                           # 3
        else:
            s_dir = direct_prior_stack(r)                                                  # 9
            s_inv = torch.cat([l_hat, x_maps['inv_full']], dim=1)                          # 8
        return s_dir, s_inv

    def _clip(self, t):
        return t if self.act_clip is None else t.clamp(-self.act_clip, self.act_clip)

    # ---------------------------------------------------------------- forward
    def current_gamma_target(self):
        if self.gamma_delta is None:
            return self.gamma_target
        return (self.gamma_target + self.gamma_delta).clamp(0.05, 0.95)

    def forward(self, x, gt_mean=None):
        if self.gamma_target is not None:
            x = gamma_match(x, self.current_gamma_target() if gt_mean is None else gt_mean)
        lam = F.softplus(self.lam)
        mu = F.softplus(self.mu)
        stats = exposure_stats(x)
        film_s = self.stats_mlp(stats)

        L = _transmission(x, self.k_large, self.omega)                 # [B,1,H,W]
        R = (x / L.clamp(min=self.l_min)).clamp(0.0, 1.0)              # E = x / t
        x_maps = {}
        if self.progressive:
            x_maps['inv_lum'] = torch.cat([1.0 - _luma(x), _transmission(x, 3, self.omega)], dim=1)
        if self.K > 1 or not self.progressive:
            x_maps['inv_full'] = inverted_prior_stack(x, omega=self.omega, k_large=self.k_large)
        f_dir = f_inv = None
        for k in range(self.K):
            # 1. data step (closed form)
            L_hat = ((R * x).sum(1, keepdim=True) + lam[k] * L) / ((R * R).sum(1, keepdim=True) + lam[k])
            L_hat = L_hat.clamp(min=self.l_min)
            R_hat = (L_hat * x + mu[k] * R) / (L_hat * L_hat + mu[k])

            # 2. prior step (learned, shared blocks)
            s_dir, s_inv = self._priors(k, x_maps, R_hat, L_hat)
            g_dir = self.stem_dir[k](s_dir)
            g_inv = self.stem_inv[k](s_inv)
            if f_dir is not None:                                      # feature memory across stages
                g_dir = g_dir + f_dir
                g_inv = g_inv + f_inv
            film = (film_s + self.stage_film[k])[:, :, None, None]
            gd, bd, gi, bi = film.chunk(4, dim=1)
            f_dir = g_dir * (1.0 + gd) + bd
            f_inv = g_inv * (1.0 + gi) + bi
            for blk in self.blocks:
                if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                    # same computation, activations recomputed in backward (saves GPU memory, ~1.3x slower step)
                    f_dir, f_inv = _ckpt(blk, f_dir, f_inv, use_reentrant=False)
                else:
                    f_dir, f_inv = blk(f_dir, f_inv)
                f_dir, f_inv = self._clip(f_dir), self._clip(f_inv)

            L = (L_hat + self.head_l(f_inv)).clamp(min=self.l_min)
            R = R_hat + self.head_r(f_dir)

        ctx = torch.cat([stats, f_dir.mean(dim=(2, 3)), f_inv.mean(dim=(2, 3))], dim=1)
        logit = self.gain_mlp(ctx)
        if self.gain_clip is not None:
            logit = logit.clamp(-self.gain_clip, self.gain_clip)
        out = R * torch.exp(logit)[:, :, None, None]
        if self.training:
            return out
        return out.clamp(0.0, 1.0)


if __name__ == '__main__':
    torch.manual_seed(0)
    for cfg in [dict(), dict(progressive_priors=False), dict(base_channels=16), dict(base_channels=22),
                dict(num_stages=2), dict(blocks_per_stage=1), dict(num_stages=1, blocks_per_stage=4)]:
        net = DIFIEUnfold(**cfg)
        n = sum(p.numel() for p in net.parameters())
        net.eval()
        with torch.no_grad():
            for h, w in [(256, 256), (400, 600), (397, 601)]:
                x = torch.rand(1, 3, h, w) * 0.15
                y = net(x)
                assert y.shape == x.shape and torch.isfinite(y).all(), (cfg, y.shape)
        print(f'{cfg or "default (c19, K3, B2, progressive)"}: params {n:,}  shapes OK')
    # at init (zero heads, zero FiLM/gain) the output must equal the pure unfolding of the data steps
    net = DIFIEUnfold().train()
    x = torch.rand(2, 3, 96, 96) * 0.2
    y = net(x)
    y.mean().backward()
    bad = [n_ for n_, p in net.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, gradients finite')
    print(f'learned data-step weights at init: lam={F.softplus(net.lam).tolist()}, mu={F.softplus(net.mu).tolist()}')
    # gamma matching: dataset key resolves to the training-set mean; train-mode gt_mean override works
    net = DIFIEUnfold(progressive_priors=False, gamma_target='lolv2_real')
    print(f'gamma_target lolv2_real -> {net.gamma_target}')
    y = net.train()(x, gt_mean=torch.tensor([0.40, 0.48]))
    y.mean().backward()
    with torch.no_grad():
        assert net.eval()(x).shape == x.shape
    print('gamma_target model OK (train with per-image gt_mean, eval with fixed target)')
