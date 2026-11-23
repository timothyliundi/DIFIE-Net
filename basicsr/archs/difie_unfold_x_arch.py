"""
DIFIE-Unfold-X: Unfold K2 with three optional architecture changes (all off = DIFIEUnfold exactly).

1. output_mode='additive'  (default 'retinex' = DIFIEUnfold: y = R_K * g with R = x / L)
   The Retinex output divides by the illumination (clamped at l_min = 0.05), which multiplies sensor
   noise in dark regions by up to 1 / l_min = 20x. The additive form of DIFIE-LN / Multinex
   (Brateanu et al., arXiv:2604.10359, Eq. 1-3) never divides:
       y = x * g + dL (*) dR,     dL = out_l(f_inv) (1 ch),  dR = out_r(f_dir) (3 ch)
   The two unfolding stages (data steps, priors, shared blocks) still run and produce the features;
   only the output is built differently. out_l / out_r are new heads (+780 params at c19); out_l's last
   layer is zero-initialised so training starts at y = x * g and both factors receive gradients.

2. prior_attn=True: component-wise attention on the prior maps of every stage, following Multinex's
   CWA (Eq. 16: A = sigmoid(Conv1x1(DWConv7x7(S))), bias-free 1x1). Per branch and stage:
       f = stem(S) * 2 * sigmoid(Conv1x1(DWConv7x7(S)))
   The 1x1 is zero-initialised, so the attention starts at exactly 1 (identity).
   +2,346 params at c19, K2 (direct 9 maps: 621, inverted 8 maps: 552, per stage).

3. rep=True: the shared dual-inversion blocks are trained with re-parameterisation branches
   (as DIFIEUnfoldRep); reparameterize() merges them, and the merged state_dict loads into the
   same class with rep=False (reparam_convert_x.py).

l_min (illumination floor, existing DIFIEUnfold argument) can be raised in the yml to limit the noise
amplification of the Retinex output without any other change.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _transmission
    from basicsr.archs.difie3_arch import (DualInversionBlock, SimpleGate, RepDWConv, RepPWConv, Head,
                                           exposure_stats, inverted_prior_stack, _luma)
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold, _transmission
    from difie3_arch import (DualInversionBlock, SimpleGate, RepDWConv, RepPWConv, Head,
                             exposure_stats, inverted_prior_stack, _luma)

try:
    from basicsr.utils.registry import ARCH_REGISTRY

    def _register(cls):
        if cls.__name__ not in ARCH_REGISTRY:
            ARCH_REGISTRY.register()(cls)
        return cls
except Exception:
    def _register(cls):
        return cls


class PriorAttention(nn.Module):
    """Multinex-style component-wise attention: per-map 7x7 depthwise conv, bias-free 1x1 to c channels."""
    def __init__(self, k, c):
        super().__init__()
        self.dw = nn.Conv2d(k, k, 7, padding=3, groups=k)
        self.pw = nn.Conv2d(k, c, 1, bias=False)
        nn.init.zeros_(self.pw.weight)                 # 2 * sigmoid(0) = 1 -> identity at init

    def forward(self, s):
        return 2.0 * torch.sigmoid(self.pw(self.dw(s)))


@_register
class DIFIEUnfoldX(DIFIEUnfold):
    def __init__(self, output_mode='retinex', prior_attn=False, rep=False, **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldX: gamma_target is not supported'
        assert output_mode in ('retinex', 'additive'), output_mode
        super().__init__(**kw)
        c, norm = self.c, kw.get('norm', True)
        self.output_mode, self.use_prior_attn, self.rep = output_mode, prior_attn, rep
        if rep:
            self.blocks = nn.ModuleList([DualInversionBlock(c, rep=True, norm=norm) for _ in range(len(self.blocks))])
            for m in self.blocks.modules():
                if isinstance(m, SimpleGate):
                    m.clip = self.act_clip
        if prior_attn:
            self.attn_dir = nn.ModuleList([PriorAttention(s[0].in_channels, c) for s in self.stem_dir])
            self.attn_inv = nn.ModuleList([PriorAttention(s[0].in_channels, c) for s in self.stem_inv])
        if output_mode == 'additive':
            self.out_l = Head(c, 1)
            self.out_r = Head(c, 3)
            nn.init.zeros_(self.out_l.body[-1].weight)
            nn.init.zeros_(self.out_l.body[-1].bias)

    @torch.no_grad()
    def reparameterize(self):
        targets = [(n, m) for n, m in self.named_modules() if isinstance(m, (RepDWConv, RepPWConv))]
        for name, m in targets:
            parent_name, _, attr = name.rpartition('.')
            parent = self.get_submodule(parent_name) if parent_name else self
            setattr(parent, attr, m.merged())
        self.rep = False
        return self

    def forward(self, x):
        lam = F.softplus(self.lam)
        mu = F.softplus(self.mu)
        stats = exposure_stats(x)
        film_s = self.stats_mlp(stats)

        L = _transmission(x, self.k_large, self.omega)
        R = (x / L.clamp(min=self.l_min)).clamp(0.0, 1.0)
        x_maps = {}
        if self.progressive:
            x_maps['inv_lum'] = torch.cat([1.0 - _luma(x), _transmission(x, 3, self.omega)], dim=1)
        if self.K > 1 or not self.progressive:
            x_maps['inv_full'] = inverted_prior_stack(x, omega=self.omega, k_large=self.k_large)
        f_dir = f_inv = None
        for k in range(self.K):                                            # as DIFIEUnfold ...
            L_hat = ((R * x).sum(1, keepdim=True) + lam[k] * L) / ((R * R).sum(1, keepdim=True) + lam[k])
            L_hat = L_hat.clamp(min=self.l_min)
            R_hat = (L_hat * x + mu[k] * R) / (L_hat * L_hat + mu[k])
            s_dir, s_inv = self._priors(k, x_maps, R_hat, L_hat)
            g_dir = self.stem_dir[k](s_dir)
            g_inv = self.stem_inv[k](s_inv)
            if self.use_prior_attn:                                        # ... + change 2
                g_dir = g_dir * self.attn_dir[k](s_dir)
                g_inv = g_inv * self.attn_inv[k](s_inv)
            if f_dir is not None:
                g_dir = g_dir + f_dir
                g_inv = g_inv + f_inv
            film = (film_s + self.stage_film[k])[:, :, None, None]
            gd, bd, gi, bi = film.chunk(4, dim=1)
            f_dir = g_dir * (1.0 + gd) + bd
            f_inv = g_inv * (1.0 + gi) + bi
            for blk in self.blocks:
                f_dir, f_inv = blk(f_dir, f_inv)
                f_dir, f_inv = self._clip(f_dir), self._clip(f_inv)
            if k < self.K - 1 or self.output_mode == 'retinex':
                L = (L_hat + self.head_l(f_inv)).clamp(min=self.l_min)
                R = R_hat + self.head_r(f_dir)

        ctx = torch.cat([stats, f_dir.mean(dim=(2, 3)), f_inv.mean(dim=(2, 3))], dim=1)
        logit = self.gain_mlp(ctx)
        if self.gain_clip is not None:
            logit = logit.clamp(-self.gain_clip, self.gain_clip)
        g = torch.exp(logit)[:, :, None, None]
        if self.output_mode == 'additive':                                 # change 1
            out = x * g + self.out_l(f_inv) * self.out_r(f_dir)
        else:
            out = R * g
        if self.training:
            return out
        return out.clamp(0.0, 1.0)


if __name__ == '__main__':
    torch.manual_seed(0)
    base_kw = dict(num_stages=2, progressive_priors=False)
    base = DIFIEUnfold(**base_kw)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.02 * torch.randn_like(p))
    same = DIFIEUnfoldX(**base_kw)
    same.load_state_dict(base.state_dict(), strict=True)
    x = torch.rand(1, 3, 128, 192) * 0.2
    with torch.no_grad():
        d = (base.eval()(x) - same.eval()(x)).abs().max().item()
    print(f'all switches off == DIFIEUnfold: max diff {d:.1e}')
    assert d < 1e-6
    n0 = sum(p.numel() for p in base.parameters())
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        FlopCounterMode = None
    for name, cfg in [('K2 (retinex output)', {}), ('K2 additive output', dict(output_mode='additive')),
                      ('K2 additive + prior attention', dict(output_mode='additive', prior_attn=True)),
                      ('K2 l_min 0.15', dict(l_min=0.15))]:
        net = DIFIEUnfoldX(**base_kw, **cfg).eval()
        n = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            for h, w in [(256, 256), (400, 600), (397, 601)]:
                y = net(torch.rand(1, 3, h, w) * 0.15)
                assert y.shape == (1, 3, h, w) and torch.isfinite(y).all()
            macs = ''
            if FlopCounterMode is not None:
                with FlopCounterMode(display=False) as fc:
                    net(torch.rand(1, 3, 256, 256))
                macs = f' | {fc.get_total_flops() / 2e9:.3f} GMACs @256x256'
        print(f'{name:32s} params {n:,} (+{n - n0}){macs} | shapes OK')
    # re-parameterisation: merged == branches, and merged loads into rep=False
    for cfg in [dict(), dict(output_mode='additive', prior_attn=True)]:
        rep = DIFIEUnfoldX(**base_kw, rep=True, **cfg)
        n_train = sum(p.numel() for p in rep.parameters())
        with torch.no_grad():
            for p in rep.parameters():
                p.add_(0.03 * torch.randn_like(p))
            rep.eval()
            y0 = rep(x)
            rep.reparameterize()
            plain = DIFIEUnfoldX(**base_kw, **cfg).eval()
            plain.load_state_dict(rep.state_dict(), strict=True)
            d = (y0 - plain(x)).abs().max().item()
        n_dep = sum(p.numel() for p in plain.parameters())
        print(f'rep {cfg or "(retinex)"}: training {n_train:,} -> deployed {n_dep:,} | max |rep - merged| {d:.1e}')
        assert d < 1e-4
    for cfg in [dict(output_mode='additive', prior_attn=True, rep=True)]:
        net = DIFIEUnfoldX(**base_kw, **cfg).train()
        net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
        bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
        assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
