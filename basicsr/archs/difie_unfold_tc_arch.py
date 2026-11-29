"""
DIFIE-Unfold-TC: Unfold K2 with a per-image TONE CURVE on the output (idea B).

Motivation (analyze_error.py): ~70-75% of the squared error on all three datasets is global brightness /
white balance per image. K2 corrects that with only 3 linear gains, y = R_K * g, which scale shadows and
highlights by the same factor. A light-enhancement curve (Zero-DCE, Guo et al. CVPR 2020; LiteIE) can
lift shadows more than highlights while keeping [0, 1] and staying monotonic:
    y_0 = clamp(R_K * g, 0, 1)
    y_i = y_{i-1} + a_i * y_{i-1} * (1 - y_{i-1}),   i = 1..curve_iters,   a_i = tanh(.) in [-1, 1]
one a_i per RGB channel and iteration, predicted per image by the SAME small MLP as the gain
(its last layer outputs 3 + 3 * curve_iters numbers instead of 3).

Only change vs DIFIEUnfold. The last MLP layer is zero-initialised, so g = 1 and a_i = 0 at the start:
the curve is the identity. curve_iters = 0 reproduces DIFIEUnfold exactly (same state_dict).
Params: + 3 * curve_iters * (stats_hidden + 1) = +204 for curve_iters 4 (19,477 -> 19,681); ~0 FLOPs.
rep = True: re-parameterised training of the shared blocks (merge with reparam_convert_generic.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _transmission
    from basicsr.archs.difie3_arch import (DualInversionBlock, SimpleGate, RepDWConv, RepPWConv,
                                           exposure_stats, inverted_prior_stack, _luma)
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold, _transmission
    from difie3_arch import (DualInversionBlock, SimpleGate, RepDWConv, RepPWConv,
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


@_register
class DIFIEUnfoldTC(DIFIEUnfold):
    def __init__(self, curve_iters=4, rep=False, **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldTC: gamma_target is not supported'
        super().__init__(**kw)
        self.curve_iters, self.rep = int(curve_iters), rep
        if self.curve_iters > 0:
            last = self.gain_mlp[-1]
            self.gain_mlp[-1] = nn.Linear(last.in_features, 3 + 3 * self.curve_iters)
            nn.init.zeros_(self.gain_mlp[-1].weight)
            nn.init.zeros_(self.gain_mlp[-1].bias)
        if rep:
            norm = kw.get('norm', True)
            self.blocks = nn.ModuleList([DualInversionBlock(self.c, rep=True, norm=norm) for _ in range(len(self.blocks))])
            for m in self.blocks.modules():
                if isinstance(m, SimpleGate):
                    m.clip = self.act_clip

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
        for k in range(self.K):                                            # identical to DIFIEUnfold
            L_hat = ((R * x).sum(1, keepdim=True) + lam[k] * L) / ((R * R).sum(1, keepdim=True) + lam[k])
            L_hat = L_hat.clamp(min=self.l_min)
            R_hat = (L_hat * x + mu[k] * R) / (L_hat * L_hat + mu[k])
            s_dir, s_inv = self._priors(k, x_maps, R_hat, L_hat)
            g_dir = self.stem_dir[k](s_dir)
            g_inv = self.stem_inv[k](s_inv)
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
            L = (L_hat + self.head_l(f_inv)).clamp(min=self.l_min)
            R = R_hat + self.head_r(f_dir)

        ctx = torch.cat([stats, f_dir.mean(dim=(2, 3)), f_inv.mean(dim=(2, 3))], dim=1)
        p = self.gain_mlp(ctx)
        logit = p[:, :3]
        if self.gain_clip is not None:
            logit = logit.clamp(-self.gain_clip, self.gain_clip)
        out = R * torch.exp(logit)[:, :, None, None]
        if self.curve_iters > 0:                                           # the only change: tone curve
            a = torch.tanh(p[:, 3:]).view(-1, self.curve_iters, 3, 1, 1)
            y = out.clamp(0.0, 1.0)
            for i in range(self.curve_iters):
                y = y + a[:, i] * y * (1.0 - y)
            out = y
        if self.training:
            return out
        return out.clamp(0.0, 1.0)


if __name__ == '__main__':
    torch.manual_seed(0)
    kw = dict(num_stages=2, progressive_priors=False)
    base = DIFIEUnfold(**kw)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.02 * torch.randn_like(p))
    same = DIFIEUnfoldTC(curve_iters=0, **kw)
    same.load_state_dict(base.state_dict(), strict=True)
    x = torch.rand(1, 3, 128, 192) * 0.2
    with torch.no_grad():
        d = (base.eval()(x) - same.eval()(x)).abs().max().item()
    print(f'curve_iters 0 == DIFIEUnfold: max diff {d:.1e}')
    assert d < 1e-6
    # with curve, at init the curve is the identity: same output as K2 with the same trunk
    tc = DIFIEUnfoldTC(curve_iters=4, **kw)
    sd = {k: v for k, v in base.state_dict().items() if not k.startswith('gain_mlp.2')}
    missing, unexpected = tc.load_state_dict(sd, strict=False)
    assert not unexpected and all(m.startswith('gain_mlp.2') for m in missing), (missing, unexpected)
    with torch.no_grad():
        tc.gain_mlp[2].weight.zero_()
        tc.gain_mlp[2].bias.zero_()
        base.gain_mlp[2].weight.zero_()
        base.gain_mlp[2].bias.zero_()
        d = (base.eval()(x) - tc.eval()(x)).abs().max().item()
    print(f'curve_iters 4 at init == K2 (identity curve): max diff {d:.1e}')
    assert d < 1e-6
    n0 = sum(p.numel() for p in base.parameters())
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        FlopCounterMode = None
    for n in (0, 4):
        net = DIFIEUnfoldTC(curve_iters=n, **kw).eval()
        cnt = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            for h, w in [(256, 256), (400, 600), (397, 601)]:
                y = net(torch.rand(1, 3, h, w) * 0.15)
                assert y.shape == (1, 3, h, w) and torch.isfinite(y).all()
            macs = ''
            if FlopCounterMode is not None:
                with FlopCounterMode(display=False) as fc:
                    net(torch.rand(1, 3, 256, 256))
                macs = f' | {fc.get_total_flops() / 2e9:.3f} GMACs @256x256'
        print(f'curve_iters {n}: params {cnt:,} (+{cnt - n0}){macs} | shapes OK')
    rep = DIFIEUnfoldTC(curve_iters=4, rep=True, **kw)
    n_train = sum(p.numel() for p in rep.parameters())
    with torch.no_grad():
        for p in rep.parameters():
            p.add_(0.03 * torch.randn_like(p))
        rep.eval()
        y0 = rep(x)
        rep.reparameterize()
        plain = DIFIEUnfoldTC(curve_iters=4, **kw).eval()
        plain.load_state_dict(rep.state_dict(), strict=True)
        d = (y0 - plain(x)).abs().max().item()
    print(f'rep: training {n_train:,} -> deployed {sum(p.numel() for p in plain.parameters()):,} | max |rep - merged| {d:.1e}')
    assert d < 1e-4
    net = DIFIEUnfoldTC(curve_iters=4, rep=True, **kw).train()
    with torch.no_grad():
        net.gain_mlp[2].weight.normal_(0, 0.05)                           # non-trivial curve for the gradient check
    net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
    bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
