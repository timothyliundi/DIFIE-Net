"""
DIFIE-Unfold-LR: Unfold K2 with the inverted (illumination) branch at LOW resolution.

Motivation (analyze_error.py, LOLv1, vs Multinex): the fine-detail / noise error of both models is the
same; Multinex's advantage is entirely in global and smooth, low-frequency illumination / colour error.
K2 runs both branches at full resolution with 3x3 / dilated-3x3 convs, so the illumination branch only
sees a few dozen pixels. Illumination is smooth, so it does not need full resolution.

Only change vs DIFIEUnfold (inv_scale = 1 reproduces it exactly):
  - the inverted prior maps of each stage ([L_hat, 7 maps of x]) are average-pooled to 1/inv_scale size
    before the inverted stem; the whole inverted branch (stem, NAFUnitLite units, f_inv) runs there;
  - the cross gate of each Dual-Inversion Block already works across resolutions (difie3_arch:
    the direct features are pooled for the gate, the direct gate is upsampled back);
  - the illumination correction dL = head_l(f_inv) is computed at low resolution and upsampled
    bilinearly: L = max(L_hat + up(dL), l_min). The data steps, the direct branch, R and the output
    y = R_K * g stay at full resolution.
  With inv_scale = 4 the same convs cover 16x the image area; no parameters are added (pooling and
  bilinear upsampling have none) and the inverted branch costs ~1/16 of its full-resolution MACs.
rep = True: re-parameterised training of the shared blocks (merge with reparam_convert_generic.py).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _transmission
    from basicsr.archs.difie3_arch import (DualInversionBlock, SimpleGate, RepDWConv, RepPWConv,
                                           exposure_stats, inverted_prior_stack, _luma, _down, _up)
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold, _transmission
    from difie3_arch import (DualInversionBlock, SimpleGate, RepDWConv, RepPWConv,
                             exposure_stats, inverted_prior_stack, _luma, _down, _up)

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
class DIFIEUnfoldLR(DIFIEUnfold):
    def __init__(self, inv_scale=4, rep=False, **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldLR: gamma_target is not supported'
        super().__init__(**kw)
        self.inv_scale, self.rep = int(inv_scale), rep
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
        H, W = x.shape[-2:]
        s = self.inv_scale
        lo = (max(1, -(-H // s)), max(1, -(-W // s)))                      # ceil division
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
        for k in range(self.K):
            L_hat = ((R * x).sum(1, keepdim=True) + lam[k] * L) / ((R * R).sum(1, keepdim=True) + lam[k])
            L_hat = L_hat.clamp(min=self.l_min)
            R_hat = (L_hat * x + mu[k] * R) / (L_hat * L_hat + mu[k])
            s_dir, s_inv = self._priors(k, x_maps, R_hat, L_hat)
            g_dir = self.stem_dir[k](s_dir)
            g_inv = self.stem_inv[k](_down(s_inv, lo))                     # change: inverted branch at low res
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
            L = (L_hat + _up(self.head_l(f_inv), (H, W))).clamp(min=self.l_min)   # change: upsample dL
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
    kw = dict(num_stages=2, progressive_priors=False)
    base = DIFIEUnfold(**kw)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.02 * torch.randn_like(p))
    same = DIFIEUnfoldLR(inv_scale=1, **kw)
    same.load_state_dict(base.state_dict(), strict=True)
    x = torch.rand(1, 3, 128, 192) * 0.2
    with torch.no_grad():
        d = (base.eval()(x) - same.eval()(x)).abs().max().item()
    print(f'inv_scale 1 == DIFIEUnfold: max diff {d:.1e}')
    assert d < 1e-6
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        FlopCounterMode = None
    for s in (1, 2, 4):
        net = DIFIEUnfoldLR(inv_scale=s, **kw).eval()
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
        print(f'inv_scale {s}: params {n:,}{macs} | shapes OK (incl. odd 397x601)')
    rep = DIFIEUnfoldLR(inv_scale=4, rep=True, **kw)
    n_train = sum(p.numel() for p in rep.parameters())
    with torch.no_grad():
        for p in rep.parameters():
            p.add_(0.03 * torch.randn_like(p))
        rep.eval()
        y0 = rep(x)
        rep.reparameterize()
        plain = DIFIEUnfoldLR(inv_scale=4, **kw).eval()
        plain.load_state_dict(rep.state_dict(), strict=True)
        d = (y0 - plain(x)).abs().max().item()
    print(f'rep: training {n_train:,} -> deployed {sum(p.numel() for p in plain.parameters()):,} | max |rep - merged| {d:.1e}')
    assert d < 1e-4
    net = DIFIEUnfoldLR(inv_scale=4, rep=True, **kw).train()
    net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
    bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
