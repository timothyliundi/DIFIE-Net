"""
DIFIE-Unfold-GH: DIFIE-Unfold + an IAT-style global head (option B, one change vs Unfold K2).

Motivation: on LOLv2-Real the remaining error is mostly global brightness / colour (the oracle
gamma experiment closed ~1.2 dB). Unfold's output head only has 3 per-channel gains predicted
from 8 hand-crafted statistics + globally pooled features (no spatial layout). IAT (Cui et al.,
BMVC 2022, arXiv:2205.14871) predicts a per-image colour matrix and gamma from the image with a
small global branch and reaches 23.50 dB on LOLv2-Real at ~90K params.

Change (everything else identical to DIFIEUnfold):
  old:  y = R_K * g,                          g = exp(gain_mlp([stats, GAP f_dir, GAP f_inv]))      (3 numbers)
  new:  z = M (R_K * g)                      M = I + dM   (3x3 colour matrix, per image)
        y = max(z, eps) ** gamma            gamma = exp(0.5 * tanh(a))  in [0.61, 1.65]
        [log g, dM, a] = MLP([stats, GAP f_dir, GAP f_inv, ctx])                                 (3 + 9 + 1 numbers)
        ctx = tiny conv encoder on a 64x64 thumbnail of [x, clamp(R_K, 0, 1)]   (sees scene layout)
  The last MLP layer is zero-initialised -> g = 1, M = I, gamma = 1 at init (same start as K2,
  except negative training values of R_K are clipped to eps before the gamma).

Params (c = 19): encoder 1,744 + MLP 1,837 = 3,581, replacing the 803-param gain_mlp -> +2,778
  (K2: 19,477 -> 22,255, still 50% fewer than Multinex). MACs: the encoder runs on a 64x64 thumbnail
  (~1.0 M MACs) -> about +0.06% at 256x256.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _transmission
    from basicsr.archs.difie3_arch import exposure_stats, inverted_prior_stack, _luma
except ImportError:                                    # standalone self-test next to difie_unfold_arch.py
    from difie_unfold_arch import DIFIEUnfold, _transmission
    from difie3_arch import exposure_stats, inverted_prior_stack, _luma

try:
    from basicsr.utils.registry import ARCH_REGISTRY

    def _register(cls):
        if cls.__name__ not in ARCH_REGISTRY:
            ARCH_REGISTRY.register()(cls)
        return cls
except Exception:
    def _register(cls):
        return cls


class GlobalContext(nn.Module):
    """64x64 thumbnail of [x, R] (6 ch) -> 3 strided convs -> GAP -> [B, ch]."""
    def __init__(self, ch=16, thumb=64):
        super().__init__()
        self.thumb = thumb
        self.body = nn.Sequential(
            nn.Conv2d(6, ch, 3, stride=2, padding=1), nn.GELU(),                       # 32x32
            nn.Conv2d(ch, ch, 3, stride=2, padding=1, groups=ch), nn.Conv2d(ch, ch, 1), nn.GELU(),   # 16x16
            nn.Conv2d(ch, ch, 3, stride=2, padding=1, groups=ch), nn.Conv2d(ch, ch, 1), nn.GELU(),   # 8x8
        )

    def forward(self, x, r):
        t = F.adaptive_avg_pool2d(torch.cat([x, r.clamp(0.0, 1.0)], dim=1), self.thumb)
        return self.body(t).mean(dim=(2, 3))


@_register
class DIFIEUnfoldGH(DIFIEUnfold):
    def __init__(self, gh_channels=16, gh_hidden=24, gh_thumb=64, gamma_range=0.5, **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldGH: gamma_target is not supported'
        super().__init__(**kw)
        c = self.c
        del self.gain_mlp                                                  # replaced by the global head
        self.gctx = GlobalContext(gh_channels, gh_thumb)
        self.head_mlp = nn.Sequential(nn.Linear(8 + 2 * c + gh_channels, gh_hidden), nn.GELU(),
                                      nn.Linear(gh_hidden, 3 + 9 + 1))
        nn.init.zeros_(self.head_mlp[-1].weight)
        nn.init.zeros_(self.head_mlp[-1].bias)
        self.gamma_range = gamma_range
        self.register_buffer('eye', torch.eye(3), persistent=False)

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

        # global head (the only change)
        ctx = torch.cat([stats, f_dir.mean(dim=(2, 3)), f_inv.mean(dim=(2, 3)), self.gctx(x, R)], dim=1)
        p = self.head_mlp(ctx)
        logit, d_m, a = p[:, :3], p[:, 3:12], p[:, 12:13]
        if self.gain_clip is not None:
            logit = logit.clamp(-self.gain_clip, self.gain_clip)
        z = R * torch.exp(logit)[:, :, None, None]
        m = self.eye + d_m.view(-1, 3, 3)                                  # [B, 3, 3]
        z = torch.einsum('bij,bjhw->bihw', m, z)
        gamma = torch.exp(self.gamma_range * torch.tanh(a))[:, :, None, None]
        out = z.clamp(min=1e-4).pow(gamma)
        if self.training:
            return out
        return out.clamp(0.0, 1.0)


if __name__ == '__main__':
    torch.manual_seed(0)
    base = DIFIEUnfold(num_stages=2, progressive_priors=False)
    net = DIFIEUnfoldGH(num_stages=2, progressive_priors=False)
    nb, nn_ = sum(p.numel() for p in base.parameters()), sum(p.numel() for p in net.parameters())
    print(f'Unfold K2 params {nb:,} -> with global head {nn_:,} (+{nn_ - nb:,})')
    # at init the head is the identity: same output as K2 with the same trunk weights (eval, values in [0,1])
    sd = {k: v for k, v in base.state_dict().items() if not k.startswith('gain_mlp')}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    assert not unexpected and all(k.startswith(('gctx', 'head_mlp')) for k in missing), (missing, unexpected)
    base.eval(); net.eval()
    with torch.no_grad():
        for h, w in [(256, 256), (400, 600), (397, 601)]:
            x = torch.rand(1, 3, h, w) * 0.15
            yb, yn = base(x), net(x)
            assert yn.shape == x.shape and torch.isfinite(yn).all()
            print(f'  {h}x{w}: max |GH - K2| at init = {(yb - yn).abs().max().item():.1e} '
                  '(should be <= 1e-4: only the eps clip before the gamma differs)')
            assert (yb - yn).abs().max().item() <= 1.01e-4
    net.train()
    for p_ in net.head_mlp[-1].parameters():                              # non-trivial head for the gradient check
        p_.data.normal_(0, 0.05)
    y = net(torch.rand(2, 3, 128, 128) * 0.2)
    y.mean().backward()
    bad = [n for n, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
    try:
        from torch.utils.flop_counter import FlopCounterMode
        for name, m in [('K2', base), ('K2 + GH', net)]:
            m.eval()
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                m(torch.rand(1, 3, 256, 256))
            print(f'{name}: {fc.get_total_flops() / 2e9:.4f} GMACs @256x256')
    except Exception as e:
        print('FLOP count skipped:', e)
