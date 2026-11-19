"""
DIFIE-Unfold-Plus: DIFIE-Unfold with two optional changes, both aimed at LOLv1 (noise / detail capacity)
while staying under 50K parameters. Nothing else differs from DIFIEUnfold (same priors, data steps,
FiLM, heads and global gain), so DIFIEUnfoldPlus(share_blocks=True, half_res_stages=()) == DIFIEUnfold.

1. share_blocks=False ("untied"): every unfolding stage gets its OWN blocks_per_stage dual-inversion
   blocks instead of reusing one shared set. Same number of block passes, so FLOPs and latency are
   unchanged; parameters grow by (num_stages - 1) * blocks_per_stage blocks.
   K2, c19: 19,477 -> 34,297 params (+14,820, 2 extra blocks of 7,410).

2. half_res_stages=(0,): the blocks of those stages run at 1/2 resolution (mini U-Net step):
       f_out = f + up( blocks(down(f)) - down(f) )
   down = 2x2 average pooling, up = bilinear back to the full size. The residual keeps the full-
   resolution detail; the blocks add a correction computed with 2x the receptive field (dilated 3x3
   convs see 4x the area) at ~1/4 of their FLOPs. Zero extra parameters. Intended for stage 1
   (illumination / noise at coarse scale), stage 2 stays at full resolution for detail.

The shared heads stay shared (they only map features to dL / dR).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _transmission
    from basicsr.archs.difie3_arch import DualInversionBlock, SimpleGate, exposure_stats, inverted_prior_stack, _luma
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold, _transmission
    from difie3_arch import DualInversionBlock, SimpleGate, exposure_stats, inverted_prior_stack, _luma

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
class DIFIEUnfoldPlus(DIFIEUnfold):
    def __init__(self, share_blocks=False, half_res_stages=(), **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldPlus: gamma_target is not supported'
        super().__init__(**kw)
        self.share_blocks = share_blocks
        self.half_res_stages = tuple(int(k) for k in (half_res_stages or ()))
        assert all(0 <= k < self.K for k in self.half_res_stages), self.half_res_stages
        if not share_blocks:
            bps = len(self.blocks)
            norm = kw.get('norm', True)
            # stage 0 keeps the blocks created by DIFIEUnfold (same names as before); stages >= 1 get new ones
            self.stage_blocks = nn.ModuleList(
                [nn.ModuleList([DualInversionBlock(self.c, norm=norm) for _ in range(bps)]) for _ in range(self.K - 1)])
            for m in self.stage_blocks.modules():
                if isinstance(m, SimpleGate):
                    m.clip = self.act_clip

    def _blocks_for(self, k):
        if self.share_blocks or k == 0:
            return self.blocks
        return self.stage_blocks[k - 1]

    def _run_blocks(self, k, f_dir, f_inv):
        blocks = self._blocks_for(k)
        if k in self.half_res_stages:
            size = f_dir.shape[-2:]
            d_dir = F.avg_pool2d(f_dir, 2, ceil_mode=True)
            d_inv = F.avg_pool2d(f_inv, 2, ceil_mode=True)
            o_dir, o_inv = d_dir, d_inv
            for blk in blocks:
                o_dir, o_inv = blk(o_dir, o_inv)
                o_dir, o_inv = self._clip(o_dir), self._clip(o_inv)
            up = lambda t: F.interpolate(t, size=size, mode='bilinear', align_corners=False)
            return self._clip(f_dir + up(o_dir - d_dir)), self._clip(f_inv + up(o_inv - d_inv))
        for blk in blocks:
            f_dir, f_inv = blk(f_dir, f_inv)
            f_dir, f_inv = self._clip(f_dir), self._clip(f_inv)
        return f_dir, f_inv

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
        for k in range(self.K):                                            # identical to DIFIEUnfold ...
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
            f_dir, f_inv = self._run_blocks(k, f_dir, f_inv)              # ... except this line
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
    base_kw = dict(num_stages=2, progressive_priors=False)
    base = DIFIEUnfold(**base_kw).eval()
    # 1. share_blocks=True, no half-res must reproduce DIFIEUnfold exactly
    same = DIFIEUnfoldPlus(share_blocks=True, **base_kw).eval()
    same.load_state_dict(base.state_dict(), strict=True)
    with torch.no_grad():
        for p in base.parameters():                                       # non-trivial weights
            p.add_(0.02 * torch.randn_like(p))
        same.load_state_dict(base.state_dict(), strict=True)
        x = torch.rand(1, 3, 128, 192) * 0.2
        d = (base(x) - same(x)).abs().max().item()
    print(f'shared, full-res == DIFIEUnfold: max diff {d:.1e}')
    assert d < 1e-6
    cfgs = [('K2 shared c19 (= Unfold K2)', dict(share_blocks=True)),
            ('K2 untied c19', dict()),
            ('K2 untied c21', dict(base_channels=21)),
            ('K2 untied c19, stage 1 half-res', dict(half_res_stages=[0]))]
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        FlopCounterMode = None
    for name, cfg in cfgs:
        net = DIFIEUnfoldPlus(**base_kw, **cfg).eval()
        n = sum(p.numel() for p in net.parameters())
        with torch.no_grad():
            for h, w in [(256, 256), (400, 600), (397, 601)]:
                y = net(torch.rand(1, 3, h, w) * 0.15)
                assert y.shape == (1, 3, h, w) and torch.isfinite(y).all()
            macs = ''
            if FlopCounterMode is not None:
                with FlopCounterMode(display=False) as fc:
                    net(torch.rand(1, 3, 256, 256))
                macs = f' | {fc.get_total_flops() / 2e9:.2f} GMACs @256x256'
        print(f'{name:34s} params {n:,}{macs} | shapes OK')
    net = DIFIEUnfoldPlus(**base_kw, half_res_stages=[0]).train()
    net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
    bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK (untied + half-res), every parameter gets a finite gradient')
