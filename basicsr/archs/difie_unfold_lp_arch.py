"""
DIFIE-Unfold-LP: Unfold K2 with a selectable (lean) prior set.

The full prior set has 9 direct maps [R, G, B, Y, Cb, Cr, r, g, saturation] (from R_hat) and 8 inverted maps
[L_hat, 1 - max RGB, 1 - Y, t3, t15, x/t R, x/t G, x/t B]. Y, Cb, Cr are linear mixes of R, G, B (the first
1x1 conv of the stem can form them itself); 1 - Y largely repeats 1 - max RGB and L_hat; t3 is a fine-scale
copy of t15 (illumination is smooth). The lean default keeps 6 + 6 maps with one clear role each:
  direct   [R, G, B, r, g, saturation]                 indices 0, 1, 2, 6, 7, 8
  inverted [L_hat, 1 - max RGB, t15, x/t (3 ch)]        indices 0, 1, 4, 5, 6, 7
Only change vs DIFIEUnfold: the selected maps are passed to the stems (smaller first 1x1 conv).
Keeping all indices reproduces DIFIEUnfold exactly. Lean set: 19,477 -> 19,287 params.
rep = True: re-parameterised training of the shared blocks (merge with reparam_convert_generic.py).
"""
import torch
import torch.nn as nn

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _stem
    from basicsr.archs.difie3_arch import DualInversionBlock, SimpleGate, RepDWConv, RepPWConv
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold, _stem
    from difie3_arch import DualInversionBlock, SimpleGate, RepDWConv, RepPWConv

try:
    from basicsr.utils.registry import ARCH_REGISTRY

    def _register(cls):
        if cls.__name__ not in ARCH_REGISTRY:
            ARCH_REGISTRY.register()(cls)
        return cls
except Exception:
    def _register(cls):
        return cls

LEAN_DIR = (0, 1, 2, 6, 7, 8)
LEAN_INV = (0, 1, 4, 5, 6, 7)


@_register
class DIFIEUnfoldLP(DIFIEUnfold):
    def __init__(self, prior_keep_dir=LEAN_DIR, prior_keep_inv=LEAN_INV, rep=False, **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldLP: gamma_target is not supported'
        assert kw.get('progressive_priors', True) is False, 'DIFIEUnfoldLP needs progressive_priors: false'
        super().__init__(**kw)
        self.keep_dir = [int(i) for i in prior_keep_dir]
        self.keep_inv = [int(i) for i in prior_keep_inv]
        assert all(0 <= i < 9 for i in self.keep_dir) and all(0 <= i < 8 for i in self.keep_inv)
        self.register_buffer('idx_dir', torch.tensor(self.keep_dir), persistent=False)
        self.register_buffer('idx_inv', torch.tensor(self.keep_inv), persistent=False)
        self.stem_dir = nn.ModuleList([_stem(len(self.keep_dir), self.c) for _ in range(self.K)])
        self.stem_inv = nn.ModuleList([_stem(len(self.keep_inv), self.c) for _ in range(self.K)])
        self.rep = rep
        if rep:
            norm = kw.get('norm', True)
            self.blocks = nn.ModuleList([DualInversionBlock(self.c, rep=True, norm=norm) for _ in range(len(self.blocks))])
            for m in self.blocks.modules():
                if isinstance(m, SimpleGate):
                    m.clip = self.act_clip

    def _priors(self, k, x_maps, r_hat, l_hat):
        s_dir, s_inv = super()._priors(k, x_maps, r_hat, l_hat)                # full 9 + 8 maps
        return s_dir.index_select(1, self.idx_dir), s_inv.index_select(1, self.idx_inv)

    @torch.no_grad()
    def reparameterize(self):
        targets = [(n, m) for n, m in self.named_modules() if isinstance(m, (RepDWConv, RepPWConv))]
        for name, m in targets:
            parent_name, _, attr = name.rpartition('.')
            parent = self.get_submodule(parent_name) if parent_name else self
            setattr(parent, attr, m.merged())
        self.rep = False
        return self


if __name__ == '__main__':
    torch.manual_seed(0)
    kw = dict(num_stages=2, progressive_priors=False)
    base = DIFIEUnfold(**kw)
    with torch.no_grad():
        for p in base.parameters():
            p.add_(0.02 * torch.randn_like(p))
    full = DIFIEUnfoldLP(prior_keep_dir=range(9), prior_keep_inv=range(8), **kw)
    full.load_state_dict(base.state_dict(), strict=True)
    x = torch.rand(1, 3, 128, 192) * 0.2
    with torch.no_grad():
        d = (base.eval()(x) - full.eval()(x)).abs().max().item()
    print(f'all 17 maps kept == DIFIEUnfold: max diff {d:.1e}')
    assert d < 1e-6
    n0 = sum(p.numel() for p in base.parameters())
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except Exception:
        FlopCounterMode = None
    net = DIFIEUnfoldLP(**kw).eval()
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
    print(f'lean 6 + 6 maps: params {n:,} ({n - n0:+d}){macs} | shapes OK')
    rep = DIFIEUnfoldLP(rep=True, **kw)
    n_train = sum(p.numel() for p in rep.parameters())
    with torch.no_grad():
        for p in rep.parameters():
            p.add_(0.03 * torch.randn_like(p))
        rep.eval()
        y0 = rep(x)
        rep.reparameterize()
        plain = DIFIEUnfoldLP(**kw).eval()
        plain.load_state_dict(rep.state_dict(), strict=True)
        d = (y0 - plain(x)).abs().max().item()
    print(f'rep: training {n_train:,} -> deployed {sum(p.numel() for p in plain.parameters()):,} | max |rep - merged| {d:.1e}')
    assert d < 1e-4
    net = DIFIEUnfoldLP(rep=True, **kw).train()
    net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
    bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
