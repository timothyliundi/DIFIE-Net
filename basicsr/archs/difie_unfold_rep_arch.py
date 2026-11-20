"""
DIFIE-Unfold-Rep: DIFIE-Unfold K2 trained with structural re-parameterisation (RepVGG, Ding et al.
CVPR 2021; linear over-parameterisation as in ExpandNets / ECBSR). Only change vs DIFIEUnfold:
the shared dual-inversion blocks are built with rep=True (RepDWConv / RepPWConv from difie3_arch).

  training : every depthwise 3x3 = dw3x3 + dw1x1 + alpha*identity,
             every 1x1 = 1x1 + (1x1 expand -> 1x1 project) [+ alpha*identity]
             (extra LINEAR branches only, no BatchNorm -> the merge is exact)
  deploy   : reparameterize() merges each into one plain conv. The merged state_dict has exactly
             the keys and shapes of DIFIEUnfold, so it loads into the normal K2 (strict=True):
             19,477 params and 1.79 GMACs, identical to Unfold K2.

Training-time params (c19, K2): ~67K (only during training; ~1.5-2x slower steps, more memory).
Validation during training runs the unmerged model, which gives the same outputs as the merged one.
Convert a trained checkpoint with reparam_convert_unfold.py.
"""
import torch
import torch.nn as nn

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold
    from basicsr.archs.difie3_arch import DualInversionBlock, SimpleGate, RepDWConv, RepPWConv
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold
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


@_register
class DIFIEUnfoldRep(DIFIEUnfold):
    def __init__(self, **kw):
        assert kw.get('gamma_target') is None, 'DIFIEUnfoldRep: gamma_target is not supported'
        super().__init__(**kw)
        norm = kw.get('norm', True)
        self.blocks = nn.ModuleList([DualInversionBlock(self.c, rep=True, norm=norm) for _ in range(len(self.blocks))])
        for m in self.blocks.modules():
            if isinstance(m, SimpleGate):
                m.clip = self.act_clip

    @torch.no_grad()
    def reparameterize(self):
        """Merge all RepDWConv / RepPWConv branches into plain convs, in place."""
        targets = [(name, m) for name, m in self.named_modules() if isinstance(m, (RepDWConv, RepPWConv))]
        for name, m in targets:
            parent_name, _, attr = name.rpartition('.')
            parent = self.get_submodule(parent_name) if parent_name else self
            setattr(parent, attr, m.merged())
        return self


if __name__ == '__main__':
    torch.manual_seed(0)
    kw = dict(num_stages=2, progressive_priors=False)
    plain = DIFIEUnfold(**kw)
    rep = DIFIEUnfoldRep(**kw)
    n_plain = sum(p.numel() for p in plain.parameters())
    n_train = sum(p.numel() for p in rep.parameters())
    with torch.no_grad():
        for p in rep.parameters():                                         # make every branch non-trivial
            p.add_(0.03 * torch.randn_like(p))
    rep.eval()
    x = torch.rand(1, 3, 128, 192) * 0.2
    with torch.no_grad():
        y_rep = rep(x)
        rep.reparameterize()
        y_merged = rep(x)
        plain.load_state_dict(rep.state_dict(), strict=True)               # merged keys == plain K2 keys
        y_plain = plain.eval()(x)
    n_dep = sum(p.numel() for p in rep.parameters())
    print(f'params: training {n_train:,} -> deployed {n_dep:,} (plain Unfold K2: {n_plain:,})')
    d1 = (y_rep - y_merged).abs().max().item()
    d2 = (y_merged - y_plain).abs().max().item()
    print(f'max |branches - merged| = {d1:.1e}, max |merged - plain K2| = {d2:.1e} (both should be < 1e-4)')
    assert n_dep == n_plain and d1 < 1e-4 and d2 < 1e-6
    net = DIFIEUnfoldRep(**kw).train()
    net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
    bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
