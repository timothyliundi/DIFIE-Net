"""
DIFIE-Unfold-GV: DIFIE-Unfold K2 + a gamma-normalised VIEW of the input as 3 extra prior channels.

Motivation (stable-level results, mean of the last 20 validations):
  replacing the input by its gamma-matched version (DIFIE-LN c19, training-set target) gave
  LOLv1 +0.58 dB but LOLv2-Syn -1.45 dB: the brightness-normalised image helps, but replacing the
  input throws away each image's own brightness. Here the original input is kept everywhere and
  the gamma-matched image is only ADDED as an extra view, so the network can use both.

  x_g = gamma_match(x, t)      t = ONE fixed number: the mean GT brightness of the TRAINING set
                               ('lolv1' 0.4551, 'lolv2_real' 0.4430, 'lolv2_syn' 0.4993; see
                               difie3_arch.GAMMA_TARGETS). Same t for every image, train and test.
                               No test data and no per-image GT is used.
  direct priors of every stage: [direct_prior_stack(R_hat) (9 ch), x_g (3 ch)] -> 12 ch

Only change vs DIFIEUnfold: the direct stems take 12 instead of 9 channels.
Params: + 3 * base_channels per stage (K2, c19: 19,477 -> 19,591, +114). FLOPs: ~ +0.1%.
"""
import torch

try:
    from basicsr.archs.difie_unfold_arch import DIFIEUnfold, _stem
    from basicsr.archs.difie3_arch import gamma_match, resolve_gamma_target
except ImportError:                                    # standalone self-test next to the other arch files
    from difie_unfold_arch import DIFIEUnfold, _stem
    from difie3_arch import gamma_match, resolve_gamma_target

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
class DIFIEUnfoldGV(DIFIEUnfold):
    def __init__(self, gamma_view_target='lolv2_real', **kw):
        assert kw.get('gamma_target') is None, 'use gamma_view_target (extra view), not gamma_target (replaces x)'
        super().__init__(**kw)
        self.gv_target = resolve_gamma_target(gamma_view_target)
        assert isinstance(self.gv_target, (int, float)), 'gamma_view_target must be a number or a dataset key'
        self.stem_dir = torch.nn.ModuleList(
            [_stem(s[0].in_channels + 3, self.c) for s in self.stem_dir])   # +3 channels for x_g
        self._xg = None

    def _priors(self, k, x_maps, r_hat, l_hat):
        s_dir, s_inv = super()._priors(k, x_maps, r_hat, l_hat)
        return torch.cat([s_dir, self._xg], dim=1), s_inv

    def forward(self, x):
        self._xg = gamma_match(x, self.gv_target).detach()     # fixed pre-processing, no gradient
        try:
            return super().forward(x)
        finally:
            self._xg = None


if __name__ == '__main__':
    torch.manual_seed(0)
    base = DIFIEUnfold(num_stages=2, progressive_priors=False)
    for key in ('lolv1', 'lolv2_real', 'lolv2_syn'):
        net = DIFIEUnfoldGV(gamma_view_target=key, num_stages=2, progressive_priors=False)
        nb, nn_ = sum(p.numel() for p in base.parameters()), sum(p.numel() for p in net.parameters())
        print(f'{key}: target {net.gv_target} | params {nb:,} -> {nn_:,} (+{nn_ - nb})')
    net.eval()
    with torch.no_grad():
        for h, w in [(256, 256), (400, 600), (397, 601)]:
            x = torch.rand(1, 3, h, w) * 0.15
            y = net(x)
            assert y.shape == x.shape and torch.isfinite(y).all()
            xg = gamma_match(x, net.gv_target)
            print(f'  {h}x{w}: OK | input mean {x.mean():.3f} -> gamma view mean {xg.mean():.3f} (target {net.gv_target})')
    net.train()
    net(torch.rand(2, 3, 96, 96) * 0.2).mean().backward()
    bad = [k for k, p in net.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not bad, bad
    print('backward OK, every parameter gets a finite gradient')
    try:
        from torch.utils.flop_counter import FlopCounterMode
        for name, m in [('K2', base.eval()), ('K2 + gamma view', net.eval())]:
            with FlopCounterMode(display=False) as fc, torch.no_grad():
                m(torch.rand(1, 3, 256, 256))
            print(f'{name}: {fc.get_total_flops() / 2e9:.4f} GMACs @256x256')
    except Exception as e:
        print('FLOP count skipped:', e)
