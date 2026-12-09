"""
Annealed PAL: global photometric alignment loss whose weight fades to 0 during training
(training only: 0 params, 0 inference cost, same deployed model).

    L = MultinexHybridLoss(f, y) + alpha(t) * L1(C* f + b*, y)          (C*, b* as in PALHybridLoss)

    alpha(t) = alpha                                        t <= hold_until      (LR cycle 1)
             = alpha * 0.5 * (1 + cos(pi * (t - hold_until) / (fade_end - hold_until)))
                                                            hold_until < t < fade_end
             = 0                                            t >= fade_end        (plain Multinex loss)

Defaults (fixed before training, same for all three datasets): alpha 0.6, hold_until 46000
(end of the first LR cycle), fade_end 98000 (middle of the second cycle). The low-LR half of
training (98K-150K) therefore uses only the normal loss, so the final brightness is set by the
training labels, while PAL shapes the early structure/colour learning.

Uses only the TRAINING ground truth. Needs:
  - basicsr/losses/difie_align_loss.py (PALHybridLoss) and multinex_hybrid_loss.py
  - llie_model.py that calls  cri_pix.set_iter(current_iter)  before the pixel loss
    (the loss refuses to run without it, so it can never silently stay at full PAL).
File name ends in _loss.py, so basicsr/losses/__init__.py registers it automatically.
"""
import math

import torch.nn as nn

from basicsr.losses.difie_align_loss import PALHybridLoss
from basicsr.utils.registry import LOSS_REGISTRY


def _register(cls):
    if cls.__name__ not in LOSS_REGISTRY:
        LOSS_REGISTRY.register()(cls)
    return cls


@_register
class PALAnnealHybridLoss(nn.Module):
    def __init__(self, w_pixloss=1.0, w_perc=0.01, w_msssim=0.2, alpha=0.6, eps=1e-3,
                 hold_until=46000, fade_end=98000):
        super().__init__()
        assert 0 <= hold_until < fade_end
        self.pal = PALHybridLoss(w_pixloss, w_perc, w_msssim, alpha=alpha, eps=eps)
        self.alpha0 = float(alpha)
        self.hold_until, self.fade_end = int(hold_until), int(fade_end)
        self.it = None

    def set_iter(self, it):
        self.it = int(it)

    def alpha_at(self, it):
        if it <= self.hold_until:
            return self.alpha0
        if it >= self.fade_end:
            return 0.0
        r = (it - self.hold_until) / (self.fade_end - self.hold_until)
        return self.alpha0 * 0.5 * (1.0 + math.cos(math.pi * r))

    def forward(self, pred, target):
        if self.it is None:
            raise RuntimeError('PALAnnealHybridLoss needs the iteration: use the llie_model.py '
                               'that calls cri_pix.set_iter(current_iter).')
        self.pal.alpha = self.alpha_at(self.it)
        return self.pal(pred, target)   # alpha 0 -> exactly MultinexHybridLoss


if __name__ == '__main__':
    import torch
    from basicsr.losses.multinex_hybrid_loss import MultinexHybridLoss
    torch.manual_seed(0)
    y = torch.rand(2, 3, 128, 128)
    f = (0.7 * y + 0.05 * torch.randn_like(y)).clamp(0, 1).requires_grad_(True)
    L, pal = PALAnnealHybridLoss(), PALHybridLoss(alpha=0.6)
    pal.base = base = L.pal.base            # same VGG instance, so the comparison is exact
    try:
        L(f, y); raise SystemExit('should have refused without set_iter')
    except RuntimeError:
        print('refuses to run without set_iter: ok')
    for it in (1, 46000, 60000, 72000, 98000, 150000):
        L.set_iter(it)
        print(f'iter {it:>6}: alpha {L.alpha_at(it):.3f}  loss {L(f, y).item():.5f}')
    L.set_iter(1);      d1 = (L(f, y) - pal(f, y)).abs().item()
    L.set_iter(120000); d2 = (L(f, y) - base(f, y)).abs().item()
    print(f'iter 1 == PAL: diff {d1:.1e};  iter 120000 == Multinex loss: diff {d2:.1e}')
    assert d1 < 1e-6 and d2 < 1e-6
    L.set_iter(70000); f.grad = None; L(f, y).backward()
    assert torch.isfinite(f.grad).all(); print('gradient finite: ok')
