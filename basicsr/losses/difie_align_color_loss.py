"""
Colour-only PAL: like PALHybridLoss, but the global BRIGHTNESS error is not forgiven.

  aligned  = C* f + b*                     (per-image 3x3 + bias ridge fit of y from f, stop-gradient; as PAL)
  aligned' = aligned * s,  s = mean(Y(f)) / mean(Y(aligned))   (stop-gradient; Y = Rec.601 luma)
  L = MultinexHybridLoss(f, y) + alpha * L1(aligned', y)

aligned' has the colour / white balance of the target but the overall brightness of the prediction, so the extra
term forgives colour errors only; a brightness error is still penalised by both terms. Motivation: PAL helped
LOLv1 (+0.72) and LOLv2-Syn (+0.19) but hurt LOLv2-Real (-1.13), whose test labels are darker than its training
labels; PAL's extra term ignores brightness, which weakens brightness supervision. This variant keeps it.
Training-only: 0 params, same deployed model. Uses only training GT. alpha = 0 -> plain MultinexHybridLoss.
Needs difie_align_loss.py in basicsr/losses.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from basicsr.losses.difie_align_loss import PALHybridLoss
from basicsr.losses.multinex_hybrid_loss import MultinexHybridLoss
from basicsr.utils.registry import LOSS_REGISTRY


def _register(cls):
    """Register once: running this file as a script imports basicsr.losses first, which already registered it."""
    if cls.__name__ not in LOSS_REGISTRY:
        LOSS_REGISTRY.register()(cls)
    return cls

_LUMA = (0.299, 0.587, 0.114)


def _luma_mean(img):
    w = img.new_tensor(_LUMA).view(1, 3, 1, 1)
    return (img * w).sum(1).mean(dim=(1, 2))                                   # [B]


@_register
class PALColorHybridLoss(nn.Module):
    def __init__(self, w_pixloss=1.0, w_perc=0.01, w_msssim=0.2, alpha=0.6, eps=1e-3, min_luma=1e-3):
        super().__init__()
        self.base = MultinexHybridLoss(w_pixloss, w_perc, w_msssim)
        self.alpha, self.eps, self.min_luma = float(alpha), float(eps), float(min_luma)

    def aligned(self, pred, target):
        C, b = PALHybridLoss.fit(pred, target, self.eps)
        B, _, H, W = pred.shape
        al = (C.to(pred.dtype) @ pred.flatten(2) + b.to(pred.dtype)).view(B, 3, H, W)
        with torch.no_grad():
            s = _luma_mean(pred.detach()) / _luma_mean(al.detach()).clamp(min=self.min_luma)
        return al * s[:, None, None, None]

    def forward(self, pred, target):
        loss = self.base(pred, target)
        if self.alpha == 0:
            return loss
        return loss + self.alpha * F.l1_loss(self.aligned(pred, target), target)


if __name__ == '__main__':
    torch.manual_seed(0)
    y = torch.rand(4, 3, 128, 128) * 0.8 + 0.1
    f = (0.9 * y + 0.02 * torch.randn_like(y)).clamp(0, 1).requires_grad_(True)
    base = MultinexHybridLoss()
    d = (PALColorHybridLoss(alpha=0)(f, y) - base(f, y)).abs().item()
    print(f'alpha 0 == MultinexHybridLoss: diff {d:.1e}'); assert d < 1e-7
    L = PALColorHybridLoss()
    # pure colour cast, same brightness -> extra term ~ 0 (forgiven)
    M = torch.tensor([[1.10, 0.0, 0.0], [0.0, 0.95, 0.0], [0.0, 0.0, 0.93]])
    cast = (M @ y.flatten(2)).view_as(y)
    cast = cast * (_luma_mean(y) / _luma_mean(cast))[:, None, None, None]
    e_cast = F.l1_loss(L.aligned(cast, y), y).item()
    # pure brightness change (darker by 20%) -> extra term clearly > 0 (not forgiven)
    e_dark = F.l1_loss(L.aligned(0.8 * y, y), y).item()
    e_dark_pal = F.l1_loss((lambda C, b: (C @ (0.8 * y).flatten(2) + b).view_as(y))(*PALHybridLoss.fit(0.8 * y, y, 1e-3)), y).item()
    print(f'extra term: colour cast {e_cast:.4f} (forgiven) | 20% darker {e_dark:.4f} (penalised; plain PAL {e_dark_pal:.4f})')
    assert e_cast < 0.02 and e_dark > 5 * max(e_cast, e_dark_pal)
    f.grad = None
    L(f, y).backward()
    assert f.grad is not None and torch.isfinite(f.grad).all()
    print('backward OK, finite gradient')
