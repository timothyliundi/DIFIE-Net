"""
Brightness-/colour-aligned versions of MultinexHybridLoss (training only: 0 params, 0 inference cost).
Both use only the TRAINING ground truth of each training pair - nothing from the test set.

1. GTMeanHybridLoss - GT-Mean loss (Liao et al., ICCV 2025, arXiv:2507.20148):
      L = W * L(f, y) + (1 - W) * L(c * f, y),   c = mean(y) / mean(f)   (per image)
      W = clip(D_B, 0, 1), D_B = Bhattacharyya distance between N(mean(f), (s*mean(f))^2) and
      N(mean(y), (s*mean(y))^2), computed without gradient. s = sigma (paper: 0.1).
      Large brightness mismatch -> W ~ 1 (normal loss); small mismatch -> mostly the brightness-
      aligned loss, so the gradient goes to structure / noise instead of a global brightness offset.
      The paper does not say whether c is detached; here c stays differentiable (the aligned term is
      then exactly invariant to the global brightness of f). sigma = 0 -> plain MultinexHybridLoss.

2. PALHybridLoss - global photometric alignment loss (arXiv:2604.08172):
      L = MultinexHybridLoss(f, y) + alpha * L1(C* f + b*, y)
      C* (3x3) and b* (3) = per-image ridge least-squares fit of y from f, stop-gradient:
      C* = Cov(y, f) (Cov(f, f) + eps I)^-1,  b* = mean(y) - C* mean(f).   Paper: alpha 0.6 (enhancement), eps 1e-3.
      alpha = 0 -> plain MultinexHybridLoss.

File name ends in _loss.py, so basicsr/losses/__init__.py registers both automatically.
Needs multinex_hybrid_loss.py in basicsr/losses and pytorch-msssim.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from pytorch_msssim import ms_ssim

from basicsr.losses.multinex_hybrid_loss import MultinexHybridLoss
from basicsr.utils.registry import LOSS_REGISTRY


def _register(cls):
    """Register once: running this file as a script imports basicsr.losses first, which already registered it."""
    if cls.__name__ not in LOSS_REGISTRY:
        LOSS_REGISTRY.register()(cls)
    return cls


def _hybrid_per_image(base, pred, target):
    """MultinexHybridLoss terms, one value per image ([B]); mean over the batch = base(pred, target)."""
    loss = 0
    if base.w_pix != 0:
        loss = loss + base.w_pix * (pred - target).pow(2).mean(dim=(1, 2, 3))
    if base.vgg is not None:
        fa, fb = base.vgg.vgg(target), base.vgg.vgg(pred)
        loss = loss + base.w_perc * (fa - fb).pow(2).mean(dim=(1, 2, 3))
    if base.w_ms != 0:
        ms = ms_ssim(target, pred, data_range=1.0, size_average=False,
                     weights=[0.99, 0.009, 0.001], win_size=5)
        loss = loss + base.w_ms * (1.0 - ms)
    return loss


@_register
class GTMeanHybridLoss(nn.Module):
    def __init__(self, w_pixloss=1.0, w_perc=0.01, w_msssim=0.2, sigma=0.1, eps=1e-4):
        super().__init__()
        self.base = MultinexHybridLoss(w_pixloss, w_perc, w_msssim)
        self.sigma, self.eps = float(sigma), float(eps)

    def forward(self, pred, target):
        if self.sigma == 0:
            return self.base(pred, target)
        mf = pred.mean(dim=(1, 2, 3)).clamp(min=self.eps)                     # [B]
        my = target.mean(dim=(1, 2, 3)).clamp(min=self.eps)
        with torch.no_grad():
            sf, sy = self.sigma * mf, self.sigma * my
            v = sf * sf + sy * sy
            db = 0.25 * (my - mf) ** 2 / v + 0.5 * torch.log(v / (2.0 * sf * sy))
            w = db.clamp(0.0, 1.0)
        c = (my / mf)[:, None, None, None]
        aligned = (c * pred).clamp(0.0, 1.0)                                  # VGG / MS-SSIM expect [0, 1]
        l_raw = _hybrid_per_image(self.base, pred, target)
        l_al = _hybrid_per_image(self.base, aligned, target)
        return (w * l_raw + (1.0 - w) * l_al).mean()


@_register
class PALHybridLoss(nn.Module):
    def __init__(self, w_pixloss=1.0, w_perc=0.01, w_msssim=0.2, alpha=0.6, eps=1e-3):
        super().__init__()
        self.base = MultinexHybridLoss(w_pixloss, w_perc, w_msssim)
        self.alpha, self.eps = float(alpha), float(eps)

    @staticmethod
    def fit(pred, target, eps):
        """Per-image ridge fit target ~ C pred + b. Returns C [B,3,3], b [B,3,1] (no gradient)."""
        with torch.no_grad():
            p = pred.detach().float().flatten(2)                               # [B,3,N]
            t = target.float().flatten(2)
            mp, mt = p.mean(2, keepdim=True), t.mean(2, keepdim=True)
            pc, tc = p - mp, t - mt
            n = p.shape[2]
            cov_pp = pc @ pc.transpose(1, 2) / n                               # [B,3,3]
            cov_tp = tc @ pc.transpose(1, 2) / n
            a = cov_pp + eps * torch.eye(3, device=p.device, dtype=p.dtype)
            C = torch.linalg.solve(a, cov_tp.transpose(1, 2)).transpose(1, 2)  # C = cov_tp a^-1 (a symmetric)
            b = mt - C @ mp
        return C, b

    def forward(self, pred, target):
        loss = self.base(pred, target)
        if self.alpha == 0:
            return loss
        C, b = self.fit(pred, target, self.eps)
        B, _, H, W = pred.shape
        aligned = (C.to(pred.dtype) @ pred.flatten(2) + b.to(pred.dtype)).view(B, 3, H, W)
        return loss + self.alpha * F.l1_loss(aligned, target)


if __name__ == '__main__':
    torch.manual_seed(0)
    y = torch.rand(4, 3, 192, 192)
    f = (0.7 * y + 0.05 * torch.randn_like(y)).clamp(0, 1).requires_grad_(True)
    base = MultinexHybridLoss()
    d = (_hybrid_per_image(base, f, y).mean() - base(f, y)).abs().item()
    print(f'per-image hybrid == MultinexHybridLoss: diff {d:.1e}'); assert d < 1e-5
    d = (GTMeanHybridLoss(sigma=0)(f, y) - base(f, y)).abs().item()
    print(f'GT-mean sigma 0 == base: diff {d:.1e}'); assert d < 1e-7
    d = (PALHybridLoss(alpha=0)(f, y) - base(f, y)).abs().item()
    print(f'PAL alpha 0 == base: diff {d:.1e}'); assert d < 1e-7
    # PAL fit recovers a known colour transform exactly
    Ct = torch.tensor([[1.2, 0.1, 0.0], [0.0, 0.9, 0.05], [0.1, 0.0, 1.1]])
    x = torch.rand(2, 3, 64, 64)
    t = (Ct @ x.flatten(2) + torch.tensor([[0.02], [-0.01], [0.03]])).view_as(x)
    C, b = PALHybridLoss.fit(x, t, eps=1e-8)
    print(f'PAL fit error |C - C_true| {(C - Ct).abs().max().item():.1e}'); assert (C - Ct).abs().max() < 1e-3
    # GT-mean: brightness-aligned part ignores a global gain
    gm = GTMeanHybridLoss()
    l_dark, l_same = gm((0.5 * y).requires_grad_(True), y).item(), gm(y.clone().requires_grad_(True), y).item()
    print(f'GT-mean loss: 0.5*y -> {l_dark:.4f} (large mismatch, W=1), y -> {l_same:.4f}')
    for L in (GTMeanHybridLoss(), PALHybridLoss()):
        f.grad = None
        L(f, y).backward()
        assert f.grad is not None and torch.isfinite(f.grad).all()
        print(f'{type(L).__name__}: loss {L(f, y).item():.4f}, gradient finite')
