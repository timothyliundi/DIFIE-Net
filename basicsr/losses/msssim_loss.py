"""
MS-SSIM loss (Wang et al., 2003) as used by Multinex (weight 0.2).
File name ends in _loss.py, so BasicSR's losses/__init__.py registers it automatically.

Valid (unpadded) Gaussian filtering, 5 scales, standard weights. Needs patches with a
short side > (11 - 1) * 2**4 = 160 px; 256 crops are fine. Values are clamped to a small
positive minimum before the fractional powers, so gradients stay finite.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import LOSS_REGISTRY

_WEIGHTS = (0.0448, 0.2856, 0.3001, 0.2363, 0.1333)


def _gauss_win(size=11, sigma=1.5):
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _filter(x, win):
    c = x.shape[1]
    k = win.shape[0]
    x = F.conv2d(x, win.view(1, 1, 1, k).expand(c, 1, 1, k), groups=c)
    return F.conv2d(x, win.view(1, 1, k, 1).expand(c, 1, k, 1), groups=c)


def _ssim_cs(x, y, win, c1, c2):
    mu_x, mu_y = _filter(x, win), _filter(y, win)
    sxx = _filter(x * x, win) - mu_x ** 2
    syy = _filter(y * y, win) - mu_y ** 2
    sxy = _filter(x * y, win) - mu_x * mu_y
    cs = (2 * sxy + c2) / (sxx + syy + c2)
    ssim = ((2 * mu_x * mu_y + c1) / (mu_x ** 2 + mu_y ** 2 + c1)) * cs
    return ssim.flatten(1).mean(1), cs.flatten(1).mean(1)          # per image


@LOSS_REGISTRY.register()
class MSSSIMLoss(nn.Module):
    def __init__(self, loss_weight=1.0, window_size=11, sigma=1.5, data_range=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.register_buffer('win', _gauss_win(window_size, sigma))
        self.register_buffer('weights', torch.tensor(_WEIGHTS))
        self.c1 = (0.01 * data_range) ** 2
        self.c2 = (0.03 * data_range) ** 2

    def forward(self, pred, target):
        pred, target = pred.float(), target.float()
        win = self.win.to(pred.device)
        mcs = []
        for i in range(len(_WEIGHTS)):
            ssim, cs = _ssim_cs(pred, target, win, self.c1, self.c2)
            if i < len(_WEIGHTS) - 1:
                mcs.append(cs.clamp(min=1e-6))
                pred = F.avg_pool2d(pred, 2)
                target = F.avg_pool2d(target, 2)
        ssim = ssim.clamp(min=1e-6)
        w = self.weights.to(pred.device)
        ms = torch.prod(torch.stack(mcs, dim=1) ** w[:-1], dim=1) * ssim ** w[-1]
        return self.loss_weight * (1.0 - ms.mean())
