"""
Multinex's HybridLoss (from the Multinex code's losses.py), registered for BasicSR 1.4.2.
File name ends in _loss.py, so basicsr/losses/__init__.py imports it automatically.

  loss = w_pixloss * PIX + w_perc * MSE(VGG19 features[:16]) + w_msssim * (1 - MS-SSIM)
  PIX = MSE (pix_type 'mse', default = Multinex) or Charbonnier sqrt(d^2 + eps^2) (pix_type 'charbonnier',
  eps 1e-3, as in LapSRN / Restormer); only the pixel term changes.
  MS-SSIM: pytorch_msssim.ms_ssim, data_range 1, win_size 5, scale weights [0.99, 0.009, 0.001]
  (so it is almost single-scale SSIM with a 5x5 window).

Needs:  pip install pytorch-msssim
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from pytorch_msssim import ms_ssim

from basicsr.utils.registry import LOSS_REGISTRY


class _VGGFeatMSE(nn.Module):
    def __init__(self):
        super().__init__()
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features[:16]
        self.vgg = vgg.eval()
        for p in self.vgg.parameters():
            p.requires_grad = False

    def forward(self, a, b):
        return F.mse_loss(self.vgg(a), self.vgg(b))


@LOSS_REGISTRY.register()
class MultinexHybridLoss(nn.Module):
    def __init__(self, w_pixloss=1.0, w_perc=0.01, w_msssim=0.2, pix_type='mse', charb_eps=1e-3):
        super().__init__()
        assert pix_type in ('mse', 'charbonnier'), pix_type
        self.w_pix, self.w_perc, self.w_ms = w_pixloss, w_perc, w_msssim
        self.pix_type, self.charb_eps = pix_type, charb_eps
        self.vgg = _VGGFeatMSE() if w_perc != 0 else None

    def forward(self, pred, target):
        loss = 0
        if self.w_pix != 0:
            if self.pix_type == 'mse':
                pix = F.mse_loss(pred, target)
            else:
                pix = torch.sqrt((pred - target) ** 2 + self.charb_eps ** 2).mean()
            loss = loss + self.w_pix * pix
        if self.vgg is not None:
            loss = loss + self.w_perc * self.vgg(target, pred)
        if self.w_ms != 0:
            ms = ms_ssim(target, pred, data_range=1.0, size_average=True,
                         weights=[0.99, 0.009, 0.001], win_size=5)
            loss = loss + self.w_ms * (1.0 - ms)
        return loss
