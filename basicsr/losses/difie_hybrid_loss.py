"""
DIFIEHybridLoss = MultinexHybridLoss (MSE + 0.2 (1 - MS-SSIM) + 0.01 VGG) + w_fft * frequency loss.

Frequency loss (as in MIMO-UNet, Cho et al. ICCV 2021, and the Fourier losses of FourLLIE / LLFDisc):
    L_fft = mean | rfft2(pred) - rfft2(target) |   over the real and imaginary parts,
with orthonormal FFT (norm='ortho') so its scale is comparable to a pixel loss. It penalises errors in
fine detail and noise (high frequencies) and in global structure (low frequencies) directly.
Computed in float32. w_fft = 0 gives exactly MultinexHybridLoss.

File name ends in _loss.py, so BasicSR imports it automatically. Needs multinex_hybrid_loss.py.
"""
import torch

from basicsr.losses.multinex_hybrid_loss import MultinexHybridLoss
from basicsr.utils.registry import LOSS_REGISTRY


def fft_l1(pred, target):
    fp = torch.fft.rfft2(pred.float(), norm='ortho')
    ft = torch.fft.rfft2(target.float(), norm='ortho')
    return (torch.view_as_real(fp) - torch.view_as_real(ft)).abs().mean()


@LOSS_REGISTRY.register()
class DIFIEHybridLoss(MultinexHybridLoss):
    def __init__(self, w_fft=0.05, **kw):
        super().__init__(**kw)
        self.w_fft = w_fft

    def forward(self, pred, target):
        loss = super().forward(pred, target)
        if self.w_fft:
            loss = loss + self.w_fft * fft_l1(pred, target)
        return loss
