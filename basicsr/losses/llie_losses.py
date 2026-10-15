import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import LOSS_REGISTRY


def _fspecial_gauss_1d(size, sigma):
    coords = torch.arange(size, dtype=torch.float32)
    coords -= size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    return g / g.sum()


def _gaussian_filter(channel, kernel_size=11, sigma=1.5):
    g1d = _fspecial_gauss_1d(kernel_size, sigma)
    g2d = torch.outer(g1d, g1d)
    kernel = g2d.expand(channel, 1, kernel_size, kernel_size).contiguous()
    return kernel


@LOSS_REGISTRY.register()
class SSIMLoss(nn.Module):
    """Differentiable SSIM loss for structural regularization."""
    def __init__(self, loss_weight=1.0, window_size=11, reduction='mean'):
        super().__init__()
        self.loss_weight = loss_weight
        self.window_size = window_size
        self.reduction = reduction
        self.channel = 3
        kernel = _gaussian_filter(self.channel, self.window_size, sigma=1.5)
        self.register_buffer('kernel', kernel)

    def forward(self, pred, target):
        if pred.shape[1] != self.channel:
            self.channel = pred.shape[1]
            self.kernel = _gaussian_filter(self.channel, self.window_size, sigma=1.5).to(pred.device)

        c1 = 0.01 ** 2
        c2 = 0.03 ** 2

        mu1 = F.conv2d(pred, self.kernel, padding=self.window_size // 2, groups=self.channel)
        mu2 = F.conv2d(target, self.kernel, padding=self.window_size // 2, groups=self.channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(pred * pred, self.kernel, padding=self.window_size // 2, groups=self.channel) - mu1_sq
        sigma2_sq = F.conv2d(target * target, self.kernel, padding=self.window_size // 2, groups=self.channel) - mu2_sq
        sigma12 = F.conv2d(pred * target, self.kernel, padding=self.window_size // 2, groups=self.channel) - mu1_mu2

        ssim_map = ((2 * mu1_mu2 + c1) * (2 * sigma12 + c2)) / ((mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2))

        loss = torch.clamp(1.0 - ssim_map, min=0.0, max=2.0)
        if self.reduction == 'mean':
            return self.loss_weight * loss.mean()
        return self.loss_weight * loss


@LOSS_REGISTRY.register()
class ColorCosineLoss(nn.Module):
    """Cosine similarity loss to preserve chromatic angles and prevent color shifts."""
    def __init__(self, loss_weight=1.0, eps=1e-6):
        super().__init__()
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, pred, target):
        dot_product = torch.sum(pred * target, dim=1)
        norm_pred = torch.norm(pred, dim=1)
        norm_target = torch.norm(target, dim=1)
        
        cos_sim = dot_product / (norm_pred * norm_target + self.eps)
        loss = 1.0 - cos_sim
        return self.loss_weight * torch.mean(loss)

@LOSS_REGISTRY.register()
class FFTLoss(nn.Module):
    """Frequency-domain L1 Loss to capture fine structural edges."""
    def __init__(self, loss_weight=0.1, reduction='mean'):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, pred, target):
        pred_fft = torch.fft.rfft2(pred, norm='backward')
        target_fft = torch.fft.rfft2(target, norm='backward')
        
        pred_mag = torch.abs(pred_fft)
        target_mag = torch.abs(target_fft)

        loss = F.l1_loss(pred_mag, target_mag, reduction=self.reduction)
        return self.loss_weight * loss

@LOSS_REGISTRY.register()
class MeanIlluminationLoss(nn.Module):
    """
    Penalizes global DC brightness mismatch across entire patches:
    L_mean = |mean(I_pred) - mean(I_gt)|
    Anchors scene exposure and stops batch-to-batch PSNR bouncing.
    """
    def __init__(self, loss_weight: float = 1.0, reduction: str = 'mean'):
        super().__init__()
        self.loss_weight = loss_weight

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        # Compute mean intensity per image: shape (B, 1, 1, 1)
        pred_mean = pred.mean(dim=[-3, -2, -1])
        target_mean = target.mean(dim=[-3, -2, -1])
        loss = torch.abs(pred_mean - target_mean).mean()
        return self.loss_weight * loss