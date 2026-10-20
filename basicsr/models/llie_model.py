import torch
from collections import OrderedDict
from basicsr.models.sr_model import SRModel
from basicsr.losses import build_loss
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class LLIEModel(SRModel):
    """Model wrapper supporting Pixel, SSIM, Color, and Mean Illumination objectives."""
    def init_training_settings(self):
        super().init_training_settings()
        train_opt = self.opt['train']

        # SSIM Loss
        if train_opt.get('ssim_opt'):
            self.cri_ssim = build_loss(train_opt['ssim_opt']).to(self.device)
        else:
            self.cri_ssim = None

        # Color Loss
        if train_opt.get('color_opt'):
            self.cri_color = build_loss(train_opt['color_opt']).to(self.device)
        else:
            self.cri_color = None

        # Mean Illumination Anchor Loss
        if train_opt.get('mean_opt'):
            self.cri_mean = build_loss(train_opt['mean_opt']).to(self.device)
        else:
            self.cri_mean = None

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()

        # 1. Pixel (Charbonnier/L1) Loss
        if self.cri_pix:
            l_pix = self.cri_pix(self.output, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix

        # 2. SSIM Loss
        if self.cri_ssim:
            l_ssim = self.cri_ssim(self.output, self.gt)
            l_total += l_ssim
            loss_dict['l_ssim'] = l_ssim

        # 3. Color Cosine Loss
        if self.cri_color:
            l_color = self.cri_color(self.output, self.gt)
            l_total += l_color
            loss_dict['l_color'] = l_color

        # 4. Global Illumination Anchor Loss
        if self.cri_mean:
            l_mean = self.cri_mean(self.output, self.gt)
            l_total += l_mean
            loss_dict['l_mean'] = l_mean

        # 5. Perceptual (VGG) Loss — built by SRModel from `perceptual_opt`,
        #    but must be applied here because this method overrides SRModel's.
        if getattr(self, 'cri_perceptual', None):
            l_percep, l_style = self.cri_perceptual(self.output, self.gt)
            if l_percep is not None:
                l_total += l_percep
                loss_dict['l_percep'] = l_percep
            if l_style is not None:
                l_total += l_style
                loss_dict['l_style'] = l_style

        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)