import torch
from collections import OrderedDict
from basicsr.models.sr_model import SRModel
from basicsr.losses import build_loss
from basicsr.utils.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register()
class LLIEModel(SRModel):
    """Model wrapper supporting L1, SSIM, and Color-consistency objectives."""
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

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad()
        self.output = self.net_g(self.lq)

        l_total = 0
        loss_dict = OrderedDict()

        # 1. Pixel L1 Loss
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

        l_total.backward()
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)