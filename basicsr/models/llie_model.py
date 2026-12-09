import math
import random

import torch
from collections import OrderedDict
from torch.optim.lr_scheduler import _LRScheduler

from basicsr.models.sr_model import SRModel
from basicsr.losses import build_loss
from basicsr.utils.registry import MODEL_REGISTRY


# --------------------------------------------------------------------------- #
#  Pieces of the Restormer/Retinexformer training pipeline used by the Multinex
#  code, so it can be reproduced in this BasicSR 1.4.2 repo. All are optional and
#  OFF unless set in the yml, so older configs behave exactly as before.
# --------------------------------------------------------------------------- #
class CosineAnnealingRestartCyclicLR(_LRScheduler):
    """Cosine annealing with restarts and a separate eta_min per cycle (Restormer).
    Example (Multinex LOLv2-Real yml): periods [46000, 104000], restart_weights [1, 1],
    eta_mins [3e-4, 1e-6]."""
    def __init__(self, optimizer, periods, restart_weights=(1, ), eta_mins=(0, ), last_epoch=-1):
        self.periods = list(periods)
        self.restart_weights = list(restart_weights)
        self.eta_mins = list(eta_mins)
        assert len(self.periods) == len(self.restart_weights) == len(self.eta_mins)
        self.cumulative_period = [sum(self.periods[:i + 1]) for i in range(len(self.periods))]
        super().__init__(optimizer, last_epoch)

    def get_lr(self):
        idx = len(self.cumulative_period) - 1
        for i, p in enumerate(self.cumulative_period):
            if self.last_epoch <= p:
                idx = i
                break
        weight = self.restart_weights[idx]
        start = 0 if idx == 0 else self.cumulative_period[idx - 1]
        period = self.periods[idx]
        eta_min = self.eta_mins[idx]
        t = min(max(self.last_epoch - start, 0), period)
        return [eta_min + weight * 0.5 * (base_lr - eta_min) * (1 + math.cos(math.pi * t / period))
                for base_lr in self.base_lrs]


class MixingAugment:
    """Mixup between training pairs (Restormer 'mixing_augs'). With use_identity, each batch
    is mixed with probability 1/2, otherwise left unchanged."""
    def __init__(self, mixup_beta=1.2, use_identity=True):
        self.dist = torch.distributions.beta.Beta(torch.tensor([float(mixup_beta)]),
                                                  torch.tensor([float(mixup_beta)]))
        self.use_identity = use_identity

    def __call__(self, gt, lq):
        if self.use_identity and random.randint(0, 1) == 1:
            return gt, lq
        lam = self.dist.rsample((1, 1)).item()
        idx = torch.randperm(gt.size(0), device=gt.device)
        return lam * gt + (1 - lam) * gt[idx], lam * lq + (1 - lam) * lq[idx]


@MODEL_REGISTRY.register()
class LLIEModel(SRModel):
    """Model wrapper supporting Pixel, SSIM, Color, Mean Illumination and Perceptual objectives,
    optional bf16, and optional Restormer-style mixup / gradient clipping / cyclic cosine LR."""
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

        # Optional mixup (train: mixing_augs: {mixup: true, mixup_beta: 1.2, use_identity: true})
        mix = train_opt.get('mixing_augs')
        self.mixing = MixingAugment(mix.get('mixup_beta', 1.2), mix.get('use_identity', True)) \
            if mix and mix.get('mixup', False) else None

        # Optional gradient clipping (train: use_grad_clip: true, grad_clip_norm: 0.01)
        self.grad_clip = float(train_opt.get('grad_clip_norm', 0.01)) if train_opt.get('use_grad_clip') else None

    def setup_schedulers(self):
        sched = self.opt['train']['scheduler']
        if sched.get('type') == 'CosineAnnealingRestartCyclicLR':
            kw = dict(sched)
            kw.pop('type')
            for optimizer in self.optimizers:
                self.schedulers.append(CosineAnnealingRestartCyclicLR(optimizer, **kw))
        else:
            super().setup_schedulers()

    def optimize_parameters(self, current_iter):
        self.optimizer_g.zero_grad(set_to_none=True)

        if self.mixing is not None:
            self.gt, self.lq = self.mixing(self.gt, self.lq)

        # Optional mixed precision: train: {amp_dtype: bf16}. Network forward and the VGG
        # perceptual loss run in bfloat16 (fast on RTX 30/40/50); pixel/SSIM/colour losses,
        # weights, optimizer, EMA and validation stay in float32. bf16 needs no GradScaler.
        amp = str(self.opt['train'].get('amp_dtype', '')).lower()
        use_amp = amp in ('bf16', 'bfloat16') and self.device.type == 'cuda'

        loss_dict = OrderedDict()
        l_total = 0

        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_amp):
            # gamma_gt_in_train: give the network each training image's own GT mean as the
            # gamma target (as in the modified Multinex code); validation/test use the fixed
            # gamma_target from network_g instead (use the TRAINING-set mean: 'lolv1' 0.4551,
            # 'lolv2_real' 0.4430, 'lolv2_syn' 0.4993 - never the test-set mean).
            if self.opt['train'].get('gamma_gt_in_train', False):
                self.output = self.net_g(self.lq, gt_mean=self.gt.mean(dim=(1, 2, 3)))
            else:
                self.output = self.net_g(self.lq)
            # 5. Perceptual (VGG) Loss - built by SRModel from `perceptual_opt`,
            #    applied here because this method overrides SRModel's.
            if getattr(self, 'cri_perceptual', None):
                l_percep, l_style = self.cri_perceptual(self.output, self.gt)
                if l_percep is not None:
                    l_percep = l_percep.float()
                    l_total += l_percep
                    loss_dict['l_percep'] = l_percep
                if l_style is not None:
                    l_style = l_style.float()
                    l_total += l_style
                    loss_dict['l_style'] = l_style

        out = self.output.float()

        # 1. Pixel loss (MSE/L1/Charbonnier, or MultinexHybridLoss)
        if self.cri_pix is not None and hasattr(self.cri_pix, 'set_iter'):
            self.cri_pix.set_iter(current_iter)   # losses with a schedule (PALAnnealHybridLoss)
        if self.cri_pix:
            l_pix = self.cri_pix(out, self.gt)
            l_total += l_pix
            loss_dict['l_pix'] = l_pix

        # 2. SSIM Loss
        if self.cri_ssim:
            l_ssim = self.cri_ssim(out, self.gt)
            l_total += l_ssim
            loss_dict['l_ssim'] = l_ssim

        # 3. Color Cosine Loss
        if self.cri_color:
            l_color = self.cri_color(out, self.gt)
            l_total += l_color
            loss_dict['l_color'] = l_color

        # 4. Global Illumination Anchor Loss
        if self.cri_mean:
            l_mean = self.cri_mean(out, self.gt)
            l_total += l_mean
            loss_dict['l_mean'] = l_mean

        l_total.backward()
        if self.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(self.net_g.parameters(), self.grad_clip)
        self.optimizer_g.step()

        self.log_dict = self.reduce_loss_dict(loss_dict)

        if self.ema_decay > 0:
            self.model_ema(decay=self.ema_decay)
