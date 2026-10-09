import torch
import torch.nn as nn
import torch.nn.functional as F
from basicsr.utils.registry import LOSS_REGISTRY


@LOSS_REGISTRY.register()
class DualBranchConsistencyLoss(nn.Module):
    """
    Enforces photometric and structural consistency between:
    - P1: Direct RGB branch output
    - P2: Reconstructed (1-Y)CbCr branch output
    """
    def __init__(self, loss_weight=0.2, reduction='mean'):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self, p1, p2):
        l1_diff = F.l1_loss(p1, p2, reduction=self.reduction)
        # Cosine chromatic alignment between both branch outputs
        eps = 1e-6
        norm_p1 = F.normalize(p1, p=2, dim=1, eps=eps)
        norm_p2 = F.normalize(p2, p=2, dim=1, eps=eps)
        cosine_diff = 1.0 - torch.mean(torch.sum(norm_p1 * norm_p2, dim=1))
        
        return self.loss_weight * (l1_diff + 0.5 * cosine_diff)