"""
Multinex - reimplementation from the paper, for a same-protocol baseline.

Brateanu, Mu, Ancuti, Ancuti, "Multinex: Lightweight Low-light Image Enhancement via
Multi-prior Retinex", arXiv:2604.10359. Official code was not public at the time of writing,
so this follows the paper's equations (Sec. 3, Supp. C.1):

  I_hat = I + f_L(S_L(I)) (*) f_R(S_R(I))                                   (Eq. 3)
  S_L = [Y_709, V_max, Lightness, L2-norm]           (K=4, Eq. 4-8)
  S_R = [Cb, Cr, r, g, S]                            (K=5, Eq. 9-14)
  f(S) = Conv1x1( FB^T( CWA(S) (*) FB^T( Conv1x1(S) ) ) )                  (Eq. 17-18)
  FB   = MSEF -> DSConv3x3 -> ReLU -> MSEF                                 (Eq. 15)
  CWA  = sigmoid( Conv1x1_nobias( DWConv7x7(S) ) )                         (Eq. 16)
  MSEF = X + DWConv3x3(LN(X)) * (w * LN(X)),  w = tanh(W2 ReLU(W1 GAP(LN(X))))  (Eq. 35-37)

Choices the paper leaves open (documented, change if the official code differs):
  - hidden width C = 39 ("H-Dim 39", Table 4), T = 3 FBs per stage;
  - SE bottleneck d = C // 8 -> 44,542 params, matching the reported 0.0446M;
  - Cb/Cr shifted by +0.5 and the L2 norm divided by sqrt(3), so all priors are in [0, 1]
    as the paper states;
  - no activation on f_L / f_R outputs ("no restrictive activation"); output clamped to
    [0, 1] only at inference (same convention as DIFIE-Net).
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from basicsr.utils.registry import ARCH_REGISTRY
    _register = ARCH_REGISTRY.register()
except Exception:
    def _register(cls):
        return cls


# --------------------------------------------------------------------------- #
#  Analytic guidance stacks
# --------------------------------------------------------------------------- #
def luminance_stack(x, eps=1e-6):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    vmax = x.max(dim=1, keepdim=True)[0]
    vmin = x.min(dim=1, keepdim=True)[0]
    y709 = 0.2126 * r + 0.7152 * g + 0.0722 * b
    light = 0.5 * (vmax + vmin)
    l2 = torch.sqrt(r * r + g * g + b * b + eps) / math.sqrt(3.0)
    return torch.cat([y709, vmax, light, l2], dim=1)                      # K_L = 4


def reflectance_stack(x, eps=1e-6):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    vmax = x.max(dim=1, keepdim=True)[0]
    vmin = x.min(dim=1, keepdim=True)[0]
    cb = -0.168736 * r - 0.331264 * g + 0.5 * b + 0.5
    cr = 0.5 * r - 0.418688 * g - 0.081312 * b + 0.5
    s = r + g + b + eps
    sat = (vmax - vmin) / (vmax + eps)
    return torch.cat([cb, cr, r / s, g / s, sat], dim=1)                 # K_R = 5


# --------------------------------------------------------------------------- #
#  Building blocks
# --------------------------------------------------------------------------- #
class ChannelLayerNorm(nn.Module):
    """LayerNorm over channels for NCHW tensors (as in LYT-Net)."""
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


class MSEF(nn.Module):
    """Multi-stage squeeze & excite fusion: X + DWConv(LN X) * (w * LN X)."""
    def __init__(self, c, reduction=8):
        super().__init__()
        d = max(1, c // reduction)
        self.norm = ChannelLayerNorm(c)
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.fc1 = nn.Linear(c, d)
        self.fc2 = nn.Linear(d, c)

    def forward(self, x):
        xn = self.norm(x)
        w = torch.tanh(self.fc2(F.relu(self.fc1(xn.mean(dim=(2, 3))))))   # [B, C]
        z = xn * w[:, :, None, None]
        return x + self.dw(xn) * z


class DSConv(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.dw = nn.Conv2d(c, c, 3, padding=1, groups=c)
        self.pw = nn.Conv2d(c, c, 1)

    def forward(self, x):
        return self.pw(self.dw(x))


class FusionBlock(nn.Module):
    """FB = MSEF o ReLU o DSConv o MSEF."""
    def __init__(self, c, reduction=8):
        super().__init__()
        self.msef1 = MSEF(c, reduction)
        self.ds = DSConv(c)
        self.msef2 = MSEF(c, reduction)

    def forward(self, x):
        return self.msef2(F.relu(self.ds(self.msef1(x))))


class CWA(nn.Module):
    """Component-wise attention: sigmoid(Conv1x1_nobias(DWConv7x7(S)))."""
    def __init__(self, k, c):
        super().__init__()
        self.dw = nn.Conv2d(k, k, 7, padding=3, groups=k)
        self.pw = nn.Conv2d(k, c, 1, bias=False)

    def forward(self, s):
        return torch.sigmoid(self.pw(self.dw(s)))


class FusionModule(nn.Module):
    """f(S) = Conv1x1( FB^T( CWA(S) * FB^T( Conv1x1(S) ) ) )."""
    def __init__(self, k, d_out, c=39, t=3, reduction=8):
        super().__init__()
        self.proj = nn.Conv2d(k, c, 1)
        self.stage1 = nn.Sequential(*[FusionBlock(c, reduction) for _ in range(t)])
        self.cwa = CWA(k, c)
        self.stage2 = nn.Sequential(*[FusionBlock(c, reduction) for _ in range(t)])
        self.out = nn.Conv2d(c, d_out, 1)

    def forward(self, s):
        f = self.stage1(self.proj(s))
        f = self.cwa(s) * f
        return self.out(self.stage2(f))


@_register
class MultinexNet(nn.Module):
    def __init__(self, hidden=39, num_fb=3, se_reduction=8, clamp_in_train=False):
        super().__init__()
        self.f_l = FusionModule(4, 1, hidden, num_fb, se_reduction)
        self.f_r = FusionModule(5, 3, hidden, num_fb, se_reduction)
        self.clamp_in_train = clamp_in_train

    def forward(self, x):
        d_l = self.f_l(luminance_stack(x))          # [B,1,H,W]
        d_r = self.f_r(reflectance_stack(x))        # [B,3,H,W]
        out = x + d_l * d_r
        if self.training and not self.clamp_in_train:
            return out
        return torch.clamp(out, 0.0, 1.0)


if __name__ == '__main__':
    net = MultinexNet()
    n = sum(p.numel() for p in net.parameters())
    print(f'params: {n:,}  (paper: 0.0446M; expected 44,542)')
    net.eval()
    with torch.no_grad():
        for h, w in [(256, 256), (400, 600), (397, 601)]:
            y = net(torch.rand(1, 3, h, w) * 0.15)
            assert y.shape == (1, 3, h, w)
    print('shapes OK for 256x256, 400x600, 397x601')
    net.train()
    net(torch.rand(2, 3, 128, 128) * 0.2).mean().backward()
    print('backward OK')
