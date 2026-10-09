import torch
from basicsr.archs.dualpath_ycbcr_arch import DualPathYCbCrNet
from thop import clever_format, profile

model = DualPathYCbCrNet(base_channels=28, num_blocks=3)
model.eval()

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Trainable Parameters: {total_params:,} ({total_params / 1e6:.4f}M)")

x = torch.randn(1, 3, 256, 256).clamp(0, 1)
flops, params = profile(model, inputs=(x,), verbose=False)
flops, params = clever_format([flops, params], "%.3f")
print(f"FLOPs: {flops}, Params: {params}")