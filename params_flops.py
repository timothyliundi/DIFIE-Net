import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from basicsr.archs.omniluma_arch import OmniLumaNet
from thop import clever_format, profile

model = OmniLumaNet(in_channels=6, out_channels=3, base_channels=26, num_blocks=3)
model.eval()

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Parameters: {total_params:,} ({total_params / 1e6:.4f}M)")

x = torch.randn(1, 3, 256, 256).clamp(0, 1)
flops, params = profile(model, inputs=(x,), verbose=False)
flops, params = clever_format([flops, params], "%.3f")
print(f"FLOPs (1x3x256x256): {flops}, Params: {params}")