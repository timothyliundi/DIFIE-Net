import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
from basicsr.archs.difie_arch import DIFIENet
from thop import clever_format, profile

# Instantiate with channels=20, blocks=3
model = DIFIENet(base_channels=20, num_blocks=3)
model.eval()

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Total Trainable Parameters: {total_params:,} ({total_params / 1e6:.4f}M)")

# Standard publication benchmark shape: [1, 3, 256, 256]
x = torch.randn(1, 3, 256, 256).clamp(0, 1)

flops, params = profile(model, inputs=(x,), verbose=False)
flops, params = clever_format([flops, params], "%.3f")
print(f"FLOPs (1x3x256x256): {flops}, Params: {params}")