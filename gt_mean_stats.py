"""
Mean brightness of the ground-truth (normal-light) images, per dataset and per split.

The gamma strategy uses one target mean per dataset (RGB mean over all pixels, as in the
modified Multinex_arch.py: torch.pow(img, gamma).mean((1, 2, 3))). A fair target must come
from the TRAINING targets only. This script shows train vs test so you can see where a
given value (e.g. 0.45 / 0.36 / 0.45) comes from.

Run from the repo root:   python gt_mean_stats.py
"""
import os

import numpy as np
from PIL import Image

KEYS = {'LOLv1': 'lolv1', 'LOLv2-Real': 'lolv2_real', 'LOLv2-Synthetic': 'lolv2_syn'}

SETS = {
    'LOLv1': ('data/LOLv1/Train/target', 'data/LOLv1/Test/target'),
    'LOLv2-Real': ('data/LOLv2/Real_captured/Train/Normal', 'data/LOLv2/Real_captured/Test/Normal'),
    'LOLv2-Synthetic': ('data/LOLv2/Synthetic/Train/Normal', 'data/LOLv2/Synthetic/Test/Normal'),
}


def rgb_means(folder):
    vals = []
    for f in sorted(os.listdir(folder)):
        if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            im = np.asarray(Image.open(os.path.join(folder, f)).convert('RGB'), dtype=np.float64) / 255.0
            vals.append(im.mean())
    return np.array(vals)


print(f'{"dataset":16s} | {"train GT mean":>14s} | {"test GT mean":>13s} | test / train')
suggest = []
for name, (tr, te) in SETS.items():
    if not (os.path.isdir(tr) and os.path.isdir(te)):
        print(f'{name:16s} | folder missing')
        continue
    a, b = rgb_means(tr), rgb_means(te)
    print(f'{name:16s} | {a.mean():14.4f} | {b.mean():13.4f} | {b.mean() / a.mean():.3f}'
          f'   (n = {len(a)} / {len(b)}; per-image median {np.median(a):.4f} / {np.median(b):.4f})')
    suggest.append((name, a.mean()))
print('\nUse the TRAIN column as gamma_target for honest results; a value equal to the TEST column '
      'means the target was taken from the test set.')
print('\nyml lines (network_g), honest values:')
for name, m in suggest:
    print(f'  {name:16s}  gamma_target: {KEYS[name]:11s}   # = {m:.4f}, training-set GT mean')
try:
    from basicsr.archs.difie3_arch import GAMMA_TARGETS
    for name, m in suggest:
        if abs(GAMMA_TARGETS[KEYS[name]] - m) > 5e-4:
            print(f'  NOTE: GAMMA_TARGETS[{KEYS[name]!r}] = {GAMMA_TARGETS[KEYS[name]]} differs from {m:.4f}; update difie3_arch.py')
except Exception:
    pass
