"""
Why does a checkpoint score far below its training log? Checks, on the first N test images:
  - what is inside the checkpoint file (top-level keys, BatchNorm running stats)
  - every weight set in the file ('params', 'params_ema', or the raw state_dict) x input order (RGB, BGR)
  - PSNR (8-bit, as eval_llie.py) and output mean brightness vs GT mean
Usage (repo root):
  python diag_ckpt.py --yml options/train/train_Multinex_official_MultinexProtocol_LOLv2_Real_save500.yml --ckpt <file.pth> [--n 10]
Nothing is written.
"""
import argparse
import os

import numpy as np
import torch
import yaml
from PIL import Image

import basicsr.archs  # noqa: F401
from basicsr.metrics import calculate_psnr
from basicsr.utils.registry import ARCH_REGISTRY

EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--n', type=int, default=10)
    a = ap.parse_args()
    opt = yaml.safe_load(open(a.yml, 'r', encoding='utf-8'))
    kw = dict(opt['network_g'])
    arch = kw.pop('type')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    raw = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    print('file type:', type(raw).__name__)
    sets = {}
    if isinstance(raw, dict):
        print('top-level keys:', list(raw.keys())[:12], '...' if len(raw) > 12 else '')
        for k in ('params', 'params_ema', 'state_dict', 'model', 'net_g'):
            if k in raw and isinstance(raw[k], dict):
                sets[k] = raw[k]
        if not sets and all(torch.is_tensor(v) for v in raw.values()):
            sets['raw state_dict'] = raw
    elif isinstance(raw, torch.nn.Module):
        sets['saved module'] = raw.state_dict()
    for name, sd in sets.items():
        sd = {k[7:] if k.startswith('module.') else k: v for k, v in sd.items()}
        sets[name] = sd
        n_bn = sum('running_mean' in k for k in sd)
        print(f'  [{name}] {len(sd)} tensors, {n_bn} BatchNorm running_mean buffers')

    lq_dir, gt_dir = opt['datasets']['val']['dataroot_lq'], opt['datasets']['val']['dataroot_gt']
    L = sorted(f for f in os.listdir(lq_dir) if f.lower().endswith(EXTS))[:a.n]
    G = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(EXTS))
    same = set(L) <= set(G)
    pairs = [(np.asarray(Image.open(os.path.join(lq_dir, f)).convert('RGB')).copy(),
              np.asarray(Image.open(os.path.join(gt_dir, f if same else G[i])).convert('RGB')).copy()) for i, f in enumerate(L)]
    gt_mean = np.mean([g.mean() / 255 for _, g in pairs])

    for name, sd in sets.items():
        net = ARCH_REGISTRY.get(arch)(**kw)
        missing, unexpected = net.load_state_dict(sd, strict=False)
        print(f'\n[{name}] missing {len(missing)} {missing[:3]} | unexpected {len(unexpected)} {unexpected[:3]}')
        net = net.to(dev).eval()
        for order in ('RGB', 'BGR'):
            ps, means = [], []
            with torch.no_grad():
                for lq, gt in pairs:
                    x = lq[..., ::-1].copy() if order == 'BGR' else lq
                    x = torch.from_numpy(x).permute(2, 0, 1)[None].float().div(255.0).to(dev)
                    y = net(x)
                    if isinstance(y, (list, tuple)):
                        y = y[-1]
                    y = y.clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                    if order == 'BGR':
                        y = y[..., ::-1]
                    out = (y * 255.0).round().astype(np.uint8)
                    ps.append(calculate_psnr(out, gt, crop_border=0, input_order='HWC', test_y_channel=False))
                    means.append(out.mean() / 255)
            print(f'   input {order}: PSNR {np.mean(ps):.2f} on {len(pairs)} images | output mean {np.mean(means):.3f} vs GT mean {gt_mean:.3f}')


if __name__ == '__main__':
    main()
