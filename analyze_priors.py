"""
How much does a trained DIFIE-Unfold model actually use each of its 17 prior maps?
No training; runs a checkpoint on a test set. Two measures per map:

  1. weight share : || W_stem[:, i] ||_2  x  std(map i)   (first 1x1 conv of each stem, both stages),
                    as % of its branch. Large = the stem passes a lot of this map's variation on.
  2. PSNR drop    : the map is replaced by its own per-image mean (all spatial detail removed) in BOTH
                    stages, everything else unchanged, and PSNR is measured again on the test set.
                    Large drop = the model needs this map. ~0 = the model ignores it / it is redundant.

Usage (repo root), e.g. the final merged K2 on LOLv1:
  python analyze_priors.py --yml options/train/train_DIFIEUnfoldRep_MultinexProtocol_LOLv1_c19_K2B2_rep.yml
      --ckpt experiments/DIFIEUnfoldRep_c19_K2B2_rep_MultinexProtocol_LOLv1/models/net_g_118000_deploy.pth --deploy
Works for DIFIEUnfold-based models with progressive_priors: false (9 direct + 8 inverted maps).
Writes prior_usage.csv next to the checkpoint.
"""
import argparse
import csv
import os

import numpy as np
import torch
import yaml
from PIL import Image

import basicsr.archs  # noqa: F401
from basicsr.metrics import calculate_psnr
from basicsr.utils.registry import ARCH_REGISTRY

DIR_NAMES = ['R', 'G', 'B', 'Y', 'Cb', 'Cr', 'r (chroma)', 'g (chroma)', 'saturation']
INV_NAMES = ['L_hat (illum.)', '1 - max RGB', '1 - Y', 't (3x3)', 't (15x15)', 'x/t R', 'x/t G', 'x/t B']
EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def build(net_opt, deploy):
    kw = dict(net_opt)
    arch = kw.pop('type')
    if deploy:
        if arch == 'DIFIEUnfoldRep':
            arch = 'DIFIEUnfold'
        if 'rep' in kw:
            kw['rep'] = False
    return ARCH_REGISTRY.get(arch)(**kw)


def load(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8).copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--deploy', action='store_true')
    a = ap.parse_args()
    with open(a.yml, 'r', encoding='utf-8') as f:
        opt = yaml.safe_load(f)
    lq_dir, gt_dir = opt['datasets']['val']['dataroot_lq'], opt['datasets']['val']['dataroot_gt']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = build(opt['network_g'], a.deploy)
    sd = torch.load(a.ckpt, map_location='cpu')
    for k in ('params_ema', 'params'):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    net.load_state_dict(sd, strict=True)
    net = net.to(dev).eval()
    assert not net.progressive and len(net.stem_dir) == net.K, 'needs progressive_priors: false'
    assert net.stem_dir[0][0].in_channels == 9 and net.stem_inv[0][0].in_channels == 8, 'needs the full 9 + 8 prior set'

    L = sorted(f for f in os.listdir(lq_dir) if f.lower().endswith(EXTS))
    G = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(EXTS))
    same = set(L) == set(G)
    imgs = [(load(os.path.join(lq_dir, f)), load(os.path.join(gt_dir, f if same else G[i]))) for i, f in enumerate(L)]

    state = {'branch': None, 'idx': None, 'stats': None}

    def make_hook(branch, stage):
        def hook(mod, inp):
            s = inp[0]
            if state['stats'] is not None:                              # collect per-map std
                state['stats'][(branch, stage)].append(s.std(dim=(2, 3)).mean(0).cpu())
            if state['branch'] == branch:
                s = s.clone()
                i = state['idx']
                s[:, i:i + 1] = s[:, i:i + 1].mean(dim=(2, 3), keepdim=True)
                return (s,)
        return hook

    hooks = []
    for k in range(net.K):
        hooks.append(net.stem_dir[k].register_forward_pre_hook(make_hook('dir', k)))
        hooks.append(net.stem_inv[k].register_forward_pre_hook(make_hook('inv', k)))

    def run():
        ps = []
        with torch.no_grad():
            for lq, gt in imgs:
                x = torch.from_numpy(lq).permute(2, 0, 1)[None].float().div(255.0).to(dev)
                y = net(x).clamp(0, 1)
                out = (y[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
                ps.append(calculate_psnr(out, gt, crop_border=0, input_order='HWC', test_y_channel=False))
        return float(np.mean(ps))

    state['stats'] = {(b, k): [] for b in ('dir', 'inv') for k in range(net.K)}
    base = run()
    stds = {key: torch.stack(v).mean(0) for key, v in state['stats'].items()}
    state['stats'] = None

    rows = []
    for branch, names in (('dir', DIR_NAMES), ('inv', INV_NAMES)):
        stems = net.stem_dir if branch == 'dir' else net.stem_inv
        share = torch.zeros(len(names))
        for k in range(net.K):
            w = stems[k][0].weight.detach().cpu()[:, :, 0, 0]            # [c, maps]
            share += w.norm(dim=0) * stds[(branch, k)]
        share = 100 * share / share.sum()
        for i, n in enumerate(names):
            state['branch'], state['idx'] = branch, i
            drop = base - run()
            rows.append(('direct' if branch == 'dir' else 'inverted', n, float(share[i]), drop))
        state['branch'] = None
    for h in hooks:
        h.remove()

    print(f'baseline PSNR {base:.3f} dB on {len(imgs)} images ({lq_dir})')
    print(f'{"branch":9s} {"map":16s} {"weight share":>12s} {"PSNR drop if removed":>21s}')
    for r in rows:
        print(f'{r[0]:9s} {r[1]:16s} {r[2]:11.1f}% {r[3]:+20.3f} dB')
    out = os.path.join(os.path.dirname(a.ckpt), 'prior_usage.csv')
    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['branch', 'map', 'weight_share_percent', 'psnr_drop_db'])
        w.writerows(rows)
    print(f'saved {out}')


if __name__ == '__main__':
    main()
