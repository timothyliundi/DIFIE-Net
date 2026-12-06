"""
Two checks for a checkpoint that scores far lower here than in the repo it was trained in:
  1. Are the two dataset copies the same? (file names, MD5 of files, mean brightness) for the test Low/Normal and train Low folders.
  2. PSNR of the checkpoint on the first N test images in four settings:
       data = this repo's copy / the other repo's copy,  BatchNorm = eval mode / train mode (batch statistics).
Usage (thesis repo root, one line):
  python diag_data_bn.py --yml options/train/train_Multinex_official_MultinexProtocol_LOLv2_Real_save500.yml
      --ckpt <file.pth> --other_root C:\\Users\\1411b\\Desktop\\1146055\\multinex [--n 20]
The dataset folders are taken from the yml (relative paths) and resolved against both roots. Nothing is written.
"""
import argparse
import hashlib
import os

import numpy as np
import torch
import yaml
from PIL import Image

import basicsr.archs  # noqa: F401
from basicsr.metrics import calculate_psnr
from basicsr.utils.registry import ARCH_REGISTRY

EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def listdir(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS)) if os.path.isdir(d) else []


def md5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()[:10]


def load(p):
    return np.asarray(Image.open(p).convert('RGB')).copy()


def compare(rel, root_a, root_b):
    a, b = os.path.join(root_a, rel), os.path.join(root_b, rel)
    fa, fb = listdir(a), listdir(b)
    print(f'\n{rel}\n  here : {len(fa)} files {fa[:2]}\n  other: {len(fb)} files {fb[:2]}')
    if not fa or not fb:
        print('  (one folder missing)')
        return
    common = sorted(set(fa) & set(fb))
    pairs = [(f, f) for f in common[:5]] if common else list(zip(fa[:5], fb[:5]))
    same = sum(md5(os.path.join(a, x)) == md5(os.path.join(b, y)) for x, y in pairs)
    ma = np.mean([load(os.path.join(a, x)).mean() / 255 for x, _ in pairs])
    mb = np.mean([load(os.path.join(b, y)).mean() / 255 for _, y in pairs])
    print(f'  same names: {len(common)} | identical bytes in {same}/{len(pairs)} sampled files | '
          f'mean brightness here {ma:.4f} vs other {mb:.4f}')


def set_bn_train(net, on):
    for m in net.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            m.train(on)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--other_root', required=True)
    ap.add_argument('--n', type=int, default=20)
    a = ap.parse_args()
    opt = yaml.safe_load(open(a.yml, 'r', encoding='utf-8'))
    val, tr = opt['datasets']['val'], opt['datasets']['train']
    here = os.getcwd()
    for rel in (val['dataroot_lq'], val['dataroot_gt'], tr['dataroot_lq']):
        compare(rel, here, a.other_root)

    kw = dict(opt['network_g'])
    arch = kw.pop('type')
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    sd = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    sd = sd.get('params', sd) if isinstance(sd, dict) else sd
    net = ARCH_REGISTRY.get(arch)(**kw)
    net.load_state_dict(sd, strict=True)
    net = net.to(dev).eval()

    print()
    for root_name, root in (('here', here), ('other', a.other_root)):
        lq_dir, gt_dir = os.path.join(root, val['dataroot_lq']), os.path.join(root, val['dataroot_gt'])
        L, G = listdir(lq_dir)[:a.n], listdir(gt_dir)
        if not L or not G:
            print(f'data {root_name}: test folders not found')
            continue
        same = set(L) <= set(G)
        pairs = [(load(os.path.join(lq_dir, f)), load(os.path.join(gt_dir, f if same else G[i]))) for i, f in enumerate(L)]
        for bn in (False, True):
            set_bn_train(net, bn)
            ps, means = [], []
            with torch.no_grad():
                for lq, gt in pairs:
                    x = torch.from_numpy(lq).permute(2, 0, 1)[None].float().div(255.0).to(dev)
                    y = net(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                    out = (y * 255.0).round().astype(np.uint8)
                    ps.append(calculate_psnr(out, gt, crop_border=0, input_order='HWC', test_y_channel=False))
                    means.append(out.mean() / 255)
            gt_mean = np.mean([g.mean() / 255 for _, g in pairs])
            print(f'data {root_name:5s} | BatchNorm {"train" if bn else "eval "} | PSNR {np.mean(ps):.2f} on {len(pairs)} images '
                  f'| output mean {np.mean(means):.3f} vs GT {gt_mean:.3f}')
        set_bn_train(net, False)


if __name__ == '__main__':
    main()
