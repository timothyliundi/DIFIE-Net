"""
Evaluate one checkpoint on a test set: enhanced images + PSNR / SSIM / LPIPS.

  PSNR, SSIM : BasicSR calculate_psnr / calculate_ssim on 8-bit RGB images, crop_border 0,
               test_y_channel false -> the same numbers as the validation in the training log.
  LPIPS      : lpips package (Zhang et al., CVPR 2018), AlexNet backbone (the package default and the
               usual choice in LLIE papers), on the same 8-bit outputs scaled to [-1, 1]. Lower is better.
               (Multinex does not state which backbone it used; say "LPIPS (AlexNet)" in the thesis.)
  No GT-mean, no test-time augmentation.

Setup once:  pip install lpips     (downloads the AlexNet weights on first use)

Usage (from the repo root, one line), e.g. a merged re-parameterised checkpoint:
  python eval_llie.py --yml options/train/train_DIFIEUnfoldRep_MultinexProtocol_LOLv1_c19_K2B2_rep.yml
      --ckpt experiments/DIFIEUnfoldRep_c19_K2B2_rep_MultinexProtocol_LOLv1/models/net_g_118000_deploy.pth
      --deploy --out results/K2rep_LOLv1
  --deploy : the checkpoint is a merged (deployed) file -> build the plain architecture
             (DIFIEUnfoldRep -> DIFIEUnfold, any yml with rep: true -> rep: false, DIFIENetV3 rep_branches -> false).
  Without --deploy the architecture is built exactly as in the yml (normal checkpoints).
Test folders are read from datasets: val: in the yml. Writes <out>/images/*.png and <out>/metrics.csv.
"""
import argparse
import csv
import os

import numpy as np
import torch
import yaml
from PIL import Image

import basicsr.archs  # noqa: F401  (registers the archs)
from basicsr.metrics import calculate_psnr, calculate_ssim
from basicsr.utils.registry import ARCH_REGISTRY

EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def build_net(net_opt, deploy):
    kw = dict(net_opt)
    arch = kw.pop('type')
    if deploy:
        if arch == 'DIFIEUnfoldRep':
            arch = 'DIFIEUnfold'
        if 'rep' in kw:                      # DIFIEUnfoldX, DIFIEUnfoldLR, ...
            kw['rep'] = False
        if arch == 'DIFIENetV3':
            kw['rep_branches'] = False
    return ARCH_REGISTRY.get(arch)(**kw), arch


def load_rgb(path):
    return np.asarray(Image.open(path).convert('RGB'), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--deploy', action='store_true')
    ap.add_argument('--lpips_net', default='alex', choices=['alex', 'vgg', 'squeeze'])
    ap.add_argument('--no_save', action='store_true', help='do not write the enhanced images')
    a = ap.parse_args()

    with open(a.yml, 'r', encoding='utf-8') as f:
        opt = yaml.safe_load(f)
    val = opt['datasets']['val']
    lq_dir, gt_dir = val['dataroot_lq'], val['dataroot_gt']

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net, arch = build_net(opt['network_g'], a.deploy)
    sd = torch.load(a.ckpt, map_location='cpu')
    for k in ('params_ema', 'params'):
        if isinstance(sd, dict) and k in sd:
            sd = sd[k]
            break
    net.load_state_dict(sd, strict=True)
    net = net.to(dev).eval()
    n_params = sum(p.numel() for p in net.parameters())

    import lpips
    lp = lpips.LPIPS(net=a.lpips_net, verbose=False).to(dev).eval()

    names = sorted(f for f in os.listdir(lq_dir) if f.lower().endswith(EXTS))
    gts = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(EXTS))
    assert len(names) == len(gts), f'{len(names)} inputs but {len(gts)} targets'
    same_names = set(names) == set(gts)          # otherwise pair by sorted order (e.g. low00690 / normal00690)
    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    rows = []
    with torch.no_grad():
        for i, n in enumerate(names):
            lq = load_rgb(os.path.join(lq_dir, n))
            gt = load_rgb(os.path.join(gt_dir, n if same_names else gts[i]))
            x = torch.from_numpy(lq).permute(2, 0, 1)[None].float().div(255.0).to(dev)
            y = net(x).clamp(0.0, 1.0)
            out = (y[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)   # as BasicSR tensor2img
            psnr = calculate_psnr(out, gt, crop_border=0, input_order='HWC', test_y_channel=False)
            ssim = calculate_ssim(out, gt, crop_border=0, input_order='HWC', test_y_channel=False)
            to_t = lambda im: torch.from_numpy(im).permute(2, 0, 1)[None].float().div(127.5).sub(1.0).to(dev)
            lpv = lp(to_t(out), to_t(gt)).item()
            rows.append((n, psnr, ssim, lpv))
            if not a.no_save:
                Image.fromarray(out).save(os.path.join(a.out, 'images', os.path.splitext(n)[0] + '.png'))

    m = np.mean([r[1:] for r in rows], axis=0)
    with open(os.path.join(a.out, 'metrics.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'psnr', 'ssim', f'lpips_{a.lpips_net}'])
        w.writerows(rows)
        w.writerow(['MEAN', f'{m[0]:.4f}', f'{m[1]:.4f}', f'{m[2]:.4f}'])
    print(f'{arch} | params {n_params:,} | {len(rows)} images from {lq_dir}')
    print(f'PSNR {m[0]:.4f} | SSIM {m[1]:.4f} | LPIPS ({a.lpips_net}) {m[2]:.4f}')
    print(f'saved {a.out}/metrics.csv' + ('' if a.no_save else f' and {len(rows)} images in {a.out}/images'))


if __name__ == '__main__':
    main()
