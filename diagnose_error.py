"""
Where does the PSNR error come from?  Global brightness, global colour, or local detail?

Usage (from the repo root) - RECOMMENDED: pass the training yml so the network is
built with exactly the settings it was trained with (inv_scale, channels, ...):
  python diagnose_error.py --yml options/train/train_DIFIENetV3_LOLv2_Syn_C.yml ^
      --ckpt experiments/DIFIENetV3_c22_b4_s1_50k_LOLv2_Synthetic_C/models/net_g_latest.pth ^
      --lq data/LOLv2/Synthetic/Test/Low --gt data/LOLv2/Synthetic/Test/Normal
BasicSR also copies the yml into each experiment folder, so you can point --yml there.
Without --yml, --arch and --opts are used (defaults may NOT match the trained model).

Reports, averaged over the test set:
  psnr          : normal PSNR (same as BasicSR, uint8, RGB)
  psnr_gtmean   : after scaling the output so its mean grey level matches GT
                  -> the gain over psnr = error caused by GLOBAL BRIGHTNESS
  psnr_chanmean : after matching each RGB channel mean to GT
                  -> extra gain = error caused by GLOBAL COLOUR CAST
  what is left  : LOCAL error (noise, detail, local exposure)
Also prints the 10 worst images and their brightness ratio (output mean / GT mean).
"""
import argparse
import glob
import os
import os.path as osp

import cv2
import numpy as np
import torch

from basicsr.utils.registry import ARCH_REGISTRY
import basicsr.archs  # noqa: F401  (registers all *_arch.py)


def psnr(a, b):
    a = np.clip(np.round(a * 255), 0, 255)
    b = np.clip(np.round(b * 255), 0, 255)
    mse = np.mean((a - b) ** 2)
    return 100.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def read(p):
    return cv2.imread(p, cv2.IMREAD_COLOR)[:, :, ::-1].astype(np.float32) / 255.0  # RGB


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', default='', help='training yml; network_g is read from it')
    ap.add_argument('--arch', default='DIFIENetV2')
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--lq', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--key', default='params_ema', help='params_ema or params')
    ap.add_argument('--opts', default='', help='extra arch kwargs, e.g. "base_channels=24,num_blocks=4"')
    ap.add_argument('--tta', action='store_true', help='self-ensemble over 8 flips/rotations (8x slower)')
    a = ap.parse_args()

    if a.yml:
        import yaml
        with open(a.yml, 'r', encoding='utf-8') as f:
            kw = dict(yaml.safe_load(f)['network_g'])
        arch = kw.pop('type')
    else:
        arch, kw = a.arch, {}
    for kv in filter(None, a.opts.split(',')):   # --opts overrides yml values
        k, v = kv.split('=')
        kw[k.strip()] = eval(v)
    print(f'network: {arch} {kw}')
    net = ARCH_REGISTRY.get(arch)(**kw)
    sd = torch.load(a.ckpt, map_location='cpu')
    sd = sd.get(a.key, sd.get('params', sd))
    net.load_state_dict(sd, strict=True)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    net = net.to(dev).eval()

    lqs = sorted(glob.glob(osp.join(a.lq, '*')))
    rows = []
    for lp in lqs:
        name = osp.basename(lp)
        gp = osp.join(a.gt, name)
        if not osp.exists(gp):  # LOLv2 names: low00690.png <-> normal00690.png
            gp = osp.join(a.gt, name.replace('low', 'normal'))
        x = read(lp)
        g = read(gp)
        with torch.no_grad():
            t = torch.from_numpy(x.transpose(2, 0, 1)).unsqueeze(0).to(dev)
            if a.tta:
                # self-ensemble: 4 rotations x 2 flips, each undone, outputs averaged
                acc = 0
                for k in range(4):
                    for flip in (False, True):
                        ti = torch.rot90(t, k, dims=(2, 3))
                        if flip:
                            ti = ti.flip(3)
                        yi = net(ti).clamp(0, 1)
                        if flip:
                            yi = yi.flip(3)
                        acc = acc + torch.rot90(yi, -k, dims=(2, 3))
                y = (acc / 8.0)[0].cpu().numpy().transpose(1, 2, 0)
            else:
                y = net(t).clamp(0, 1)[0].cpu().numpy().transpose(1, 2, 0)

        p0 = psnr(y, g)
        k = g.mean() / max(y.mean(), 1e-6)
        p1 = psnr(np.clip(y * k, 0, 1), g)
        kc = g.mean(axis=(0, 1)) / np.maximum(y.mean(axis=(0, 1)), 1e-6)
        p2 = psnr(np.clip(y * kc, 0, 1), g)
        rows.append((name, p0, p1, p2, y.mean() / max(g.mean(), 1e-6)))

    P = np.array([r[1:4] for r in rows])
    m = P.mean(0)
    print(f'images: {len(rows)}')
    print(f'psnr            {m[0]:6.2f}')
    print(f'psnr_gtmean     {m[1]:6.2f}   (+{m[1]-m[0]:.2f} dB from global brightness)')
    print(f'psnr_chanmean   {m[2]:6.2f}   (+{m[2]-m[1]:.2f} dB from global colour cast)')
    ratios = np.array([r[4] for r in rows])
    print(f'brightness ratio out/gt: median {np.median(ratios):.3f}, '
          f'<0.8: {np.sum(ratios < 0.8)} imgs, >1.2: {np.sum(ratios > 1.2)} imgs')
    print('\nworst 10:')
    for r in sorted(rows, key=lambda r: r[1])[:10]:
        print(f'  {r[0]:20s} psnr {r[1]:5.2f}  gtmean {r[2]:5.2f}  ratio {r[4]:.2f}')


if __name__ == '__main__':
    main()
