"""
Where does the PSNR error of an enhanced test set come from: global brightness / colour, smooth local
shading, or fine detail / noise? Runs on saved output images (e.g. results/<run>/images from eval_llie.py);
no model, no GPU.

Per image (8-bit RGB, same PSNR as BasicSR):
  1. raw PSNR.
  2. global fit: one gain per colour channel, least squares (a_c = sum(p*g) / sum(p*p)).
     The PSNR increase = how much of the error is GLOBAL brightness / white balance.
  3. the remaining error e = gt - a*pred is split with a Gaussian blur (sigma 3 px):
        low  = blur(e)      -> smooth local shading / colour errors
        high = e - blur(e)  -> fine detail and NOISE
     reported as shares of the remaining MSE.
  4. noise check: high-frequency energy of the output divided by that of the ground truth
     (> 1: the output has more fine-scale variation than the target, i.e. leftover noise;
      < 1: the output is smoother than the target, i.e. lost detail).
  5. share of the raw squared error that sits in the darkest 30% of the INPUT pixels
     (where the noise was amplified most).

Usage (repo root):
  python analyze_error.py --pred results/K2rep_LOLv1/images --gt data/LOLv1/Test/target --lq data/LOLv1/Test/input
  (pairs by file name, or by sorted order when the names differ, e.g. low00690 / normal00690)
Writes <pred>/../error_analysis.csv.
"""
import argparse
import csv
import os

import cv2
import numpy as np
from PIL import Image

EXTS = ('.png', '.jpg', '.jpeg', '.bmp')


def load(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.float64)


def listing(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS))


def psnr(mse):
    return 10 * np.log10(255.0 ** 2 / max(mse, 1e-10))


def high(img, sigma):
    return img - cv2.GaussianBlur(img, (0, 0), sigma)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--lq', default=None, help='input folder, for the dark-region share')
    ap.add_argument('--sigma', type=float, default=3.0)
    ap.add_argument('--dark', type=float, default=0.30, help='darkest fraction of input pixels')
    a = ap.parse_args()

    P, G = listing(a.pred), listing(a.gt)
    L = listing(a.lq) if a.lq else None
    assert len(P) == len(G), f'{len(P)} outputs but {len(G)} targets'
    by_name = set(os.path.splitext(f)[0] for f in P) == set(os.path.splitext(f)[0] for f in G)
    gmap = {os.path.splitext(f)[0]: f for f in G}
    rows = []
    for i, f in enumerate(P):
        p = load(os.path.join(a.pred, f))
        g = load(os.path.join(a.gt, gmap[os.path.splitext(f)[0]] if by_name else G[i]))
        mse_raw = np.mean((g - p) ** 2)
        gain = (p * g).sum(axis=(0, 1)) / np.maximum((p * p).sum(axis=(0, 1)), 1e-8)
        pg = np.clip(p * gain, 0, 255)
        e = g - pg
        mse_fit = np.mean(e ** 2)
        e_low = cv2.GaussianBlur(e, (0, 0), a.sigma)
        e_high = e - e_low
        low_mse, high_mse = np.mean(e_low ** 2), np.mean(e_high ** 2)
        hf_ratio = np.mean(high(p, 1.0) ** 2) / max(np.mean(high(g, 1.0) ** 2), 1e-8)
        dark_share = np.nan
        if L:
            lq = load(os.path.join(a.lq, L[i])).mean(axis=2)
            m = lq <= np.quantile(lq, a.dark)
            se = ((g - p) ** 2).sum(axis=2)
            dark_share = se[m].sum() / max(se.sum(), 1e-8)
        rows.append([f, psnr(mse_raw), psnr(mse_fit), *gain, low_mse / (low_mse + high_mse),
                     high_mse / (low_mse + high_mse), hf_ratio, dark_share])

    r = np.array([x[1:] for x in rows], dtype=float)
    out_csv = os.path.join(os.path.dirname(os.path.normpath(a.pred)), 'error_analysis.csv')
    with open(out_csv, 'w', newline='') as fh:
        w = csv.writer(fh)
        w.writerow(['image', 'psnr', 'psnr_after_global_gain', 'gain_r', 'gain_g', 'gain_b',
                    'low_freq_share', 'high_freq_share', 'hf_energy_out_over_gt', 'dark30_share'])
        w.writerows(rows)
    mse_raw_all = np.mean(255.0 ** 2 / 10 ** (r[:, 0] / 10))
    mse_fit_all = np.mean(255.0 ** 2 / 10 ** (r[:, 1] / 10))
    print(f'{a.pred}  ({len(rows)} images)')
    print(f'  PSNR (mean over images)          {r[:, 0].mean():.2f} dB')
    print(f'  PSNR after per-channel gain fit  {r[:, 1].mean():.2f} dB   (+{r[:, 1].mean() - r[:, 0].mean():.2f})')
    print(f'  share of MSE that is global      {100 * (1 - mse_fit_all / mse_raw_all):.0f} %')
    print(f'  remaining error: smooth (low-freq) {100 * r[:, 5].mean():.0f} %  |  fine detail / noise (high-freq) {100 * r[:, 6].mean():.0f} %')
    print(f'  high-freq energy output / GT     {np.median(r[:, 7]):.2f}  (median; > 1 = leftover noise, < 1 = over-smoothed)')
    print(f'  mean fitted gain R / G / B       {r[:, 2].mean():.3f} / {r[:, 3].mean():.3f} / {r[:, 4].mean():.3f}  (> 1: output too dark)')
    if L:
        print(f'  error in darkest {int(100 * a.dark)}% of input   {100 * np.nanmean(r[:, 8]):.0f} % of the squared error')
    print(f'  per-image values: {out_csv}')


if __name__ == '__main__':
    main()
