"""
Where does the remaining error of a trained model come from, and how much could a denoiser fix?
Runs the model itself (one or more checkpoints) on the TRAIN and/or TEST split given in the yml.
Decisions should be made from the TRAIN numbers; the TEST numbers are for the write-up only
(nothing here is tuned on them).

Per image, on 8-bit RGB outputs (same PSNR as BasicSR):
  psnr             raw PSNR
  +gain            PSNR after one gain per colour channel (global brightness / white balance)
  +affine          PSNR after a full 3x3 colour matrix + offset (what PAL forgives)
  after the affine fit, the remaining error e is split with a Gaussian blur (sigma 3):
     smooth %      blur(e)        smooth local shading / colour
     fine %        e - blur(e)    fine detail + noise
  fine-scale check (sigma 1 high-pass of output p_h and target g_h):
     hf_ratio      |p_h|^2 / |g_h|^2      > 1 leftover noise, < 1 over-smoothed
     hf_corr       corr(p_h, g_h)         how much of the output's fine detail is real detail
     noise %       share of the output's fine-scale energy NOT explained by the target's
                   (1 - hf_corr^2) -> fine-scale content that is noise / artefacts
  denoise headroom: best PSNR change from a fixed, parameter-free filter on the output
     (Gaussian sigma 0.5 / 0.8, guided filter r 2 / 4, eps 1e-3 / 1e-2, guided by the output's own luma).
     The SAME filter (best on the train split) is also reported on the test split.
     > 0 : a denoiser has room;  <= 0 : outputs are already as smooth as the targets allow.
  alignment        PSNR change after the best sub-pixel shift (phase correlation), 8-px border cropped:
                   size of the error that comes from input/target misalignment (no model can fix it)
  dark30 %         share of the squared error in the darkest 30 % of the input pixels
  bright ratio     mean(output) / mean(target)   (< 1 output darker, > 1 brighter)

Usage (repo root, one line), e.g. normal and PAL on LOLv2-Real:
  python diagnose_error.py --yml options/train/train_DIFIEUnfoldRep_MultinexProtocol_LOLv2_Real_c19_K2B2_rep_save500.yml --deploy
      --run normal=experiments/DIFIEUnfoldRep_c19_K2B2_rep_MultinexProtocol_LOLv2_Real_save500/models/net_g_95500_deploy.pth
      --run pal=experiments/DIFIEUnfoldRep_c19_K2B2_rep_MultinexProtocol_LOLv2_Real_save500_pal/models/net_g_53000_deploy.pth
      --out results/diagnose_LOLv2_Real
Options: --splits train test (default both), --max_images N (per split, evenly spaced; default all).
Writes <out>/<run>_<split>.csv (per image) and <out>/summary.csv. No GT-mean, nothing changes the models.
"""
import argparse
import csv
import os

import cv2
import numpy as np
from PIL import Image

EXTS = ('.png', '.jpg', '.jpeg', '.bmp')
FILTERS = [('gauss0.5', 'g', 0.5, None), ('gauss0.8', 'g', 0.8, None),
           ('guided_r2_e1e-3', 'gf', 2, 1e-3), ('guided_r2_e1e-2', 'gf', 2, 1e-2),
           ('guided_r4_e1e-3', 'gf', 4, 1e-3), ('guided_r4_e1e-2', 'gf', 4, 1e-2)]


# ----------------------------------------------------------------------------- analysis (numpy only)
def psnr(mse):
    return 10.0 * np.log10(255.0 ** 2 / max(float(mse), 1e-10))


def to_u8(x):
    return np.clip(np.round(x), 0, 255)


def luma(img):
    return img @ np.array([0.299, 0.587, 0.114])


def guided_filter(p, guide, r, eps):
    """He et al. guided filter, per channel, guide and p in [0, 1]."""
    k = (2 * r + 1, 2 * r + 1)
    box = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI = box(guide)
    vI = box(guide * guide) - mI * mI
    out = np.empty_like(p)
    for c in range(3):
        pc = p[..., c]
        mp = box(pc)
        a = (box(guide * pc) - mI * mp) / (vI + eps)
        b = mp - a * mI
        out[..., c] = box(a) * guide + box(b)
    return out


def apply_filter(p, kind, a, b):
    if kind == 'g':
        return cv2.GaussianBlur(p, (0, 0), a)
    x = p / 255.0
    return guided_filter(x, luma(x), a, b) * 255.0


def best_shift_gain(p, g, crop=8):
    """PSNR change after the sub-pixel shift that best aligns output to target (both cropped)."""
    pl, gl = luma(p).astype(np.float32), luma(g).astype(np.float32)
    win = cv2.createHanningWindow(pl.shape[::-1], cv2.CV_32F)
    (dx, dy), _ = cv2.phaseCorrelate(pl, gl, win)
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    ps = cv2.warpAffine(p.astype(np.float32), m, (p.shape[1], p.shape[0]), flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REFLECT).astype(np.float64)
    c = (slice(crop, -crop), slice(crop, -crop))
    before = psnr(np.mean((g[c] - p[c]) ** 2))
    after = psnr(np.mean((g[c] - to_u8(ps)[c]) ** 2))
    return after - before, float(np.hypot(dx, dy))


def analyse(p, g, lq):
    """p, g, lq: float64 HxWx3 in [0, 255] (p already 8-bit rounded)."""
    r = {}
    mse = np.mean((g - p) ** 2)
    r['psnr'] = psnr(mse)
    gain = (p * g).sum(axis=(0, 1)) / np.maximum((p * p).sum(axis=(0, 1)), 1e-8)
    r['psnr_gain'] = psnr(np.mean((g - to_u8(p * gain)) ** 2))
    X = np.concatenate([p.reshape(-1, 3), np.ones((p.shape[0] * p.shape[1], 1))], 1)
    coef, *_ = np.linalg.lstsq(X, g.reshape(-1, 3), rcond=None)
    pa = to_u8((X @ coef).reshape(p.shape))
    r['psnr_affine'] = psnr(np.mean((g - pa) ** 2))
    e = g - pa
    el = cv2.GaussianBlur(e, (0, 0), 3.0)
    lo, hi = np.mean(el ** 2), np.mean((e - el) ** 2)
    r['smooth_share'] = lo / max(lo + hi, 1e-12)
    r['fine_share'] = hi / max(lo + hi, 1e-12)
    ph, gh = p - cv2.GaussianBlur(p, (0, 0), 1.0), g - cv2.GaussianBlur(g, (0, 0), 1.0)
    r['hf_ratio'] = np.mean(ph ** 2) / max(np.mean(gh ** 2), 1e-12)
    cc = np.sum(ph * gh) / max(np.sqrt(np.sum(ph ** 2) * np.sum(gh ** 2)), 1e-12)
    r['hf_corr'] = cc
    r['noise_share'] = 1.0 - cc ** 2
    for name, kind, a, b in FILTERS:
        r['d_' + name] = psnr(np.mean((g - to_u8(apply_filter(p, kind, a, b))) ** 2)) - r['psnr']
    r['d_align'], r['shift_px'] = best_shift_gain(p, g)
    if lq is not None:
        li = lq.mean(axis=2)
        m = li <= np.quantile(li, 0.30)
        se = ((g - p) ** 2).sum(axis=2)
        r['dark30_share'] = se[m].sum() / max(se.sum(), 1e-12)
    r['bright_ratio'] = p.mean() / max(g.mean(), 1e-8)
    return r


def mean_psnr_from(rows, key):
    """dataset PSNR as BasicSR reports it = mean of per-image PSNR."""
    return float(np.mean([x[key] for x in rows]))


# ----------------------------------------------------------------------------- model + data
def listing(d):
    return sorted(f for f in os.listdir(d) if f.lower().endswith(EXTS))


def load(p):
    return np.asarray(Image.open(p).convert('RGB'), dtype=np.uint8)


def pairs(ds, max_images):
    lq_dir, gt_dir = ds['dataroot_lq'], ds['dataroot_gt']
    L, G = listing(lq_dir), listing(gt_dir)
    assert len(L) == len(G), f'{lq_dir}: {len(L)} inputs but {len(G)} targets'
    same = set(L) == set(G)
    idx = range(len(L))
    if max_images and max_images < len(L):
        idx = np.linspace(0, len(L) - 1, max_images).round().astype(int)
    return [(L[i], os.path.join(lq_dir, L[i]), os.path.join(gt_dir, L[i] if same else G[i])) for i in idx]


def main():
    import torch
    import yaml
    import basicsr.archs  # noqa: F401
    from basicsr.utils.registry import ARCH_REGISTRY

    ap = argparse.ArgumentParser()
    ap.add_argument('--yml', required=True)
    ap.add_argument('--run', action='append', required=True, help='label=checkpoint (repeat)')
    ap.add_argument('--deploy', action='store_true')
    ap.add_argument('--splits', nargs='+', default=['train', 'test'], choices=['train', 'test'])
    ap.add_argument('--max_images', type=int, default=0)
    ap.add_argument('--out', required=True)
    a = ap.parse_args()

    with open(a.yml, 'r', encoding='utf-8') as f:
        opt = yaml.safe_load(f)
    dsets = {'train': opt['datasets']['train'], 'test': opt['datasets']['val']}
    kw = dict(opt['network_g'])
    arch = kw.pop('type')
    if a.deploy:
        arch = 'DIFIEUnfold' if arch == 'DIFIEUnfoldRep' else arch
        if 'rep' in kw:
            kw['rep'] = False
        if arch == 'DIFIENetV3':
            kw['rep_branches'] = False
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(a.out, exist_ok=True)
    summary = []

    for spec in a.run:
        label, ckpt = spec.split('=', 1)
        net = ARCH_REGISTRY.get(arch)(**kw)
        sd = torch.load(ckpt, map_location='cpu')
        for k in ('params_ema', 'params'):
            if isinstance(sd, dict) and k in sd:
                sd = sd[k]
                break
        net.load_state_dict(sd, strict=True)
        net = net.to(dev).eval()
        best_filter = None
        for split in [s for s in ('train', 'test') if s in a.splits]:
            rows = []
            items = pairs(dsets[split], a.max_images)
            with torch.no_grad():
                for k, (name, lp, gp) in enumerate(items):
                    lq = load(lp)
                    x = torch.from_numpy(lq).permute(2, 0, 1)[None].float().div(255.0).to(dev)
                    y = net(x).clamp(0, 1)[0].permute(1, 2, 0).cpu().numpy()
                    p = (y * 255.0).round()
                    r = analyse(p.astype(np.float64), load(gp).astype(np.float64), lq.astype(np.float64))
                    r['image'] = name
                    rows.append(r)
                    if (k + 1) % 100 == 0:
                        print(f'  {label} {split}: {k + 1}/{len(items)}')
            keys = [k for k in rows[0] if k != 'image']
            with open(os.path.join(a.out, f'{label}_{split}.csv'), 'w', newline='') as fh:
                w = csv.writer(fh)
                w.writerow(['image'] + keys)
                for r in rows:
                    w.writerow([r['image']] + [f'{r[k]:.5f}' for k in keys])
            M = {k: float(np.mean([r[k] for r in rows])) for k in keys}
            fnames = [n for n, *_ in FILTERS]
            if split == 'train' or best_filter is None:
                best_filter = max(fnames, key=lambda n: M['d_' + n])
            s = dict(run=label, split=split, n=len(rows), psnr=M['psnr'],
                     gain_dB=M['psnr_gain'] - M['psnr'], affine_dB=M['psnr_affine'] - M['psnr'],
                     smooth_pct=100 * M['smooth_share'], fine_pct=100 * M['fine_share'],
                     hf_ratio=float(np.median([r['hf_ratio'] for r in rows])), hf_corr=M['hf_corr'],
                     noise_pct=100 * M['noise_share'], best_filter=best_filter,
                     filter_dB=M['d_' + best_filter], align_dB=M['d_align'],
                     shift_px=float(np.median([r['shift_px'] for r in rows])),
                     dark30_pct=100 * M.get('dark30_share', np.nan), bright_ratio=M['bright_ratio'])
            summary.append(s)
            print(f'\n== {label} | {split} ({len(rows)} images) ==')
            print(f'  PSNR                                 {s["psnr"]:.2f} dB')
            print(f'  + per-channel gain (global)          +{s["gain_dB"]:.2f} dB')
            print(f'  + 3x3 colour matrix (what PAL forgives) +{s["affine_dB"]:.2f} dB')
            print(f'  remaining error: smooth {s["smooth_pct"]:.0f} % | fine detail+noise {s["fine_pct"]:.0f} %')
            print(f'  fine scale: output/GT energy {s["hf_ratio"]:.2f} (median), corr {s["hf_corr"]:.2f}, '
                  f'noise-like {s["noise_pct"]:.0f} % of output fine-scale energy')
            print(f'  fixed denoise filter {best_filter} (chosen on train): {s["filter_dB"]:+.2f} dB')
            print(f'  misalignment: best shift {s["shift_px"]:.2f} px (median) -> {s["align_dB"]:+.2f} dB')
            print(f'  error in darkest 30 % of input       {s["dark30_pct"]:.0f} %')
            print(f'  brightness output / target           {s["bright_ratio"]:.3f}')

    with open(os.path.join(a.out, 'summary.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0].keys()))
        w.writeheader()
        for s in summary:
            w.writerow({k: (f'{v:.4f}' if isinstance(v, float) else v) for k, v in s.items()})
    print(f'\nsaved {a.out}/summary.csv and per-image CSVs')


if __name__ == '__main__':
    main()
