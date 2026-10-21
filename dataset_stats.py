"""
Is LOLv2-Real's test set exposed differently from its training set?
No model needed. Compares, per split:
  - mean brightness of the low inputs and of the normal-light targets
  - the per-image amplification target = mean(GT) / mean(LQ)
If test targets need much less amplification than training targets for similar
inputs, any model trained on the train split will over-brighten the test split.

Usage:  python dataset_stats.py --root data/LOLv2/Real_captured
"""
import argparse
import glob
import os.path as osp

import cv2
import numpy as np


def luma_mean(p):
    im = cv2.imread(p, cv2.IMREAD_COLOR).astype(np.float32) / 255.0   # BGR
    return float((0.0722 * im[..., 0] + 0.7152 * im[..., 1] + 0.2126 * im[..., 2]).mean())


def split_stats(root, split):
    lqs = sorted(glob.glob(osp.join(root, split, 'Low', '*')))
    rows = []
    for lp in lqs:
        name = osp.basename(lp)
        gp = osp.join(root, split, 'Normal', name)
        if not osp.exists(gp):
            gp = osp.join(root, split, 'Normal', name.replace('low', 'normal'))
        lq, gt = luma_mean(lp), luma_mean(gp)
        rows.append((name, lq, gt, gt / max(lq, 1e-4)))
    return rows


def summary(tag, rows):
    lq = np.array([r[1] for r in rows])
    gt = np.array([r[2] for r in rows])
    amp = np.array([r[3] for r in rows])
    print(f'{tag:6s} n={len(rows):4d} | LQ mean {lq.mean():.4f} (median {np.median(lq):.4f}) | '
          f'GT mean {gt.mean():.4f} (median {np.median(gt):.4f}) | '
          f'amplification GT/LQ median {np.median(amp):6.2f}  [p10 {np.percentile(amp,10):5.2f}, p90 {np.percentile(amp,90):5.2f}]')
    return lq, gt, amp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/LOLv2/Real_captured')
    a = ap.parse_args()
    tr = split_stats(a.root, 'Train')
    te = split_stats(a.root, 'Test')
    lq_tr, gt_tr, amp_tr = summary('Train', tr)
    lq_te, gt_te, amp_te = summary('Test', te)

    # For each test image, what amplification did TRAINING images with similar input brightness need?
    order = np.argsort(lq_tr)
    expected = []
    for lq in lq_te:
        idx = order[np.argsort(np.abs(lq_tr[order] - lq))[:20]]   # 20 nearest training inputs by brightness
        expected.append(np.median(amp_tr[idx]))
    expected = np.array(expected)
    ratio = expected / amp_te
    print(f'\nTest images: amplification a model would learn from similar-brightness training inputs,')
    print(f'divided by what the test GT actually needs -> median {np.median(ratio):.3f}, '
          f'>1.2: {np.sum(ratio > 1.2)} imgs, <0.8: {np.sum(ratio < 0.8)} imgs')
    print('(compare with the model brightness ratio from diagnose_error.py: v2 1.253, v3 1.266)')

    print('\nTest images whose GT is darkest relative to the training trend:')
    for i in np.argsort(-ratio)[:10]:
        print(f'  {te[i][0]:16s} LQ {te[i][1]:.4f}  GT {te[i][2]:.4f}  needs x{te[i][3]:5.2f}, '
              f'training trend x{expected[i]:5.2f}')


if __name__ == '__main__':
    main()
