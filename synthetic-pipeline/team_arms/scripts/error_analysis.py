"""Classify VALIDATION errors of a native-resolution prediction against the manual mask (IoU 0.5 matching).

Ground-truth cells that are not matched are classified as
  missed   >= 80% of the cell has no predicted cell at all,
  merged   the predicted cell covering most of it also covers most of another true cell,
  split    two or more predicted cells each cover >= 20% of it,
  contour  the rest (a predicted cell is there, but the outline overlaps < 0.5 IoU).
Unmatched predicted cells are 'false on background' when >= 80% of them lies outside every true cell.
Counts are also split by true-cell size (native px^2: small < 5k, medium 5k-100k, large > 100k).

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/error_analysis.py --pred /path/pred_callus_{n}.tif --samples 1,2
"""
import argparse
import os
import sys
from collections import Counter

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--pred', required=True, help='path with {n} for the sample number')
p.add_argument('--samples', default='1,2')
args = p.parse_args()

tot, by_size, fp_bg, n_pred_unmatched, n_gt = Counter(), {}, 0, 0, 0
for n in [int(s) for s in args.samples.split(',')]:
    ov = evalkit.overlap(evalkit.mask_memmap(n), tifffile.imread(args.pred.format(n=n)), 1)
    area_t, area_p = ov.sum(1), ov.sum(0)
    inter = ov[1:, 1:].astype(np.float64)
    at, ap = area_t[1:].astype(np.float64), area_p[1:].astype(np.float64)
    has_t = at > 0
    iou = inter / np.maximum(at[:, None] + ap[None, :] - inter, 1)
    matched_t = (iou >= 0.5).any(1)
    matched_p = (iou >= 0.5).any(0)
    cover = inter / np.maximum(at[:, None], 1)            # fraction of each true cell covered by each predicted cell
    covers_most = cover >= 0.5
    multi_gt_pred = covers_most.sum(0) >= 2               # predicted cells spanning >= 2 true cells
    for g in np.flatnonzero(has_t):
        size = 'small' if at[g] < 5_000 else 'medium' if at[g] < 100_000 else 'large'
        if matched_t[g]:
            kind = 'matched'
        elif ov[g + 1, 0] / at[g] >= 0.8:
            kind = 'missed'
        elif (covers_most[g] & multi_gt_pred).any():
            kind = 'merged'
        elif (cover[g] >= 0.2).sum() >= 2:
            kind = 'split'
        else:
            kind = 'contour'
        tot[kind] += 1
        by_size.setdefault(size, Counter())[kind] += 1
    n_gt += int(has_t.sum())
    un_p = np.flatnonzero((ap > 0) & ~matched_p)
    n_pred_unmatched += len(un_p)
    fp_bg += int((ov[0, un_p + 1] / np.maximum(ap[un_p], 1) >= 0.8).sum())

kinds = ['matched', 'missed', 'merged', 'split', 'contour']
print(f"true cells: {n_gt}")
print("  " + "  ".join(f"{k}: {tot[k]} ({100 * tot[k] / n_gt:.0f}%)" for k in kinds))
for size in ['small', 'medium', 'large']:
    c, t = by_size.get(size, Counter()), sum(by_size.get(size, Counter()).values())
    print(f"  {size:6s} (n={t}): " + "  ".join(f"{k} {100 * c[k] / max(t, 1):.0f}%" for k in kinds))
print(f"unmatched predicted cells: {n_pred_unmatched}; of these on background (false detections): {fp_bg}")
