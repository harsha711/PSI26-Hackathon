"""2x -> 3x merge (the rule teammates found worth +0.03-0.04): keep every 3x cell, add each 2x cell that lies mostly
(>= cover) on pixels where the 3x prediction has no cell. Optionally a 6x giant-cell layer first (team two-pass rule).
Works on saved prediction TIFFs (runs/<arm>/preds), scored at native resolution with evalkit on VALIDATION.

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/merge_23.py --arm i_real5_e100
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--arm', required=True)
p.add_argument('--channels', default='polyt')
p.add_argument('--samples', default='1,2')
p.add_argument('--cover', default='0.5,0.6,0.7,0.8,0.9')
p.add_argument('--giant-thr', default='0,50000,100000', help='0 = no 6x layer')
args = p.parse_args()


def load(n, f):
    return tifffile.imread(f'runs/{args.arm}/preds/{args.arm}_callus_{n}_{args.channels}_f{f}.tif').astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def add_cells(base, extra, cover):
    """Add extra-cells lying >= cover on base background (labels offset to stay unique)."""
    area = np.bincount(extra.ravel())
    on_bg = np.bincount(extra[base == 0].ravel(), minlength=len(area))
    keep = on_bg >= cover * np.maximum(area, 1)
    keep[0] = False
    out = base.copy()
    sel = keep[extra] & (base == 0)
    out[sel] = extra[sel] + base.max() + 1
    return out


def giant_layer(base, coarse, thr, f_grid=2):
    """Team two-pass rule: coarse cells >= thr (native px^2) replace the base cells lying mostly inside them."""
    area_c = np.bincount(coarse.ravel()) * f_grid * f_grid
    big_lut = area_c >= thr
    big_lut[0] = False
    big = big_lut[coarse]
    fa = np.bincount(base.ravel())
    inside = np.bincount(base[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[base], 0, base)
    fill = big & (out == 0)
    out[fill] = coarse[fill] + out.max() + 1
    return out


rows = []
for n in [int(s) for s in args.samples.split(',')]:
    gt_mm = evalkit.mask_memmap(n)
    p2 = load(n, 2)
    p3, p6 = to_grid(load(n, 3), p2.shape), to_grid(load(n, 6), p2.shape)
    for g in [int(v) for v in args.giant_thr.split(',')]:
        base = giant_layer(p3, p6, g) if g else p3
        for c in [0.0] + [float(v) for v in args.cover.split(',')]:
            m = add_cells(base, p2, c) if c else base
            r = {'arm': args.arm, 'sample': n, 'giant_thr': g, 'cover': c}
            r.update(evalkit.score(evalkit.overlap(gt_mm, m.astype(np.uint32), 2)))
            rows.append(r)
os.makedirs('runs_infer', exist_ok=True)
with open('runs_infer/merge_23.jsonl', 'a') as fh:
    fh.writelines(json.dumps(r) + '\n' for r in rows)
print(f'[merge_23] {args.arm} (val {args.samples}); cover 0 = no 2x cells added')
for g in sorted({r['giant_thr'] for r in rows}):
    for c in sorted({r['cover'] for r in rows}):
        s = evalkit.pooled([r for r in rows if r['giant_thr'] == g and r['cover'] == c])
        print(f"  6x giants>={g or '-':>6} 2x cover>={c:.1f}: AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} "
              f"recall S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}", flush=True)
