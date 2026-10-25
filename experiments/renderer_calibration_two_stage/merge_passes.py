"""Two-pass inference merge (playbook arm 0b): giant cells from a coarse pass, the rest from a fine pass.

Rule: keep coarse-pass cells whose native area >= area_thr; drop fine-pass cells lying mostly
(> --cover of their area) inside a kept coarse cell; keep all other fine cells; fill kept coarse
cells wherever no fine cell remains. Every (fine, coarse, area_thr) combination is scored at
native resolution, with fine-only and coarse-only references, pooled over samples.

usage (on the VM, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/merge_passes.py --preds baseline/preds --samples 1,2 --channels polyt \
      --fine 2,3 --coarse 6,8 --area-thr 50000,100000,200000 --out baseline/merge_polyt.json
Prediction files are named [{tag}_]callus_{n}_{channels}_f{f}.tif, as written by baseline_eval / evalkit.
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import cv2
import fastremap
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--preds', required=True)
p.add_argument('--tag', default='')
p.add_argument('--samples', default='1,2')
p.add_argument('--channels', default='polyt')
p.add_argument('--fine', default='2,3')
p.add_argument('--coarse', default='6,8')
p.add_argument('--area-thr', default='50000,100000,200000')
p.add_argument('--cover', type=float, default=0.5)
p.add_argument('--out', required=True)
args = p.parse_args()


def load_pred(n, f):
    prefix = f'{args.tag}_' if args.tag else ''
    return tifffile.imread(os.path.join(args.preds, f'{prefix}callus_{n}_{args.channels}_f{f}.tif'))


def to_grid(c, shape):
    ry, rx = shape[0] / c.shape[0], shape[1] / c.shape[1]
    if ry == rx == int(ry):
        return np.repeat(np.repeat(c, int(ry), axis=0), int(ry), axis=1)
    return cv2.resize(c.astype(np.float32), (shape[1], shape[0]),
                      interpolation=cv2.INTER_NEAREST).astype(np.uint32)


def merge(fine, ff, c, area_thr, cover):
    area_c = np.bincount(c.ravel()) * ff * ff  # native px^2
    big_lut = area_c >= area_thr
    big_lut[0] = False
    big = big_lut[c]
    fa = np.bincount(fine.ravel())
    inside = np.bincount(fine[big].ravel(), minlength=len(fa))
    drop = inside > cover * np.maximum(fa, 1)
    drop[0] = False
    out = fine.astype(np.uint32)
    out[drop[fine]] = 0
    fill = big & (out == 0)
    out[fill] = c[fill].astype(np.uint32) + int(out.max())
    return fastremap.renumber(out, preserve_zero=True)[0]


samples = [int(s) for s in args.samples.split(',')]
fines = [int(f) for f in args.fine.split(',')]
coarses = [int(f) for f in args.coarse.split(',')]
thrs = [int(t) for t in args.area_thr.split(',')]
rows = []
for n in samples:
    gt = evalkit.gt_native(n)
    for fc in coarses:
        rows.append({'sample': n, 'mode': 'coarse_only', 'coarse': fc,
                     **evalkit.score(evalkit.overlap(gt, load_pred(n, fc), fc))})
    for ff in fines:
        fine = load_pred(n, ff)
        rows.append({'sample': n, 'mode': 'fine_only', 'fine': ff, **evalkit.score(evalkit.overlap(gt, fine, ff))})
        for fc in coarses:
            if fc <= ff:
                continue
            c = to_grid(load_pred(n, fc), fine.shape)
            for thr in thrs:
                m = merge(fine, ff, c, thr, args.cover)
                rows.append({'sample': n, 'mode': 'merge', 'fine': ff, 'coarse': fc, 'area_thr': thr,
                             **evalkit.score(evalkit.overlap(gt, m, ff))})
        print(f'callus_{n} fine f={ff} done', flush=True)

groups = defaultdict(list)
for r in rows:
    groups[(r['mode'], r.get('fine'), r.get('coarse'), r.get('area_thr'))].append(r)
summary = []
for (mode, ff, fc, thr), rs in groups.items():
    s = evalkit.pooled(rs)
    summary.append({'mode': mode, 'fine': ff, 'coarse': fc, 'area_thr': thr, **s})
summary.sort(key=lambda s: -s['all_AP50'])
with open(args.out, 'w') as fh:
    json.dump({'args': vars(args), 'pooled': summary, 'rows': rows}, fh, indent=1)
print(f'pooled over samples {samples} ({args.channels}), best first:')
for s in summary:
    print(f"{s['mode']:11s} fine={s['fine']} coarse={s['coarse']} thr={s['area_thr']}: "
          f"AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} recall50 S/M/L="
          f"{s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}")
