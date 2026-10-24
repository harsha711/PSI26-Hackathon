"""Three-scale merge on VALIDATION: two-pass 3x + 6x (the team rule in merge_passes.py), then small cells from 2x.

Small cells are the weak spot of every model (recall ~0.1-0.3), and a finer 2x pass resolves them better.
Rule: M = two-pass merge(fine 3x, coarse 6x, giant_thr); then add each 2x cell whose native area < small_thr
and which lies mostly (> cover) on pixels where M has no cell. Masks are rebuilt from runs_infer flows at the
given thresholds, merged on the 2x grid and scored at native resolution with evalkit.

usage (from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/merge3.py --tag real_only_polyt --members real_only_polyt --cpt 0.0 --ft 0.4 --aug 0
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True)
p.add_argument('--members', required=True, help='comma-separated models (>1 = ensemble of saved flows)')
p.add_argument('--channels', default='polyt')
p.add_argument('--samples', default='1,2')
p.add_argument('--cpt', type=float, default=0.0)
p.add_argument('--ft', type=float, default=0.4)
p.add_argument('--aug', type=int, default=0)
p.add_argument('--giant-thr', default='50000,100000,200000')
p.add_argument('--small-thr', default='0,3000,5000,10000', help='0 = plain two-pass (reference)')
p.add_argument('--cover', type=float, default=0.5)
args = p.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def masks(n, f):
    arrs = [np.load(f'runs_infer/flows/{m}_callus_{n}_{args.channels}_f{f}_aug{args.aug}.npz') for m in args.members.split(',')]
    dP = np.mean([a['dP'].astype(np.float32) for a in arrs], axis=0)
    cp = np.mean([a['cellprob'].astype(np.float32) for a in arrs], axis=0)
    return dynamics.resize_and_compute_masks(dP, cp, niter=200, cellprob_threshold=args.cpt, flow_threshold=args.ft,
                                             resize=None, min_size=15, max_size_fraction=0.4, device=dev).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def two_pass(fine, coarse, area_thr, f_grid=2):
    """Same rule as merge_passes.py: keep coarse cells >= area_thr (native px^2), drop fine cells mostly inside them."""
    area_c = np.bincount(coarse.ravel()) * f_grid * f_grid
    big_lut = area_c >= area_thr
    big_lut[0] = False
    big = big_lut[coarse]
    fa = np.bincount(fine.ravel())
    inside = np.bincount(fine[big].ravel(), minlength=len(fa))
    drop = inside > args.cover * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[fine], 0, fine)
    off = out.max() + 1
    fill = big & (out == 0)
    out[fill] = coarse[fill] + off
    return out


def add_small(m, fine2, small_thr, f_grid=2):
    a2 = np.bincount(fine2.ravel()) * f_grid * f_grid
    on_bg = np.bincount(fine2[m == 0].ravel(), minlength=len(a2))
    keep = (a2 < small_thr) & (on_bg > args.cover * np.maximum(a2 / (f_grid * f_grid), 1))
    keep[0] = False
    out = m.copy()
    sel = keep[fine2] & (m == 0)
    out[sel] = fine2[sel] + m.max() + 1
    return out


rows = []
for n in [int(s) for s in args.samples.split(',')]:
    gt_mm = evalkit.mask_memmap(n)
    p2 = masks(n, 2)
    p3, p6 = to_grid(masks(n, 3), p2.shape), to_grid(masks(n, 6), p2.shape)
    for gthr in [int(v) for v in args.giant_thr.split(',')]:
        m = two_pass(p3, p6, gthr)
        for sthr in [int(v) for v in args.small_thr.split(',')]:
            mm = add_small(m, p2, sthr) if sthr else m
            r = {'tag': args.tag, 'members': args.members, 'sample': n, 'cpt': args.cpt, 'ft': args.ft, 'aug': args.aug,
                 'giant_thr': gthr, 'small_thr': sthr}
            r.update(evalkit.score(evalkit.overlap(gt_mm, mm.astype(np.uint32), 2)))
            rows.append(r)
            with open('runs_infer/merge3.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
for gthr in sorted({r['giant_thr'] for r in rows}):
    for sthr in sorted({r['small_thr'] for r in rows}):
        s = evalkit.pooled([r for r in rows if r['giant_thr'] == gthr and r['small_thr'] == sthr])
        print(f"[merge3] {args.tag} giant>={gthr} small<{sthr or '-'}: AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} "
              f"recall50 S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}", flush=True)
