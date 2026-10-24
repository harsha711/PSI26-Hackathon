"""Final model selection on VALIDATION: ensemble x test-time augmentation x thresholds, all with the 3-scale merge.

Reads network outputs saved by `infer_sweep.py flows` (runs_infer/flows). For each combination: average the members'
flow fields and cell probabilities (ensemble), build masks at 2x, 3x and 6x, merge (6x giants >= GIANT px^2, then
2x cells lying >= COVER on background; rule from merge_23.py), and score at native resolution with evalkit.

usage (from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/final_select.py --set dino_s0=i_dino_real5_e100 \
      --set dino_ens3=i_dino_real5_e100,i_dino_real5_e100_s1,i_dino_real5_e100_s2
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

GIANT, COVER = 50000, 0.8  # frozen from merge_23 on validation (robust for cover 0.5-0.8)
p = argparse.ArgumentParser()
p.add_argument('--set', action='append', required=True, help='NAME=member1,member2,...')
p.add_argument('--samples', default='1,2')
p.add_argument('--augment', default='0,1')
p.add_argument('--cpt', default='-0.5,0.0,0.5')
p.add_argument('--ft', default='0.4')
p.add_argument('--niter', type=int, default=200)
p.add_argument('--members2', default='', help='models for the 2x pass only (e.g. a model trained at 2x); default: same as the set')
p.add_argument('--min2', default='0', help='comma-separated: smallest native area (px^2) of a cell added by the 2x pass')
p.add_argument('--scale4', action='store_true', help='before the 2x pass, add 4x cells lying >= COVER on background')
args = p.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def masks(members, n, f, aug, c, ft):
    arrs = [np.load(f'runs_infer/flows/{m}_callus_{n}_polyt_f{f}_aug{aug}.npz') for m in members]
    dP = np.mean([a['dP'].astype(np.float32) for a in arrs], axis=0)
    cp = np.mean([a['cellprob'].astype(np.float32) for a in arrs], axis=0)
    return dynamics.resize_and_compute_masks(dP, cp, niter=args.niter, cellprob_threshold=c, flow_threshold=ft, resize=None,
                                             min_size=15, max_size_fraction=0.4, device=dev).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def add_free(out, p, min_area=0):
    area = np.bincount(p.ravel())
    on_bg = np.bincount(p[out == 0].ravel(), minlength=len(area))
    keep = (on_bg >= COVER * np.maximum(area, 1)) & (area * 4 >= min_area)
    keep[0] = False
    sel = keep[p] & (out == 0)
    out[sel] = p[sel] + out.max() + 1
    return out


def merge(p3, p6, p2, min2=0, p4=None):
    area_c = np.bincount(p6.ravel()) * 4  # 2x grid -> native px^2
    big_lut = area_c >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    fill = big & (out == 0)
    out[fill] = p6[fill] + out.max() + 1
    if p4 is not None:
        out = add_free(out, p4)
    return add_free(out, p2, min2)


results = []
for spec in args.set:
    name, members = spec.split('=', 1)
    members = members.split(',')
    for aug in [int(a) for a in args.augment.split(',')]:
        for c in [float(v) for v in args.cpt.split(',')]:
            for ft in [float(v) for v in args.ft.split(',')]:
                min2s = [float(v) for v in args.min2.split(',')]
                rows = {k: [] for k in min2s}
                for n in [int(s) for s in args.samples.split(',')]:
                    p2 = masks(args.members2.split(',') if args.members2 else members, n, 2, aug, c, ft)
                    p3 = to_grid(masks(members, n, 3, aug, c, ft), p2.shape)
                    p6 = to_grid(masks(members, n, 6, aug, c, ft), p2.shape)
                    p4 = to_grid(masks(members, n, 4, aug, c, ft), p2.shape) if args.scale4 else None
                    for k in min2s:
                        m = merge(p3, p6, p2, k, p4)
                        rows[k].append(evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)))
                for k in min2s:
                    s = evalkit.pooled(rows[k])
                    per = [round(q['all_tp50'] / max(q['all_tp50'] + q['all_fp50'] + q['all_fn50'], 1), 3) for q in rows[k]]
                    r = {'set': name, 'members': members, 'augment': aug, 'cpt': c, 'ft': ft, 'niter': args.niter,
                         'min2': k, 'scale4': args.scale4, 'per_sample': per, **s}
                    results.append(r)
                    with open('runs_infer/final_select.jsonl', 'a') as fh:
                        fh.write(json.dumps(r) + '\n')
                    print(f"[final] {name:22s} TTA={aug} cellprob={c:+.1f} flow={ft} niter={args.niter} min2={k:.0f} 4x={int(args.scale4)}: "
                          f"AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} recall S/M/L={s['small_recall50']:.2f}/"
                          f"{s['medium_recall50']:.2f}/{s['large_recall50']:.2f} per-sample {per}", flush=True)
best = max(results, key=lambda r: r['all_AP50'])
print(f"\nBEST on validation: {best['set']} TTA={best['augment']} cellprob={best['cpt']} flow={best['ft']} "
      f"AP50={best['all_AP50']:.3f} AP75={best['all_AP75']:.3f}")
