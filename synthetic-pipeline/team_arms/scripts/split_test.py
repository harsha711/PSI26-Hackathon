"""Rule-based split stage on VALIDATION, targeting merged cells (the dominant error: 49% of small true cells).

After the usual 3-scale merge (3x cells + 6x giants), a non-giant cell C is replaced by the 2x cells inside it when
  - at least 2 2x cells lie inside C (each with >= INSIDE of its area within C),
  - together they cover >= COVER_C of C, and
  - C is smaller than MAX_AREA native px^2 (large cells are almost always right: 91% matched).
The 2x pass resolves small cells better, so it serves as boundary evidence. Then 2x cells on background are added
(>= 80%, as before). Masks come from saved flows (runs_infer/flows), scored with evalkit at native resolution.

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/split_test.py --members i_dino_real5_e100 --augment 1
"""
import argparse
import itertools
import json
import os
import sys

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402

GIANT, FILL_COVER = 50000, 0.8
p = argparse.ArgumentParser()
p.add_argument('--members', required=True)
p.add_argument('--name', default='')
p.add_argument('--samples', default='1,2')
p.add_argument('--augment', type=int, default=1)
p.add_argument('--inside', default='0.6,0.8')
p.add_argument('--cover-c', default='0.5,0.7')
p.add_argument('--max-area', default='20000,50000,100000')
args = p.parse_args()
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
members = args.members.split(',')


def masks(n, f):
    arrs = [np.load(f'runs_infer/flows/{m}_callus_{n}_polyt_f{f}_aug{args.augment}.npz') for m in members]
    dP = np.mean([a['dP'].astype(np.float32) for a in arrs], axis=0)
    cp = np.mean([a['cellprob'].astype(np.float32) for a in arrs], axis=0)
    return dynamics.resize_and_compute_masks(dP, cp, niter=200, cellprob_threshold=0.0, flow_threshold=0.4, resize=None,
                                             min_size=15, max_size_fraction=0.4, device=dev).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def giant_layer(p3, p6):
    area6 = np.bincount(p6.ravel()) * 4
    big_lut = area6 >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    off = out.max() + 1
    fill = big & (out == 0)
    out[fill] = p6[fill] + off
    return out, off  # labels >= off are giants


def split(m, giant_off, p2, inside_thr, cover_thr, max_area):
    area_m = np.bincount(m.ravel())
    area_2 = np.bincount(p2.ravel())
    both = (m > 0) & (p2 > 0)
    key = p2[both] * (m.max() + 1) + m[both]
    uk, cnt = np.unique(key, return_counts=True)
    child, host = uk // (m.max() + 1), uk % (m.max() + 1)
    ok = cnt >= inside_thr * area_2[child]                       # 2x cell lies mostly inside host
    child, host, cnt = child[ok], host[ok], cnt[ok]
    n_child = np.bincount(host, minlength=len(area_m))
    cov = np.bincount(host, weights=cnt, minlength=len(area_m)) / np.maximum(area_m, 1)
    do = (n_child >= 2) & (cov >= cover_thr) & (area_m * 4 < max_area)
    do[0] = False
    do[giant_off:] = False                                       # never split giant cells
    out = m.copy()
    split_px = do[m]
    out[split_px] = 0
    lut = np.zeros(len(area_2), np.int64)
    sel = do[host]
    lut[child[sel]] = np.arange(1, sel.sum() + 1) + m.max()
    paint = split_px & (lut[p2] > 0)
    out[paint] = lut[p2][paint]
    return out, int(do.sum())


def fill_bg(out, p2):
    a2 = np.bincount(p2.ravel())
    on_bg = np.bincount(p2[out == 0].ravel(), minlength=len(a2))
    keep = on_bg >= FILL_COVER * np.maximum(a2, 1)
    keep[0] = False
    res = out.copy()
    s = keep[p2] & (out == 0)
    res[s] = p2[s] + out.max() + 1
    return res


data = {}
for n in [int(s) for s in args.samples.split(',')]:
    p2 = masks(n, 2)
    m, off = giant_layer(to_grid(masks(n, 3), p2.shape), to_grid(masks(n, 6), p2.shape))
    data[n] = (p2, m, off)
combos = [None] + list(itertools.product([float(v) for v in args.inside.split(',')],
                                         [float(v) for v in args.cover_c.split(',')],
                                         [int(v) for v in args.max_area.split(',')]))
tag = args.name or args.members
for combo in combos:
    rows, n_split = [], 0
    for n, (p2, m, off) in data.items():
        if combo is None:
            res = fill_bg(m, p2)
        else:
            sm, k = split(m, off, p2, *combo)
            n_split += k
            res = fill_bg(sm, p2)
        rows.append(evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), res.astype(np.uint32), 2)))
    s = evalkit.pooled(rows)
    label = 'no split (current recipe)' if combo is None else f'inside>={combo[0]} cover>={combo[1]} area<{combo[2]}'
    print(f"[split] {tag} TTA={args.augment} {label:38s} cells split={n_split:4d}: AP50={s['all_AP50']:.3f} "
          f"AP75={s['all_AP75']:.3f} recall S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/"
          f"{s['large_recall50']:.2f}", flush=True)
    with open('runs_infer/split_test.jsonl', 'a') as fh:
        fh.write(json.dumps({'tag': tag, 'augment': args.augment, 'combo': combo, 'n_split': n_split, **s}) + '\n')
