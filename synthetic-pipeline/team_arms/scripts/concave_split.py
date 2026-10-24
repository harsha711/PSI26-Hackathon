"""Post-processing on VALIDATION: split non-convex predicted cells (likely merged neighbours) by watershed.

Starts from the adit_v1 prediction (cpdino real5, TTA, 3-scale merge; rebuilt from saved flows on the 2x grid).
For each predicted cell with solidity < S and area >= AMIN: find >= 2 cores as local maxima of a landscape
(distance to the cell edge, or the network's 2x cell probability) at least MD px apart, watershed the cell from
those cores, and keep the split only if every piece has >= AMIN/3 px. Every setting is scored with evalkit.

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/concave_split.py
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402

MODEL, GIANT, COVER, AUG = 'i_dino_real5_e100', 50000, 0.8, 1
CACHE = 'runs_infer/split_cache'


def masks(n, f):
    a = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f{f}_aug{AUG}.npz')
    return dynamics.resize_and_compute_masks(a['dP'].astype(np.float32), a['cellprob'].astype(np.float32), niter=200,
                                             cellprob_threshold=0.0, flow_threshold=0.4, resize=None, min_size=15,
                                             max_size_fraction=0.4, device=torch.device('cuda')).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def merge(p3, p6, p2):  # identical to final_select.merge (adit_v1)
    area_c = np.bincount(p6.ravel()) * 4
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
    area2 = np.bincount(p2.ravel())
    on_bg = np.bincount(p2[out == 0].ravel(), minlength=len(area2))
    keep = on_bg >= COVER * np.maximum(area2, 1)
    keep[0] = False
    sel = keep[p2] & (out == 0)
    out[sel] = p2[sel] + out.max() + 1
    return out


def base(n):
    os.makedirs(CACHE, exist_ok=True)
    path = f'{CACHE}/callus_{n}.npz'
    if not os.path.exists(path):
        p2 = masks(n, 2)
        m = merge(to_grid(masks(n, 3), p2.shape), to_grid(masks(n, 6), p2.shape), p2)
        cp = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f2_aug{AUG}.npz')['cellprob'].astype(np.float32)
        np.savez_compressed(path, m=m.astype(np.int32), cp=cp)
    d = np.load(path)
    return d['m'].astype(np.int64), d['cp']


def split(m, cp, S, amin, md, land):
    out = m.copy()
    nxt = out.max() + 1
    n_split = 0
    for r in regionprops(m):
        if r.area < amin or r.solidity >= S:
            continue
        y0, x0, y1, x1 = r.bbox
        cell = r.image
        if land == 'dist':
            score = ndi.distance_transform_edt(cell)
        else:
            score = np.where(cell, ndi.gaussian_filter(cp[y0:y1, x0:x1], 1.0), -1e9)
        pk = peak_local_max(score, min_distance=md, labels=cell.astype(int), exclude_border=False)
        if len(pk) < 2:
            continue
        markers = np.zeros(cell.shape, np.int32)
        for i, (yy, xx) in enumerate(pk, 1):
            markers[yy, xx] = i
        ws = watershed(-score, markers, mask=cell)
        sizes = np.bincount(ws.ravel())[1:]
        if sizes.min() < amin / 3:
            continue
        sub = out[y0:y1, x0:x1]
        for k in range(2, ws.max() + 1):
            sub[ws == k] = nxt
            nxt += 1
        n_split += 1
    return out, n_split


def job(cfg):
    S, amin, md, land = cfg
    rows, ns = [], 0
    for n in (1, 2):
        m, cp = base(n)
        if S < 1.0:
            m, k = split(m, cp, S, amin, md, land)
            ns += k
        rows.append(evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)))
    s = evalkit.pooled(rows)
    return dict(S=S, amin=amin, md=md, land=land, n_split=ns, **s)


if __name__ == '__main__':
    for n in (1, 2):
        base(n)  # build the cache on the GPU once, before forking
    grid = [(1.0, 0, 0, 'none')] + list(itertools.product([0.80, 0.85, 0.90], [60, 150], [4, 7], ['dist', 'cellprob']))
    with Pool(8) as pool:
        for r in pool.imap_unordered(job, grid):
            with open('runs_infer/concave_split.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"[split] S<{r['S']:.2f} area>={r['amin']:3d} md={r['md']} {r['land']:8s} split={r['n_split']:4d}: "
                  f"AP50={r['all_AP50']:.3f} AP75={r['all_AP75']:.3f} recall S/M/L={r['small_recall50']:.2f}/"
                  f"{r['medium_recall50']:.2f}/{r['large_recall50']:.2f}", flush=True)
