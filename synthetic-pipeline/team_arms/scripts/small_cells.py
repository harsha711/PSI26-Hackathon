"""Small-cell rules on VALIDATION 1+2, on top of the adit_v2/v3 merge (3x, 6x giants, 4x on free pixels, 2x >= 4,000
px^2 on free pixels). Most missed small cells are swallowed by a neighbour's mask, so the rules use the finer 2x pass
to split merged cells:

  carve  : a small 2x cell S (MINS <= area < SMALL native px^2) lying >= 80% inside one merged cell C, at most half of C,
           while the rest of C is mostly one other 2x cell L  ->  S becomes its own cell, C keeps the rest
  split  : a merged cell C (< AMAX px^2) holding >= 2 well-formed 2x cells (>= 80% inside C, >= 1,000 px^2) that
           together cover >= COV of C  ->  C is replaced by those 2x cells (leftover pixels go to the nearest piece)

Masks are built once per sample from saved flows (infer_sweep.py flows) and cached; every rule is scored with evalkit.
usage (from ~/psi_work): ~/venvs/dino/bin/python -I scripts/small_cells.py --members adit_v3[,adit_v3__clahe] [--aug 0]
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi
from skimage.segmentation import expand_labels

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402

GIANT, COVER, MIN2 = 50000, 0.8, 4000
p = argparse.ArgumentParser()
p.add_argument('--members', required=True)
p.add_argument('--tag', default='')
p.add_argument('--aug', type=int, default=1, help='1 = flows with test-time augmentation (the real pipeline), 0 = quick check')
args = p.parse_args()
members = args.members.split(',')
tag = args.tag or '+'.join(members)
CACHE = f'runs_infer/small_cells/{tag}'
os.makedirs(CACHE, exist_ok=True)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def masks(n, f):
    path = f'{CACHE}/callus_{n}_f{f}.npy'
    if not os.path.exists(path):
        arrs = [np.load(f'runs_infer/flows/{m}_callus_{n}_polyt_f{f}_aug{args.aug}.npz') for m in members]
        dP = np.mean([a['dP'].astype(np.float32) for a in arrs], axis=0)
        cp = np.mean([a['cellprob'].astype(np.float32) for a in arrs], axis=0)
        m = dynamics.resize_and_compute_masks(dP, cp, niter=200, cellprob_threshold=0.0, flow_threshold=0.4,
                                              resize=None, min_size=15, max_size_fraction=0.4, device=dev)
        np.save(path, m.astype(np.int32))
    return np.load(path).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def add_free(out, p_, min_area=0):
    a = np.bincount(p_.ravel())
    on_bg = np.bincount(p_[out == 0].ravel(), minlength=len(a))
    keep = (on_bg >= COVER * np.maximum(a, 1)) & (a * 4 >= min_area)
    keep[0] = False
    sel = keep[p_] & (out == 0)
    out[sel] = p_[sel] + out.max() + 1
    return out


def merge(p3, p6, p4, p2):  # identical to final_candidate_v2/v3 predict.merge
    area6 = np.bincount(p6.ravel()) * 4
    big_lut = area6 >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    fill = big & (out == 0)
    out[fill] = p6[fill] + out.max() + 1
    out = add_free(out, p4)
    return add_free(out, p2, MIN2)


def pairs(p2, out):
    """(2x label, merged label, pixel count) for every overlapping pair"""
    sel = (p2 > 0) & (out > 0)
    k = out.max() + 1
    u, c = np.unique(p2[sel] * k + out[sel], return_counts=True)
    return u // k, u % k, c


def carve(out, p2, mins, small):
    out = out.copy()
    a2 = np.bincount(p2.ravel()) * 4  # native px^2
    ac = np.bincount(out.ravel()) * 4
    s, c, n = pairs(p2, out)
    n4 = n * 4
    best = {}  # 2x label -> (merged label, overlap) with the largest overlap
    for si, ci, ni in zip(s, c, n4):
        if ni > best.get(si, (0, 0))[1]:
            best[si] = (ci, ni)
    by_c = {}
    for si, ci, ni in zip(s, c, n4):
        by_c.setdefault(ci, []).append((si, ni))
    nxt, done = out.max() + 1, 0
    for si, (ci, ni) in best.items():
        if not (mins <= a2[si] < small) or ni < 0.8 * a2[si] or a2[si] > 0.5 * ac[ci]:
            continue
        rest = ac[ci] - ni
        if not any(sj != si and nj >= 0.5 * rest for sj, nj in by_c[ci]):
            continue  # the 2x pass does not see the rest of C as one other cell
        sel = (p2 == si) & (out == ci)
        out[sel] = nxt
        nxt += 1
        done += 1
    return out, done


def split(out, p2, amax, cov):
    out = out.copy()
    a2 = np.bincount(p2.ravel()) * 4
    ac = np.bincount(out.ravel()) * 4
    s, c, n = pairs(p2, out)
    by_c = {}
    for si, ci, ni in zip(s, c, n * 4):
        if ni >= 0.8 * a2[si] and a2[si] >= 1000:
            by_c.setdefault(ci, []).append((si, ni))
    objs = ndi.find_objects(out)
    nxt, done = out.max() + 1, 0
    for ci, pieces in by_c.items():
        if len(pieces) < 2 or ac[ci] >= amax or sum(ni for _, ni in pieces) < cov * ac[ci]:
            continue
        sl = objs[ci - 1]
        cell = out[sl] == ci
        sub = np.zeros(cell.shape, np.int64)
        for si, _ in pieces:
            sub[(p2[sl] == si) & cell] = nxt
            nxt += 1
        sub = np.where(cell, expand_labels(sub, 10), 0)
        o = out[sl]
        o[cell] = sub[cell]
        done += 1
    return out, done


def score(ms):
    rows = [evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)) for n, m in zip((1, 2), ms)]
    s = evalkit.pooled(rows)
    per = [round(r['all_tp50'] / max(r['all_tp50'] + r['all_fp50'] + r['all_fn50'], 1), 3) for r in rows]
    return s, per


if __name__ == '__main__':
    base, p2s = [], []
    for n in (1, 2):
        p2 = masks(n, 2)
        g = {f: to_grid(masks(n, f), p2.shape) for f in (3, 6, 4)}
        base.append(merge(g[3], g[6], g[4], p2))
        p2s.append(p2)
    variants = [('base', None)]
    variants += [(f'carve min{mn} small<{sm}', ('carve', mn, sm)) for mn in (500, 1000) for sm in (2500, 5000)]
    variants += [(f'split <{am} cov{cv}', ('split', am, cv)) for am in (20000, 50000) for cv in (0.7, 0.85)]
    variants += [('carve min500 small<5000 + split <20000 cov0.85', ('both',))]
    for name, v in variants:
        ms, k = [], 0
        for b, p2 in zip(base, p2s):
            if v is None:
                m = b
            elif v[0] == 'carve':
                m, d = carve(b, p2, v[1], v[2])
                k += d
            elif v[0] == 'split':
                m, d = split(b, p2, v[1], v[2])
                k += d
            else:
                m, d1 = carve(b, p2, 500, 5000)
                m, d2 = split(m, p2, 20000, 0.85)
                k += d1 + d2
            ms.append(m)
        s, per = score(ms)
        r = dict(tag=tag, rule=name, changed=k, per_sample=per, **s)
        with open('runs_infer/small_cells.jsonl', 'a') as fh:
            fh.write(json.dumps(r) + '\n')
        print(f"[{tag}] {name:48s} changed={k:4d}  AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f}  "
              f"recall S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}  "
              f"per-sample {per}", flush=True)
