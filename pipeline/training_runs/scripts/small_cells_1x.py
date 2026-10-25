"""Small cells from a FULL-RESOLUTION (1x) pass, VALIDATION 1+2, quick mode (plain input, no TTA).

Every raw scale of adit_v3 (2x, 3x, 4x) finds only 11-20% of the small GT cells (< 5,000 px^2), so post-processing
on those scales cannot recover them. Here the model also runs at 1x, where small cells are 2-3x larger in pixels.
  1. raw 1x pass alone: share of small GT cells matched (IoU >= 0.5)
  2. adit_v2/v3 merge (quick masks from small_cells.py --tag quick_plain_noTTA), plus small 1x cells
     (MINS <= area < SMALL native px^2):
       add   : 1x small cells lying >= 80% on free pixels
       carve : 1x small cells lying >= 80% inside one merged cell, at most half of it, while the 1x pass sees the
               rest of that cell as one other cell
usage (from ~/psi_work, after infer_sweep.py flows --model adit_v3=... --factors 1 --augment 0):
  ~/venvs/dino/bin/python -I scripts/small_cells_1x.py
"""
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402

Q = 'runs_infer/small_cells/quick_plain_noTTA'
GIANT, COVER, MIN2 = 50000, 0.8, 4000


def masks1(n, g=4, margin=256):
    """1x masks built tile by tile (whole-image mask building needs > 9 GB of RAM): each tile keeps the cells whose
    centre lies in its core; the margin is wider than any small cell, so small cells are never cut."""
    path = f'{Q}/callus_{n}_f1.npy'
    if not os.path.exists(path):
        a = np.load(f'runs_infer/flows/adit_v3_callus_{n}_polyt_f1_aug0.npz')
        dP, cp = a['dP'], a['cellprob']
        H, W = cp.shape
        out = np.zeros((H, W), np.int32)
        nxt = 1
        ys, xs = np.linspace(0, H, g + 1).astype(int), np.linspace(0, W, g + 1).astype(int)
        for i in range(g):
            for j in range(g):
                y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
                Y0, Y1, X0, X1 = max(y0 - margin, 0), min(y1 + margin, H), max(x0 - margin, 0), min(x1 + margin, W)
                m = dynamics.resize_and_compute_masks(dP[:, Y0:Y1, X0:X1].astype(np.float32),
                                                      cp[Y0:Y1, X0:X1].astype(np.float32), niter=200,
                                                      cellprob_threshold=0.0, flow_threshold=0.4, resize=None,
                                                      min_size=15, max_size_fraction=0.4,
                                                      device=torch.device('cuda')).astype(np.int64)
                if m.max() == 0:
                    continue
                labs = np.arange(1, m.max() + 1)
                cnt = np.bincount(m.ravel(), minlength=m.max() + 1)[1:]
                yy, xx = np.nonzero(m)
                cy = np.bincount(m[yy, xx], weights=yy, minlength=m.max() + 1)[1:] / np.maximum(cnt, 1) + Y0
                cx = np.bincount(m[yy, xx], weights=xx, minlength=m.max() + 1)[1:] / np.maximum(cnt, 1) + X0
                keep = (cnt > 0) & (cy >= y0) & (cy < y1) & (cx >= x0) & (cx < x1)
                lut = np.zeros(m.max() + 1, np.int64)
                lut[labs[keep]] = np.arange(nxt, nxt + keep.sum())
                nxt += int(keep.sum())
                new = lut[m]
                view = out[Y0:Y1, X0:X1]
                put = (new > 0) & (view == 0)
                view[put] = new[put]
        np.save(path, out)
    return np.load(path).astype(np.int64)


def to_grid(m, shape):
    import cv2
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def add_free(out, p_, min_area=0, max_area=np.inf, scale=4):
    a = np.bincount(p_.ravel())
    on_bg = np.bincount(p_[out == 0].ravel(), minlength=len(a))
    keep = (on_bg >= COVER * np.maximum(a, 1)) & (a * scale >= min_area) & (a * scale < max_area)
    keep[0] = False
    sel = keep[p_] & (out == 0)
    out[sel] = p_[sel] + out.max() + 1
    return out, int(keep.sum())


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
    out, _ = add_free(out, p4)
    out, _ = add_free(out, p2, MIN2)
    return out


def carve(out, p1g, mins, small):
    """p1g: the 1x masks on the 2x grid (areas x4 = native px^2)"""
    out = out.copy()
    a1 = np.bincount(p1g.ravel()) * 4
    ac = np.bincount(out.ravel()) * 4
    sel = (p1g > 0) & (out > 0)
    k = out.max() + 1
    u, cnt = np.unique(p1g[sel] * k + out[sel], return_counts=True)
    s, c, n4 = u // k, u % k, cnt * 4
    best, by_c = {}, {}
    for si, ci, ni in zip(s, c, n4):
        if ni > best.get(si, (0, 0))[1]:
            best[si] = (ci, ni)
        by_c.setdefault(ci, []).append((si, ni))
    nxt, done = out.max() + 1, 0
    for si, (ci, ni) in best.items():
        if not (mins <= a1[si] < small) or ni < 0.8 * a1[si] or a1[si] > 0.5 * ac[ci]:
            continue
        rest = ac[ci] - ni
        if not any(sj != si and nj >= 0.5 * rest for sj, nj in by_c[ci]):
            continue
        m = (p1g == si) & (out == ci)
        out[m] = nxt
        nxt += 1
        done += 1
    return out, done


def score(ms):
    rows = [evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)) for n, m in zip((1, 2), ms)]
    s = evalkit.pooled(rows)
    per = [round(r['all_tp50'] / max(r['all_tp50'] + r['all_fp50'] + r['all_fn50'], 1), 3) for r in rows]
    return s, per


if __name__ == '__main__':
    base, p1s, raw = [], [], [0, 0]
    for n in (1, 2):
        p1 = masks1(n)
        ov = evalkit.overlap(evalkit.mask_memmap(n), p1.astype(np.uint32), 1)
        at, ap = ov.sum(1)[1:], ov.sum(0)[1:]
        inter = ov[1:, 1:].astype(np.float64)
        iou = inter / np.maximum(at[:, None] + ap[None, :] - inter, 1)
        small = (at > 0) & (at < 5000)
        raw[0] += int(small.sum())
        raw[1] += int((small & (iou.max(1) >= 0.5)).sum())
        p2 = np.load(f'{Q}/callus_{n}_f2.npy').astype(np.int64)
        g = {f: to_grid(np.load(f'{Q}/callus_{n}_f{f}.npy'), p2.shape) for f in (3, 6, 4)}
        base.append(merge(g[3], g[6], g[4], p2))
        p1s.append(to_grid(p1, p2.shape))
        del ov, inter, iou
    print(f'raw 1x pass alone: small GT cells matched IoU>=0.5: {raw[1]}/{raw[0]} ({raw[1] / raw[0]:.0%})  '
          f'(2x: 20%, 3x: 18%, 4x: 11%)', flush=True)
    variants = [('base', None)]
    variants += [(f'add 1x small {mn}-{sm}', ('add', mn, sm)) for mn in (500, 1000) for sm in (2500, 5000)]
    variants += [(f'carve 1x small {mn}-{sm}', ('carve', mn, sm)) for mn in (500, 1000) for sm in (2500, 5000)]
    variants += [('add + carve 1x small 1000-5000', ('both', 1000, 5000))]
    for name, v in variants:
        ms, k = [], 0
        for b, p1g in zip(base, p1s):
            m = b.copy()
            if v is not None and v[0] in ('add', 'both'):
                m, d = add_free(m, p1g, v[1], v[2])
                k += d
            if v is not None and v[0] in ('carve', 'both'):
                m, d = carve(m, p1g, v[1], v[2])
                k += d
            ms.append(m)
        s, per = score(ms)
        r = dict(tag='quick_1x', rule=name, changed=k, per_sample=per, **s)
        with open('runs_infer/small_cells.jsonl', 'a') as fh:
            fh.write(json.dumps(r) + '\n')
        print(f"[quick_1x] {name:34s} changed={k:4d}  AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f}  "
              f"recall S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}  "
              f"per-sample {per}", flush=True)
