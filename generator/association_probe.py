"""Paired real-v3 image/mask association probe on DEV and previously inspected spares.

Runs on Brev's cached 3x images, never opens VAL or TEST. The same real mask is
used for each real/synthetic comparison. Outputs only aggregate JSON; no images.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_v3
import edge_assoc


def normalized(image):
    image = image.astype(np.float32)
    valid = image > 0
    lo, hi = np.percentile(image[valid], [1, 99])
    return (image - lo) / max(float(hi - lo), 1.0)


def measure(mask, dapi, polyt):
    mask = np.asarray(mask, np.int32)
    fg = mask > 0
    # Inner cell-cell and cell-background boundary pixels, using 4-neighbours.
    contact = np.zeros(mask.shape, bool)
    edge = np.zeros(mask.shape, bool)
    for axis in (0, 1):
        a, b = (mask[:-1], mask[1:]) if axis == 0 else (mask[:, :-1], mask[:, 1:])
        diff = a != b
        both = diff & (a > 0) & (b > 0)
        one = diff & ((a > 0) ^ (b > 0))
        if axis == 0:
            contact[:-1] |= both
            contact[1:] |= both
            edge[:-1] |= one & (a > 0)
            edge[1:] |= one & (b > 0)
        else:
            contact[:, :-1] |= both
            contact[:, 1:] |= both
            edge[:, :-1] |= one & (a > 0)
            edge[:, 1:] |= one & (b > 0)
    dist = ndi.distance_transform_edt(~(contact | edge))
    area = np.bincount(mask.ravel())
    border = np.unique(np.r_[mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    eligible = np.ones(len(area), bool)
    eligible[0] = False
    eligible[border] = False
    # Native area bins from evalkit, divided by 9 for 3x masks.
    groups = {'small': (9, 5000 / 9), 'medium': (5000 / 9, 100000 / 9),
              'large': (100000 / 9, np.inf)}
    x = {'dapi': normalized(dapi), 'polyt': normalized(polyt)}
    out = []
    for name, img in x.items():
        for size, (lo, hi) in groups.items():
            ids = eligible & (area >= lo) & (area < hi)
            if not ids.any():
                continue
            select = ids[mask]
            inner = select & (dist >= 4) & (dist <= 8)
            if inner.sum() < 30:
                continue
            inner_mean = float(img[inner].mean())
            for loc, boundary in [('contact', contact), ('edge', edge)]:
                band = select & boundary
                if band.sum() < 10:
                    continue
                out.append({'channel': name, 'size': size, 'location': loc,
                            'contrast': float(img[band].mean()) - inner_mean,
                            'n_cells': int(ids.sum()), 'n_boundary_px': int(band.sum())})
    inside = fg & (dist >= 4)
    if inside.sum() > 100:
        out.append({'channel': 'joint', 'size': 'all', 'location': 'interior',
                    'contrast': float(np.corrcoef(x['dapi'][inside], x['polyt'][inside])[0, 1]),
                    'n_cells': int(eligible.sum()), 'n_boundary_px': int(inside.sum())})
    return out


def pick_windows(mask, n, seed):
    h, w = mask.shape
    candidates = []
    for y in range(0, h - 511, 384):
        for x in range(0, w - 511, 384):
            m = mask[y:y + 512, x:x + 512]
            coverage = float((m > 0).mean())
            if coverage >= 0.3 and len(np.unique(m)) >= 6:
                candidates.append((y, x, coverage))
    rng = np.random.default_rng(seed)
    selected = []
    for lo, hi in [(0.3, 0.6), (0.6, 0.85), (0.85, 1.01)]:
        group = [c for c in candidates if lo <= c[2] < hi]
        take = min(len(group), max(n // 3, 1))
        if take:
            selected.extend(group[i] for i in rng.choice(len(group), take, replace=False))
    remaining = [c for c in candidates if c not in selected]
    if len(selected) < n and remaining:
        selected.extend(remaining[i] for i in rng.choice(len(remaining),
                                                         min(n - len(selected), len(remaining)), replace=False))
    return selected[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--per-sample', type=int, default=12)
    p.add_argument('--edge-boost', action='store_true', help='include fixed edge-signal ablation')
    a = p.parse_args()
    rows = []
    for sample in (9, 3, 4, 6, 10):
        with np.load(os.path.join(a.data, f'callus_{sample}_f3.npz')) as z:
            mask, dapi, polyt = z['mask'], z['dapi'], z['polyt']
            windows = pick_windows(mask, a.per_sample, 2026 + sample)
            for k, (y, x, coverage) in enumerate(windows):
                sl = np.s_[y:y + 512, x:x + 512]
                m = np.ascontiguousarray(mask[sl]).astype(np.uint32)
                rng = np.random.default_rng([2026, sample, y, x])
                sd, sp, _ = render_v3.render(m, rng,
                                             render_v3.sample_params(rng, px_scale=4 / 3))
                variants = [('real', dapi[sl], polyt[sl]), ('v3', sd, sp)]
                if a.edge_boost:
                    variants.append(('v3edge', edge_assoc.apply(sd, m, 0.20),
                                     edge_assoc.apply(sp, m, 0.12)))
                for source, di, po in variants:
                    for row in measure(m, di, po):
                        rows.append({'sample': sample, 'crop': k, 'coverage': coverage,
                                     'source': source, **row})
        print(f'sample {sample}: {len(windows)} matched crops, {len(rows)} feature rows', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w') as f:
        json.dump({'method': 'same real masks, 512px at 3x, percentile 1..99 per crop',
                   'per_sample': a.per_sample, 'rows': rows}, f)
    print(f'wrote {len(rows)} rows to {a.out}', flush=True)


if __name__ == '__main__':
    main()
