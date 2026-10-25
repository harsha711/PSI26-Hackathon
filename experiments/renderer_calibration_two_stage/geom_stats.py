"""Geometry of training masks at the 3x training scale: real crops vs synthetic mask sets (Sat Oct 24, Harsha: "use geometry
as well to create a robust dataset"). Measures what Cellpose learns from the labels, independent of image appearance.

Per cell (cells touching the crop border are skipped): log10 area, solidity (area / convex hull area: < 1 for lobed,
jigsaw-like cells), circularity 4 pi A / P^2, eccentricity, neighbour count (8-adjacency after closing <= 2 px gaps), and
the share of the cell's outline that touches another cell directly (vs background: annotation gaps between cells).
Per crop: cells per 512^2, background fraction, share of tissue area in giant cells (> 100k px^2 native = 11.1k px^2 at 3x).
Reports medians and KS distances of every set against the held-out real crops (spares 6, 10; DEV 9, 3, 4 vs 6, 10 = floor).

usage: python -I geom_stats.py --real real_dev --sets tissue=data/synth_v3_tissue,sections=data/synth_v3_sections \
           --out geom_stats.json
       sets: NAME=DIR of *_masks.tif, or NAME=real:9,3,4 for real windows (only DEV and spares are allowed)
"""
import argparse
import glob
import json
import os
import sys
from multiprocessing import Pool

import fastremap
import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.stats import ks_2samp
from skimage.measure import regionprops

CELL = ['log10_area', 'solidity', 'circularity', 'eccentricity', 'neighbours', 'touch_frac']
CROP = ['cells_per_512', 'bg_frac', 'giant_area_frac', 'median_log10_area', 'p10_solidity', 'touch_frac_crop']
GIANT = 100_000 / 9          # px^2 at 3x


def measure_crop(m):
    m = fastremap.renumber(np.ascontiguousarray(m).astype(np.uint32), preserve_zero=True)[0].astype(np.int32)
    H, W = m.shape
    fg = m > 0
    border = np.unique(np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]))
    # outline pixels of each cell (8-neighbourhood; the crop edge does not count) and those touching another cell directly
    P = np.pad(m, 1, mode='edge')
    other, bgn = np.zeros(m.shape, bool), np.zeros(m.shape, bool)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy or dx:
                s = P[1 + dy:1 + dy + H, 1 + dx:1 + dx + W]
                other |= (s != m) & (s > 0)
                bgn |= s == 0
    edge = fg & (other | bgn)
    n_edge = np.bincount(m[edge], minlength=m.max() + 1)
    n_other = np.bincount(m[edge & other], minlength=m.max() + 1)
    # neighbours after closing <= 2 px gaps: dilate labels into background by 1 px and count contacts
    grown = np.where(fg, m, ndi.grey_dilation(m, size=3))
    gpairs = set()
    for a, b in ((grown[:, :-1], grown[:, 1:]), (grown[:-1], grown[1:])):
        d = (a != b) & (a > 0) & (b > 0)
        for u, v in zip(a[d], b[d]):
            gpairs.add((min(u, v), max(u, v)))
    deg = np.zeros(m.max() + 1, int)
    for u, v in gpairs:
        deg[u] += 1
        deg[v] += 1
    cells = []
    for r in regionprops(m):
        if r.label in border or r.area < 9:
            continue
        per = max(r.perimeter, 1.0)
        cells.append([np.log10(r.area), r.solidity, min(4 * np.pi * r.area / per ** 2, 1.0), r.eccentricity,
                      deg[r.label], n_other[r.label] / max(n_edge[r.label], 1)])
    c = np.array(cells, float) if cells else np.zeros((0, len(CELL)))
    areas = np.bincount(m.ravel())[1:]
    crop = [len(areas) * (512 * 512) / (H * W), float((~fg).mean()), float(areas[areas > GIANT].sum() / max(fg.sum(), 1)),
            float(np.median(c[:, 0])) if len(c) else np.nan, float(np.percentile(c[:, 1], 10)) if len(c) else np.nan,
            float(np.mean(c[:, 5])) if len(c) else np.nan]
    return c, crop


def real_windows(data, samples, win=512, stride=384, min_fg=0.3, min_cells=5):
    assert set(samples) <= {9, 3, 4, 6, 10}, 'only DEV and spares'
    out = []
    for n in samples:
        m = np.load(os.path.join(data, f'callus_{n}_f3.npz'))['mask']
        for y in range(0, m.shape[0] - win + 1, stride):
            for x in range(0, m.shape[1] - win + 1, stride):
                mc = m[y:y + win, x:x + win]
                if (mc > 0).mean() >= min_fg and len(fastremap.unique(mc)) - 1 >= min_cells:
                    out.append(mc)
    return out


def _job(path_or_arr):
    m = tifffile.imread(path_or_arr) if isinstance(path_or_arr, str) else path_or_arr
    return measure_crop(m)


def measure_set(spec, data, procs):
    if spec.startswith('real:'):
        items = real_windows(data, [int(s) for s in spec[5:].split(',')])
    else:
        items = sorted(glob.glob(os.path.join(spec, '*_masks.tif')))
    with Pool(procs) as pool:
        res = pool.map(_job, items, chunksize=4)
    cells = np.concatenate([r[0] for r in res]) if res else np.zeros((0, len(CELL)))
    crops = np.array([r[1] for r in res], float)
    return cells, crops


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--real', default='real_dev')
    p.add_argument('--sets', default='')
    p.add_argument('--out', default='')
    p.add_argument('--procs', type=int, default=8)
    p.add_argument('--ref', default='real_heldout', help='reference set for KS (real_dev or real_heldout)')
    a = p.parse_args()
    specs = {'real_dev': 'real:9,3,4', 'real_heldout': 'real:6,10'}
    for kv in filter(None, a.sets.split(',')):
        k, v = kv.split('=', 1)
        specs[k] = v
    res = {k: measure_set(v, a.real, a.procs) for k, v in specs.items()}
    ref_cells, ref_crops = res[a.ref]
    out = {'specs': specs, 'sets': {}}
    print(f"{'set':16s}{'crops':>6s}{'cells':>7s} | medians: " + ' '.join(f'{k:>12s}' for k in CELL + CROP))
    for k, (cells, crops) in res.items():
        med = [float(np.nanmedian(cells[:, i])) if len(cells) else np.nan for i in range(len(CELL))] + \
              [float(np.nanmedian(crops[:, i])) for i in range(len(CROP))]
        print(f'{k:16s}{len(crops):6d}{len(cells):7d} | ' + ' '.join(f'{v:12.3f}' for v in med))
        ks = {}
        if k != a.ref:
            for i, s in enumerate(CELL):
                ks[s] = float(ks_2samp(cells[:, i], ref_cells[:, i]).statistic)
            for i, s in enumerate(CROP):
                x, y = crops[:, i][np.isfinite(crops[:, i])], ref_crops[:, i][np.isfinite(ref_crops[:, i])]
                ks[s] = float(ks_2samp(x, y).statistic) if len(x) > 5 else np.nan
        out['sets'][k] = {'n_crops': len(crops), 'n_cells': len(cells), 'median': dict(zip(CELL + CROP, med)), 'ks_vs_heldout': ks,
                          'deciles': {s: np.nanpercentile(cells[:, i], np.arange(10, 100, 10)).round(3).tolist()
                                      for i, s in enumerate(CELL)} if len(cells) else {}}
    print(f"\nKS distance to {a.ref} (the other real set gives the real-vs-real floor)")
    print(f"{'set':16s} " + ' '.join(f'{k[:12]:>12s}' for k in CELL + CROP))
    for k, r in out['sets'].items():
        if r['ks_vs_heldout']:
            print(f'{k:16s} ' + ' '.join(f"{r['ks_vs_heldout'][s]:12.2f}" for s in CELL + CROP))
    if a.out:
        json.dump(out, open(a.out, 'w'), indent=1)
        print('wrote', a.out)


if __name__ == '__main__':
    main()
