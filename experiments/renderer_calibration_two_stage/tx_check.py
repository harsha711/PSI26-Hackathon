"""Transcript step 0: verify transcript coordinates against masks and PolyT, and measure per-cell counts.

DEV samples only (9, 3, 4). Files: /srv/hackathon-data/callus/data/callus_{n}_transcripts_merscope[_filtered].txt
with columns gene, transcript_score, x, y. The organizers' napari browser plots (y, x) directly on the
12000^2 image, i.e. x = column, y = row in native pixels; this script checks that from the data:
  1. fraction of FILTERED transcripts (defined as 'under the masks') that land on a labelled pixel,
     for the identity mapping and the alternatives (swap, flips) -> identity should be ~1.0 and best;
  2. fraction of RAW transcripts on tissue (the rest is background signal);
  3. correlation of transcript density with PolyT intensity over tissue at 12x (PolyT stains mRNA);
  4. transcripts per cell and per 1000 px^2 of cell area (native px), from the filtered file;
  5. an overlay figure figs/tx_align_<n>.png (PolyT crop + transcript dots + mask outlines).

usage (on the VM, from ~/psi_work; CPU only, ~1 GB RAM):
  CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I scripts/tx_check.py --samples 9,3,4
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

DEV = {9, 3, 4}
p = argparse.ArgumentParser()
p.add_argument('--samples', default='9,3,4')
p.add_argument('--out', default='runs/tx_check.json')
p.add_argument('--figs', default='figs')
args = p.parse_args()
samples = [int(s) for s in args.samples.split(',')]
assert set(samples) <= DEV, f'step 0 uses DEV samples only, got {samples}'
os.makedirs(args.figs, exist_ok=True)


def read_tx(n, filtered):
    f = f'{evalkit.ROOT}/data/callus_{n}_transcripts_merscope{"_filtered" if filtered else ""}.txt'
    return pd.read_csv(f, sep='\t', usecols=['gene', 'transcript_score', 'x', 'y'],
                       dtype={'gene': 'category', 'transcript_score': np.float32, 'x': np.float64, 'y': np.float64})


def labels_at(mm, queries):
    """Native mask labels for several {name: (rows, cols)} point sets in ONE sequential pass over the memmap
    (the native mask is 576 MB and the disk is shared)."""
    H, W = mm.shape
    prep = {}
    for name, (rows, cols) in queries.items():
        rows, cols = np.floor(rows).astype(np.int64), np.floor(cols).astype(np.int64)
        ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
        idx = np.nonzero(ok)[0]
        idx = idx[np.argsort(rows[idx], kind='stable')]
        prep[name] = (idx, rows[idx], cols[idx], np.zeros(rows.size, np.int64))
    for y0 in range(0, H, evalkit.STRIP):
        strip = None
        for idx, r, c, out in prep.values():
            a, b = np.searchsorted(r, [y0, y0 + evalkit.STRIP])
            if a < b:
                strip = np.asarray(mm[y0:y0 + evalkit.STRIP]) if strip is None else strip
                out[idx[a:b]] = strip[r[a:b] - y0, c[a:b]]
    return {name: v[3] for name, v in prep.items()}


def mappings(x, y, H, W):
    """(row, col) candidates for transcript (x, y)."""
    return {'identity (row=y, col=x)': (y, x), 'swap (row=x, col=y)': (x, y),
            'flip rows': (H - 1 - y, x), 'flip cols': (y, W - 1 - x)}


res, t0 = {}, time.time()
for n in samples:
    mm = evalkit.mask_memmap(n)
    H, W = mm.shape
    raw, filt = read_tx(n, False), read_tx(n, True)
    r = {'n_raw': len(raw), 'n_filtered': len(filt), 'n_genes': int(raw['gene'].nunique()),
         'x_range': [float(raw.x.min()), float(raw.x.max())], 'y_range': [float(raw.y.min()), float(raw.y.max())],
         'image_shape': [H, W], 'score_quantiles_5_50_95': [float(q) for q in raw.transcript_score.quantile([.05, .5, .95])]}
    # 1-2: which mapping puts filtered transcripts on cells (and raw transcripts on tissue)
    rr, cc = raw.y.to_numpy(), raw.x.to_numpy()
    maps = mappings(filt.x.to_numpy(), filt.y.to_numpy(), H, W)
    labs = labels_at(mm, {**maps, 'raw': (rr, cc)})
    r['on_cell_fraction'] = {name: {'filtered': float((labs[name] > 0).mean())} for name in maps}
    r['on_cell_fraction']['identity (row=y, col=x)']['raw'] = float((labs['raw'] > 0).mean())
    # 3: transcript density vs PolyT at 12x, over tissue
    f = 12
    gt = evalkit.load_mask(n, 3)  # cached; native row/col 1::3
    m12 = gt[1::4, 1::4] > 0      # native 4::12, close enough for a tissue map
    pol = evalkit.load_image(n, 'polyt', 3)
    pol12 = pol[:m12.shape[0] * 4, :m12.shape[1] * 4].reshape(m12.shape[0], 4, m12.shape[1], 4).mean(axis=(1, 3))
    dens = np.zeros(m12.shape, np.float64)
    ri, ci = (rr // f).astype(np.int64), (cc // f).astype(np.int64)
    ok = (ri >= 0) & (ri < m12.shape[0]) & (ci >= 0) & (ci < m12.shape[1])
    np.add.at(dens, (ri[ok], ci[ok]), 1)
    tis = m12 & (pol12 > 0)
    r['corr_density_polyt_12x'] = float(np.corrcoef(dens[tis], pol12[tis])[0, 1])
    r['corr_density_polyt_12x_smoothed'] = float(np.corrcoef(cv2.GaussianBlur(dens, (0, 0), 2)[tis],
                                                             cv2.GaussianBlur(pol12, (0, 0), 2)[tis])[0, 1])
    # 4: per-cell counts from the filtered file (identity mapping)
    lab_f = labs['identity (row=y, col=x)']
    ids, area3 = np.unique(gt[gt > 0], return_counts=True)
    area = dict(zip(ids.tolist(), (area3 * 9).tolist()))  # native px^2, approximated from the 3x mask
    cnt = pd.Series(lab_f[lab_f > 0]).value_counts()
    per_cell = np.array([cnt.get(i, 0) for i in ids])
    a = np.array([area[i] for i in ids], np.float64)
    r['per_cell'] = {'n_cells': int(ids.size), 'frac_cells_with_0': float((per_cell == 0).mean()),
                     'count_quantiles_10_50_90': [float(q) for q in np.percentile(per_cell, [10, 50, 90])],
                     'per_1000px2_quantiles_10_50_90': [float(q) for q in np.percentile(1000 * per_cell / a, [10, 50, 90])],
                     'corr_log_count_log_area': float(np.corrcoef(np.log1p(per_cell), np.log(a))[0, 1])}
    # 5: overlay figure, 1500^2 native window centred on the densest tissue block
    by, bx = np.unravel_index(np.argmax(cv2.blur(m12.astype(np.float32), (125, 125))), m12.shape)
    y0, x0 = int(np.clip(by * f - 750, 0, H - 1500)), int(np.clip(bx * f - 750, 0, W - 1500))
    win = pol[y0 // 3:(y0 + 1500) // 3, x0 // 3:(x0 + 1500) // 3]
    lo, hi = np.percentile(win, [1, 99.5])
    img = cv2.cvtColor((np.clip((win - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    img = cv2.resize(img, (1000, 1000), interpolation=cv2.INTER_LINEAR)
    mw = gt[y0 // 3:(y0 + 1500) // 3, x0 // 3:(x0 + 1500) // 3]
    mw = cv2.resize(mw.astype(np.float32), (1000, 1000), interpolation=cv2.INTER_NEAREST)
    edge = (cv2.morphologyEx(mw, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0)
    img[edge] = (0, 200, 255)
    sel = (rr >= y0) & (rr < y0 + 1500) & (cc >= x0) & (cc < x0 + 1500)
    for yy, xx in zip(((rr[sel] - y0) * 1000 / 1500).astype(int), ((cc[sel] - x0) * 1000 / 1500).astype(int)):
        img[max(yy - 1, 0):yy + 2, max(xx - 1, 0):xx + 2] = (255, 0, 255)
    cv2.imwrite(f'{args.figs}/tx_align_{n}.png', img)
    r['figure'] = {'path': f'{args.figs}/tx_align_{n}.png', 'native_window_y0_x0_size': [y0, x0, 1500]}
    res[n] = r
    del mm
    print(f'\n=== callus {n} ({time.time() - t0:.0f}s): {r["n_raw"]} raw / {r["n_filtered"]} filtered transcripts, '
          f'{r["n_genes"]} genes; x {r["x_range"][0]:.0f}..{r["x_range"][1]:.0f}, '
          f'y {r["y_range"][0]:.0f}..{r["y_range"][1]:.0f}, image {H}x{W}', flush=True)
    for name, v in r['on_cell_fraction'].items():
        extra = f', raw on cells {v["raw"]:.3f}' if 'raw' in v else ''
        print(f'  on-cell fraction, {name:24s}: filtered {v["filtered"]:.3f}{extra}')
    print(f'  corr(transcript density, PolyT) at 12x: {r["corr_density_polyt_12x"]:.3f} '
          f'(smoothed {r["corr_density_polyt_12x_smoothed"]:.3f})')
    pc = r['per_cell']
    print(f'  per cell: {pc["n_cells"]} cells, {100 * pc["frac_cells_with_0"]:.0f}% with none, count p10/50/90 '
          f'{pc["count_quantiles_10_50_90"]}, per 1000 px^2 {[round(q, 2) for q in pc["per_1000px2_quantiles_10_50_90"]]}, '
          f'corr(log count, log area) {pc["corr_log_count_log_area"]:.2f}')
with open(args.out, 'w') as fh:
    json.dump(res, fh, indent=1)
print(f'wrote {args.out}')
