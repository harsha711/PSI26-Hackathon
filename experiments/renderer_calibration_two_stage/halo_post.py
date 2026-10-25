"""halo_post.py -- give rendered synthetic pairs the real tissue-surround relation (Sat Oct 24, ~2:30 pm; Harsha OK).

Why (assoc_local.py; NOTES Timeline 2:25 pm): in real 3x images the signal does not step down at the annotated tissue
boundary. It stays near the cell's interior level for ~3 px outside the mask and fades over 5-10 px, and internal mask
gaps stay at tissue level. Renderer v3 drops right at the mask line (DAPI 3 px outside the mask, relative to the cell's
interior, per-crop p1-p99 units: real +0.004, v3 -0.16). The surround level varies crop to crop (per-sample means
-0.14..+0.24), which is why one fixed edge boost (edge_assoc.py, inside the mask) could not fit.

Images change, masks never do. Per channel, in the crop's p1-p99 units (association_probe.normalized):
  1. interior level of each cell = mean of its pixels 4-8 px from any cell boundary (the probe's ring), else its mean;
  2. tissue = mask > 0 closed by a radius-3 disk with holes < 2000 px filled; internal gaps = tissue minus cells;
  3. every non-cell pixel gets target = (interior level of its nearest cell) + delta, with weight 1 in internal gaps and
     within d0 px of the nearest cell, then a cosine fall to 0 at d0 + fall px;
  4. the pixel's local background mean (normalised Gaussian, sigma 2, cells excluded) moves to the target, so the old
     noise texture stays;
  5. cell pixels within 3 px of the background move toward their nearest surround pixel by k * (surround - cell level),
     decaying with depth (real edge contrast follows the surround with slope ~0.76; v3 0.46);
  6. a +-2 px band around the cell-background boundary is re-blurred (sigma s_b), as the renderer's PSF would have
     mixed the edge pixels with the new surround.
Per crop (seeded): d0 ~ U(3, 5), fall ~ U(5, 10), s_b ~ U(0.8, 1.5), k ~ U(0.35, 0.5),
delta = 0.145 * t(3 dof) clipped to [-0.45, 0.6] for both channels (PolyT adds N(0, 0.05)). Fitted to the real per-crop
surround minus interior on DEV 9, 3, 4 + spares 6, 10 (DAPI p5/p25/p50/p75/p95 -0.37/-0.19/-0.05/+0.03/+0.38; the 2-10 px
measure sits ~0.05 below delta because of the fall-off). First version (delta ~ N(0.03, 0.15), no coupling): the step was
gone but crops varied too little (p5..p95 -0.21..+0.19) and edge pixels followed the surround with slope 0.43.

usage: python -I halo_post.py build --input data/synth_v3_tissue --out data/synth_v3halo_tissue
       python -I halo_post.py check --data ~/Documents/psi/localwork/real_dev --out <dir>
           (DEV 9, 3, 4 + spares 6, 10; real vs v3 vs v3 + halo on the SAME real masks, probe grid; no image output)
"""
import argparse
import glob
import json
import os
import shutil
import sys
import time

import numpy as np
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FORBIDDEN = {1, 2, 5, 7, 8, 11}   # validation + test: never opened here


def draw_params(rng):
    delta = float(np.clip(0.145 * rng.standard_t(3), -0.45, 0.6))
    return {'d0': float(rng.uniform(3, 5)), 'fall': float(rng.uniform(5, 10)), 'delta_dapi': delta,
            'delta_polyt': float(np.clip(delta + rng.normal(0, 0.05), -0.5, 0.65)), 'blur': float(rng.uniform(0.8, 1.5)),
            'k_edge': float(rng.uniform(0.35, 0.5))}


def geometry(mask):
    """Mask-only maps shared by both channels."""
    from skimage.morphology import disk, remove_small_holes
    fg = mask > 0
    # cell boundaries (4-neighbour label change, cell side) -> interior ring 4-8 px, as association_probe.measure
    bnd = np.zeros(mask.shape, bool)
    for axis in (0, 1):
        a, b = (mask[:-1], mask[1:]) if axis == 0 else (mask[:, :-1], mask[:, 1:])
        diff = a != b
        if axis == 0:
            bnd[:-1] |= diff & (a > 0)
            bnd[1:] |= diff & (b > 0)
        else:
            bnd[:, :-1] |= diff & (a > 0)
            bnd[:, 1:] |= diff & (b > 0)
    dist_b = ndi.distance_transform_edt(~bnd)
    inner = fg & (dist_b >= 4) & (dist_b <= 8)
    closed = ndi.binary_closing(fg, structure=disk(3)) | fg
    closed = remove_small_holes(closed, area_threshold=2000)
    gap = closed & ~fg
    d_out, ind = ndi.distance_transform_edt(~fg, return_indices=True)
    nearest = mask[ind[0], ind[1]]
    d_in, ind_in = ndi.distance_transform_edt(fg, return_indices=True)
    band = (fg & (d_in <= 2)) | (~fg & (d_out <= 2))
    return dict(fg=fg, inner=inner, gap=gap, d_out=d_out, nearest=nearest, band=band, d_in=d_in, ind_in=ind_in)


def halo_channel(img, mask, g, d0, fall, delta, blur, k_edge):
    """One channel (uint16 2D). Returns uint16 with the surround moved to the cells' interior level + delta."""
    fg = g['fg']
    valid = img > 0
    if not fg.any() or fg.all() or valid.sum() < 100:
        return img.copy()
    lo, hi = np.percentile(img[valid], [1, 99])
    scale = max(float(hi - lo), 1.0)
    x = (img.astype(np.float32) - lo) / scale
    n = int(mask.max()) + 1
    s_in = np.bincount(mask[g['inner']], weights=x[g['inner']], minlength=n)
    c_in = np.bincount(mask[g['inner']], minlength=n)
    s_all = np.bincount(mask[fg], weights=x[fg], minlength=n)
    c_all = np.bincount(mask[fg], minlength=n)
    level = np.where(c_in > 0, s_in / np.maximum(c_in, 1), s_all / np.maximum(c_all, 1)).astype(np.float32)
    target = level[g['nearest']] + delta
    d = g['d_out']
    w = np.where(d <= d0, 1.0, 0.5 * (1.0 + np.cos(np.pi * np.clip((d - d0) / fall, 0.0, 1.0)))).astype(np.float32)
    w[g['gap']] = 1.0
    w[fg | ~valid] = 0.0
    bgm = (~fg & valid).astype(np.float32)
    smooth_bg = ndi.gaussian_filter(x * bgm, 2.0) / np.maximum(ndi.gaussian_filter(bgm, 2.0), 1e-3)
    y = x + w * (target - smooth_bg)
    # edge pixels follow their nearest surround pixel (cells within 3 px of background)
    edge_zone = fg & (g['d_in'] <= 3)
    if edge_zone.any():
        iy, ix = g['ind_in'][0][edge_zone], g['ind_in'][1][edge_zone]
        sur = ndi.gaussian_filter(y, 1.0)[iy, ix]
        cell_level = level[mask[edge_zone]]
        y[edge_zone] += k_edge * (sur - cell_level) * np.exp(-(g['d_in'][edge_zone] - 1.0) / 1.5)
    yb = ndi.gaussian_filter(y, blur)
    band = g['band'] & valid
    y[band] = yb[band]
    out = np.clip(np.rint(y * scale + lo), 1, 65535).astype(np.uint16)
    out[~valid] = img[~valid]
    return out


def apply_pair(img2, mask, params):
    """img2: (2, H, W) uint16 [PolyT, DAPI] (build_synth_dataset order)."""
    m = np.ascontiguousarray(mask).astype(np.int32)
    g = geometry(m)
    out = img2.copy()
    out[0] = halo_channel(img2[0], m, g, params['d0'], params['fall'], params['delta_polyt'], params['blur'], params['k_edge'])
    out[1] = halo_channel(img2[1], m, g, params['d0'], params['fall'], params['delta_dapi'], params['blur'], params['k_edge'])
    return out


# ---------------------------------------------------------------------------------------------------- build
def build(a):
    import tifffile
    files = sorted(glob.glob(os.path.join(a.input, '*_img.tif')))
    if not files:
        sys.exit(f'no *_img.tif in {a.input}')
    os.makedirs(a.out, exist_ok=True)
    name = os.path.basename(os.path.normpath(a.out))
    t0 = time.time()
    with open(os.path.join(a.out, 'manifest.jsonl'), 'w') as man:
        for i, f in enumerate(files):
            stem = f[:-len('_img.tif')]
            img, mask = tifffile.imread(f), tifffile.imread(stem + '_masks.tif')
            if img.ndim != 3 or img.shape[0] != 2 or img.shape[1:] != mask.shape:
                sys.exit(f'shape mismatch: {f}')
            params = draw_params(np.random.default_rng([2026, 777, a.set_seed, i]))
            out = apply_pair(img, mask, params)
            out_stem = os.path.join(a.out, f'{name}_{i:05d}')
            tifffile.imwrite(out_stem + '_img.tif', out, compression='zlib')
            shutil.copyfile(stem + '_masks.tif', out_stem + '_masks.tif')
            man.write(json.dumps({'id': os.path.basename(out_stem), 'source_pair': os.path.basename(stem),
                                  'halo_post': params}) + '\n')
            if (i + 1) % 50 == 0:
                print(f'{i + 1}/{len(files)} pairs, {time.time() - t0:.0f} s', flush=True)
    print(f'wrote {len(files)} pairs to {a.out}', flush=True)


# ---------------------------------------------------------------------------------------------------- check
def check(a):
    """Real vs v3 vs v3 + halo on the same real masks (DEV + spares), measured with assoc_local's per-cell tables."""
    import assoc_local as al
    import render_v3
    import association_probe as probe
    os.makedirs(a.out, exist_ok=True)
    rows, probe_rows = [], []
    t0 = time.time()
    for sample in a.samples:
        assert sample not in FORBIDDEN, sample
        with np.load(os.path.join(a.data, f'callus_{sample}_f3.npz')) as z:
            mask, dapi, polyt = z['mask'], z['dapi'], z['polyt']
        closed, dout, tfrac = al.tissue_maps(mask)
        wins = al.candidate_windows(mask, a.stride)
        assign = al.assign_cells(mask, wins, 100)
        for wi, cells in sorted(assign.items()):
            y, x, cov = wins[wi]
            sl = np.s_[y:y + al.WIN, x:x + al.WIN]
            m = np.ascontiguousarray(mask[sl]).astype(np.int32)
            rng = np.random.default_rng([2026, sample, y, x])                   # == association_probe / assoc_local
            sd, sp, _ = render_v3.render(m.astype(np.uint32), rng, render_v3.sample_params(rng, px_scale=4 / 3))
            params = draw_params(np.random.default_rng([2026, 777, sample, y, x]))
            hp = apply_pair(np.stack([sp, sd]), m, params)
            srcs = {'real': (dapi[sl], polyt[sl]), 'v3': (sd, sp), 'v3halo': (hp[1], hp[0])}
            g, aux = al.geometry_table(m, cells, closed[sl], dout[sl], tfrac[sl])
            for src, (di, po) in srcs.items():
                im = al.image_table(m, cells, aux, di, po)
                for j in range(len(cells)):
                    r = {'sample': sample, 'win': wi, 'source': src, 'n_edge': float(g['n_edge'][j])}
                    r.update({k: float(v[j]) for k, v in im.items()})
                    rows.append(r)
                for pr in probe.measure(m.astype(np.uint32), di, po):
                    probe_rows.append({'sample': sample, 'win': wi, 'source': src, **pr})
        print(f'sample {sample}: {len(assign)} windows, {time.time() - t0:.0f} s', flush=True)
        del mask, dapi, polyt, closed, dout, tfrac
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, 'halo_cells.csv.gz'), index=False, float_format='%.6g')
    pr = pd.DataFrame(probe_rows)
    summary = {'samples': a.samples, 'stride': a.stride}
    edge = df[df.n_edge >= 10]
    prof = ['in1', 'in2', 'in3', 'out1', 'out2', 'out3', 'out4_6', 'out7_10']
    print('\nEdge cells (>= 10 edge px), intensity minus own interior, mean over cells:')
    for ch in ('dapi', 'polyt'):
        for src in ('real', 'v3', 'v3halo'):
            e = edge[edge.source == src]
            vals = [float(e[f'{ch}_{p}'].mean()) for p in prof]
            summary[f'profile_{ch}_{src}'] = dict(zip(prof, vals))
            print(f'  {ch:5s} {src:7s} n={len(e):4d} ' + ' '.join(f'{p}={v:+.3f}' for p, v in zip(prof, vals)))
    print('\nPer sample: edge contrast (edge px - interior) and surround (2-10 px out) - interior, edge cells:')
    for ch in ('dapi', 'polyt'):
        for smp in a.samples:
            line = []
            for src in ('real', 'v3', 'v3halo'):
                e = edge[(edge.source == src) & (edge['sample'] == smp)]
                ec = float(e[f'{ch}_edge_c'].mean())
                sur = float((e[f'{ch}_bg_near'] - e[f'{ch}_inner']).mean())
                summary[f'{ch}_s{smp}_{src}'] = {'edge_c': ec, 'surround_minus_inner': sur, 'n': int(len(e))}
                line.append(f'{src} edge {ec:+.3f} surround {sur:+.3f}')
            print(f'  {ch:5s} sample {smp:2d}: ' + ' | '.join(line))
    print('\nCrop-level spread (SD over windows of the mean edge contrast, edge cells) and contacts (all cells):')
    for ch in ('dapi', 'polyt'):
        for src in ('real', 'v3', 'v3halo'):
            e = edge[edge.source == src]
            sd_crop = float(e.groupby(['sample', 'win'])[f'{ch}_edge_c'].mean().std())
            con = float(df[df.source == src][f'{ch}_contact_c'].mean())
            summary[f'{ch}_{src}_crop_sd'] = sd_crop
            summary[f'{ch}_{src}_contact_c'] = con
            print(f'  {ch:5s} {src:7s} crop SD of edge contrast {sd_crop:.3f}; mean contact contrast {con:+.3f}')
    print('\nPer-window surround (2-10 px out) minus interior, edge cells, and per-cell slope of edge contrast on it:')
    for ch in ('dapi', 'polyt'):
        for src in ('real', 'v3', 'v3halo'):
            e = edge[edge.source == src]
            sur = e[f'{ch}_bg_near'] - e[f'{ch}_inner']
            w = sur.groupby([e['sample'], e['win']]).mean()
            q = np.nanpercentile(w, [5, 25, 50, 75, 95])
            ok = np.isfinite(sur) & np.isfinite(e[f'{ch}_edge_c'])
            slope = float(np.polyfit(sur[ok], e[f'{ch}_edge_c'][ok], 1)[0])
            summary[f'{ch}_{src}_surround_pct'] = [float(v) for v in q]
            summary[f'{ch}_{src}_edge_on_surround_slope'] = slope
            print(f'  {ch:5s} {src:7s} p5/p25/p50/p75/p95 ' + ' '.join(f'{v:+.2f}' for v in q) + f'; slope {slope:.2f}')
    print('\nProbe metric (association_probe.measure, edge location): mean over windows, synthetic minus real:')
    pe = pr[pr.location == 'edge']
    for ch in ('dapi', 'polyt'):
        for size in ('medium', 'large'):
            sub = pe[(pe.channel == ch) & (pe['size'] == size)].pivot_table(index=['sample', 'win'], columns='source',
                                                                             values='contrast')
            sub = sub.dropna()
            for src in ('v3', 'v3halo'):
                gap = (sub[src] - sub['real'])
                summary[f'probe_{ch}_{size}_{src}_gap'] = {'mean': float(gap.mean()), 'mean_abs': float(gap.abs().mean()),
                                                           'n': int(len(gap))}
            print(f'  {ch:5s} {size:6s} n={len(sub):3d}: v3 gap {summary[f"probe_{ch}_{size}_v3_gap"]["mean"]:+.3f} '
                  f'(|.| {summary[f"probe_{ch}_{size}_v3_gap"]["mean_abs"]:.3f}); v3halo gap '
                  f'{summary[f"probe_{ch}_{size}_v3halo_gap"]["mean"]:+.3f} '
                  f'(|.| {summary[f"probe_{ch}_{size}_v3halo_gap"]["mean_abs"]:.3f})')
    json.dump(summary, open(os.path.join(a.out, 'halo_check.json'), 'w'), indent=1)
    print(f'\nwrote {a.out}/halo_check.json, halo_cells.csv.gz ({time.time() - t0:.0f} s)')


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--input', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--set-seed', type=int, default=0, help='0 for tissue, 1 for sections (keeps the draws distinct)')
    c = sub.add_parser('check')
    c.add_argument('--data', required=True)
    c.add_argument('--out', required=True)
    c.add_argument('--samples', default='9,3,4,6,10')
    c.add_argument('--stride', type=int, default=384)
    a = p.parse_args()
    if a.cmd == 'build':
        build(a)
    else:
        a.samples = [int(s) for s in a.samples.split(',')]
        if set(a.samples) & FORBIDDEN:
            sys.exit('validation/test samples are off limits')
        check(a)


if __name__ == '__main__':
    main()
