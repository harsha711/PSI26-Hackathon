"""assoc_local.py -- which LOCAL factors explain real cell-edge appearance, and does render v3 reproduce them?
(Follow-up to Codex's point, Sat Oct 24 ~2 pm; laptop only, CPU, DEV 9, 3, 4 + spares 6, 10. Never VAL or TEST.)

Stage `measure` (per cell, real and v3 on the SAME real mask):
  * crops: every 512^2 window of the 3x sample on a stride-128 grid (--stride; the association_probe grid, stride
    384, is a subset), tissue coverage >= 0.3, >= 6 labels. Each cell (area >= --min-area px at 3x) is measured once, in the window where it lies fully inside
    and is closest to the centre. v3 is rendered per window exactly as association_probe.py does (seed
    [2026, sample, y, x], sample_params(px_scale=4/3)), so the probe's 12 windows/sample get identical renders.
  * contrasts (association_probe definitions, per-crop p1..p99 normalisation): edge = cell pixels 4-touching
    background, contact = cell pixels 4-touching another cell, inner = cell pixels 4..8 px from any boundary pixel.
    Per cell: edge_c = mean(edge px) - mean(inner px), contact_c likewise. Pooled per crop and size bin these give
    association_probe.measure() exactly (checked by --probe-json).
  * covariates: area, solidity, number of neighbours, fraction of the outline facing background, fraction of the
    edge facing the OUTER background (vs an internal gap filled by closing r=3 px + holes < 2000 px), distance to
    the tissue surface (EDT of that closed tissue on the whole sample), tissue fraction in a 65 px box, PolyT
    focus (log ratio of LoG energy at sigma 1 vs sigma 3 in a 33 px box) and Laplacian energy, background
    brightness 2..10 px outside the edge (per channel), DAPI nucleus-like blob (max DoG 1.5-5 px inside the cell),
    edge profile across the cell-background boundary (inside 1, 2, 3 px; outside 1, 2, 3, 4-6, 7-10 px).
Stage `analyze`: rank correlations (within sample, window-cluster bootstrap CIs), cross-validated additive models
(leave-one-SAMPLE-out and crop-grouped 5-fold; R^2 for sample id / local / both), real vs v3 dependencies,
per-cell v3-minus-real gap vs geometry, v3 render parameters that drive v3's edge contrast.

Stage `registration`: per-direction edge profiles on the whole samples (rules out a global mask-image offset).
Outputs (no images of real pixels): cells.csv.gz, windows.json, probe_check.json, model_results.json,
registration.json, bins_*.png, edge_profiles.png.
    python -I assoc_local.py --data ~/Documents/psi/localwork/real_dev --out ~/Documents/psi/localwork/assoc_local \
        [--probe-json paired_v3.json] [--stride 128] [--boot 200] [--stage all|measure|analyze|registration]
"""
import argparse
import gzip
import json
import os
import sys
import time

import numpy as np
from scipy import ndimage as ndi
from scipy.stats import rankdata

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import render_v3                     # noqa: E402
import association_probe as probe    # noqa: E402  (read-only reuse: normalized, measure, pick_windows)

SAMPLES = (9, 3, 4, 6, 10)
FORBIDDEN = {1, 2, 5, 7, 8, 11}      # validation + test: never opened here
WIN, STRIDE = 512, 384
CH = ('dapi', 'polyt')
PROF = ('in1', 'in2', 'in3', 'out1', 'out2', 'out3', 'out4_6', 'out7_10')


# ----------------------------------------------------------------------------------------------- geometry helpers
def boundaries(m):
    """association_probe.measure's 4-neighbour boundary sets: contact (both sides of cell-cell), edge (cell side of
    cell-background). Also returns the undirected neighbour pairs."""
    contact = np.zeros(m.shape, bool)
    edge = np.zeros(m.shape, bool)
    pairs = []
    for axis in (0, 1):
        a, b = (m[:-1], m[1:]) if axis == 0 else (m[:, :-1], m[:, 1:])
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
        pairs.append(np.stack([np.minimum(a[both], b[both]), np.maximum(a[both], b[both])], 1))
    pairs = np.unique(np.concatenate(pairs), axis=0) if len(pairs) else np.zeros((0, 2), m.dtype)
    return contact, edge, pairs


def tissue_maps(mask):
    """Whole-sample tissue: mask > 0 closed with a radius-3 disk, holes < 2000 px (3x) filled.
    Returns (closed tissue bool, distance to the nearest non-tissue pixel float32, tissue fraction in a 65 px box)."""
    from skimage.morphology import disk, remove_small_holes
    fg = mask > 0
    closed = ndi.binary_closing(fg, structure=disk(3)) | fg
    closed = remove_small_holes(closed, area_threshold=2000)
    dout = ndi.distance_transform_edt(closed).astype(np.float32)
    tfrac = ndi.uniform_filter(fg.astype(np.float32), 65, mode='constant')
    return closed, dout, tfrac


def candidate_windows(mask, stride=STRIDE):
    """Same rule as association_probe.pick_windows (before its random selection); its grid is stride 384, and a
    stride of 384/k keeps the probe windows in the set."""
    h, w = mask.shape
    out = []
    for y in range(0, h - WIN + 1, stride):
        for x in range(0, w - WIN + 1, stride):
            m = mask[y:y + WIN, x:x + WIN]
            cov = float((m > 0).mean())
            if cov >= 0.3 and len(np.unique(m)) >= 6:
                out.append((y, x, cov))
    return out


def assign_cells(mask, windows, min_area):
    """Each cell (area >= min_area) -> the window where it is fully inside (not touching the crop border) and its
    bounding-box centre is closest to the window centre. Returns {window index: array of labels}."""
    area = np.bincount(mask.ravel())
    objs = ndi.find_objects(mask)
    wy = np.array([w[0] for w in windows], float)
    wx = np.array([w[1] for w in windows], float)
    out = {}
    for lab0, sl in enumerate(objs):
        lab = lab0 + 1
        if sl is None or area[lab] < min_area:
            continue
        r0, r1, c0, c1 = sl[0].start, sl[0].stop, sl[1].start, sl[1].stop
        ok = (r0 >= wy + 1) & (r1 <= wy + WIN - 1) & (c0 >= wx + 1) & (c1 <= wx + WIN - 1)
        if not ok.any():
            continue
        cy, cx = 0.5 * (r0 + r1), 0.5 * (c0 + c1)
        d = (wy + WIN / 2 - cy) ** 2 + (wx + WIN / 2 - cx) ** 2
        d[~ok] = np.inf
        out.setdefault(int(np.argmin(d)), []).append(lab)
    return {k: np.array(v, np.int64) for k, v in out.items()}


def solidity(m, cells):
    from skimage.measure import regionprops
    want = set(int(c) for c in cells)
    sol = {}
    for rp in regionprops(m):
        if rp.label in want:
            sol[rp.label] = float(rp.solidity)
    return np.array([sol.get(int(c), np.nan) for c in cells])


# ----------------------------------------------------------------------------------------------- per-cell measures
def geometry_table(m, cells, closed_c, dout_c, tfrac_c):
    """Mask-only covariates (identical for real and v3). m: crop labels (int32, global ids)."""
    contact, edge, pairs = boundaries(m)
    fg = m > 0
    bnd = contact | edge
    dist = ndi.distance_transform_edt(~bnd)
    inner = fg & (dist >= 4) & (dist <= 8)
    n = int(m.max()) + 1
    cnt = lambda sel: np.bincount(m[sel], minlength=n)            # noqa: E731
    area = np.bincount(m.ravel(), minlength=n)
    n_edge, n_contact, n_inner, n_bnd = cnt(edge), cnt(contact), cnt(inner), cnt(bnd)
    nb = np.bincount(pairs.ravel(), minlength=n) if len(pairs) else np.zeros(n, int)
    outer_bg = ~closed_c & ~fg
    near_outer = ndi.binary_dilation(outer_bg, structure=ndi.generate_binary_structure(2, 1))
    n_edge_outer = cnt(edge & near_outer)
    dmin = ndi.minimum(dout_c, labels=m, index=cells)
    dmean = ndi.mean(dout_c, labels=m, index=cells)
    tf = np.bincount(m[bnd], weights=tfrac_c[bnd], minlength=n)
    yy, xx = np.nonzero(fg)
    cy = np.bincount(m[fg], weights=yy, minlength=n)
    cx = np.bincount(m[fg], weights=xx, minlength=n)
    c = cells
    g = dict(area=area[c], n_edge=n_edge[c], n_contact=n_contact[c], n_inner=n_inner[c], n_boundary=n_bnd[c],
             n_nb=nb[c], frac_bg=n_edge[c] / np.maximum(n_bnd[c], 1),
             frac_edge_outer=np.where(n_edge[c] > 0, n_edge_outer[c] / np.maximum(n_edge[c], 1), np.nan),
             dout_min=np.asarray(dmin) - 1.0, dout_mean=np.asarray(dmean) - 1.0,
             tfrac65=tf[c] / np.maximum(n_bnd[c], 1), cy=cy[c] / area[c], cx=cx[c] / area[c],
             solidity=solidity(m, c))
    aux = dict(contact=contact, edge=edge, bnd=bnd, dist=dist, inner=inner, n=n, near_outer=near_outer,
               outer_bg=outer_bg)
    return g, aux


def image_table(m, cells, aux, dapi, polyt):
    """Image measures for one source (real or v3) on the crop."""
    fg = m > 0
    n = aux['n']
    c = cells
    edge, contact, inner, bnd, dist = aux['edge'], aux['contact'], aux['inner'], aux['bnd'], aux['dist']
    bg = ~fg
    dbg, ind = ndi.distance_transform_edt(bg, return_indices=True)
    owner = np.where(bg, m[ind[0], ind[1]], 0)
    del ind
    din = ndi.distance_transform_edt(fg)
    out = {}
    zero = np.zeros(n)
    for ch, raw in (('dapi', dapi), ('polyt', polyt)):
        valid = raw > 0
        img = probe.normalized(raw)            # identical normalisation to the probe
        s = lambda sel, lab=m: np.bincount(lab[sel], weights=img[sel], minlength=n)   # noqa: E731
        k = lambda sel, lab=m: np.bincount(lab[sel], minlength=n)                      # noqa: E731
        se, ne = s(edge), k(edge)
        sc, nc = s(contact), k(contact)
        si, ni = s(inner), k(inner)
        mean = lambda a, b: np.where(b[c] > 0, a[c] / np.maximum(b[c], 1), np.nan)    # noqa: E731
        inn = mean(si, ni)
        out[f'{ch}_sum_edge'] = se[c]
        out[f'{ch}_sum_contact'] = sc[c]
        out[f'{ch}_sum_inner'] = si[c]
        out[f'{ch}_inner'] = inn
        out[f'{ch}_edge_c'] = mean(se, ne) - inn
        out[f'{ch}_contact_c'] = mean(sc, nc) - inn
        # profile across the cell-background boundary (inside: own pixels by distance to background)
        for name, lo, hi in (('in1', 0, 1.5), ('in2', 1.5, 2.5), ('in3', 2.5, 3.5)):
            sel = fg & (din > lo) & (din <= hi)
            out[f'{ch}_{name}'] = mean(s(sel), k(sel)) - inn
        for name, lo, hi in (('out1', 0, 1.5), ('out2', 1.5, 2.5), ('out3', 2.5, 3.5), ('out4_6', 3.5, 6.5),
                             ('out7_10', 6.5, 10.5)):
            sel = bg & valid & (dbg > lo) & (dbg <= hi)
            out[f'{ch}_{name}'] = mean(s(sel, owner), k(sel, owner)) - inn
        sel = bg & valid & (dbg >= 2) & (dbg <= 10)
        out[f'{ch}_bg_near'] = mean(s(sel, owner), k(sel, owner))
        # split by what the edge faces: OUTER background (outside the closed tissue) vs internal gaps
        for tag, eo, bo in (('outer', edge & aux['near_outer'], sel & aux['outer_bg']),
                            ('gap', edge & ~aux['near_outer'], sel & ~aux['outer_bg'])):
            out[f'{ch}_edge_{tag}_c'] = mean(s(eo), k(eo)) - inn
            out[f'{ch}_n_edge_{tag}'] = k(eo)[c]
            out[f'{ch}_bg_near_{tag}'] = mean(s(bo, owner), k(bo, owner))
        out[f'{ch}_n_zero'] = k(fg & ~valid)[c] if (fg & ~valid).any() else zero[c]
        if ch == 'polyt':
            l1 = ndi.gaussian_laplace(img, 1.0)
            l3 = ndi.gaussian_laplace(img, 3.0) * 9.0       # scale-normalised (sigma^2)
            e1 = ndi.uniform_filter(l1 * l1, 33)
            e3 = ndi.uniform_filter(l3 * l3, 33)
            fr = np.log((e1 + 1e-9) / (e3 + 1e-9))
            out['polyt_focus'] = mean(np.bincount(m[bnd], weights=fr[bnd], minlength=n), k(bnd))
            out['polyt_lapE'] = mean(np.bincount(m[bnd], weights=e1[bnd], minlength=n), k(bnd))
        else:
            dog = ndi.gaussian_filter(img, 1.5) - ndi.gaussian_filter(img, 5.0)
            core = fg & (dist >= 2)
            pk = ndi.maximum(dog, labels=np.where(core, m, 0), index=c)
            out['dapi_nuc_peak'] = np.where(np.asarray(k(core))[c] > 0, np.asarray(pk, float), np.nan)
    return out


# ----------------------------------------------------------------------------------------------- stage: measure
def measure_all(a):
    os.makedirs(a.out, exist_ok=True)
    probe_ref = None
    if a.probe_json and os.path.exists(a.probe_json):
        probe_ref = json.load(open(a.probe_json))['rows']
    rows, win_rows, check = [], [], []
    t0 = time.time()
    for sample in a.samples:
        assert sample not in FORBIDDEN, sample
        with np.load(os.path.join(a.data, f'callus_{sample}_f3.npz')) as z:
            mask, dapi, polyt = z['mask'], z['dapi'], z['polyt']
        closed, dout, tfrac = tissue_maps(mask)
        wins = candidate_windows(mask, a.stride)
        probe_wins = [(y, x) for y, x, _ in probe.pick_windows(mask, 12, 2026 + sample)]
        assign = assign_cells(mask, wins, a.min_area)
        todo = sorted(set(assign) | {i for i, w in enumerate(wins) if (w[0], w[1]) in probe_wins})
        if a.max_windows:
            todo = todo[:a.max_windows]
        print(f'sample {sample}: {len(wins)} candidate windows, {len(todo)} measured, '
              f'{sum(len(v) for v in assign.values())} cells assigned', flush=True)
        for wi in todo:
            y, x, cov = wins[wi]
            sl = np.s_[y:y + WIN, x:x + WIN]
            m = np.ascontiguousarray(mask[sl]).astype(np.int32)
            rng = np.random.default_rng([2026, sample, y, x])          # == association_probe.py
            sd, sp, params = render_v3.render(m.astype(np.uint32), rng,
                                              render_v3.sample_params(rng, px_scale=4 / 3))
            srcs = {'real': (dapi[sl], polyt[sl]), 'v3': (sd, sp)}
            if (y, x) in probe_wins and probe_ref is not None:
                k = probe_wins.index((y, x))
                for src, (di, po) in srcs.items():
                    mine = {(r['channel'], r['size'], r['location']): r['contrast']
                            for r in probe.measure(m.astype(np.uint32), di, po)}
                    ref = {(r['channel'], r['size'], r['location']): r['contrast'] for r in probe_ref
                           if r['sample'] == sample and r['crop'] == k and r['source'] == src}
                    keys = sorted(set(mine) | set(ref))
                    diffs = [abs(mine.get(q, np.nan) - ref.get(q, np.nan)) for q in keys]
                    check.append({'sample': sample, 'crop': k, 'source': src, 'n_keys': len(keys),
                                  'max_abs_diff': float(np.nanmax(diffs)) if diffs else None,
                                  'n_missing': int(np.isnan(diffs).sum())})
            cells = assign.get(wi, np.zeros(0, np.int64))
            win_rows.append({'sample': sample, 'win': wi, 'y': y, 'x': x, 'coverage': cov,
                             'probe_crop': probe_wins.index((y, x)) if (y, x) in probe_wins else -1,
                             'n_cells': int(len(cells)),
                             'v3_params': {kk: v for kk, v in params.items() if isinstance(v, (int, float, bool))}})
            if not len(cells):
                continue
            g, aux = geometry_table(m, cells, closed[sl], dout[sl], tfrac[sl])
            g['cy'] = g['cy'] + y
            g['cx'] = g['cx'] + x
            for src, (di, po) in srcs.items():
                im = image_table(m, cells, aux, di, po)
                cols = {'sample': np.full(len(cells), sample), 'win': np.full(len(cells), wi),
                        'label': cells, 'source': np.full(len(cells), src)}
                cols.update({kk: np.asarray(v, float) for kk, v in g.items()})
                cols.update({kk: np.asarray(v, float) for kk, v in im.items()})
                rows.append(cols)
        print(f'  done sample {sample}: {sum(len(r["label"]) for r in rows)} rows so far, '
              f'{time.time() - t0:.0f} s', flush=True)
        del mask, dapi, polyt, closed, dout, tfrac
    import pandas as pd
    df = pd.concat([pd.DataFrame(r) for r in rows], ignore_index=True)
    df.to_csv(os.path.join(a.out, 'cells.csv.gz'), index=False, float_format='%.6g')
    json.dump(win_rows, open(os.path.join(a.out, 'windows.json'), 'w'))
    if check:
        mx = max(c['max_abs_diff'] for c in check if c['max_abs_diff'] is not None)
        json.dump({'note': 'association_probe.measure on the probe windows, laptop vs Brev paired_v3.json',
                   'n_crop_sources': len(check), 'max_abs_diff': mx,
                   'n_missing_keys': int(sum(c['n_missing'] for c in check)), 'per_crop': check},
                  open(os.path.join(a.out, 'probe_check.json'), 'w'), indent=1)
        print(f'probe check: {len(check)} crop-sources, max |diff| {mx:.3g}', flush=True)
    print(f'wrote {len(df)} rows ({df.label.nunique()} labels) in {time.time() - t0:.0f} s', flush=True)
    return df


# ----------------------------------------------------------------------------------------------- stage: analyze
GEOM = ['log_area', 'solidity', 'n_nb', 'frac_bg', 'frac_edge_outer', 'log_dout', 'tfrac65']
IMG_EDGE = ['polyt_focus', 'log_polyt_lapE', 'dapi_bg_near', 'polyt_bg_near', 'dapi_nuc_peak']
IMG_CONTACT = ['polyt_focus', 'log_polyt_lapE', 'dapi_nuc_peak']
LABELS = {'log_area': 'log cell area', 'solidity': 'solidity', 'n_nb': 'neighbours',
          'frac_bg': 'outline fraction facing background', 'frac_edge_outer': 'edge fraction facing OUTER bg',
          'log_dout': 'log(1 + distance to tissue surface)', 'tfrac65': 'tissue fraction (65 px box)',
          'polyt_focus': 'PolyT focus (LoG s1/s3 energy, log)', 'log_polyt_lapE': 'log PolyT Laplacian energy',
          'dapi_bg_near': 'DAPI background 2-10 px outside', 'polyt_bg_near': 'PolyT background 2-10 px outside',
          'dapi_nuc_peak': 'DAPI nucleus-like blob (DoG max)'}


def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 8 or np.ptp(x[ok]) == 0 or np.ptp(y[ok]) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x[ok]), rankdata(y[ok]))[0, 1])


def within_rho(x, y, smp):
    v, w = [], []
    for s in np.unique(smp):
        k = smp == s
        r = spearman(x[k], y[k])
        if np.isfinite(r):
            v.append(r)
            w.append(k.sum())
    return float(np.average(v, weights=w)) if v else np.nan


def quint_effect(x, y, smp):
    """Within-sample: mean y in the top 20% of x minus the bottom 20% (n-weighted over samples)."""
    v, w = [], []
    for s in np.unique(smp):
        k = (smp == s) & np.isfinite(x) & np.isfinite(y)
        if k.sum() < 25:
            continue
        lo, hi = np.percentile(x[k], [20, 80])
        a, b = y[k & (x <= lo)], y[k & (x >= hi)]
        if lo == hi or len(a) < 5 or len(b) < 5:
            continue
        v.append(b.mean() - a.mean())
        w.append(k.sum())
    return float(np.average(v, weights=w)) if v else np.nan


def boot_ci(fn, smp, win, B, seed=0):
    """Window-cluster bootstrap within samples; fn(index array) -> statistic. Returns (lo, hi) 95%."""
    rng = np.random.default_rng(seed)
    groups = {s: [np.flatnonzero((smp == s) & (win == w)) for w in np.unique(win[smp == s])] for s in np.unique(smp)}
    vals = []
    for _ in range(B):
        idx = []
        for s, gl in groups.items():
            pick = rng.integers(0, len(gl), len(gl))
            idx.extend(gl[i] for i in pick)
        v = fn(np.concatenate(idx))
        if np.isfinite(v):
            vals.append(v)
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if len(vals) > 20 else (np.nan, np.nan)


def design(Xtr, Xte):
    """Additive piecewise-linear basis: z-score + hinges at the training quartiles (per covariate)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Ztr, Zte = (Xtr - mu) / sd, (Xte - mu) / sd
    q = np.percentile(Ztr, [25, 50, 75], axis=0)
    B = lambda Z: np.hstack([Z] + [np.maximum(0, Z - q[j]) for j in range(3)])   # noqa: E731
    return B(Ztr), B(Zte)


def ridge(Btr, ytr, Bte, lam=10.0):
    mb, my = Btr.mean(0), ytr.mean()
    A = Btr - mb
    w = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ (ytr - my))
    return my + (Bte - mb) @ w


def onehot(smp, levels):
    return (smp[:, None] == np.array(levels)[None, :]).astype(float)


def cv_r2(X, y, smp, win, scheme, model, seed=0):
    """Out-of-fold predictions -> pooled R^2 (SST about the pooled mean). model: 'sample', 'local', 'both'."""
    levels = sorted(np.unique(smp))
    pred = np.full(len(y), np.nan)
    if scheme == 'loso':
        folds = [smp == s for s in levels]
    else:
        rng = np.random.default_rng(seed)
        uw = np.unique(np.stack([smp, win], 1), axis=0)
        f = rng.integers(0, 5, len(uw))
        key = {(int(s), int(w)): int(ff) for (s, w), ff in zip(uw, f)}
        fid = np.array([key[(int(s), int(w))] for s, w in zip(smp, win)])
        folds = [fid == k for k in range(5)]
    for te in folds:
        tr = ~te
        parts_tr, parts_te = [], []
        if model in ('local', 'both'):
            btr, bte = design(X[tr], X[te])
            parts_tr.append(btr)
            parts_te.append(bte)
        if model in ('sample', 'both'):
            parts_tr.append(onehot(smp[tr], levels) * 3.0)   # lightly penalised (scale up)
            parts_te.append(onehot(smp[te], levels) * 3.0)
        pred[te] = ridge(np.hstack(parts_tr), y[tr], np.hstack(parts_te))
    sse = np.sum((y - pred) ** 2)
    sst = np.sum((y - y.mean()) ** 2)
    out = {'r2': float(1 - sse / sst)}
    if scheme == 'loso':   # how well the transferred local model ranks cells inside each held-out sample
        out['within_r_by_sample'] = {int(s): float(np.corrcoef(pred[smp == s], y[smp == s])[0, 1])
                                     for s in levels if np.std(pred[smp == s]) > 0}
    return out


def eta2(y, g):
    gm = y.mean()
    ssb = sum((g == u).sum() * (y[g == u].mean() - gm) ** 2 for u in np.unique(g))
    return float(ssb / np.sum((y - gm) ** 2))


def prepare(df):
    import pandas as pd
    d = df.copy()
    d['log_area'] = np.log(d['area'])
    d['log_dout'] = np.log1p(np.maximum(d['dout_min'], 0))
    d['log_polyt_lapE'] = np.log(d['polyt_lapE'] + 1e-9)
    d.loc[d['n_edge'] == 0, 'frac_edge_outer'] = 0.0     # interior cells: no edge, none facing the outer background
    for ch in CH:
        d[f'{ch}_bgdiff'] = d[f'{ch}_bg_near'] - d[f'{ch}_inner']          # outside (2-10 px) minus own interior
        d[f'{ch}_edgepx'] = d[f'{ch}_edge_c'] + d[f'{ch}_inner']           # mean of the edge pixels themselves
        grp = d.groupby(['source', 'sample', 'win'])
        pooled = grp[f'{ch}_sum_inner'].transform('sum') / grp['n_inner'].transform('sum')
        d[f'{ch}_inner_rel'] = d[f'{ch}_inner'] - pooled                  # cell vs the crop's cells (pooled)
    real = d[d.source == 'real'].set_index(['sample', 'label']).sort_index()
    v3 = d[d.source == 'v3'].set_index(['sample', 'label']).sort_index()
    assert (real.index == v3.index).all()
    return real.reset_index(), v3.reset_index(), pd


def analyze(a):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(os.path.join(a.out, 'cells.csv.gz'))
    real, v3, _ = prepare(df)
    res = {'n_cells_measured': int(len(real)), 'n_windows': int(real.groupby(['sample', 'win']).ngroups),
           'cells_per_sample': {int(k): int(v) for k, v in real.groupby('sample').size().items()}}
    ok_cell = (real.dapi_n_zero == 0) & (real.polyt_n_zero == 0) & (v3.dapi_n_zero == 0) & (v3.polyt_n_zero == 0) \
        & (real.n_inner >= 20)
    outcomes = {'dapi_edge_c': ('edge', IMG_EDGE), 'polyt_edge_c': ('edge', IMG_EDGE),
                'dapi_bgdiff': ('edge_aux', IMG_CONTACT), 'polyt_bgdiff': ('edge_aux', IMG_CONTACT),
                'dapi_inner_rel': ('all', IMG_CONTACT), 'polyt_inner_rel': ('all', IMG_CONTACT),
                'dapi_contact_c': ('contact', IMG_CONTACT), 'polyt_contact_c': ('contact', IMG_CONTACT)}
    B = a.boot
    for out_name, (kind, img_cov) in outcomes.items():
        sel = ok_cell & {'edge': real.n_edge >= 10, 'edge_aux': real.n_edge >= 10,
                         'contact': real.n_contact >= 10, 'all': real.n_inner >= 20}[kind]
        covs = GEOM + img_cov
        R, V = real[sel].reset_index(drop=True), v3[sel].reset_index(drop=True)
        fin = np.isfinite(R[covs].to_numpy()).all(1) & np.isfinite(V[covs].to_numpy()).all(1) \
            & np.isfinite(R[out_name].to_numpy()) & np.isfinite(V[out_name].to_numpy())
        R, V = R[fin].reset_index(drop=True), V[fin].reset_index(drop=True)
        smp, win = R['sample'].to_numpy(), R['win'].to_numpy()
        yr, yv = R[out_name].to_numpy(), V[out_name].to_numpy()
        gap = yv - yr
        block = {'n_cells': int(len(R)), 'n_windows': int(R.groupby(['sample', 'win']).ngroups),
                 'n_by_sample': {int(s): int((smp == s).sum()) for s in np.unique(smp)}}
        block['mean'] = {'real': float(yr.mean()), 'v3': float(yv.mean()), 'gap_v3_minus_real': float(gap.mean())}
        block['mean_by_sample'] = {int(s): {'real': float(yr[smp == s].mean()), 'v3': float(yv[smp == s].mean()),
                                            'gap': float(gap[smp == s].mean()), 'sd_real': float(yr[smp == s].std())}
                                   for s in np.unique(smp)}
        wkey = smp * 1000 + win
        block['variance_shares_real'] = {'between_sample': eta2(yr, smp), 'between_window_incl_sample': eta2(yr, wkey)}
        block['variance_shares_v3'] = {'between_sample': eta2(yv, smp), 'between_window_incl_sample': eta2(yv, wkey)}
        block['variance_shares_gap'] = {'between_sample': eta2(gap, smp), 'between_window_incl_sample': eta2(gap, wkey)}
        # rank correlations and top-vs-bottom-quintile effects, real vs v3 (v3 uses its own image covariates)
        cor = {}
        for c in covs:
            xr, xv = R[c].to_numpy(), V[c].to_numpy()
            ent = {'rho_real': within_rho(xr, yr, smp), 'rho_v3': within_rho(xv, yv, smp),
                   'rho_gap': within_rho(xr, gap, smp) if c in GEOM else np.nan,
                   'q5_minus_q1_real': quint_effect(xr, yr, smp), 'q5_minus_q1_v3': quint_effect(xv, yv, smp),
                   'rho_real_pooled': spearman(xr, yr),
                   'rho_real_by_sample': {int(s): spearman(xr[smp == s], yr[smp == s]) for s in np.unique(smp)}}
            if B:
                ent['rho_real_ci'] = boot_ci(lambda i: within_rho(xr[i], yr[i], smp[i]), smp, win, B)
                ent['rho_v3_ci'] = boot_ci(lambda i: within_rho(xv[i], yv[i], smp[i]), smp, win, B)
                ent['q5_minus_q1_real_ci'] = boot_ci(lambda i: quint_effect(xr[i], yr[i], smp[i]), smp, win, B)
                ent['q5_minus_q1_v3_ci'] = boot_ci(lambda i: quint_effect(xv[i], yv[i], smp[i]), smp, win, B)
                if c in GEOM:
                    ent['rho_gap_ci'] = boot_ci(lambda i: within_rho(xr[i], gap[i], smp[i]), smp, win, B)
            cor[c] = ent
        block['covariates'] = cor
        # cross-validated models
        Xr, Xv = R[covs].to_numpy(float), V[covs].to_numpy(float)
        Xg = R[GEOM].to_numpy(float)
        models = {}
        for tag, X, y in (('real', Xr, yr), ('v3', Xv, yv), ('gap_geom_only', Xg, gap)):
            mm = {}
            for model in ('sample', 'local', 'both'):
                r2s = [cv_r2(X, y, smp, win, 'crop5', model, seed=k)['r2'] for k in range(5)]
                mm[f'crop5_{model}'] = {'r2_mean': float(np.mean(r2s)), 'r2_sd_over_fold_seeds': float(np.std(r2s))}
            for model in ('sample', 'local', 'both'):
                mm[f'loso_{model}'] = cv_r2(X, y, smp, win, 'loso', model)
            models[tag] = mm
        if kind == 'edge':   # geometry-only vs image-only parts, real
            for tag, cs in (('real_geom_only', GEOM), ('real_image_only', img_cov)):
                X = R[cs].to_numpy(float)
                models[tag] = {'crop5_local': float(np.mean([cv_r2(X, yr, smp, win, 'crop5', 'local', seed=k)['r2']
                                                             for k in range(5)])),
                               'loso_local': cv_r2(X, yr, smp, win, 'loso', 'local')}
        block['models'] = models
        if kind == 'edge':
            prof = {}
            for src, T in (('real', R), ('v3', V)):
                ch = out_name.split('_')[0]
                prof[src] = {int(s): {p: float(np.nanmean(T.loc[smp == s, f'{ch}_{p}'])) for p in PROF}
                             for s in np.unique(smp)}
                prof[src]['all'] = {p: float(np.nanmean(T[f'{ch}_{p}'])) for p in PROF}
            block['edge_profile_minus_inner'] = prof
            # bg_near in real vs v3 (local background brightness, same cells)
            block['bg_near_mean'] = {src: {ch: float(T[f'{ch}_bg_near'].mean()) for ch in CH}
                                     for src, T in (('real', R), ('v3', V))}
            ch = out_name.split('_')[0]
            # what the edge faces: OUTER background (tissue surface) vs internal gaps (filled by the closing)
            feo = R['frac_edge_outer'].to_numpy()
            kinds = {'outer(>=0.9)': feo >= 0.9, 'mixed': (feo > 0.1) & (feo < 0.9), 'gap(<=0.1)': feo <= 0.1}
            split = {}
            for kname, kk in kinds.items():
                ent = {'n': int(kk.sum())}
                for s in list(np.unique(smp)) + ['all']:
                    q = kk & ((smp == s) if s != 'all' else True)
                    if q.sum() < 5:
                        continue
                    ent[str(s)] = {'n': int(q.sum()), 'real': float(yr[q].mean()), 'v3': float(yv[q].mean()),
                                   'gap': float(gap[q].mean()),
                                   'bg_minus_inner_real': float((R[f'{ch}_bg_near'] - R[f'{ch}_inner'])[q].mean()),
                                   'bg_minus_inner_v3': float((V[f'{ch}_bg_near'] - V[f'{ch}_inner'])[q].mean())}
                split[kname] = ent
            split['share_gap_facing_by_sample'] = {int(s): float(kinds['gap(<=0.1)'][smp == s].mean())
                                                  for s in np.unique(smp)}
            block['edge_type_split'] = split
            # effective mixing: within-sample OLS slope of edge contrast on (background near - interior)
            mix = {}
            for src, T, y in (('real', R, yr), ('v3', V, yv)):
                x = (T[f'{ch}_bg_near'] - T[f'{ch}_inner']).to_numpy()

                def slope(i, x=x, y=y):
                    xs, ys, ss = x[i], y[i], smp[i]
                    xc, yc = xs.copy(), ys.copy()
                    for s in np.unique(ss):
                        q = ss == s
                        xc[q] -= xs[q].mean()
                        yc[q] -= ys[q].mean()
                    return float((xc * yc).sum() / max((xc * xc).sum(), 1e-12))
                allidx = np.arange(len(y))
                mix[src] = {'slope': slope(allidx), 'ci': boot_ci(slope, smp, win, B) if B else None,
                            'intercept_at_equal_brightness': float(np.mean(y - slope(allidx) * x)),
                            'rho': within_rho(x, y, smp)}
            block['mixing_slope_edge_vs_bg_minus_inner'] = mix
            # composition: how much of the per-sample gap would remain if v3 matched real within each edge type?
            comp = {}
            for s in np.unique(smp):
                q = smp == s
                comp[int(s)] = {'gap': float(gap[q].mean()),
                                'gap_outer_cells': float(gap[q & kinds['outer(>=0.9)']].mean())
                                if (q & kinds['outer(>=0.9)']).sum() >= 5 else None,
                                'gap_gap_cells': float(gap[q & kinds['gap(<=0.1)']].mean())
                                if (q & kinds['gap(<=0.1)']).sum() >= 5 else None}
            block['gap_by_sample_and_edge_type'] = comp
        res[out_name] = block
        print(f'{out_name}: n={len(R)}  real {yr.mean():+.3f}  v3 {yv.mean():+.3f}  '
              f'R2 crop5 sample/local/both {models["real"]["crop5_sample"]["r2_mean"]:.3f}/'
              f'{models["real"]["crop5_local"]["r2_mean"]:.3f}/{models["real"]["crop5_both"]["r2_mean"]:.3f}  '
              f'LOSO local {models["real"]["loso_local"]["r2"]:.3f}', flush=True)
        if kind in ('edge', 'all', 'edge_aux'):
            plot_bins(plt, R, V, out_name, covs, smp, os.path.join(a.out, f'bins_{out_name}.png'))
        if kind == 'edge':   # edge pixels as a mix of the own interior and the outside: E ~ I + B (within sample)
            ch = out_name.split('_')[0]
            reg = {}
            for src, T in (('real', R), ('v3', V)):
                y = T[f'{ch}_edgepx'].to_numpy()
                X = T[[f'{ch}_inner', f'{ch}_bg_near']].to_numpy(float)
                reg[src] = {'coef_inner_bg': [float(v) for v in within_ols(y, X, smp)]}
                if B:
                    reg[src]['ci_inner'] = boot_ci(lambda i: within_ols(y[i], X[i], smp[i])[0], smp, win, B)
                    reg[src]['ci_bg'] = boot_ci(lambda i: within_ols(y[i], X[i], smp[i])[1], smp, win, B)
            res[out_name]['edge_px_regression_E_on_inner_and_bg'] = reg
    res['probe_style_decomposition'] = probe_decomposition(pd.concat([real, v3], ignore_index=True))
    res['edge_type_pixel_pooled'] = edge_type_pooled(real, v3, ok_cell)
    plot_profiles(plt, real, v3, ok_cell & (real.n_edge >= 10), os.path.join(a.out, 'edge_profiles.png'))
    # v3 render parameters vs per-window mean v3 DAPI edge contrast (what drives v3 itself)
    wins = json.load(open(os.path.join(a.out, 'windows.json')))
    sel = ok_cell & (real.n_edge >= 10)
    for out_name in ('dapi_edge_c', 'polyt_edge_c'):
        per = v3[sel].groupby(['sample', 'win'])[out_name].mean()
        perr = real[sel].groupby(['sample', 'win'])[out_name].mean()
        pmap = {(w['sample'], w['win']): w['v3_params'] for w in wins}
        keys = [k for k in per.index if k in pmap]
        y = np.array([per[k] for k in keys])
        yrw = np.array([perr[k] for k in keys])
        names = [k for k, v in pmap[keys[0]].items() if isinstance(v, float)]
        drivers = {}
        for nme in names:
            x = np.array([pmap[k].get(nme, np.nan) for k in keys], float)
            drivers[nme] = spearman(x, y)
        top = sorted(drivers.items(), key=lambda t: -abs(t[1]) if np.isfinite(t[1]) else 0)[:12]
        res[f'v3_param_drivers_{out_name}'] = {'n_windows': len(keys), 'top_spearman': top,
                                               'window_mean_sd_real': float(yrw.std()), 'window_mean_sd_v3': float(y.std())}
    # sanity: does the focus measure track the v3 PSF? (validates the covariate)
    per_f = v3.groupby(['sample', 'win'])['polyt_focus'].mean()
    pmap = {(w['sample'], w['win']): w['v3_params'] for w in wins}
    keys = [k for k in per_f.index if k in pmap]
    res['check_focus_vs_v3_psf_p'] = spearman(np.array([pmap[k]['psf_p'] for k in keys]),
                                             np.array([per_f[k] for k in keys]))
    res['focus_by_sample'] = {src: {int(s): float(T[T['sample'] == s].polyt_focus.mean()) for s in SAMPLES}
                              for src, T in (('real', real), ('v3', v3))}
    json.dump(res, open(os.path.join(a.out, 'model_results.json'), 'w'), indent=1, default=float)
    print('wrote model_results.json', flush=True)
    return res


def within_ols(y, X, smp):
    Xc, yc = X.astype(float).copy(), y.astype(float).copy()
    for s in np.unique(smp):
        q = smp == s
        Xc[q] -= X[q].mean(0)
        yc[q] -= y[q].mean()
    return np.linalg.lstsq(Xc, yc, rcond=None)[0]


def probe_decomposition(d):
    """association_probe-style pooled edge contrast per window and size bin, P = E_edge - I_all, split into
    C = E_edge - I_edgecells (edge pixels vs the edge cells' own interior) and S = I_edgecells - I_all (surface cells
    vs all cells of that size in the crop). Mean over windows, per sample; real, v3 and gap = v3 - real."""
    out = {}
    for ch in CH:
        for size, (lo, hi) in (('medium', (5000 / 9, 100000 / 9)), ('large', (100000 / 9, np.inf))):
            recs = []
            for (s, w), g in d[(d.area >= lo) & (d.area < hi)].groupby(['sample', 'win']):
                res = {}
                for src in ('real', 'v3'):
                    t = g[g.source == src]
                    e = t[t.n_edge >= 1]
                    if e.n_edge.sum() < 10 or t.n_inner.sum() < 30 or e.n_inner.sum() < 1:
                        res = None
                        break
                    E = e[f'{ch}_sum_edge'].sum() / e.n_edge.sum()
                    Ie = e[f'{ch}_sum_inner'].sum() / e.n_inner.sum()
                    Ia = t[f'{ch}_sum_inner'].sum() / t.n_inner.sum()
                    res[src] = (E - Ia, E - Ie, Ie - Ia)
                if res:
                    recs.append((s,) + res['real'] + res['v3'])
            a = np.array(recs, float)
            names = ['P_real', 'C_real', 'S_real', 'P_v3', 'C_v3', 'S_v3']
            ent = {}
            for s in list(SAMPLES) + ['all']:
                q = (a[:, 0] == s) if s != 'all' else np.ones(len(a), bool)
                if q.sum() == 0:
                    continue
                m = a[q, 1:].mean(0)
                e2 = {n: float(v) for n, v in zip(names, m)}
                e2.update(gap_P=float(m[3] - m[0]), gap_C=float(m[4] - m[1]), gap_S=float(m[5] - m[2]),
                          n_windows=int(q.sum()))
                ent[str(s)] = e2
            out[f'{ch}_{size}'] = ent
    return out


def edge_type_pooled(real, v3, ok_cell):
    """Edge pixels split by what they face (outer background vs internal gap), pixel-pooled per sample."""
    out = {}
    for ch in CH:
        ent = {}
        for s in list(SAMPLES) + ['all']:
            q = ok_cell & (real.n_edge >= 1) & ((real['sample'] == s) if s != 'all' else True)
            e = {}
            for tag in ('outer', 'gap'):
                n = real.loc[q, f'{ch}_n_edge_{tag}'].to_numpy()
                for src, T in (('real', real), ('v3', v3)):
                    c = T.loc[q, f'{ch}_edge_{tag}_c'].to_numpy()
                    b = (T.loc[q, f'{ch}_bg_near_{tag}'] - T.loc[q, f'{ch}_inner']).to_numpy()
                    k = (n > 0) & np.isfinite(c)
                    e[f'{tag}_{src}'] = float((c[k] * n[k]).sum() / max(n[k].sum(), 1)) if k.any() else None
                    kb = np.isfinite(b)
                    e[f'{tag}_bg_minus_inner_{src}'] = float(np.mean(b[kb])) if kb.any() else None
                e[f'{tag}_n_px'] = int(n.sum())
                e[f'{tag}_n_cells'] = int((n > 0).sum())
            e['share_px_facing_gaps'] = e['gap_n_px'] / max(e['gap_n_px'] + e['outer_n_px'], 1)
            ent[str(s)] = e
        out[ch] = ent
    return out


def plot_profiles(plt, real, v3, sel, path):
    """Mean intensity across the cell-background boundary minus the cell interior, per sample (numbers only)."""
    xs = [-3, -2, -1, 1, 2, 3, 5, 8.5]
    keys = ['in3', 'in2', 'in1', 'out1', 'out2', 'out3', 'out4_6', 'out7_10']
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    cols = {9: '#1b9e77', 3: '#d95f02', 4: '#7570b3', 6: '#e7298a', 10: '#66a61e'}
    for ax, ch in zip(axs, CH):
        for s in SAMPLES:
            q = sel & (real['sample'] == s)
            for T, ls in ((real, '-'), (v3, '--')):
                ax.plot(xs, [np.nanmean(T.loc[q, f'{ch}_{k}']) for k in keys], ls, color=cols[s], marker='o', ms=3,
                        lw=1.2, label=f'{s} ' + ('real' if T is real else 'v3'))
        ax.axvline(0, color='0.6', lw=0.8)
        ax.axhline(0, color='0.85', lw=0.8)
        ax.set_title(f'{ch}: edge cells, intensity minus own interior (4-8 px in)', fontsize=9)
        ax.set_xlabel('distance from the mask boundary (px at 3x; <0 inside the cell)', fontsize=8)
        ax.tick_params(labelsize=7)
    axs[1].legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_bins(plt, R, V, out_name, covs, smp, path):
    """Mean edge contrast in 6 within-sample quantile bins of each covariate (real vs v3, numbers only)."""
    n = len(covs)
    cols = 4
    rows = -(-n // cols)
    fig, axs = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows), squeeze=False)
    yr, yv = R[out_name].to_numpy(), V[out_name].to_numpy()
    for ax, c in zip(axs.ravel(), covs):
        for src, T, y, col in (('real', R, yr, '#1f6f8b'), ('v3', V, yv, '#c8553d')):
            x = T[c].to_numpy(float)
            q = np.full(len(x), -1)
            for s in np.unique(smp):
                k = smp == s
                r = rankdata(x[k]) / k.sum()
                q[k] = np.minimum((r * 6).astype(int), 5)
            mx = [np.nanmedian(x[q == b]) for b in range(6)]
            my = [y[q == b].mean() for b in range(6)]
            se = [y[q == b].std() / np.sqrt(max((q == b).sum(), 1)) for b in range(6)]
            ax.errorbar(range(6), my, yerr=se, color=col, marker='o', ms=3, lw=1.2, capsize=2,
                        label=f'{src}')
        ax.set_title(LABELS.get(c, c), fontsize=8)
        ax.set_xlabel('within-sample sextile', fontsize=7)
        ax.tick_params(labelsize=7)
        ax.axhline(0, color='0.7', lw=0.6)
    for ax in axs.ravel()[n:]:
        ax.axis('off')
    axs[0, 0].legend(fontsize=7)
    fig.suptitle(f'{out_name}: mean per-cell contrast by covariate sextile (real vs v3, same masks; mean +- SE)',
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def registration_check(a):
    """Is the flat intensity across the tissue-surface mask boundary a global mask-image offset? Whole sample, per
    direction the edge faces (background up / down / left / right): mean normalised intensity at offsets along that
    direction from each edge pixel (negative = inside the cell) minus the same cell 4 px inside. A global shift
    would make opposite directions differ; signal extending past the mask on all sides would not.
    (An FFT cross-correlation of the tissue mask with the image was tried first: its peak is too flat, <1.5% above
    zero shift and at the +-10 px search limit, so it cannot resolve offsets of a few px.)"""
    offs = [-3, -2, -1, 0, 1, 2, 3, 5, 8]
    out = {}
    for sample in a.samples:
        assert sample not in FORBIDDEN
        with np.load(os.path.join(a.data, f'callus_{sample}_f3.npz')) as z:
            mask = z['mask']
            fg = mask > 0
            H, W = fg.shape
            ent = {}
            for ch in CH:
                raw = z[ch]
                img = probe.normalized(raw)
                valid = raw > 0
                del raw
                dd = {}
                for name, (sy, sx) in {'up': (-1, 0), 'down': (1, 0), 'left': (0, -1), 'right': (0, 1)}.items():
                    nb = np.zeros_like(fg)                             # edge pixel facing background this way
                    nb[max(-sy, 0):H - max(sy, 0), max(-sx, 0):W - max(sx, 0)] = \
                        ~fg[max(sy, 0):H - max(-sy, 0), max(sx, 0):W - max(-sx, 0)]
                    ys, xs = np.nonzero(fg & nb)
                    del nb
                    ry, rx = ys - 4 * sy, xs - 4 * sx                  # reference 4 px inside, same cell
                    ok = (ry >= 0) & (ry < H) & (rx >= 0) & (rx < W)
                    ys, xs, ry, rx = ys[ok], xs[ok], ry[ok], rx[ok]
                    same = mask[ry, rx] == mask[ys, xs]
                    ys, xs, ry, rx = ys[same], xs[same], ry[same], rx[same]
                    prof = {}
                    for k in offs:
                        qy, qx = ys + k * sy, xs + k * sx
                        ok = (qy >= 0) & (qy < H) & (qx >= 0) & (qx < W)
                        ok[ok] &= valid[qy[ok], qx[ok]] & valid[ry[ok], rx[ok]]
                        if k > 0:
                            ok[ok] &= ~fg[qy[ok], qx[ok]]
                        else:
                            ok[ok] &= mask[qy[ok], qx[ok]] == mask[ys[ok], xs[ok]]
                        prof[k] = float((img[qy[ok], qx[ok]] - img[ry[ok], rx[ok]]).mean()) if ok.any() else None
                    dd[name] = {'n_edge_px': int(len(ys)), 'profile_minus_4px_inside': prof}
                ent[ch] = dd
                del img, valid
            out[sample] = ent
            del mask, fg
        print(f'sample {sample}: ' + '; '.join(
            f"{ch} {d}: " + ' '.join(f"{k}:{v:+.2f}" for k, v in ent[ch][d]['profile_minus_4px_inside'].items()
                                    if v is not None)
            for ch in CH for d in ent[ch]), flush=True)
    json.dump(out, open(os.path.join(a.out, 'registration.json'), 'w'), indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--samples', default='9,3,4,6,10')
    p.add_argument('--min-area', type=int, default=100)
    p.add_argument('--stride', type=int, default=128, help='window grid stride (384 = probe grid; 128 keeps it)')
    p.add_argument('--probe-json', default='')
    p.add_argument('--max-windows', type=int, default=0, help='debug: windows per sample')
    p.add_argument('--boot', type=int, default=200)
    p.add_argument('--stage', default='all', choices=('all', 'measure', 'analyze', 'registration'))
    a = p.parse_args()
    a.samples = [int(s) for s in a.samples.split(',')]
    if set(a.samples) & FORBIDDEN:
        sys.exit('validation/test samples are off limits')
    if a.stage in ('all', 'measure'):
        measure_all(a)
    if a.stage in ('all', 'analyze'):
        analyze(a)
    if a.stage in ('all', 'registration'):
        registration_check(a)


if __name__ == '__main__':
    main()
