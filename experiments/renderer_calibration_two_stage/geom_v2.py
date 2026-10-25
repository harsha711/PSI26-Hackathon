"""Geometry v2: label masks closer to real callus geometry, for synthetic training pairs (Sat Oct 24, NOTES 11:05 am).

geom_stats.py (KS vs held-out real masks) found: procedural tissue has too many tiny cells and too-convex cells (median
solidity 0.90 vs 0.86); mesh sections have cells ~1.5x too large in area, thin background gaps between cells (4 vs 6
neighbours) and mostly-empty crops. Label-preserving transforms at the 3x training scale:
  warp(amp, sigma)  smooth random displacement field (Gaussian-filtered noise; RMS amp px per axis, correlation length
                    sigma px), nearest-neighbour resampling: walls become wavy, cells less convex. Afterwards each label
                    keeps its largest connected piece; cut-off pieces go to the nearest remaining cell.
  merge(amin)       cells smaller than amin px^2 join the neighbour they share most outline with
  close(r)          background gaps narrower than ~2r px inside the tissue go to the nearest cell
  zoom(z)           extra nearest-neighbour zoom (sections: cells too large)
Families: tissue (procedural tissue_gen masks), sections (callus mesh sections), realaug (DEV 9, 3, 4 masks, warped:
new real-like geometry; spares 6, 10 stay held out for the check).

calibrate: grid per family; for each setting, random 512^2 crops are measured with geom_stats.measure_crop and compared with
  real DEV 9, 3, 4 crops (mean KS over the targeted statistics). The best setting is then checked against held-out 6, 10.
build: write transformed full masks at 3x (uint32 TIFF) for build_synth_dataset.py (--mask-zoom 1.0 --px-scale 1.3333).

usage: python -I geom_v2.py calibrate --out geom_v2_calib.json
       python -I geom_v2.py build --family tissue --amp 3 --sigma 8 --amin 300 --copies 1 --out geo2/tissue
"""
import argparse
import glob
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.stats import ks_2samp
from skimage.measure import label as cc_label

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import geom_stats as GS  # noqa: E402

SRC = {'tissue': '../../localwork/vm_copy/tissue_masks/tissue_*.tif', 'sections': '../../localwork/vm_copy/section_masks/sec_*.tif'}
TARGET = ['log10_area', 'solidity', 'neighbours', 'touch_frac']            # per cell
TARGET_CROP = ['cells_per_512', 'bg_frac', 'p10_solidity', 'giant_area_frac']  # per crop


def zoom_labels(m, z):
    if z == 1.0:
        return m
    H, W = m.shape
    yy = np.clip((np.arange(int(round(H * z))) / z).astype(int), 0, H - 1)
    xx = np.clip((np.arange(int(round(W * z))) / z).astype(int), 0, W - 1)
    return m[yy][:, xx]


def tidy(m):
    """Each label keeps its largest 4-connected piece; the other pieces go to the nearest kept cell."""
    cc = cc_label(m, background=0, connectivity=1)
    if cc.max() == 0:
        return m
    size = np.bincount(cc.ravel())
    owner = np.zeros(cc.max() + 1, np.int64)
    owner[cc.ravel()] = m.ravel()
    best = {}
    for c in np.argsort(size[1:])[::-1] + 1:   # largest pieces first
        best.setdefault(owner[c], c)
    keep = np.zeros(cc.max() + 1, bool)
    keep[list(best.values())] = True
    frag = (cc > 0) & ~keep[cc]
    if not frag.any():
        return m
    out = np.where(frag, 0, m)
    _, (iy, ix) = ndi.distance_transform_edt(out == 0, return_indices=True)
    out[frag] = out[iy[frag], ix[frag]]
    return out


def warp(m, amp, sigma, rng):
    if amp <= 0:
        return m
    H, W = m.shape
    d = [ndi.gaussian_filter(rng.standard_normal((H, W)).astype(np.float32), sigma) for _ in range(2)]
    s = amp / max(float(np.sqrt((d[0] ** 2 + d[1] ** 2).mean() / 2)), 1e-9)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    w = ndi.map_coordinates(m, [yy + s * d[0], xx + s * d[1]], order=0, mode='nearest')
    return tidy(w)


def merge_small(m, amin):
    if amin <= 0:
        return m
    m = m.copy()
    area = np.bincount(m.ravel())
    objs = ndi.find_objects(m)
    for lab in np.argsort(area)[:]:
        if lab == 0 or area[lab] == 0 or area[lab] >= amin or objs[lab - 1] is None:
            continue
        sl = tuple(slice(max(s.start - 2, 0), s.stop + 2) for s in objs[lab - 1])
        sub = m[sl]
        me = sub == lab
        ring = ndi.binary_dilation(me, iterations=1) & ~me
        nb = sub[ring]
        nb = nb[(nb > 0) & (nb != lab)]
        if nb.size == 0:
            continue
        tgt = np.bincount(nb).argmax()
        sub[me] = tgt
        area[tgt] += area[lab]
        area[lab] = 0
    return m


def close_gaps(m, r):
    if r <= 0:
        return m
    fg = m > 0
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    closed = ndi.binary_closing(np.pad(fg, r + 1), structure=(yy ** 2 + xx ** 2) <= r * r)[r + 1:-r - 1, r + 1:-r - 1]
    new = closed & ~fg
    _, (iy, ix) = ndi.distance_transform_edt(~fg, return_indices=True)
    out = m.copy()
    out[new] = m[iy[new], ix[new]]
    return out


def one_piece(m, min_piece=30):
    """Every label one 4-connected region: each label keeps its largest piece; any other piece of >= min_piece px becomes
    its own cell (in a 2D image it looks like one: mesh sections cut concave cells into pieces, 1-2% of real DEV labels
    are split at 3x); smaller specks become background."""
    cc = cc_label(m, background=0, connectivity=1)
    if cc.max() == 0:
        return m
    size = np.bincount(cc.ravel())
    owner = np.zeros(cc.max() + 1, np.int64)
    owner[cc.ravel()] = m.ravel()
    remap, seen, nxt = np.zeros(cc.max() + 1, np.int64), set(), int(m.max()) + 1
    for c in np.argsort(size[1:])[::-1] + 1:
        if owner[c] not in seen:
            seen.add(owner[c])
            remap[c] = owner[c]
        elif size[c] >= min_piece:
            remap[c], nxt = nxt, nxt + 1
    return remap[cc]


def transform(m, fam, prm, rng):
    if fam == 'sections':
        m = close_gaps(zoom_labels(m, prm['zoom']), prm['r'])
    else:
        m = merge_small(warp(m, prm['amp'], prm['sigma'], rng), prm.get('amin', 0))
    return one_piece(m)


def load_source(fam, path_or_n, data):
    if fam == 'realaug':
        return np.load(os.path.join(data, f'callus_{path_or_n}_f3.npz'))['mask']
    return zoom_labels(tifffile.imread(path_or_n).astype(np.uint16), 4 / 3)   # 4x working scale -> 3x (<= 2,651 labels)


_SRCS = {}


def _crop_job(a):
    fam, key, prm, seed, n_crops, min_fg = a
    m = _SRCS[(fam, key)]
    rng = np.random.default_rng(seed)
    H, W = m.shape
    pad, S, out, tries = 64, 512, [], 0
    R = int(np.ceil((S + 2 * pad) / prm.get('zoom', 1.0)))   # region size before an extra zoom
    while len(out) < n_crops and tries < 60 * n_crops:
        tries += 1
        y, x = int(rng.integers(0, max(H - R, 1))), int(rng.integers(0, max(W - R, 1)))
        reg = m[y:y + R, x:x + R].astype(np.int32)
        if reg.shape != (R, R) or (reg > 0).mean() < 0.5 * min_fg:
            continue
        t = transform(reg, fam, prm, rng)
        c = t[pad:pad + S, pad:pad + S]
        if (c > 0).mean() < min_fg or len(np.unique(c)) - 1 < 5:
            continue
        out.append(GS.measure_crop(c))
    return out


def score(res, ref):
    cells = np.concatenate([r[0] for r in res])
    crops = np.array([r[1] for r in res], float)
    rc, rk = ref
    ks = {}
    for s in TARGET:
        i = GS.CELL.index(s)
        ks[s] = float(ks_2samp(cells[:, i], rc[:, i]).statistic)
    for s in TARGET_CROP:
        i = GS.CROP.index(s)
        a, b = crops[:, i][np.isfinite(crops[:, i])], rk[:, i][np.isfinite(rk[:, i])]
        ks[s] = float(ks_2samp(a, b).statistic)
    return float(np.mean(list(ks.values()))), ks, len(crops)


def grid(fam):
    if fam == 'tissue':
        return [{'amp': a, 'sigma': s, 'amin': n} for a, s, n in itertools.product([0, 1.5, 3, 4.5], [6, 12], [0, 300])
                if not (a == 0 and s == 12)]
    if fam == 'sections':
        return [{'zoom': z, 'r': r, 'min_fg': f} for z, r, f in itertools.product([1.0, 0.9, 0.8], [0, 2, 4], [0.3, 0.7])] if not os.environ.get('GEO_SECTIONS_WIDE') else [{'zoom': 1.0, 'r': r, 'min_fg': f} for r, f in itertools.product([0, 6, 10, 16], [0.3, 0.85])]
    return [{'amp': a, 'sigma': s} for a, s in itertools.product([0, 1.5, 3], [12, 24]) if not (a == 0 and s == 24)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('mode', choices=['calibrate', 'build'])
    p.add_argument('--data', default='../../localwork/real_dev')
    p.add_argument('--families', default='tissue,sections,realaug')
    p.add_argument('--crops-per-source', type=int, default=3)
    p.add_argument('--procs', type=int, default=12)
    p.add_argument('--out', default='')
    p.add_argument('--family', default='')
    p.add_argument('--amp', type=float, default=0)
    p.add_argument('--sigma', type=float, default=8)
    p.add_argument('--amin', type=float, default=0)
    p.add_argument('--zoom', type=float, default=1.0)
    p.add_argument('--r', type=int, default=0)
    p.add_argument('--copies', type=int, default=1)
    p.add_argument('--seed', type=int, default=0)
    a = p.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))
    srcs = {f: (sorted(glob.glob(os.path.join(here, SRC[f]))) if f in SRC else [9, 3, 4]) for f in SRC} | {'realaug': [9, 3, 4]}
    data = a.data if os.path.isabs(a.data) else os.path.join(here, a.data)
    if a.mode == 'calibrate':
        dev = [c for n in (9, 3, 4) for c in [GS.measure_crop(w) for w in GS.real_windows(data, [n])]]
        held = [GS.measure_crop(w) for w in GS.real_windows(data, [6, 10])]
        ref_dev = (np.concatenate([r[0] for r in dev]), np.array([r[1] for r in dev], float))
        ref_held = (np.concatenate([r[0] for r in held]), np.array([r[1] for r in held], float))
        out = {'dev_vs_heldout_floor': score(dev, ref_held)[:2]}
        print(f"floor (real DEV vs held-out 6, 10): mean KS {out['dev_vs_heldout_floor'][0]:.3f}", flush=True)
        for fam in a.families.split(','):
            for key in srcs[fam]:
                _SRCS[(fam, key)] = load_source(fam, key, data)
            rows = []
            with Pool(a.procs) as pool:
                for gi, prm in enumerate(grid(fam)):
                    min_fg = prm.get('min_fg', 0.3)
                    n = a.crops_per_source if fam != 'realaug' else 40
                    jobs = [(fam, k, prm, [a.seed, gi, j], n, min_fg) for j, k in enumerate(srcs[fam])]
                    res = [r for rr in pool.map(_crop_job, jobs) for r in rr]
                    m_dev, ks_dev, nc = score(res, ref_dev)
                    m_held, ks_held, _ = score(res, ref_held)
                    rows.append({'params': prm, 'n_crops': nc, 'meanKS_dev': m_dev, 'meanKS_heldout': m_held,
                                 'ks_dev': ks_dev, 'ks_heldout': ks_held})
                    print(f"{fam:9s} {json.dumps(prm):48s} crops {nc:4d}  mean KS vs DEV {m_dev:.3f}  "
                          f"(held-out {m_held:.3f})  " + ' '.join(f'{k[:8]}={v:.2f}' for k, v in ks_dev.items()), flush=True)
            for key in srcs[fam]:
                _SRCS.pop((fam, key))
            best = min(rows, key=lambda r: r['meanKS_dev'])
            base = rows[0]
            print(f"==> {fam}: best by DEV {best['params']} mean KS DEV {best['meanKS_dev']:.3f} held-out "
                  f"{best['meanKS_heldout']:.3f} (untransformed: DEV {base['meanKS_dev']:.3f}, held-out "
                  f"{base['meanKS_heldout']:.3f})", flush=True)
            out[fam] = {'rows': rows, 'best': best, 'baseline': base}
        if a.out:
            json.dump(out, open(a.out, 'w'), indent=1)
    else:
        fam = a.family
        os.makedirs(a.out, exist_ok=True)
        prm = {'amp': a.amp, 'sigma': a.sigma, 'amin': a.amin} if fam != 'sections' else {'zoom': a.zoom, 'r': a.r}
        man = []
        for j, key in enumerate(srcs[fam]):
            m = load_source(fam, key, data)
            for c in range(a.copies):
                rng = np.random.default_rng([a.seed, j, c])
                t = transform(m, fam, prm, rng).astype(np.uint32)
                # checks (Codex review): every label is one 4-connected piece; how many labels the transform removed
                cc = cc_label(t, background=0, connectivity=1)
                owner = np.zeros(cc.max() + 1, np.int64)
                owner[cc.ravel()] = t.ravel()
                pieces = np.bincount(owner[1:], minlength=int(t.max()) + 1)[1:]
                split = int((pieces > 1).sum())
                n_in, n_out = len(np.unique(m)) - 1, len(np.unique(t)) - 1
                assert split == 0, f'{split} labels split into several pieces'
                name = f"{fam}_{(os.path.basename(str(key)).split('.')[0] if fam != 'realaug' else f'callus{key}')}_c{c}.tif"
                tifffile.imwrite(os.path.join(a.out, name), t, compression='zlib')
                man.append({'file': name, 'source': str(key), 'family': fam, 'params': prm, 'seed': [a.seed, j, c],
                            'labels_in': n_in, 'labels_out': n_out, 'split_labels': split})
                print(f'wrote {name} {t.shape} labels {n_in} -> {n_out} (merged or lost {n_in - n_out}), split 0', flush=True)
        json.dump(man, open(os.path.join(a.out, 'geom_manifest.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
