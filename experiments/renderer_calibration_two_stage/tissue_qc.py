#!/usr/bin/env python3
"""Geometry QC: real DEV callus masks (9, 3, 4; 4x nearest-downsampled) vs tissue_gen masks.

  python -I tissue_qc.py prep             # cache 4x DEV masks + size/orientation fields (once)
  python -I tissue_qc.py stats --n 20     # stats JSON + figures in ~/psi_work/tissue/qc/
  python -I tissue_qc.py stats --masks ~/psi_work/tissue/masks   # QC an existing batch

Per cell: equivalent diameter, centroid distance to tissue centre (/ R_eq of the tissue),
depth below the tissue outline (/ R_eq), aspect ratio + eccentricity (2nd moments),
neighbour count (interior cells; real masks get their thin <=3 px annotation gaps closed
first so that touching cells count as neighbours).  Only callus 9, 3, 4 are ever opened.
"""
import argparse
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import tifffile
from scipy import ndimage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
cv2.setNumThreads(1)

DEV = (9, 3, 4)                         # the only callus samples this script may open
RAW = '/srv/hackathon-data/callus/masks'
WORK = os.path.expanduser('~/psi_work/tissue')
REAL_DIR = f'{WORK}/real_ds4'
QC_DIR = f'{WORK}/qc'
FSTEP = 8                               # field cell (px at 4x) for the real-outline fields


# ----------------------------------------------------------------------------- real data
def load_real(n):
    assert n in DEV, f'callus {n} is not a DEV sample'
    path = f'{REAL_DIR}/callus_{n}_ds4.tif'
    if os.path.exists(path):
        return tifffile.imread(path)
    m = tifffile.memmap(f'{RAW}/callus_{n}_masks.tif', mode='r')
    H, W = m.shape
    rows = [np.asarray(m[y0 + 2:min(y0 + 400, H):4, 2::4]).astype(np.int64) for y0 in range(0, H, 400)]
    lab = np.concatenate(rows)
    del m
    present = np.zeros(int(lab.max()) + 1, bool)
    present[lab.ravel()] = True
    present[0] = True
    lut = np.cumsum(present) - 1
    lab = lut[lab].astype(np.uint32)
    os.makedirs(REAL_DIR, exist_ok=True)
    tifffile.imwrite(path, lab, compression='zlib')
    return lab


def real_tissue(lab):
    """Tissue mask of an annotated real mask (close thin gaps, fill holes)."""
    fg = ndimage.binary_closing(lab > 0, structure=np.ones((3, 3)), iterations=3)
    return ndimage.binary_fill_holes(fg)


def close_gaps(lab, tissue, maxd=3):
    """Give background pixels inside the tissue (<= maxd px from a cell) to the nearest cell."""
    gap = tissue & (lab == 0)
    if not gap.any():
        return lab
    d, idx = ndimage.distance_transform_edt(lab == 0, return_indices=True)
    take = gap & (d <= maxd)
    out = lab.copy()
    out[take] = lab[idx[0][take], idx[1][take]]
    return out


def make_fields(n, lab):
    """Coarse fields for tissue_gen outline='real': fg, local log eq-diameter, nematic Q."""
    st = cell_table(lab, real=True, keep_frame_cells=True)
    tissue = st.pop('_tissue')
    H, W = lab.shape
    ny, nx = H // FSTEP, W // FSTEP
    l = lab[:ny * FSTEP, :nx * FSTEP].astype(np.int64)

    def blockmean(a):
        return a.reshape(ny, FSTEP, nx, FSTEP).mean(axis=(1, 3))

    n_lab = len(st['area'])
    led = np.zeros(n_lab + 1)
    led[1:] = np.log(st['eqd'])
    asp = np.zeros(n_lab + 1)
    asp[1:] = np.log(np.maximum(st['aspect'], 1.0))
    psi = np.zeros(n_lab + 1)
    psi[1:] = st['psi']
    w = blockmean((l > 0).astype(np.float64))
    sm = lambda a: ndimage.gaussian_filter(a, 3.0)
    ws = sm(w) + 1e-6
    logd = sm(blockmean(led[l])) / ws
    qx = sm(blockmean(asp[l] * np.cos(2 * psi[l]))) / ws
    qy = sm(blockmean(asp[l] * np.sin(2 * psi[l]))) / ws
    fg = blockmean(tissue[:ny * FSTEP, :nx * FSTEP].astype(np.float64))
    # cells end ~0.85x their division threshold diameter -> target = local size / 0.85
    np.savez_compressed(f'{REAL_DIR}/callus_{n}_fields.npz', fg=fg.astype(np.float32),
                        logd=(logd - np.log(0.85)).astype(np.float32),
                        qx=qx.astype(np.float32), qy=qy.astype(np.float32), step=FSTEP)


# ----------------------------------------------------------------------------- statistics
def cell_table(lab, real=False, keep_frame_cells=False):
    """Per-cell geometry (cells indexed 1..n -> arrays of length n)."""
    lab = lab.astype(np.int64)
    if real:
        tissue = real_tissue(lab)
        lab = close_gaps(lab, tissue)
    else:
        tissue = ndimage.binary_fill_holes(lab > 0)
    H, W = lab.shape
    n = int(lab.max())
    ys, xs = np.nonzero(lab)
    lv = lab[ys, xs]
    ysf, xsf = ys.astype(np.float64), xs.astype(np.float64)
    area = np.bincount(lv, minlength=n + 1).astype(np.float64)
    a = np.maximum(area, 1)
    cy = np.bincount(lv, ysf, n + 1) / a
    cx = np.bincount(lv, xsf, n + 1) / a
    syy = np.bincount(lv, ysf * ysf, n + 1) / a - cy ** 2 + 1 / 12
    sxx = np.bincount(lv, xsf * xsf, n + 1) / a - cx ** 2 + 1 / 12
    sxy = np.bincount(lv, xsf * ysf, n + 1) / a - cx * cy
    del ys, xs, lv, ysf, xsf
    tr, dt = sxx + syy, np.sqrt(((sxx - syy) / 2) ** 2 + sxy ** 2)
    l1, l2 = tr / 2 + dt, np.maximum(tr / 2 - dt, 1e-6)
    aspect = np.sqrt(l1 / l2)
    ecc = np.sqrt(1 - l2 / l1)
    psi = 0.5 * np.arctan2(2 * sxy, sxx - syy)
    # tissue geometry
    tyy, txx = np.nonzero(tissue)
    tcy, tcx = tyy.mean(), txx.mean()
    req = np.sqrt(tissue.sum() / np.pi)
    del tyy, txx
    rnorm = np.hypot(cy - tcy, cx - tcx) / req
    depth = ndimage.distance_transform_edt(np.pad(tissue, 1))[1:-1, 1:-1]
    iy = np.clip(np.round(cy).astype(int), 0, H - 1)
    ix = np.clip(np.round(cx).astype(int), 0, W - 1)
    dnorm = depth[iy, ix] / req
    # neighbours (4-adjacency after gap closing)
    keys = []
    for a_, b_ in ((lab[:, :-1], lab[:, 1:]), (lab[:-1], lab[1:])):
        mk = (a_ != b_) & (a_ > 0) & (b_ > 0)
        lo, hi = np.minimum(a_[mk], b_[mk]), np.maximum(a_[mk], b_[mk])
        keys.append(lo * (n + 1) + hi)
    keys = np.unique(np.concatenate(keys))
    deg = np.bincount(keys // (n + 1), minlength=n + 1) + np.bincount(keys % (n + 1), minlength=n + 1)
    # boundary cells: touch outside-of-tissue or the frame
    outer = ndimage.binary_dilation(~tissue, iterations=2)
    outer[:2] = outer[-2:] = True
    outer[:, :2] = outer[:, -2:] = True
    bnd = np.zeros(n + 1, bool)
    bnd[np.unique(lab[outer & (lab > 0)])] = True
    edge = np.zeros(n + 1, bool)
    edge[np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))] = True
    sl = slice(1, n + 1)
    ok = (area[sl] > 0) & ~edge[sl] if keep_frame_cells is False else area[sl] > 0
    out = dict(area=area[sl][ok], eqd=2 * np.sqrt(area[sl][ok] / np.pi), aspect=aspect[sl][ok],
               ecc=ecc[sl][ok], psi=psi[sl][ok], rnorm=rnorm[sl][ok], dnorm=dnorm[sl][ok],
               deg=deg[sl][ok], boundary=bnd[sl][ok], tissue_area=float(tissue.sum()),
               req=float(req), shape=list(lab.shape), _tissue=tissue)
    return out


RBINS = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 3.0])
DBINS = np.array([0, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 1.0])


def binned_median(x, y, bins):
    out = []
    for lo, hi in zip(bins[:-1], bins[1:]):
        v = y[(x >= lo) & (x < hi)]
        out.append([float(np.median(v)), float(np.percentile(v, 25)), float(np.percentile(v, 75)),
                    int(len(v))] if len(v) >= 5 else [np.nan, np.nan, np.nan, int(len(v))])
    return out


def summarize(st):
    e = st['eqd']
    big = st['area'] >= 20
    inter = ~st['boundary'] & big
    deg = st['deg'][inter]
    return {
        'n_cells': int(len(e)),
        'tissue_area_px': st['tissue_area'],
        'eqd_p1_5_25_50_75_95_99_max': [round(float(v), 1) for v in np.percentile(e, [1, 5, 25, 50, 75, 95, 99, 100])],
        'eqd_areaweighted_median': round(float(weighted_median(e, st['area'])), 1),
        'frac_cells_eqd_gt_100': round(float((e > 100).mean()), 4),
        'aspect_median_p90': [round(float(np.median(st['aspect'][big])), 3),
                              round(float(np.percentile(st['aspect'][big], 90)), 3)],
        'ecc_median': round(float(np.median(st['ecc'][big])), 3),
        'neigh_mean_sd_interior': [round(float(deg.mean()), 2), round(float(deg.std()), 2)],
        'neigh_hist_3to10': [round(float((deg == k).mean()), 3) for k in range(3, 11)],
        'eqd_median_vs_rnorm': [round(v[0], 1) if v[3] >= 5 else None for v in binned_median(st['rnorm'], e, RBINS)],
        'eqd_median_vs_depth': [round(v[0], 1) if v[3] >= 5 else None for v in binned_median(st['dnorm'], e, DBINS)],
    }


def weighted_median(x, w):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return x[o][np.searchsorted(c, c[-1] / 2)]


# ----------------------------------------------------------------------------- drawing
FONT = cv2.FONT_HERSHEY_SIMPLEX
C_REAL = {9: (40, 60, 210), 3: (30, 150, 240), 4: (120, 40, 140)}    # BGR
C_GEN = (190, 110, 20)


class Plot:
    def __init__(self, w, h, xlim, ylim, title, xlabel, ylabel, xlog=False):
        self.img = np.full((h, w, 3), 255, np.uint8)
        self.w, self.h = w, h
        self.L, self.R, self.T, self.B = 62, 14, 34, 44
        self.xlim, self.ylim, self.xlog = xlim, ylim, xlog
        f = (lambda v: np.log10(v)) if xlog else (lambda v: v)
        self.fx = f
        self._x0, self._x1 = f(xlim[0]), f(xlim[1])
        cv2.putText(self.img, title, (self.L, 22), FONT, 0.52, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(self.img, xlabel, (self.L + (w - self.L - self.R) // 2 - 4 * len(xlabel), h - 8),
                    FONT, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.putText(self.img, ylabel, (self.L + 6, self.T + 14), FONT, 0.4, (60, 60, 60), 1, cv2.LINE_AA)

    def px(self, x, y):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        u = self.L + (self.fx(np.maximum(x, 1e-9)) - self._x0) / (self._x1 - self._x0) * (self.w - self.L - self.R)
        v = self.h - self.B - (y - self.ylim[0]) / (self.ylim[1] - self.ylim[0]) * (self.h - self.T - self.B)
        return np.stack([u, v], -1)

    def axes(self, xticks, yticks):
        x0, y0 = self.L, self.h - self.B
        x1, y1 = self.w - self.R, self.T
        for t in yticks:
            p = self.px(self.xlim[0], t)
            cv2.line(self.img, (x0, int(p[1])), (x1, int(p[1])), (232, 232, 232), 1)
            cv2.putText(self.img, f'{t:g}', (4, int(p[1]) + 4), FONT, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        for t in xticks:
            p = self.px(t, self.ylim[0])
            cv2.line(self.img, (int(p[0]), y0), (int(p[0]), y1), (232, 232, 232), 1)
            cv2.putText(self.img, f'{t:g}', (int(p[0]) - 8, y0 + 16), FONT, 0.38, (80, 80, 80), 1, cv2.LINE_AA)
        cv2.rectangle(self.img, (x0, y1), (x1, y0), (90, 90, 90), 1)

    def line(self, x, y, color, thick=2):
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 2:
            return
        p = np.round(self.px(np.asarray(x)[ok], np.clip(np.asarray(y)[ok], *self.ylim))).astype(np.int32)
        cv2.polylines(self.img, [p], False, color, thick, cv2.LINE_AA)

    def band(self, x, lo, hi, color, alpha=0.25):
        ok = np.isfinite(lo) & np.isfinite(hi)
        if ok.sum() < 2:
            return
        x, lo, hi = np.asarray(x)[ok], np.clip(np.asarray(lo)[ok], *self.ylim), np.clip(np.asarray(hi)[ok], *self.ylim)
        p = np.concatenate([self.px(x, lo), self.px(x[::-1], hi[::-1])])
        ov = self.img.copy()
        cv2.fillPoly(ov, [np.round(p).astype(np.int32)], color, cv2.LINE_AA)
        cv2.addWeighted(ov, alpha, self.img, 1 - alpha, 0, self.img)

    def legend(self, items, x=None, y=None):
        x = self.w - self.R - 150 if x is None else x
        y = self.T + 34 if y is None else y
        for i, (name, col) in enumerate(items):
            yy = y + 16 * i
            cv2.line(self.img, (x, yy - 4), (x + 22, yy - 4), col, 3, cv2.LINE_AA)
            cv2.putText(self.img, name, (x + 28, yy), FONT, 0.4, (30, 30, 30), 1, cv2.LINE_AA)


def colorize(lab, seed=1, bg=255):
    n = int(lab.max())
    lut = np.random.default_rng(seed).integers(70, 250, (n + 1, 3)).astype(np.uint8)
    lut[0] = bg
    img = lut[lab]
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:] |= lab[1:] != lab[:-1]
    img[b & (lab > 0)] = 30
    return img


def tile(img, size, scale=None, label=''):
    """Resize (keep scale if given) and centre on a white size x size canvas."""
    if scale is None:
        scale = size / max(img.shape[:2])
    h, w = int(round(img.shape[0] * scale)), int(round(img.shape[1] * scale))
    r = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 255, np.uint8)
    y0, x0 = (size - h) // 2, (size - w) // 2
    out[max(y0, 0):max(y0, 0) + min(h, size), max(x0, 0):max(x0, 0) + min(w, size)] = \
        r[max(-y0, 0):max(-y0, 0) + min(h, size), max(-x0, 0):max(-x0, 0) + min(w, size)]
    cv2.rectangle(out, (0, 0), (size - 1, size - 1), (200, 200, 200), 1)
    if label:
        cv2.putText(out, label, (8, 22), FONT, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def crop_at(lab, cy, cx, s):
    H, W = lab.shape
    y0 = int(np.clip(cy - s // 2, 0, max(H - s, 0)))
    x0 = int(np.clip(cx - s // 2, 0, max(W - s, 0)))
    return lab[y0:y0 + s, x0:x0 + s]


def zooms(lab, s=512):
    """Two crops: densest small-cell region and around a giant cell."""
    a = np.bincount(lab.ravel())
    a[0] = 0
    labs = np.nonzero(a)[0]
    eqd = 2 * np.sqrt(a[labs] / np.pi)
    small = np.isin(lab, labs[eqd <= np.percentile(eqd, 20)])
    dens = ndimage.uniform_filter(small.astype(np.float32), 151)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    big = labs[np.argsort(eqd)[int(0.97 * (len(eqd) - 1))]]
    by, bx = [v.mean() for v in np.nonzero(lab == big)]
    return crop_at(lab, cy, cx, s), crop_at(lab, by, bx, s)


# ----------------------------------------------------------------------------- figures
def hist_density(x, bins, w=None):
    h, _ = np.histogram(x, bins, weights=w)
    return h / max(h.sum(), 1e-9)


def stats_figure(real, gens, path):
    bins = np.logspace(np.log10(4), np.log10(800), 36)
    bc = np.sqrt(bins[:-1] * bins[1:])
    P = []
    # 1 eqd distribution (by count)
    p = Plot(600, 400, (4, 800), (0, 0.14), 'Equivalent diameter (cell count)', 'eq. diameter [px @4x]',
             'fraction of cells', xlog=True)
    p.axes([5, 10, 20, 50, 100, 200, 500], [0, 0.04, 0.08, 0.12])
    H = np.array([hist_density(g['eqd'], bins) for g in gens])
    p.band(bc, np.percentile(H, 10, 0), np.percentile(H, 90, 0), C_GEN)
    p.line(bc, hist_density(np.concatenate([g['eqd'] for g in gens]), bins), C_GEN, 3)
    for n, st in real.items():
        p.line(bc, hist_density(st['eqd'], bins), C_REAL[n], 2)
    p.legend([(f'real {n}', C_REAL[n]) for n in real] + [('generated (10-90%)', C_GEN)])
    P.append(p.img)
    # 2 eqd distribution (area weighted)
    p = Plot(600, 400, (4, 800), (0, 0.16), 'Equivalent diameter (area-weighted)', 'eq. diameter [px @4x]',
             'fraction of tissue area', xlog=True)
    p.axes([5, 10, 20, 50, 100, 200, 500], [0, 0.04, 0.08, 0.12, 0.16])
    H = np.array([hist_density(g['eqd'], bins, g['area']) for g in gens])
    p.band(bc, np.percentile(H, 10, 0), np.percentile(H, 90, 0), C_GEN)
    p.line(bc, hist_density(np.concatenate([g['eqd'] for g in gens]), bins,
                            np.concatenate([g['area'] for g in gens])), C_GEN, 3)
    for n, st in real.items():
        p.line(bc, hist_density(st['eqd'], bins, st['area']), C_REAL[n], 2)
    P.append(p.img)
    # 3 size vs distance from centre
    xc = 0.5 * (RBINS[:-1] + RBINS[1:])
    xc[-1] = 1.7
    p = Plot(600, 400, (0, 1.8), (0, 160), 'Median eq. diameter vs distance from tissue centre',
             'distance / R_eq(tissue)', 'eq. diameter [px] (median, IQR)')
    p.axes([0, 0.4, 0.8, 1.2, 1.6], [0, 40, 80, 120, 160])
    gall = {k: np.concatenate([g[k] for g in gens]) for k in ('rnorm', 'dnorm', 'eqd')}
    bm = np.array(binned_median(gall['rnorm'], gall['eqd'], RBINS))
    p.band(xc, bm[:, 1], bm[:, 2], C_GEN)
    p.line(xc, bm[:, 0], C_GEN, 3)
    for n, st in real.items():
        p.line(xc, np.array(binned_median(st['rnorm'], st['eqd'], RBINS))[:, 0], C_REAL[n], 2)
    P.append(p.img)
    # 4 size vs depth below outline
    xd = np.sqrt(np.maximum(DBINS[:-1], 0.005) * DBINS[1:])
    p = Plot(600, 400, (0.005, 1.0), (0, 160), 'Median eq. diameter vs depth below tissue outline',
             'depth / R_eq(tissue)', 'eq. diameter [px] (median, IQR)', xlog=True)
    p.axes([0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0], [0, 40, 80, 120, 160])
    bm = np.array(binned_median(gall['dnorm'], gall['eqd'], DBINS))
    p.band(xd, bm[:, 1], bm[:, 2], C_GEN)
    p.line(xd, bm[:, 0], C_GEN, 3)
    for n, st in real.items():
        p.line(xd, np.array(binned_median(st['dnorm'], st['eqd'], DBINS))[:, 0], C_REAL[n], 2)
    P.append(p.img)
    # 5 aspect ratio
    ab = np.linspace(1, 5, 33)
    ac = 0.5 * (ab[:-1] + ab[1:])
    p = Plot(600, 400, (1, 5), (0, 0.2), 'Aspect ratio (2nd moments), cells >= 20 px', 'major / minor axis',
             'fraction of cells')
    p.axes([1, 2, 3, 4, 5], [0, 0.05, 0.1, 0.15, 0.2])
    H = np.array([hist_density(g['aspect'][g['area'] >= 20], ab) for g in gens])
    p.band(ac, np.percentile(H, 10, 0), np.percentile(H, 90, 0), C_GEN)
    p.line(ac, hist_density(np.concatenate([g['aspect'][g['area'] >= 20] for g in gens]), ab), C_GEN, 3)
    for n, st in real.items():
        p.line(ac, hist_density(st['aspect'][st['area'] >= 20], ab), C_REAL[n], 2)
    P.append(p.img)
    # 6 neighbour counts
    nb = np.arange(2.5, 12.5, 1.0)
    ncen = np.arange(3, 12)
    p = Plot(600, 400, (2.5, 11.5), (0, 0.45), 'Neighbour count (interior cells)', 'number of neighbours',
             'fraction of cells')
    p.axes([3, 4, 5, 6, 7, 8, 9, 10, 11], [0, 0.1, 0.2, 0.3, 0.4])

    def degs(g):
        return g['deg'][~g['boundary'] & (g['area'] >= 20)]
    H = np.array([hist_density(degs(g), nb) for g in gens])
    p.band(ncen, np.percentile(H, 10, 0), np.percentile(H, 90, 0), C_GEN)
    p.line(ncen, hist_density(np.concatenate([degs(g) for g in gens]), nb), C_GEN, 3)
    for n, st in real.items():
        p.line(ncen, hist_density(degs(st), nb), C_REAL[n], 2)
    P.append(p.img)
    fig = np.concatenate([np.concatenate(P[:3], 1), np.concatenate(P[3:], 1)], 0)
    cv2.imwrite(path, fig)


def side_by_side(real_labs, gen_labs, path):
    S = 640
    sc = S / 3000.0                                   # same px scale for real (3000) and generated
    top = [tile(colorize(l), S, sc, f'REAL callus {n} (DEV, 4x)') for n, l in real_labs.items()]
    mid = [tile(colorize(l, seed=3), S, sc, f'GENERATED #{i}') for i, l in enumerate(gen_labs[:3])]
    z = []
    rn = list(real_labs)[0]
    for name, lab, seed in ((f'real {rn}', real_labs[rn], 1), ('generated', gen_labs[0], 3)):
        a, b = zooms(lab)
        z += [tile(colorize(a, seed), S * 3 // 4, 0.9375, f'{name}: dense core 512px'),
              tile(colorize(b, seed), S * 3 // 4, 0.9375, f'{name}: giant cells 512px')]
    zrow = np.concatenate(z, 1)
    zrow = np.pad(zrow, ((0, 0), (0, 3 * S - zrow.shape[1]), (0, 0)), constant_values=255)
    cv2.imwrite(path, np.concatenate([np.concatenate(top, 1), np.concatenate(mid, 1), zrow], 0))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['prep', 'stats'])
    ap.add_argument('--n', type=int, default=20)
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--masks', default=None, help='QC existing *.tif masks instead of generating')
    ap.add_argument('--real-frac', type=float, default=0.0)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    os.makedirs(QC_DIR, exist_ok=True)
    if args.mode == 'prep':
        for n in DEV:
            t0 = time.time()
            lab = load_real(n)
            make_fields(n, lab)
            print(f'callus {n}: {lab.shape} {int(lab.max())} cells, {time.time() - t0:.1f}s', flush=True)
        return

    import tissue_gen as tg
    real, real_labs = {}, {}
    for n in DEV:
        lab = load_real(n)
        st = cell_table(lab, real=True)
        st.pop('_tissue')
        real[n] = st
        real_labs[n] = lab
    gens, gen_labs, times = [], [], []
    if args.masks:
        files = sorted(glob.glob(f'{os.path.expanduser(args.masks)}/*.tif'))[:args.n]
        shown = {'procedural': 0, 'real': 0}
        for f in files:
            lab = tifffile.imread(f)
            kind = json.load(open(f[:-4] + '.json')).get('outline', 'procedural')
            if shown[kind] < (2 if kind == 'procedural' else 1):
                shown[kind] += 1
                gen_labs.append(lab)
            st = cell_table(lab)
            st.pop('_tissue')
            gens.append(st)
            times.append(json.load(open(f[:-4] + '.json'))['seconds'])
    else:
        for i in range(args.n):
            rng = np.random.default_rng([args.seed, i])
            params = {'outline': 'real'} if rng.random() < args.real_frac else None
            t0 = time.time()
            lab, used = tg.generate_tissue(rng, (2048, 2048), params)
            times.append(time.time() - t0)
            st = cell_table(lab)
            st.pop('_tissue')
            gens.append(st)
            if len(gen_labs) < 3:
                gen_labs.append(lab)
            print(f'gen {i}: {int(lab.max())} cells {times[-1]:.2f}s {used["timing"]} outline={used["outline"]}', flush=True)
    summ = {f'real_{n}': summarize(st) for n, st in real.items()}
    pooled = {k: np.concatenate([g[k] for g in gens]) for k in gens[0] if isinstance(gens[0][k], np.ndarray)}
    pooled.update(tissue_area=float(np.mean([g['tissue_area'] for g in gens])))
    summ['generated_pooled'] = summarize(pooled)
    summ['generated_pooled']['n_masks'] = len(gens)
    summ['generated_pooled']['cells_per_mask_mean'] = float(np.mean([len(g['eqd']) for g in gens]))
    if times:
        summ['generated_pooled']['sec_per_mask_mean_max'] = [round(float(np.mean(times)), 2), round(float(np.max(times)), 2)]
    for k, v in summ.items():
        print(k, json.dumps(v), flush=True)
    tag = args.tag
    with open(f'{QC_DIR}/tissue_qc_stats{tag}.json', 'w') as f:
        json.dump(summ, f, indent=1)
    stats_figure(real, gens, f'{QC_DIR}/tissue_qc_stats{tag}.png')
    side_by_side(real_labs, gen_labs, f'{QC_DIR}/tissue_side_by_side{tag}.png')
    print('figures written', flush=True)


if __name__ == '__main__':
    main()
