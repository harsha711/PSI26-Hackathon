"""Bonus track, step 1: per-section cache for serial-section alignment (plan: BONUS_ALIGN_PLAN.md, v3).

For each section of align-1 / align-2 this writes one npz with
  disp      uint8  cell-wall image at ~1.7 um/px, percentile-stretched inside tissue (display and evaluation only)
  tissue    bool   tissue mask at the display level (mask > 0, closed and hole-filled)
  labels_d  int32  cell labels at the display level (nearest sampling), for evaluation
  f_tissue, f_sdt, f_size, f_dens   float32 registration fields at ~6.8 um/px (display / 4), smoothed ~1 cell
  valid     bool   field-level mask of pixels inside the canvas (and away from it, for align-2 edge handling)
  cells     float64 (n, 7): label, area_um2, cy_um, cx_um, cov_yy, cov_xx, cov_yx (um^2), from the full-resolution mask
  meta      json   shape, um/px at each level, edge-touch flags, tissue area, cell count, median cell area
Coordinates: x = column, y = row, in um from the top-left corner of each section's own canvas.
Reads one section at a time (peak ~1.5 GB for the largest align-1 section).

Usage: python -I align_cache.py OUT_DIR [--sample align-1|align-2|all] [--only N] [--shard i/n]
"""
import sys, os, re, glob, json, time, argparse
import numpy as np
import tifffile
from scipy import ndimage as ndi
import cv2

ROOT = "/srv/hackathon-data/_bonus"
UM_PER_PX = {"align-1": 0.2125, "align-2": 0.346}   # from the TIFF XResolution tags (4.706 and 2.891 px/um)
DISP_FACTOR = {"align-1": 8, "align-2": 5}           # -> 1.70 and 1.73 um/px
FIELD_FACTOR = 4                                     # display -> field level, ~6.8-6.9 um/px


def sections(sample):
    out = []
    for p in glob.glob(f"{ROOT}/images/{sample}_*_cellwall.tif"):
        k = int(re.search(rf"{sample}_(\d+)_cellwall", p)[1])
        out.append((k, p, f"{ROOT}/masks/{sample}_{k}_masks.tif"))
    return sorted(out)


def block_mean(a, f):
    h, w = (a.shape[0] // f) * f, (a.shape[1] // f) * f
    return a[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3), dtype=np.float32)


def cell_table(m, um):
    """Per-cell area, centroid and second moments from the full-resolution mask, without full-size coordinate grids."""
    W = m.shape[1]
    idx = np.flatnonzero(m)
    lab = m.ravel()[idx].astype(np.int64)
    r = (idx // W).astype(np.float64)
    c = (idx % W).astype(np.float64)
    del idx
    n = int(lab.max()) + 1
    cnt = np.bincount(lab, minlength=n).astype(np.float64)
    sr, sc = np.bincount(lab, r, n), np.bincount(lab, c, n)
    srr, scc, src = np.bincount(lab, r * r, n), np.bincount(lab, c * c, n), np.bincount(lab, r * c, n)
    del lab, r, c
    ok = cnt > 0
    ok[0] = False
    L = np.nonzero(ok)[0]
    k = cnt[L]
    my, mx = sr[L] / k, sc[L] / k
    vyy, vxx, vyx = srr[L] / k - my ** 2, scc[L] / k - mx ** 2, src[L] / k - my * mx
    return np.column_stack([L, k * um * um, my * um, mx * um, vyy * um * um, vxx * um * um, vyx * um * um])


def process(sample, k, ip, mp, out_dir):
    t0 = time.time()
    um = UM_PER_PX[sample]
    f = DISP_FACTOR[sample]
    im = tifffile.imread(ip)
    m = tifffile.imread(mp)
    assert im.shape == m.shape and im.ndim == 2, (im.shape, m.shape)
    edge = {"top": bool(m[0].any()), "bottom": bool(m[-1].any()), "left": bool(m[:, 0].any()), "right": bool(m[:, -1].any())}
    cells = cell_table(m, um)

    # display level
    tis_frac = block_mean((m > 0).astype(np.uint8), f)
    labels_d = m[f // 2::f, f // 2::f][: tis_frac.shape[0], : tis_frac.shape[1]].astype(np.int32)
    del m
    img = block_mean(im, f)
    del im
    tissue = tis_frac > 0.5
    tissue = ndi.binary_closing(tissue, structure=np.ones((5, 5)), iterations=1)
    tissue = ndi.binary_fill_holes(tissue)
    lo, hi = np.percentile(img[tissue], [1, 99.5]) if tissue.any() else (0, 1)
    disp = np.clip((img - lo) / max(hi - lo, 1e-6) * 255, 0, 255).astype(np.uint8)

    # cell-size field: each display pixel takes the area of the cell under it, then smoothed log-area inside tissue
    area_lut = np.zeros(int(cells[:, 0].max()) + 1 if len(cells) else 1, np.float32)
    area_lut[cells[:, 0].astype(np.int64)] = cells[:, 1]
    a = area_lut[np.clip(labels_d, 0, len(area_lut) - 1)]
    has = a > 0
    loga = np.where(has, np.log(np.maximum(a, 1)), 0).astype(np.float32)
    # cell density: centroid counts per display pixel
    dens = np.zeros(disp.shape, np.float32)
    cy = np.clip((cells[:, 2] / (um * f)).astype(int), 0, disp.shape[0] - 1)
    cx = np.clip((cells[:, 3] / (um * f)).astype(int), 0, disp.shape[1] - 1)
    np.add.at(dens, (cy, cx), 1)

    # field level (~6.8 um/px): area-average, then Gaussian ~1 cell (~9 um -> ~1.3 px; use sigma 1.5)
    F = FIELD_FACTOR
    def down(x):
        return cv2.resize(x, (x.shape[1] // F, x.shape[0] // F), interpolation=cv2.INTER_AREA)
    t_f = down(tissue.astype(np.float32))
    s = 1.5
    f_tissue = cv2.GaussianBlur(t_f, (0, 0), s)
    num = cv2.GaussianBlur(down(loga), (0, 0), s)
    den = cv2.GaussianBlur(down(has.astype(np.float32)), (0, 0), s)
    f_size = np.where(den > 0.2, num / np.maximum(den, 1e-6), 0).astype(np.float32)
    if (t_f > 0.5).any():
        f_size = np.where(t_f > 0.5, f_size - np.median(f_size[t_f > 0.5]), 0).astype(np.float32)
    f_dens = cv2.GaussianBlur(down(dens) * F * F, (0, 0), s)
    tb = t_f > 0.5
    sdt = ndi.distance_transform_edt(tb) - ndi.distance_transform_edt(~tb)
    f_sdt = np.clip(sdt, -30, 30).astype(np.float32)   # field px; +-30 px = ~200 um
    # valid: inside canvas; for edge-touching sections exclude a band at the touched canvas edges
    valid = np.ones(t_f.shape, bool)
    band = 4
    if edge["top"]: valid[:band] = False
    if edge["bottom"]: valid[-band:] = False
    if edge["left"]: valid[:, :band] = False
    if edge["right"]: valid[:, -band:] = False

    meta = {
        "sample": sample, "section": k, "shape_full": [int(tis_frac.shape[0] * f), int(tis_frac.shape[1] * f)],
        "um_full": um, "um_disp": um * f, "um_field": um * f * F, "disp_factor": f, "field_factor": F,
        "edge_touch": edge, "n_cells": int(len(cells)),
        "tissue_area_mm2": float(tissue.sum() * (um * f) ** 2 / 1e6),
        "median_cell_area_um2": float(np.median(cells[:, 1])) if len(cells) else None,
        "intensity_lo_hi": [float(lo), float(hi)], "seconds": None,
    }
    meta["seconds"] = round(time.time() - t0, 1)
    tmp = f"{out_dir}/.{sample}_{k:03d}.tmp.npz"
    np.savez_compressed(tmp, disp=disp, tissue=tissue, labels_d=labels_d, f_tissue=f_tissue, f_sdt=f_sdt,
                        f_size=f_size, f_dens=f_dens, valid=valid, cells=cells, meta=json.dumps(meta))
    os.replace(tmp, f"{out_dir}/{sample}_{k:03d}.npz")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--sample", default="all")
    ap.add_argument("--only", type=int, default=None)
    ap.add_argument("--shard", default="0/1", help="i/n: process every n-th section starting at i")
    a = ap.parse_args()
    si, sn = map(int, a.shard.split("/"))
    os.makedirs(a.out_dir, exist_ok=True)
    samples = ["align-2", "align-1"] if a.sample == "all" else [a.sample]
    for s in samples:
        for j, (k, ip, mp) in enumerate(sections(s)):
            if j % sn != si:
                continue
            if a.only is not None and k != a.only:
                continue
            if os.path.exists(f"{a.out_dir}/{s}_{k:03d}.npz"):
                continue
            meta = process(s, k, ip, mp, a.out_dir)
            print(f"{s} {k:3d} cells {meta['n_cells']:6d} tissue {meta['tissue_area_mm2']:.3f} mm2 "
                  f"median cell {meta['median_cell_area_um2']:.1f} um2 edge {''.join(e[0] for e, v in meta['edge_touch'].items() if v) or '-'} "
                  f"{meta['seconds']} s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
