"""Appearance + geometry statistics of image/mask crops, to calibrate and to judge synthetic realism.

python realism_stats.py --sets real=crops_callus_ds3/train old=synth/mesh_plant_ds3 new=synth/cal_c934 \
    --ref real --max-images 150 --out runs_realism/stats

Everything is measured the way Cellpose sees it: each channel scaled to its own 1st..99th percentile
(Cellpose's default normalisation). Per cell (cells cut by the crop edge are left out):
  area, eqd (px at this scale), eccentricity, solidity, neighbours (another cell within 2 px)
  per stain: interior mean (>= 3 px from the cell's outline), band mean (< 2 px), contrast = band - interior,
  ridge = mean within 3 px of the outline - mean beyond 6 px (cells with a core; the broad real wall profile),
  texture cv (interior std / mean), gap = fraction of the band darker than the interior (broken / invisible wall)
Per image: coverage, cells per Mpx, touch1 / touch3 (fraction of outline pixels with another cell within 1 / 3 px:
the boundary convention), and per stain: background level (> 10 px from any cell), noise (Immerkaer),
sharpness (high-pass / band-pass energy inside tissue), illumination (cv of a 64 px blur over the tissue),
nbcorr (correlation of mean brightness between touching cells: regional vs cell-by-cell variation).
Writes <out>_cells.csv, <out>_images.csv and <out>_summary.md: medians per set and the distance of each
set to --ref (Wasserstein-1 divided by the ref's IQR; 0 = same distribution).
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries

from seg_metrics import relabel

F32 = np.float32
STAINS = ("dapi", "polyt")
CELL_FEATS = ["area", "eqd", "ecc", "solidity", "neighbours"] + [f"{q}_{s}" for s in STAINS
                                                                   for q in ("interior", "band", "contrast", "ridge", "cv", "gap")]
IMG_FEATS = ["coverage", "cells_per_mpx", "touch1", "touch3"] + [f"{q}_{s}" for s in STAINS
                                                                 for q in ("bg", "noise", "sharp", "illum", "nbcorr")]


def norm(ch):
    lo, hi = np.percentile(ch[::2, ::2], [1, 99])
    return (ch.astype(F32) - lo) / max(float(hi - lo), 1e-6)


def noise_sigma(x):
    """Immerkaer (1996) fast noise estimate."""
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], F32)
    r = ndi.convolve(x, k)[1:-1, 1:-1]
    return float(np.sqrt(np.pi / 2) * np.abs(r).mean() / 6)


def near_other(lab, r):
    """Pixels of a cell with a DIFFERENT cell within r px (square neighbourhood)."""
    big = np.iinfo(np.int32).max
    l32 = lab.astype(np.int32)
    mx = ndi.maximum_filter(l32, 2 * r + 1)
    mn = ndi.minimum_filter(np.where(l32 > 0, l32, big), 2 * r + 1)
    return (l32 > 0) & (((mx > 0) & (mx != l32)) | ((mn < big) & (mn != l32)))


def neighbour_counts(lab, r=2):
    n = int(lab.max())
    a, b = neighbour_pairs(lab, r)
    if not len(a):
        return np.zeros(n + 1, int)
    return np.bincount(np.concatenate([a, b]), minlength=n + 1)


def neighbour_pairs(lab, r=2):
    """Unique (a, b) label pairs of different cells within r px."""
    n = int(lab.max())
    H, W = lab.shape
    keys = []
    for dy in range(0, r + 1):
        for dx in range(-r, r + 1):
            if (dy, dx) <= (0, 0):
                continue
            a = lab[0:H - dy, max(0, -dx):W - max(0, dx)]
            b = lab[dy:H, max(0, dx):W - max(0, -dx)]
            m = (a > 0) & (b > 0) & (a != b)
            lo, hi = np.minimum(a[m], b[m]).astype(np.int64), np.maximum(a[m], b[m]).astype(np.int64)
            keys.append(lo * (n + 1) + hi)
    if not keys or not sum(len(k) for k in keys):
        return np.zeros(0, int), np.zeros(0, int)
    u = np.unique(np.concatenate(keys))
    return u // (n + 1), u % (n + 1)


def measure_cells(img, mask, keep_edge=False):
    """Per-cell rows (dict of arrays, one entry per kept cell) for a (2, H, W) image and its mask."""
    lab = relabel(mask).astype(np.int32)
    n = int(lab.max())
    if n == 0:
        return {k: np.zeros(0) for k in CELL_FEATS + ["label"]}
    bnd = find_boundaries(lab, mode="inner")
    dist = ndi.distance_transform_edt(~bnd)
    cell = lab > 0
    inner, band = cell & (dist >= 3), cell & (dist < 2)
    cnt_all = np.bincount(lab.ravel(), minlength=n + 1).astype(float)
    cnt_in = np.bincount(lab[inner], minlength=n + 1).astype(float)
    cnt_band = np.bincount(lab[band], minlength=n + 1).astype(float)
    use_all = cnt_in < 5                                     # tiny cells: interior = whole cell
    out = {"label": np.arange(n + 1), "area": cnt_all, "eqd": 2 * np.sqrt(cnt_all / np.pi)}
    t = regionprops_table(lab, properties=("label", "eccentricity", "solidity"))
    for k_, k in (("ecc", "eccentricity"), ("solidity", "solidity")):
        v = np.full(n + 1, np.nan)
        v[t["label"]] = t[k]
        out[k_] = v
    out["neighbours"] = neighbour_counts(lab).astype(float)
    for c, s in enumerate(STAINS):
        x = norm(img[c])
        si = np.bincount(lab[inner], x[inner], minlength=n + 1)
        sq = np.bincount(lab[inner], x[inner] ** 2, minlength=n + 1)
        sa = np.bincount(lab.ravel(), x.ravel(), minlength=n + 1)
        qa = np.bincount(lab.ravel(), x.ravel() ** 2, minlength=n + 1)
        m_in = np.where(use_all, sa / np.maximum(cnt_all, 1), si / np.maximum(cnt_in, 1))
        v_in = np.where(use_all, qa / np.maximum(cnt_all, 1), sq / np.maximum(cnt_in, 1)) - m_in ** 2
        m_band = np.bincount(lab[band], x[band], minlength=n + 1) / np.maximum(cnt_band, 1)
        dark = np.bincount(lab[band], (x[band] < m_in[lab[band]]).astype(float), minlength=n + 1)
        out[f"interior_{s}"] = m_in
        out[f"band_{s}"] = m_band
        out[f"contrast_{s}"] = m_band - m_in
        # ridge: real walls are broad (flat ~4 px from the hand-drawn outline, then a slow fall), so compare
        # the outer 0-3 px with the core beyond 6 px (NaN for cells too small to have a core)
        near, core = cell & (dist <= 3), cell & (dist >= 6)
        c_core = np.bincount(lab[core], minlength=n + 1)
        m_near = np.bincount(lab[near], x[near], minlength=n + 1) / np.maximum(np.bincount(lab[near], minlength=n + 1), 1)
        m_core = np.bincount(lab[core], x[core], minlength=n + 1) / np.maximum(c_core, 1)
        out[f"ridge_{s}"] = np.where(c_core >= 5, m_near - m_core, np.nan)
        out[f"cv_{s}"] = np.sqrt(np.maximum(v_in, 0)) / np.maximum(np.abs(m_in), 1e-3)
        out[f"gap_{s}"] = dark / np.maximum(cnt_band, 1)
    keep = cnt_all >= 30
    keep[0] = False
    if not keep_edge:
        edge = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
        keep[edge] = False
    return {k: np.asarray(v)[keep] for k, v in out.items()}


def measure_image(img, mask):
    lab = relabel(mask).astype(np.int32)
    cell = lab > 0
    bnd = find_boundaries(lab, mode="inner") & cell
    out = {"coverage": float(cell.mean()), "cells_per_mpx": float(lab.max() / lab.size * 1e6)}
    nb = bnd.sum()
    out["touch1"] = float((near_other(lab, 1) & bnd).sum() / max(nb, 1))
    out["touch3"] = float((near_other(lab, 3) & bnd).sum() / max(nb, 1))
    far = ndi.distance_transform_edt(~cell) > 10
    tissue = ndi.binary_dilation(cell, iterations=3)
    pa, pb = neighbour_pairs(lab)
    cnt = np.bincount(lab.ravel(), minlength=lab.max() + 1)
    for c, s in enumerate(STAINS):
        x = norm(img[c])
        mean = np.bincount(lab.ravel(), x.ravel(), minlength=lab.max() + 1) / np.maximum(cnt, 1)
        # do touching cells look alike? (real tissue: brightness varies by region, not cell by cell)
        out[f"nbcorr_{s}"] = float(np.corrcoef(mean[pa], mean[pb])[0, 1]) if len(pa) > 10 else np.nan
        g1, g3 = ndi.gaussian_filter(x, 1), ndi.gaussian_filter(x, 3)
        out[f"bg_{s}"] = float(x[far].mean()) if far.sum() > 500 else np.nan
        out[f"noise_{s}"] = noise_sigma(x)
        out[f"sharp_{s}"] = float((x - g1)[tissue].std() / max((g1 - g3)[tissue].std(), 1e-6))
        lf = ndi.gaussian_filter(x, 64)[tissue]
        out[f"illum_{s}"] = float(lf.std() / max(abs(lf.mean()), 1e-3))
    return out


def raw_range(img):
    return [[float(v) for v in np.percentile(img[c, ::2, ::2], [1, 99])] for c in range(len(STAINS))]


def pairs_in(folder, max_images, seed=0):
    files = sorted(Path(folder).glob("*_img.tif"))
    files = [f for f in files if f.with_name(f.name.replace("_img.tif", "_img_masks.tif")).exists()]
    if max_images and len(files) > max_images:
        files = [files[i] for i in sorted(np.random.default_rng(seed).choice(len(files), max_images, replace=False))]
    return [(f, f.with_name(f.name.replace("_img.tif", "_img_masks.tif"))) for f in files]


def measure_set(name, folder, max_images=0):
    import pandas as pd
    cells, imgs = [], []
    for f, m in pairs_in(folder, max_images):
        img, mask = tifffile.imread(f), tifffile.imread(m)
        c = measure_cells(img, mask)
        d = pd.DataFrame(c)
        d.insert(0, "crop", f.name.replace("_img.tif", ""))
        d.insert(0, "set", name)
        cells.append(d)
        imgs.append({"set": name, "crop": f.name.replace("_img.tif", ""), **measure_image(img, mask)})
    return pd.concat(cells, ignore_index=True), pd.DataFrame(imgs)


def w1(a, b):
    """Wasserstein-1 between two samples (quantile form)."""
    a, b = np.sort(a[np.isfinite(a)]), np.sort(b[np.isfinite(b)])
    if len(a) < 3 or len(b) < 3:
        return np.nan
    q = np.linspace(0, 1, 201)
    return float(np.abs(np.quantile(a, q) - np.quantile(b, q)).mean())


def summary(cells, imgs, ref):
    lines = []
    for title, df, feats in (("Per cell", cells, CELL_FEATS), ("Per image", imgs, IMG_FEATS)):
        sets = list(dict.fromkeys(df["set"]))
        r = df[df["set"] == ref]
        lines += [f"### {title}: median per set (distance to `{ref}` = W1 / IQR of `{ref}`)", "",
                  "| feature | " + " | ".join(sets) + " |", "|---|" + "---|" * len(sets)]
        dist_tot = {s: [] for s in sets}
        for f in feats:
            iqr = np.subtract(*np.nanpercentile(r[f], [75, 25])) if len(r) else np.nan
            row = []
            for s in sets:
                v = df.loc[df["set"] == s, f].to_numpy(float)
                med = np.nanmedian(v) if np.isfinite(v).any() else np.nan
                if s == ref:
                    row.append(f"{med:.3g}")
                else:
                    d = w1(v, r[f].to_numpy(float)) / iqr if iqr and np.isfinite(iqr) and iqr > 0 else np.nan
                    dist_tot[s].append(d)
                    row.append(f"{med:.3g} ({d:.2f})")
            lines.append(f"| {f} | " + " | ".join(row) + " |")
        lines.append("| **mean distance** | " + " | ".join(
            "" if s == ref else f"**{np.nanmean(dist_tot[s]):.2f}**" for s in sets) + " |")
        lines += ["", f"n: " + ", ".join(f"{s} {int((df['set'] == s).sum())}" for s in sets), ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sets", nargs="+", required=True, help="name=folder ...")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--max-images", type=int, default=150)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import pandas as pd
    cs, ims = [], []
    for spec in a.sets:
        name, folder = spec.split("=", 1)
        c, i = measure_set(name, folder, a.max_images)
        cs.append(c)
        ims.append(i)
        print(f"{name}: {len(i)} images, {len(c)} cells", flush=True)
    cells, imgs = pd.concat(cs, ignore_index=True), pd.concat(ims, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cells.to_csv(f"{a.out}_cells.csv", index=False)
    imgs.to_csv(f"{a.out}_images.csv", index=False)
    md = summary(cells, imgs, a.ref)
    Path(f"{a.out}_summary.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
