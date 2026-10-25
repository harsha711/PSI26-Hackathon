"""Calibrated synthetic renderer (v5): appearance sampled from MEASURED real TRAIN cells, not free ranges.

Why: stock Cellpose finds the v4 fakes (render.py) 3-4x easier than real crops: walls too clean and
regular. Here every number comes from the labelled specimens given to --calibrate (and nothing else):

  geometry  half the images: a real calibration mask, randomly rotated, anisotropically scaled (0.8-1.25),
            sheared and elastically warped (smooth field, ~0.1-0.3 cell diameters), cropped to 512-1024 px;
            the other half: mesh slices (--mesh-masks, sized to the same specimens by mesh_slice.py).
            Labels are warped with nearest-neighbour sampling, so image and mask stay exactly aligned.
  per image a real calibration crop is drawn as the reference; blur, noise, illumination, background and
            raw intensity range follow that crop's measurements (realism_stats.measure_image).
  per cell  the (interior, wall contrast, texture cv, broken-wall fraction) vector of BOTH stains is copied
            from a real cell of similar area in the reference crop: the joint distribution is kept, so faint
            walls, bright flat interiors and broken walls appear as often as in the real tissue.
  haze      smooth regions where the image is blurred further (out-of-focus / hazy areas).
  matching  after blur, the wall gain is solved so the image's median cell contrast (per stain) equals the
            reference crop's; then noise is topped up to the reference noise level.
--hard H (0..1) re-weights the per-cell draw towards low-contrast / broken-wall cells and raises haze
(hard-case variant); --cell-weights CSV (crop,label,weight) uses externally chosen cells instead
(failure-targeted variant).

python render_cal.py --calibrate crops_sub/c9 --real-masks crops_sub/c9 --mesh-masks slices/sub_c9 \
    --n 600 --workers 8 --out synth/cal_c9
python render_cal.py --calibrate crops_callus_ds3/train --paired-preview figs/cal_paired.png --n 6
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from scipy.special import ndtri
from skimage.segmentation import find_boundaries

from guard import Split, find_split, sample_of_crop
from realism_stats import STAINS, measure_cells, measure_image, noise_sigma, raw_range
from render import _field, check_train_only
from seg_metrics import relabel

F32 = np.float32
APPEAR = [f"{q}_{s}" for s in STAINS for q in ("interior", "contrast", "ridge", "cv", "gap")]


# ------------------------------------------------------------------ calibration
def calibrate(folder, weights=None):
    """Measure every real crop in folder: per-image references + a per-cell appearance pool."""
    refs = []
    for f in sorted(Path(folder).glob("*_img.tif")):
        m = f.with_name(f.name.replace("_img.tif", "_img_masks.tif"))
        img, mask = tifffile.imread(f), tifffile.imread(m)
        c = measure_cells(img, mask, keep_edge=True)
        crop = f.name.replace("_img.tif", "")
        med_ridge = {s: float(np.nanmedian(c[f"ridge_{s}"])) if np.isfinite(c[f"ridge_{s}"]).any() else 0.0 for s in STAINS}
        for s in STAINS:   # cells too small for a core: their wall step is the band contrast
            c[f"ridge_{s}"] = np.where(np.isfinite(c[f"ridge_{s}"]), c[f"ridge_{s}"], c[f"contrast_{s}"])
        w = np.ones(len(c["label"]))
        if weights is not None:
            w = np.array([weights.get((crop, int(l)), 0.0) for l in c["label"]])
        refs.append({"crop": crop, "img": measure_image(img, mask), "raw": raw_range(img),
                     "cells": {k: np.asarray(c[k], F32) for k in ["area"] + APPEAR}, "w": w,
                     "med_ridge": med_ridge})
    eqd = np.concatenate([2 * np.sqrt(r["cells"]["area"] / np.pi) for r in refs])
    return {"refs": refs, "d_ref": float(np.median(eqd))}


# ------------------------------------------------------------------ geometry
def warp_mask(mask, rng, d_ref):
    """Random rotation, anisotropic scale, shear and smooth elastic warp of a label mask (nearest neighbour)."""
    H, W = mask.shape
    S = int(min(rng.choice([512, 768, 1024]), H, W))
    th = rng.uniform(0, 2 * np.pi)
    sy, sx = np.exp(rng.uniform(np.log(0.8), np.log(1.25), 2))
    sh = rng.uniform(-0.15, 0.15)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    A = R @ np.array([[sy, sh], [0, sx]])
    ys, xs = np.nonzero(mask[::8, ::8])
    cy, cx = (ys[rng.integers(len(ys))] * 8, xs[rng.integers(len(xs))] * 8) if len(ys) else (H / 2, W / 2)
    yy, xx = np.mgrid[0:S, 0:S].astype(F32) - S / 2
    amp, sig = rng.uniform(0.1, 0.3) * d_ref, rng.uniform(1.5, 3) * d_ref
    iy = A[0, 0] * yy + A[0, 1] * xx + cy + amp * _field(rng, (S, S), sig)
    ix = A[1, 0] * yy + A[1, 1] * xx + cx + amp * _field(rng, (S, S), sig)
    out = ndi.map_coordinates(mask, [iy, ix], order=0, mode="constant", cval=0)
    out = relabel(out)
    area = np.bincount(out.ravel())
    small = area < 30
    small[0] = False
    out[small[out]] = 0
    return relabel(out)


# ------------------------------------------------------------------ renderer
def _draw_cells(rng, ref, area, hard, pool_all):
    """For each synthetic cell (by area), copy the appearance vector of a real cell of similar area."""
    pool = ref if len(ref["cells"]["area"]) >= 20 else pool_all
    la_p = np.log(np.maximum(pool["cells"]["area"], 1))
    order = np.argsort(la_p)
    la_s = np.log(np.maximum(area, 1))
    pos = np.searchsorted(la_p[order], la_s)
    w = pool["w"].astype(float).copy()
    if hard > 0:   # low contrast in both stains and broken walls = hard
        c = pool["cells"]
        z = -(c["ridge_dapi"] - np.median(c["ridge_dapi"])) / (np.std(c["ridge_dapi"]) + 1e-6) \
            - (c["ridge_polyt"] - np.median(c["ridge_polyt"])) / (np.std(c["ridge_polyt"]) + 1e-6) \
            + (c["gap_polyt"] - np.median(c["gap_polyt"])) / (np.std(c["gap_polyt"]) + 1e-6)
        w = w * np.exp(hard * np.clip(z, -3, 3))
    idx = np.empty(len(area), int)
    k = 12                                          # among the k real cells nearest in log-area, weighted
    for i, p in enumerate(pos):
        cand = order[max(0, p - k // 2): p + k // 2] if len(order) > k else order
        wc = w[cand]
        idx[i] = cand[rng.choice(len(cand), p=wc / wc.sum())] if wc.sum() > 0 else cand[rng.integers(len(cand))]
    return {q: pool["cells"][q][idx] for q in APPEAR}


def render_cal(mask, rng, cal, hard=0.0):
    """mask (H, W) -> (2, H, W) uint16 [dapi, polyt], params. Uses one random reference crop."""
    lab = relabel(mask).astype(np.int32)
    H, W = lab.shape
    n = int(lab.max())
    refs = cal["refs"]
    ref = refs[rng.integers(len(refs))]
    pool_all = {"cells": {q: np.concatenate([r["cells"][q] for r in refs]) for q in ["area"] + APPEAR},
                "w": np.concatenate([r["w"] for r in refs])}
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(F32)
    app = _draw_cells(rng, ref, area[1:], hard, pool_all)
    cell = lab > 0
    rho = float(rng.uniform(0.85, 0.99))      # v5.1 0.6-0.95: touching cells still less alike than real (nbcorr)
    if n > 1:
        # Spatial coherence (v5.1; v5.0 looked like a patchwork): real brightness varies by region, not cell by
        # cell. The drawn appearance vectors are handed to the cells in the order of a smooth random field
        # (within 4 area bins, so the size match is kept); the set of vectors, i.e. the marginals, is unchanged.
        ys, xs = np.nonzero(cell)
        cnt = np.maximum(area, 1)
        cy = (np.bincount(lab[ys, xs], ys, minlength=n + 1) / cnt)[1:].astype(int)
        cx = (np.bincount(lab[ys, xs], xs, minlength=n + 1) / cnt)[1:].astype(int)
        F = _field(rng, (H, W), rng.uniform(2, 5) * cal["d_ref"])
        key = rho * F[cy, cx] + np.sqrt(1 - rho ** 2) * rng.standard_normal(n)
        bright = app["interior_polyt"] + app["interior_dapi"]
        la = np.log(np.maximum(area[1:], 1))
        bins = np.digitize(la, np.quantile(la, [0.25, 0.5, 0.75]))
        perm = np.arange(n)
        for b in np.unique(bins):
            idx = np.flatnonzero(bins == b)
            perm[idx[np.argsort(key[idx])]] = idx[np.argsort(bright[idx])]
        app = {q: v[perm] for q, v in app.items()}
    bnd = find_boundaries(lab, mode="inner")
    dist = ndi.distance_transform_edt(~bnd).astype(F32)
    # Wall profile (v5.2), measured on the real train crops: brightness is flat for ~4 px inside the
    # hand-drawn outline, then falls slowly (no thin sharp line as in v4): plateau w0, then exp(-(d - w0) / tau)
    w0, tau = float(rng.uniform(2, 5)), float(rng.uniform(3, 8))
    prof = np.where(cell, np.exp(-np.maximum(dist - w0, 0) / tau), 0).astype(F32)
    blur = float(rng.uniform(0.4, 1.6))      # v5 test on callus 9: 0.6-2.5 came out blurrier than real
    haze_amt = float(np.clip(rng.uniform(0, 0.6) + 0.4 * hard, 0, 0.9))
    haze_w = np.clip(_field(rng, (H, W), rng.uniform(60, 200)) * 0.6 + rng.uniform(-1.2, 0.2), 0, 1) * haze_amt
    tex_sigma = lambda: rng.uniform(0.06, 0.2) * cal["d_ref"]     # v5.0 1-4 px = speckle, v5.1 4-13 px = blotches
    shared = _field(rng, (H, W), tex_sigma())
    illum_f = _field(rng, (H, W), max(H, W) / 2)
    # bright clumps along walls + a few hotspots (as in render.py v4; seen in every real train crop)
    blobs = np.zeros((H, W), F32)
    by, bx = np.nonzero(bnd & cell)
    nc = min(rng.poisson(float(np.exp(rng.uniform(np.log(5e-4), np.log(5e-3)))) * len(by)), len(by))
    if nc:
        k_ = rng.choice(len(by), nc, replace=False)
        blobs[by[k_], bx[k_]] = rng.uniform(0.3, 1.5) * rng.uniform(0.3, 1, nc)
        s_ = rng.uniform(2.0, 5.0)
        blobs = ndi.gaussian_filter(blobs, s_) * (2 * np.pi * s_ ** 2)
    cy_, cx_ = np.nonzero(cell[::8, ::8])
    nh = rng.poisson(rng.uniform(0, 6) * H * W / 1e6) if len(cy_) else 0
    if nh:
        hot = np.zeros((H, W), F32)
        k_ = rng.integers(len(cy_), size=nh)
        hot[cy_[k_] * 8, cx_[k_] * 8] = rng.uniform(0.5, 2, nh)
        s_ = rng.uniform(3, 10)
        blobs += ndi.gaussian_filter(hot, s_) * (2 * np.pi * s_ ** 2)
    blob_amp = {"dapi": 1.0, "polyt": float(rng.uniform(0.3, 1.0))}
    mix = float(rng.uniform(0.3, 0.8))
    p = {"ref": ref["crop"], "wall_plateau": round(w0, 2), "wall_tau": round(tau, 2), "blur": round(blur, 2),
         "haze": round(haze_amt, 2), "hard": hard,
         "coherence": round(rho, 2), "own_level": round(mix, 2), "n_clumps": int(nc), "n_hot": int(nh)}

    def lut(v):
        a = np.zeros(n + 1, F32)
        a[1:] = v
        return a[lab]

    def compose(s, k, base_parts=None):
        """Normalised image of stain s with wall gain k (all linear until the final percentile scaling)."""
        if base_parts is None:
            tex = 0.7 * shared + 0.3 * _field(rng, (H, W), tex_sigma())
            cvt = np.clip(0.5 * lut(app[f"cv_{s}"]), 0, 0.25)     # measured cv includes the wall halo
            lev = lut(app[f"interior_{s}"])
            # soften cell-to-cell steps (v5.3 hazy renders showed flat patches): blend with a regional average
            lev = mix * lev + (1 - mix) * ndi.gaussian_filter(lev, cal["d_ref"]) / np.maximum(ndi.gaussian_filter(
                cell.astype(F32), cal["d_ref"]), 1e-3) * cell
            interior = lev * np.clip(1 + cvt * tex, 0, None)
            gapq = ndtri(np.clip(app[f"gap_{s}"], 0.02, 0.98)).astype(F32)       # per-cell threshold
            on = 1 / (1 + np.exp(-4 * (_field(rng, (H, W), rng.uniform(3, 12)) - lut(gapq))))   # broken walls
            r_ = lut(np.maximum(app[f"ridge_{s}"], -0.02))      # deep negative ridges x gain = black outlines
            wall = r_ * prof * np.where(r_ > 0, on, 1)
            bgv = ref["img"][f"bg_{s}"]
            bgv = 0.05 if not np.isfinite(bgv) else bgv
            bgimg = bgv * np.clip(1 + 0.1 * _field(rng, (H, W), rng.uniform(30, 120)), 0, None)   # real bg is smooth
            base = (np.where(cell, interior, bgimg) + blob_amp[s] * blobs).astype(F32)
            base_parts = (base, wall.astype(F32))
        base, wall = base_parts
        # the gain sharpens bright walls only; dark walls keep their measured depth (else black outlines)
        x = ndi.gaussian_filter(base + k * np.maximum(wall, 0) + min(k, 1.0) * np.minimum(wall, 0), blur)
        x = (1 - haze_w) * x + haze_w * (ndi.gaussian_filter(x, 3 * blur + 2) + 0.15 * haze_amt)
        x = x * np.exp(np.clip(ref["img"][f"illum_{s}"], 0, 0.5) * illum_f)
        lo, hi = np.percentile(x[::2, ::2], [1, 99])
        return (x - lo) / max(float(hi - lo), 1e-6), base_parts

    near, core = cell & (dist <= 3), cell & (dist >= 6)
    c_core = np.bincount(lab[core], minlength=n + 1)
    c_near = np.maximum(np.bincount(lab[near], minlength=n + 1), 1)

    def med_contrast(x):
        """Median ridge (0-3 px mean - core mean) over cells with a core: realism_stats' ridge_<stain>."""
        ok = c_core[1:] >= 5
        if n == 0 or not ok.any():
            return 0.0
        r = np.bincount(lab[near], x[near], minlength=n + 1) / c_near \
            - np.bincount(lab[core], x[core], minlength=n + 1) / np.maximum(c_core, 1)
        return float(np.median(r[1:][ok]))

    out = []
    for c, s in enumerate(STAINS):
        target = ref["med_ridge"][s]
        x0, parts = compose(s, 0.0)
        x1, _ = compose(s, 1.0, parts)
        c0, c1 = med_contrast(x0), med_contrast(x1)
        # k < 0 flips the copied wall sign: small dense cells (mesh slices) already read darker at the
        # wall than the target from blur alone
        k = float(np.clip((target - c0) / (c1 - c0), -4, 10)) if abs(c1 - c0) > 1e-4 else 1.0
        x, _ = compose(s, k, parts)
        k2 = k
        ck = med_contrast(x)
        if abs(c1 - c0) > 1e-4 and abs(ck - target) > 0.01:      # one refinement step (percentiles moved)
            k2 = float(np.clip(k + (target - ck) / (c1 - c0), -4, 10))
            x, _ = compose(s, k2, parts)
        e0 = noise_sigma(x)
        add = np.sqrt(max(ref["img"][f"noise_{s}"] ** 2 - e0 ** 2, 0))
        x = x + rng.normal(0, add, x.shape).astype(F32)
        lo, hi = ref["raw"][c]
        raw = lo + x * (hi - lo)
        out.append(np.clip(raw, 0, 65535).astype(np.uint16))
        p.update({f"wall_gain_{s}": round(k2, 3), f"ridge_target_{s}": round(target, 4),
                  f"ridge_got_{s}": round(med_contrast(x), 4), f"noise_add_{s}": round(float(add), 4)})
    return np.stack(out), p


# ------------------------------------------------------------------ batch
def _render_one(job):
    k, src, kind, out, cal, seed, hard = job
    rng = np.random.default_rng([seed, k])
    mask = tifffile.imread(src)
    if kind == "real":
        mask = warp_mask(mask, rng, cal["d_ref"])
    else:
        mask = np.rot90(mask, rng.integers(4))
        mask = np.ascontiguousarray(mask[:, ::-1] if rng.random() < 0.5 else mask)
    if mask.max() < 5:
        return None
    img, p = render_cal(mask, rng, cal, hard)
    stem = f"synth_{k:05d}"
    tifffile.imwrite(out / f"{stem}_img.tif", img, compression="zlib")
    tifffile.imwrite(out / f"{stem}_img_masks.tif", relabel(mask), compression="zlib")
    return {"crop": stem, "mask_from": Path(src).name, "kind": kind, **p}


def paired_preview(cal_folder, cal, path, n, seed):
    """Real crop | v4 render (render.py) | v5 render (this file), all on the SAME real mask, both stains."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import render as v4
    cal4 = v4.calibrate(cal_folder)
    rng = np.random.default_rng(seed)
    files = sorted(Path(cal_folder).glob("*_img_masks.tif"))
    pick = [files[i] for i in rng.choice(len(files), min(n, len(files)), replace=False)]
    fig, ax = plt.subplots(len(pick), 6, figsize=(24, 4.2 * len(pick)))
    ax = np.atleast_2d(ax)
    cols = ["real DAPI", "real PolyT", "v4 (old) DAPI", "v4 (old) PolyT", "v5 (calibrated) DAPI", "v5 (calibrated) PolyT"]
    for r, m in enumerate(pick):
        mask = tifffile.imread(m)
        real = tifffile.imread(str(m).replace("_img_masks.tif", "_img.tif"))
        old, _ = v4.render(mask, rng, cal4)
        new, _ = render_cal(mask, rng, cal)
        for c, im in enumerate([real[0], real[1], old[0], old[1], new[0], new[1]]):
            lo, hi = np.percentile(im, [1, 99])
            ax[r, c].imshow(np.clip((im.astype(F32) - lo) / max(hi - lo, 1), 0, 1), cmap="gray")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=14)
        ax[r, 0].set_ylabel(m.name.replace("_img_masks.tif", ""), fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=70)
    print(f"paired preview -> {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calibrate", required=True, help="TRAIN crops (only the labelled specimens of this experiment)")
    ap.add_argument("--real-masks", default=None, help="TRAIN crops whose masks are warped into new geometry")
    ap.add_argument("--mesh-masks", default=None, help="folder of mesh-slice *_img_masks.tif")
    ap.add_argument("--mesh-frac", type=float, default=0.5)
    ap.add_argument("--mesh-sources", nargs="*", default=[])
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--hard", type=float, default=0.0)
    ap.add_argument("--cell-weights", default=None, help="CSV crop,label,weight for the per-cell draw")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default=None)
    ap.add_argument("--paired-preview", default=None)
    a = ap.parse_args()

    sp = Split(find_split(a.calibrate))
    cal_samples = check_train_only(a.calibrate, sp, "calibration folder")
    real_samples = check_train_only(a.real_masks, sp, "real-mask folder") if a.real_masks else []
    weights = None
    if a.cell_weights:
        import pandas as pd
        d = pd.read_csv(a.cell_weights)
        bad = sorted({sample_of_crop(c + "_img.tif") for c in d["crop"]} - set(cal_samples))
        if bad:
            raise SystemExit(f"--cell-weights names crops outside the calibration specimens: {bad}")
        weights = {(r.crop, int(r.label)): float(r.weight) for r in d.itertuples()}
    t = time.time()
    cal = calibrate(a.calibrate, weights)
    print(f"calibrated on {len(cal['refs'])} crops of {cal_samples} in {time.time() - t:.0f}s; d_ref {cal['d_ref']:.1f} px")
    if a.paired_preview:
        paired_preview(a.calibrate, cal, a.paired_preview, 6 if a.n > 6 else a.n, a.seed)
    if not a.out:
        return
    from concurrent.futures import ProcessPoolExecutor
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    real = sorted(Path(a.real_masks).glob("*_img_masks.tif")) if a.real_masks else []
    mesh = sorted(Path(a.mesh_masks).glob("*_img_masks.tif")) if a.mesh_masks else []
    frac = a.mesh_frac if (real and mesh) else (1.0 if mesh else 0.0)
    rng = np.random.default_rng(a.seed)
    jobs = []
    for k in range(a.n):
        kind = "mesh" if rng.random() < frac else "real"
        src = (mesh if kind == "mesh" else real)[rng.integers(len(mesh if kind == "mesh" else real))]
        jobs.append((k, src, kind, out, cal, a.seed, a.hard))
    params = []
    with ProcessPoolExecutor(a.workers) as ex:
        for i, row in enumerate(ex.map(_render_one, jobs, chunksize=4), start=1):
            if row:
                params.append(row)
            if i % 100 == 0:
                print(f"{i}/{a.n}", flush=True)
    json.dump({"generator": "render_cal.py (v5, calibrated)", "n_images": len(params), "seed": a.seed, "hard": a.hard,
               "calibration_samples": sorted(set(cal_samples) | set(real_samples)),
               "calibration_folder": a.calibrate, "real_masks": a.real_masks, "mesh_masks": a.mesh_masks,
               "mesh_frac": frac, "mesh_sources": a.mesh_sources, "cell_weights": a.cell_weights,
               "d_ref": cal["d_ref"], "created": time.strftime("%Y-%m-%d %H:%M")},
              open(out / "synth_manifest.json", "w"), indent=1)
    json.dump(params, open(out / "render_params.json", "w"))
    print(f"wrote {len(params)} images -> {out} in {(time.time() - t) / 60:.1f} min")


if __name__ == "__main__":
    main()
