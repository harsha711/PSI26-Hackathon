"""Synthetic DAPI + PolyT images from label masks (team playbook, section 8), in make_crops format.

Preview first (fake images rendered on the SAME masks as real train crops, side by side):
  python render.py --masks crops_callus_ds3/train --calibrate crops_callus_ds3/train \
      --preview figs/render_preview.png --n 4
Generate at scale (each mask re-rendered with fresh random settings, plus flips / 90-degree turns):
  python render.py --masks crops_callus_ds3/train --calibrate crops_callus_ds3/train \
      --n 600 --out synth/realgeom_ds3

Per image, every setting is re-drawn (domain randomization):
  cells  shared structure for both channels: small cells filled with texture, big cells rim-only
         (distance to wall < t) with a dark interior, soft switch at a random diameter cutoff
  DAPI   cell walls (boundaries, blurred; per-cell and per-region gain; gaps in the line) + a weaker
         copy of the cell structure, sparse nuclei (missing with p 0.3-0.7; central in small cells,
         near the wall in big ones), faint haze
  PolyT  the cell structure with its own texture; the nucleus shows as a hole or a spot
  both   bright clumps along walls and a few saturating hotspots (seen in the real train crops)
  tissue bright core / dim periphery, glow around the tissue, debris specks
  optics per-tile vignetting, stitching seams with dark star marks at tile corners, uneven
         illumination, gamma, Gaussian PSF, Poisson shot noise, Gaussian read noise, camera offset
Per-cell work (placing nuclei) touches only that cell's bounding box; everything else is
whole-image array maths. No step loops over full-size images once per cell.

Calibration reads ONLY train crops (checked against split.json) and sets each channel's camera
offset and dynamic range. Every real sample read (calibration crops and source masks) is listed
in synth_manifest.json as calibration_samples, which train.py's guard checks.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

from guard import LeakageError, Split, find_split, sample_of_crop
from seg_metrics import relabel

F32 = np.float32
STAINS = ("dapi", "polyt")


# ------------------------------------------------------------------ helpers
def _field(rng, shape, sigma):
    """Smooth zero-mean, unit-std random field; built at low resolution, then upsampled."""
    f = max(1.0, sigma / 4)
    small = (int(np.ceil(shape[0] / f)) + 2, int(np.ceil(shape[1] / f)) + 2)
    x = ndi.gaussian_filter(rng.standard_normal(small).astype(F32), sigma / f, mode="wrap")
    x = ndi.zoom(x, (shape[0] / small[0], shape[1] / small[1]), order=1)[: shape[0], : shape[1]]
    x = np.pad(x, ((0, shape[0] - x.shape[0]), (0, shape[1] - x.shape[1])), mode="edge")
    return (x - x.mean()) / (x.std() + 1e-6)


def _lognormal(rng, cv, n):
    return np.exp(rng.normal(0, cv, n)).astype(F32)


def _sigmoid(x):
    return 1 / (1 + np.exp(-x))


def check_train_only(folder, sp: Split, what):
    """Every crop in folder must belong to a TRAIN sample; returns the sample names."""
    files = sorted(Path(folder).glob("*_img_masks.tif")) or sorted(Path(folder).glob("*_img.tif"))
    samples = sorted({sample_of_crop(f.name) for f in files})
    bad = [s for s in samples if sp.split_of(s) != "train"]
    if bad:
        raise LeakageError(f"{what} {folder} holds non-train samples {bad}: the renderer may only read TRAIN data")
    if not samples:
        raise SystemExit(f"no crops in {folder}")
    return samples


# ------------------------------------------------------------------ calibration
def calibrate(folder):
    """Camera offset (p1) and dynamic range (p99.5 / p1) per channel, from real train crops."""
    stats = {s: {"p1": [], "ratio": []} for s in STAINS}
    for f in sorted(Path(folder).glob("*_img.tif")):
        img = tifffile.imread(f)
        for c, s in enumerate(STAINS):
            ch = img[c, ::4, ::4].astype(F32)
            ch = ch[ch > 0]                    # exact zeros are padding outside the scanned area
            if ch.size < 1000:
                continue
            p1, p99 = np.percentile(ch, [1, 99.5])
            stats[s]["p1"].append(float(p1))
            stats[s]["ratio"].append(float(p99 / max(p1, 1)))
    # absolute cell-size reference (px at this scale): the fill-vs-rim cutoff is set from it, so a
    # slice of all-small meristem cells is drawn filled, not half rim-only
    from mesh_slice import real_diameters                  # whole cells only (no crop-edge slivers)
    cal = {"d_ref": round(float(np.median(real_diameters(folder))), 1)}
    for s in STAINS:
        p1, r = np.array(stats[s]["p1"]), np.array(stats[s]["ratio"])
        # widen the measured range by 15% on each side: fakes should cover unseen samples too
        lo, hi = p1.min(), p1.max()
        rlo, rhi = r.min(), r.max()
        cal[s] = {"offset": [max(100.0, lo - 0.15 * (hi - lo + 1)), hi + 0.15 * (hi - lo + 1)],
                  "ratio": [max(1.2, rlo - 0.15 * (rhi - rlo)), rhi + 0.15 * (rhi - rlo)],
                  "measured_p1": [round(lo, 1), round(hi, 1)], "measured_ratio": [round(rlo, 2), round(rhi, 2)],
                  "n_crops": int(len(p1))}
    return cal


def measure(img, mask):
    """What Cellpose sees (each channel scaled to its own p1..p99.5): a few appearance stats."""
    lab = relabel(mask)
    bnd = find_boundaries(lab, mode="inner")
    dist = ndi.distance_transform_edt(~bnd)
    area = np.bincount(lab.ravel())
    eqd = 2 * np.sqrt(area / np.pi)
    eqd[0] = 0
    big_cut = np.median(eqd[1:]) if lab.max() else 0
    d = eqd[lab]
    cell = lab > 0
    out = {}
    for c, s in enumerate(STAINS):
        ch = img[c].astype(F32)
        lo, hi = np.percentile(ch, [1, 99.5])
        x = (ch - lo) / max(hi - lo, 1)
        small_in = cell & (d < big_cut) & (dist >= 3)
        big_rim = cell & (d >= big_cut) & (dist < 3) & ~bnd
        big_in = cell & (d >= big_cut) & (dist >= 8)
        out[s] = {"wall": float(x[bnd & cell].mean()), "small_interior": float(x[small_in].mean()),
                  "big_rim": float(x[big_rim].mean()) if big_rim.any() else np.nan,
                  "big_interior": float(x[big_in].mean()) if big_in.any() else np.nan,
                  "cv_in_cells": float(x[cell].std() / max(x[cell].mean(), 1e-6))}
    return out


# ------------------------------------------------------------------ renderer
def draw_params(rng, cal):
    """One random setting per image. cal['d_ref'] = median real TRAIN cell diameter (px) at this scale."""
    scale_ref = cal["d_ref"]
    U, LU = rng.uniform, lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    p = {
        # DAPI walls. Wall strength is solved per image so the wall level, as Cellpose sees it
        # (mean of wall pixels after p1..p99.5 scaling), hits a random target; real train crops
        # span ~0.08-0.46, the target range is wider on purpose.
        "wall_target_dapi": U(0.05, 0.7), "wall_target_polyt": U(0.05, 0.7),
        "wall_width": U(1.2, 4.0), "wall_cv": U(0.1, 0.5), "edge_gain": U(0.5, 1.8),
        "gap_sigma": U(3, 15), "gap_thr": U(0.6, 1.8), "gap_depth": U(0.0, 0.8),
        "region_amp": U(0.05, 0.35), "region_sigma": U(40, 250), "haze_d": U(0.03, 0.2),
        "dapi_fill": U(0.3, 1.0),            # DAPI shares the cell structure (filled small / rim big)
        "clump_density": LU(2e-3, 2e-2), "clump_amp": U(0.5, 3.0), "clump_sigma": U(1.0, 3.5),
        "hot_n": U(0, 6), "hot_amp": U(2.0, 8.0), "hot_sigma": U(3, 10),
        # nuclei
        "p_missing": U(0.3, 0.7), "nuc_frac": U(0.12, 0.3), "nuc_amp": LU(0.3, 2.0), "nuc_cv": U(0.2, 0.5),
        "nuc_polyt": U(0.4, 1.6),
        # PolyT fill vs rim
        "d_cut": scale_ref * LU(0.7, 2.0), "d_soft": U(2, 15), "fill_small": U(0.4, 0.85),
        "fill_cv": U(0.15, 0.5), "rim_t": U(1.5, 6.0), "rim_amp": U(0.6, 1.4), "dark_in": U(0.02, 0.25),
        "tex_amp": U(0.1, 0.4), "tex_sigma": U(4, 25), "gran_amp": U(0.0, 0.3), "gran_sigma": U(1.0, 3.0),
        # faint structureless haze where there are no labelled cells (labels stay background)
        "bg_haze": U(0.0, 0.3), "bg_haze_sigma": U(15, 80),
        # tissue level
        "glow_amp": U(0.0, 0.25), "glow_sigma": U(10, 60), "core_amp": U(0.0, 0.5), "core_sigma": U(80, 300),
        "bg": U(0.01, 0.08), "debris_density": LU(1e-5, 3e-4), "debris_amp": U(0.2, 1.5),
        # optics + camera
        "illum_amp": U(0.05, 0.3), "tile": U(300, 1100), "vignette": U(0.0, 0.3), "seam": U(0.0, 0.35),
        "seam_w": U(0.7, 2.5), "star": U(0.0, 0.5), "psf": U(1.0, 3.0), "gamma": U(0.8, 1.25),
        "photons": LU(30, 3000), "read": U(3, 30),
    }
    for s in STAINS:
        p[f"offset_{s}"] = U(*cal[s]["offset"])
        p[f"ratio_{s}"] = U(*cal[s]["ratio"])
    return p


def _grid(rng, shape, p):
    """Stitching tiles: vignetting inside each tile, dark seams, darker star marks at corners."""
    H, W = shape
    T = p["tile"]
    oy, ox = rng.uniform(0, T, 2)
    yy = (np.arange(H, dtype=F32) + oy) % T
    xx = (np.arange(W, dtype=F32) + ox) % T
    ry, rx = (yy / T - 0.5) * 2, (xx / T - 0.5) * 2                      # -1..1 inside each tile
    vig = 1 - p["vignette"] * 0.5 * (ry[:, None] ** 2 + rx[None, :] ** 2)
    dy = np.minimum(yy, T - yy)[:, None]
    dx = np.minimum(xx, T - xx)[None, :]
    s = p["seam_w"]
    seam = 1 - p["seam"] * np.maximum(np.exp(-0.5 * (dy / s) ** 2), np.exp(-0.5 * (dx / s) ** 2))
    star = 1 - p["star"] * np.exp(-0.5 * (dy ** 2 + dx ** 2) / (4 * s) ** 2)
    return (vig * seam * star).astype(F32)


def render(mask, rng, cal, naive=False):
    """mask (H, W) labels -> (2, H, W) uint16 [dapi, polyt], parameters used.

    naive=True is the ablation renderer: no walls in DAPI, every cell filled (no rim), nuclei
    centred, no wall clumps; optics, noise and camera are unchanged.
    """
    lab = relabel(mask)
    H, W = lab.shape
    n = int(lab.max())
    cell = lab > 0
    area = np.bincount(lab.ravel(), minlength=n + 1)
    eqd = (2 * np.sqrt(area / np.pi)).astype(F32)
    eqd[0] = 0
    scale_ref = float(np.median(eqd[1:])) if n else 30.0
    p = draw_params(rng, cal)

    bnd = find_boundaries(lab, mode="inner")
    dist = ndi.distance_transform_edt(~bnd).astype(F32)                 # inside a cell: distance to its wall
    tissue_edge = find_boundaries(cell, mode="outer") & ~cell            # background touching tissue

    # ---- DAPI walls
    g_wall = _lognormal(rng, p["wall_cv"], n + 1)
    g_wall[0] = p["edge_gain"]
    wall_src = (bnd | tissue_edge).astype(F32) * g_wall[lab]
    wall_src[tissue_edge] = p["edge_gain"]
    walls = ndi.gaussian_filter(wall_src, p["wall_width"]) * (2.5 * p["wall_width"])
    gaps = _sigmoid(4 * (_field(rng, (H, W), p["gap_sigma"]) - p["gap_thr"]))
    walls *= 1 - p["gap_depth"] * gaps
    if naive:
        walls[:] = 0

    # ---- shared cell structure: small cells filled, big cells rim-only with a dark interior
    w_small = _sigmoid((p["d_cut"] - eqd) / p["d_soft"]) if not naive else np.ones(n + 1, F32)
    w_small[0] = 0
    ws = w_small[lab]
    fill = p["fill_small"] + (1 - p["fill_small"]) * rng.uniform(0, 1, n + 1).astype(F32)[lab]
    rim = p["rim_amp"] * np.exp(-dist / p["rim_t"]) + p["dark_in"]
    struct = cell * (ws * fill + (1 - ws) * rim)

    def texture():
        t = np.exp(p["tex_amp"] * _field(rng, (H, W), p["tex_sigma"]))
        if p["gran_amp"] > 0:
            g = ndi.gaussian_filter(rng.standard_normal((H, W)).astype(F32), p["gran_sigma"])
            t *= np.clip(1 + p["gran_amp"] * g / (g.std() + 1e-6), 0.1, None)
        return t

    # bright clumps along walls (both channels) and a few saturating hotspots in the tissue
    clumps = np.zeros((H, W), F32)
    by, bx = np.nonzero(bnd)
    nc = min(rng.poisson(p["clump_density"] * len(by)), len(by)) if not naive else 0
    if nc:
        k = rng.choice(len(by), nc, replace=False)
        clumps[by[k], bx[k]] = p["clump_amp"] * rng.uniform(0.3, 1, nc)
        clumps = ndi.gaussian_filter(clumps, p["clump_sigma"]) * (2 * np.pi * p["clump_sigma"] ** 2)
    hot = np.zeros((H, W), F32)
    cy_, cx_ = np.nonzero(cell[::8, ::8])
    nh = rng.poisson(p["hot_n"]) if len(cy_) else 0
    if nh:
        k = rng.integers(len(cy_), size=nh)
        hot[cy_[k] * 8, cx_[k] * 8] = p["hot_amp"] * rng.uniform(0.5, 1, nh)
        hot = ndi.gaussian_filter(hot, p["hot_sigma"]) * (2 * np.pi * p["hot_sigma"] ** 2)

    dapi = p["dapi_fill"] * struct * texture() * _lognormal(rng, 0.3, n + 1)[lab] + p["haze_d"] * cell

    # ---- nuclei: only inside each cell's bounding box
    nuc = np.zeros((H, W), F32)
    small_ref = np.median(eqd[1:][eqd[1:] < p["d_cut"]]) if (eqd[1:] < p["d_cut"]).any() else scale_ref
    for i, sl in enumerate(ndi.find_objects(lab), start=1):
        if sl is None or rng.random() < p["p_missing"]:
            continue
        r = float(np.clip(p["nuc_frac"] * min(eqd[i], small_ref), 1.5, 40))
        sub = lab[sl] == i
        sd = dist[sl]
        cand = sub & (sd >= 0.8 * r)
        if not cand.any():
            continue
        if naive or eqd[i] < p["d_cut"]:                                 # small cell: near the centre
            cand &= sd >= 0.7 * sd[sub].max()
        else:                                                            # big cell: pressed against the wall
            near = cand & (sd <= 0.8 * r + 2.5)
            cand = near if near.any() else cand
        ys, xs = np.nonzero(cand)
        k = rng.integers(len(ys))
        cy, cx = sl[0].start + ys[k], sl[1].start + xs[k]
        R = int(np.ceil(2.5 * r))
        y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, H), max(cx - R, 0), min(cx + R + 1, W)
        yy, xx = np.mgrid[y0:y1, x0:x1].astype(F32)
        a, b, th = r * rng.uniform(0.8, 1.25), r * rng.uniform(0.8, 1.25), rng.uniform(0, np.pi)
        u = ((yy - cy) * np.cos(th) + (xx - cx) * np.sin(th)) / a
        v = (-(yy - cy) * np.sin(th) + (xx - cx) * np.cos(th)) / b
        blob = np.exp(-0.5 * (u * u + v * v) ** 1.5) * (lab[y0:y1, x0:x1] == i)
        blob *= float(np.exp(rng.normal(0, p["nuc_cv"])))
        nuc[y0:y1, x0:x1] = np.maximum(nuc[y0:y1, x0:x1], blob)
    dapi += p["nuc_amp"] * nuc + clumps + hot

    # ---- PolyT: same structure, its own texture and per-cell brightness
    polyt = struct * texture() * _lognormal(rng, p["fill_cv"], n + 1)[lab]
    polyt *= 1 + (p["nuc_polyt"] - 1) * np.clip(nuc, 0, 1)
    polyt += rng.uniform(0.3, 1.0) * clumps + rng.uniform(0.5, 1.2) * hot

    # ---- tissue level, then optics, per channel
    region = np.exp(p["region_amp"] * _field(rng, (H, W), p["region_sigma"]))
    core = np.exp(p["core_amp"] * _field(rng, (H, W), p["core_sigma"]))
    glow = p["glow_amp"] * ndi.gaussian_filter(cell.astype(F32), p["glow_sigma"])
    debris = np.zeros((H, W), F32)
    nd = rng.poisson(p["debris_density"] * H * W)
    debris[rng.integers(0, H, nd), rng.integers(0, W, nd)] = p["debris_amp"] * rng.uniform(0.3, 1, nd)
    debris = ndi.gaussian_filter(debris, 1.2) * 9
    illum = np.exp(p["illum_amp"] * _field(rng, (H, W), max(H, W) / 2))
    grid = _grid(rng, (H, W), p)
    haze = p["bg_haze"] * np.clip(1 + 0.6 * _field(rng, (H, W), p["bg_haze_sigma"]), 0, None) * ~cell
    wall_px = bnd & cell

    def optics(wc, rc, a, hz, sub=1):
        s_ = (slice(None, None, sub),) * 2
        x = (np.maximum(a * wc[s_] + rc[s_], 0) * region[s_] * core[s_] + glow[s_] + p["bg"] + debris[s_]
             + hz[s_]) * illum[s_] * grid[s_]
        x = ndi.gaussian_filter(x, p["psf"] / sub)
        return np.clip(x / max(float(np.percentile(x[::2, ::2], 99.5)), 1e-6), 0, None) ** p["gamma"]

    def wall_level(x, sub=1):
        lo, hi = np.percentile(x[::2, ::2], [1, 99.5])
        return float(((x[wall_px[::sub, ::sub]] - lo) / max(hi - lo, 1e-6)).mean())

    def solve_wall_gain(wc, rc, target, hz):
        """Bisection (on a half-resolution copy) for the wall gain that hits the target level.
        Below the level with no added wall signal (big-cell rims touch the wall), the gain goes
        negative: a dark wall line between two bright rims."""
        if naive or not wall_px[::2, ::2].any():
            return 0.0
        g = lambda a_: wall_level(optics(wc, rc, a_, hz, 2), 2)
        if g(0.0) > target:
            lo = -float(rc[wall_px].mean() / max(wc[wall_px].mean(), 1e-6))   # wall pixels ~zeroed
            hi = 0.0
            if g(lo) >= target:
                return lo
            for _ in range(10):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if g(mid) < target else (lo, mid)
            return (lo + hi) / 2
        f = lambda la: g(float(np.exp(la)))
        lo, hi = -7.0, 3.5
        if f(hi) <= target:
            return float(np.exp(hi))
        for _ in range(10):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if f(mid) < target else (lo, mid)
        return float(np.exp((lo + hi) / 2))

    out = []
    for s, wc, rc in (("dapi", walls, dapi), ("polyt", 0.5 * walls * cell, polyt)):
        hz = haze * rng.uniform(0.5, 1.5)
        a = solve_wall_gain(wc, rc, p[f"wall_target_{s}"], hz)
        x = optics(wc, rc, a, hz)
        p[f"wall_gain_{s}"], p[f"wall_level_{s}"] = a, wall_level(x) if wall_px.any() else np.nan
        x = rng.poisson(x * p["photons"]).astype(F32) / p["photons"]     # shot noise
        off = p[f"offset_{s}"]
        span = off * (p[f"ratio_{s}"] - 1)                               # p99.5 lands near offset * ratio
        span = min(span, (65535 - off) / 1.5)                            # leave headroom above p99.5
        x = off + x * span + rng.normal(0, p["read"], (H, W))
        out.append(np.clip(x, 0, 65535).astype(np.uint16))
    return np.stack(out), p


# ------------------------------------------------------------------ preview figure
def _show(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x.astype(F32) - lo) / max(hi - lo, 1), 0, 1)


def preview(pairs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries as fb
    cols = ["real DAPI", "fake DAPI", "real PolyT", "fake PolyT", "mask (outlines)"]
    fig, ax = plt.subplots(len(pairs), 5, figsize=(20, 4.1 * len(pairs)))
    ax = np.atleast_2d(ax)
    for r, (name, real, fake, mask) in enumerate(pairs):
        ims = [real[0], fake[0], real[1], fake[1], fb(mask, mode="inner")]
        for c, im in enumerate(ims):
            ax[r, c].imshow(_show(im) if c < 4 else im, cmap="gray", interpolation="lanczos")
            ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
            if r == 0:
                ax[r, c].set_title(cols[c], fontsize=13)
        ax[r, 0].set_ylabel(name, fontsize=10)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=80)
    print(f"preview -> {path}")


def _render_one(job):
    """One synthetic image from one source mask (random 90-degree turn / flip), written to disk."""
    k, m, out, cal, seed, naive = job
    rng = np.random.default_rng([seed, k])
    mask = np.rot90(tifffile.imread(m), rng.integers(4))
    mask = np.ascontiguousarray(mask[:, ::-1] if rng.random() < 0.5 else mask)
    img, p = render(mask, rng, cal, naive=naive)
    stem = f"synth_{k:05d}"
    tifffile.imwrite(out / f"{stem}_img.tif", img, compression="zlib")
    tifffile.imwrite(out / f"{stem}_img_masks.tif", relabel(mask), compression="zlib")
    return {"crop": stem, "mask_from": m.name, **{q: round(float(v), 4) for q, v in p.items()}}


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masks", required=True, help="folder of *_img_masks.tif (TRAIN crops or sliced masks)")
    ap.add_argument("--calibrate", required=True, help="TRAIN crops folder used to set offset/dynamic range")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--out", default=None, help="output folder (make_crops format + synth_manifest.json)")
    ap.add_argument("--preview", default=None, help="PNG: real vs fake on the same train masks")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--mesh-sources", nargs="*", default=[], help="meshes the masks were sliced from, if any")
    ap.add_argument("--naive", action="store_true", help="ablation: no DAPI walls, filled cells, centred nuclei")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--split", default=None)
    a = ap.parse_args()
    if not (a.out or a.preview):
        raise SystemExit("give --out and/or --preview")

    sp = Split(a.split or find_split(a.calibrate))
    cal_samples = check_train_only(a.calibrate, sp, "calibration folder")
    masks = sorted(Path(a.masks).glob("*_img_masks.tif"))
    mask_samples = check_train_only(a.masks, sp, "mask folder") if not a.mesh_sources else []
    cal = calibrate(a.calibrate)
    print("calibration (TRAIN only):", json.dumps(cal))
    rng = np.random.default_rng(a.seed)

    if a.preview:
        # 4 crops spread over samples and cell sizes, rendered on their own masks
        by_sample = {}
        for m in masks:
            by_sample.setdefault(sample_of_crop(m.name), []).append(m)
        pick = []
        while len(pick) < a.n and any(by_sample.values()):
            for s in sorted(by_sample):
                if by_sample[s] and len(pick) < a.n:
                    lst = by_sample[s]
                    pick.append(lst.pop(len(lst) // 2 if len(pick) % 2 else 0))
        pairs, rows = [], []
        for m in pick:
            real = tifffile.imread(str(m).replace("_img_masks.tif", "_img.tif"))
            mask = tifffile.imread(m)
            t = time.time()
            fake, p = render(mask, rng, cal, naive=a.naive)
            dt = time.time() - t
            pairs.append((m.name.replace("_img_masks.tif", ""), real, fake, mask))
            mr, mf = measure(real, mask), measure(fake, mask)
            for s in STAINS:
                rows.append((m.name.replace("_img_masks.tif", ""), s,
                             *(f"{mr[s][k]:.2f}/{mf[s][k]:.2f}" for k in mr[s])))
            print(f"rendered {m.name} {mask.shape} in {dt:.1f}s; wall target/achieved "
                  + "  ".join(f"{s} {p[f'wall_target_{s}']:.2f}/{p[f'wall_level_{s}']:.2f}" for s in STAINS))
        preview(pairs, a.preview)
        print("\nreal/fake appearance (each channel scaled to its p1..p99.5, as Cellpose sees it)")
        print(f"{'crop':32s} {'ch':6s} {'wall':>11s} {'small_in':>11s} {'big_rim':>11s} {'big_in':>11s} {'cv_cells':>11s}")
        for r in rows:
            print(f"{r[0]:32s} {r[1]:6s} " + " ".join(f"{v:>11s}" for v in r[2:]))

    if a.out:
        from concurrent.futures import ProcessPoolExecutor
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        jobs = [(k, masks[k % len(masks)], out, cal, a.seed, a.naive) for k in range(a.n)]
        params = []
        with ProcessPoolExecutor(a.workers) as ex:
            for i, row in enumerate(ex.map(_render_one, jobs), start=1):
                params.append(row)
                if i % 25 == 0:
                    print(f"{i}/{a.n}", flush=True)
        json.dump({"generator": "render.py", "naive": a.naive, "stains": list(STAINS), "n_images": a.n, "seed": a.seed,
                   "calibration_samples": sorted(set(cal_samples) | set(mask_samples)),
                   "mask_sources": {"folder": str(a.masks), "samples": mask_samples},
                   "mesh_sources": a.mesh_sources, "calibration": cal,
                   "created": time.strftime("%Y-%m-%d %H:%M")},
                  open(out / "synth_manifest.json", "w"), indent=1)
        json.dump(params, open(out / "render_params.json", "w"))
        print(f"wrote {a.n} images -> {out}")


if __name__ == "__main__":
    main()
