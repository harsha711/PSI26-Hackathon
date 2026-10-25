"""Image helpers shared by the live server and the recorded-asset exporter (web/scripts/export_assets.py).

One place decides how a stain is stretched for display, how outlines are drawn and which colour each cell gets, so
a live response and a recorded file of the same data look identical.
"""
import base64
import colorsys
import io as _io

import imageio.v3 as iio
import numpy as np
from skimage.morphology import dilation, disk
from skimage.segmentation import find_boundaries

UM_PER_PX_NATIVE = 0.108                      # assumed MERSCOPE pixel size (AGENTS §8)
STOCK = (0xFF, 0x5A, 0x36)                    # data colours: fixed across the app
OURS = (0x2F, 0xD3, 0xA0)
EXPERT = (0xFF, 0xD2, 0x3F)


def norm(a, lo=1, hi=98.5, gamma=0.55):
    p, q = np.percentile(a, [lo, hi])
    return np.clip((a - p) / (q - p + 1e-9), 0, 1) ** gamma


def gray(a):
    return (norm(a) * 255).astype(np.uint8)


def outline_rgba(mask, rgb, width=2):
    """Transparent PNG: coloured cell outlines with a 1 px dark halo underneath."""
    b = find_boundaries(mask, mode="inner")
    if width > 1:
        b = dilation(b, disk(width // 2))
    halo = dilation(b, disk(1)) & ~b
    out = np.zeros(mask.shape + (4,), np.uint8)
    out[halo] = (8, 12, 10, 170)
    out[b] = (*rgb, 255)
    return out


def cell_lut(n, seed=1):
    """Muted, varied cell colours (low saturation) so they never read as the data colours."""
    rng = np.random.default_rng(seed)
    h, l, sat = rng.uniform(0, 1, n), rng.uniform(0.42, 0.7, n), rng.uniform(0.18, 0.34, n)
    return np.array([colorsys.hls_to_rgb(*t) for t in zip(h, l, sat)])


def label_rgb(mask, lut, background=(10, 16, 14), walls=False):
    """Cell map, one colour per label; walls=True darkens each cell's border so neighbours of similar colour (e.g. the
    same size on a size scale) still read as separate cells."""
    rgb = (lut[mask] * 255).astype(np.uint8)
    if walls:
        b = find_boundaries(mask, mode="inner")
        rgb[b] = (rgb[b] * 0.35).astype(np.uint8)
    rgb[mask == 0] = background
    return rgb


def cap_rgba(mask, lut, wall=(236, 244, 240)):
    """The section drawn on the 3D cut face: cells in their colour, walls as light lines, outside transparent."""
    rgba = np.zeros(mask.shape + (4,), np.uint8)
    rgba[..., :3] = (lut[mask] * 0.92 * 255).astype(np.uint8)
    rgba[..., 3] = np.where(mask > 0, 255, 0)
    rgba[find_boundaries(mask, mode="thick")] = (*wall, 255)
    return rgba


def data_url(img, fmt="png", quality=88):
    """Encode an array as a data: URL for a JSON response."""
    buf = _io.BytesIO()
    if fmt == "jpeg":
        iio.imwrite(buf, img, extension=".jpg", quality=quality)
    else:
        iio.imwrite(buf, img, extension=".png")
    return f"data:image/{fmt};base64," + base64.b64encode(buf.getvalue()).decode()


def match_counts(pred, gt, iou=0.5):
    """TP / FP / FN at IoU ≥ 0.5 with the project scorer (strict: every unmatched prediction is an FP)."""
    from psi import evaluate as ev
    pred, gt = ev.relabel(pred)[0], ev.relabel(gt)[0]
    ti, _ = ev.match(ev.overlap_table(gt, pred), iou)
    tp = len(ti)
    return dict(tp=tp, fp=int(pred.max()) - tp, fn=int(gt.max()) - tp)


def unsure_tiles(polyt, cellprob, pred=None, truth=None, k=6, band=1.5):
    """Rank a k×k grid by the share of tissue pixels where the model's cell probability sits near the cut-off.
    With an expert mask, also report each tile's F1 and how well the ranking tracks real errors (Spearman ρ)."""
    tissue = norm(polyt, gamma=1) > 0.08
    unsure = (np.abs(cellprob) < band) & tissue
    h, w = polyt.shape[0] // k, polyt.shape[1] // k
    tiles = []
    for r in range(k):
        for c in range(k):
            sl = (slice(r * h, (r + 1) * h), slice(c * w, (c + 1) * w))
            t = dict(r=r, c=c, unsure=round(float(unsure[sl].mean()), 4))
            if pred is not None and truth is not None:
                m = match_counts(pred[sl], truth[sl])
                t["f1"] = round(2 * m["tp"] / max(1, 2 * m["tp"] + m["fp"] + m["fn"]), 3)
            tiles.append(t)
    for rank, i in enumerate(sorted(range(len(tiles)), key=lambda i: -tiles[i]["unsure"])[:9]):
        tiles[i]["rank"] = rank + 1
    out = dict(grid=k, tiles=tiles, rule=f"share of tissue pixels with |cellprob| < {band}")
    if truth is not None and pred is not None:
        u = np.array([t["unsure"] for t in tiles]); f = np.array([t["f1"] for t in tiles])
        out["spearman_unsure_vs_f1"] = round(float(np.corrcoef(u.argsort().argsort(), f.argsort().argsort())[0, 1]), 3)
    return out


def same_cell_share(pred, truth, tx, ty):
    """Share of RNA molecules that land in the cell matching the expert's cell (pred cell → the expert cell it
    overlaps most). Molecules outside any expert cell are left out."""
    yi, xi = ty.astype(int).clip(0, truth.shape[0] - 1), tx.astype(int).clip(0, truth.shape[1] - 1)
    exp_lab, lab = truth[yi, xi], pred[yi, xi]
    k = (pred > 0) & (truth > 0)
    pairs, cnt = np.unique(np.stack([pred[k], truth[k]]), axis=1, return_counts=True)
    best = {}
    for (a, b), n in zip(pairs.T, cnt):
        if n > best.get(a, (0, 0))[1]:
            best[a] = (b, n)
    lut = np.zeros(int(pred.max()) + 1, np.int64)
    for a, (b, _) in best.items():
        lut[a] = b
    mapped = lut[lab]
    inside = exp_lab > 0
    return float((mapped[inside] == exp_lab[inside]).mean()) if inside.any() else 0.0
