"""Audit the non-callus TRAIN tissues (im, sam, nodule, root) for use as extra real training data.

python tissue_audit.py --root $D --out runs_tissue/audit

Per sample (leaf and every TEST sample are skipped without reading pixels; samples not in split.json are
reported as unusable): stains present, image / mask shape, labelled coverage, number of cells, whole-cell
diameter at native resolution (median, p10, p90), the integer downsample that brings the median cell to the
callus training scale (median whole callus cell at 3x = 36.6 px), how many grid crops of 1024 px (at that scale)
reach >= 20% labelled coverage, a mask label-order score (mask_provenance.py's idea: ~1 = ids in raster order as
Cellpose / skimage.label write them, ~0.5 = drawing order) and per-stain intensity percentiles.
3D z-stacks are measured on their middle plane.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from data_io import find_samples, tiff_shape
from guard import Split, find_split

CALLUS_D = 36.6          # median whole callus cell diameter at the 3x training scale (render_cal d_ref)


def load2d(path):
    a = tifffile.imread(path)
    if a.ndim == 3 and a.shape[0] > 4 and a.shape[-1] > 4:      # z-stack: middle plane
        return a[a.shape[0] // 2], f"3D {a.shape}, middle plane"
    if a.ndim == 3:
        return (a[0] if a.shape[0] <= 4 else a[..., 0]), f"multi-channel {a.shape}"
    return a, ""


def label_order_score(m):
    """Fraction of consecutive label ids whose first pixel (raster order) comes later: 1 = raster numbering."""
    flat = m.ravel()
    ids, first = np.unique(flat, return_index=True)
    keep = ids > 0
    ids, first = ids[keep].astype(np.int64), first[keep]
    if len(ids) < 10:
        return np.nan
    order = first[np.argsort(ids)]
    return float((np.diff(order) > 0).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--organs", default="im,sam,nodule,root")
    ap.add_argument("--min-coverage", type=float, default=0.2)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    sp = Split(find_split("."))
    rows = []
    for s in find_samples(a.root):
        if s.organ not in a.organs.split(","):
            continue
        part = sp.split_of(s.name)
        r = {"organ": s.organ, "sample": s.name, "split": part or "not in split", "stains": "+".join(sorted(s.channels)),
             "has_mask": s.mask is not None}
        if part != "train" or s.mask is None:
            r["usable"] = "no: " + ("not in split.json" if part is None else f"{part} sample" if part != "train" else "no mask")
            rows.append(r)
            print(r, flush=True)
            continue
        r["image_shapes"] = {k: list(tiff_shape(p)[0]) for k, p in s.channels.items()}
        m, note = load2d(s.mask)
        r["mask_shape"], r["mask_note"] = list(tiff_shape(s.mask)[0]), note
        area = np.bincount(m.ravel().astype(np.int64))
        edge = np.unique(np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]))
        whole = area.astype(float).copy()
        whole[0] = 0
        whole[edge] = 0
        d = 2 * np.sqrt(whole[whole > 0] / np.pi)
        r["n_cells"] = int((area[1:] > 0).sum())
        r["coverage"] = round(float((m > 0).mean()), 3)
        r["diam_native_med_p10_p90"] = [round(float(np.median(d)), 1), round(float(np.percentile(d, 10)), 1),
                                        round(float(np.percentile(d, 90)), 1)] if len(d) else None
        f = max(1, int(round(np.median(d) / CALLUS_D))) if len(d) else 1
        r["downsample_to_callus_scale"] = f
        r["cell_diam_at_that_scale"] = round(float(np.median(d)) / f, 1) if len(d) else None
        H, W = m.shape
        for size in (1024, 512):
            S = size * f
            n = sum(1 for y in range(0, H - S + 1, S) for x in range(0, W - S + 1, S)
                    if (m[y:y + S, x:x + S] > 0).mean() >= a.min_coverage)
            r[f"crops_{size}px_cov{a.min_coverage}"] = n
        r["label_order_score"] = round(label_order_score(m), 3)
        r["intensity_p1_p99"] = {}
        for k, p in s.channels.items():
            img, _ = load2d(p)
            v = img[::8, ::8].astype(np.float32)
            v = v[v > 0]
            r["intensity_p1_p99"][k] = [round(float(x), 1) for x in np.percentile(v, [1, 99])] if v.size else None
        r["usable"] = "yes" if r["crops_512px_cov%s" % a.min_coverage] or r["crops_1024px_cov%s" % a.min_coverage] else "no crops"
        rows.append(r)
        print(json.dumps(r), flush=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(rows, open(f"{a.out}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
