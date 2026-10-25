"""Cut fixed, non-overlapping crops from labelled samples, per split.

python make_crops.py --root ~/hackathon-data --split split.json --out crops \
    --stains dapi,polyt --size 3072 --min-coverage 0.3

Output (Cellpose training format, also used for evaluation):
  crops/<split>/<sample>_y<Y>_x<X>_img.tif     (C, Y, X) uint16, C = len(--stains)
  crops/<split>/<sample>_y<Y>_x<X>_img_masks.tif
  crops/manifest.csv

Crops are deterministic (grid-aligned), so every run is scored on the SAME pixels.
A stain a sample doesn't have is written as zeros and flagged in the manifest.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile

from data_io import find_samples, read_region, tiff_shape
from guard import Split, check_fingerprints, fingerprint


def downsample(img, f):
    if f == 1:
        return img
    # area-average for intensity images, nearest for masks (done by caller)
    c, h, w = img.shape
    h2, w2 = h // f, w // f
    return img[:, :h2 * f, :w2 * f].reshape(c, h2, f, w2, f).mean((2, 4)).astype(img.dtype)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/hackathon-data")
    ap.add_argument("--split", required=True, help='JSON: {"train": [...], "val": [...], "test": [...]}')
    ap.add_argument("--out", default="crops")
    ap.add_argument("--stains", default="dapi,polyt")
    ap.add_argument("--size", type=int, default=3072, help="crop size at native resolution")
    ap.add_argument("--min-coverage", type=float, default=0.3, help="min fraction of crop inside labelled cells")
    ap.add_argument("--max-per-sample", type=int, default=12)
    ap.add_argument("--downsample", type=int, default=1, help="integer factor applied after cropping")
    ap.add_argument("--organs", default="", help="comma list: only crop these organs (fingerprints still "
                    "cover every split sample). Use one --out per organ group / stain set")
    a = ap.parse_args()

    stains = a.stains.split(",")
    sp = Split(a.split)                       # freezes split.json -> split.lock on first use
    by_name = {s.name: s for s in find_samples(a.root)}
    split = {p: [n for n, q in sp.of.items() if q == p] for p in ("train", "val", "test")}
    # every sample of a test_organ is test, even if nobody remembered to list it
    split["test"] += [n for n in by_name if sp.split_of(n) == "test" and n not in split["test"]]
    fps = {p: {n: [fingerprint(f) for f in [*by_name[n].channels.values(), by_name[n].mask] if f]
               for n in names if n in by_name} for p, names in split.items()}
    check_fingerprints(fps)                   # same file under two names in two splits -> abort
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump(fps, open(out / "fingerprints.json", "w"), indent=1)
    rows = []
    organs = set(filter(None, a.organs.split(",")))

    for part, names in split.items():
        (out / part).mkdir(parents=True, exist_ok=True)
        for name in names:
            s = by_name.get(name)
            if organs and s is not None and s.organ not in organs:
                continue
            if s is None or s.mask is None:
                print(f"skip {name}: not found or no mask")
                continue
            H, W = tiff_shape(s.mask)[0][-2:]
            cand = []
            for y in range(0, H - a.size + 1, a.size):
                for x in range(0, W - a.size + 1, a.size):
                    m = read_region(s.mask, y, x, a.size, a.size)
                    cov = float((m > 0).mean())
                    if cov >= a.min_coverage:
                        cand.append((y, x, cov))
            if not cand:
                print(f"{name}: no crop with coverage >= {a.min_coverage} (mask covers too little?)")
                continue
            # deterministic, evenly spread subset
            idx = np.linspace(0, len(cand) - 1, min(a.max_per_sample, len(cand))).round().astype(int)
            for y, x, cov in [cand[i] for i in sorted(set(idx))]:
                chans, missing = [], []
                for st in stains:
                    p = s.channels.get(st)
                    if p is None:
                        missing.append(st)
                        chans.append(np.zeros((a.size, a.size), np.uint16))
                        continue
                    r = read_region(p, y, x, a.size, a.size)
                    chans.append(r if r.ndim == 2 else r[0])
                img = np.stack(chans).astype(np.uint16)
                m = read_region(s.mask, y, x, a.size, a.size).astype(np.int32)
                f = a.downsample
                img = downsample(img, f)
                m = m[::f, ::f][: img.shape[1], : img.shape[2]]
                stem = f"{name}_y{y}_x{x}"
                tifffile.imwrite(out / part / f"{stem}_img.tif", img, compression="zlib")
                tifffile.imwrite(out / part / f"{stem}_img_masks.tif", m, compression="zlib")
                rows.append({"split": part, "organ": s.organ, "sample": name, "crop": stem, "y": y, "x": x,
                             "size_native": a.size, "downsample": f, "coverage": round(cov, 3),
                             "n_cells": int(len(np.unique(m)) - 1), "missing_stains": "+".join(missing)})
                print(rows[-1], flush=True)

    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} crops -> {out}")


if __name__ == "__main__":
    main()
