"""Step 0: what labelled data do we actually have?

python inventory.py --root ~/hackathon-data --out inventory.csv

Per sample: stains present, image shape, #cells, fraction of the image the
mask covers, and the cell-size distribution (equivalent diameter in px).
The size columns tell you which `diameter` / rescale each organ needs.
Reads masks in row chunks, so it is safe on the 15 GB box.
"""
import argparse
import csv
import math

import numpy as np
import tifffile

from data_io import find_samples, open_lazy, tiff_shape


def mask_stats(path, chunk_rows=1024, max_full_load_gb=3.0):
    shape, dtype = tiff_shape(path)
    if len(shape) != 2:
        return {"mask_shape": "x".join(map(str, shape)), "note": "3D mask - skipped"}
    mm = open_lazy(path)
    if mm is None:
        if path.stat().st_size / 1e9 > max_full_load_gb:
            return {"mask_shape": "x".join(map(str, shape)), "note": "compressed + large - skipped"}
        mm = tifffile.imread(path)
    counts = None
    for y in range(0, shape[0], chunk_rows):
        c = np.bincount(np.asarray(mm[y:y + chunk_rows]).ravel().astype(np.int64))
        if counts is None:
            counts = c
        else:
            n = max(len(counts), len(c))
            counts = np.pad(counts, (0, n - len(counts))) + np.pad(c, (0, n - len(c)))
    areas = counts[1:][counts[1:] > 0]
    if len(areas) == 0:
        return {"mask_shape": "x".join(map(str, shape)), "n_cells": 0}
    diam = 2 * np.sqrt(areas / math.pi)
    return {
        "mask_shape": "x".join(map(str, shape)),
        "mask_dtype": dtype,
        "n_cells": int(len(areas)),
        "coverage": round(float(areas.sum() / (shape[0] * shape[1])), 3),
        "diam_p5": round(float(np.percentile(diam, 5)), 1),
        "diam_median": round(float(np.median(diam)), 1),
        "diam_p95": round(float(np.percentile(diam, 95)), 1),
        "diam_max": round(float(diam.max()), 1),
        "frac_cells_gt_120px": round(float((diam > 120).mean()), 3),
        "frac_area_in_cells_gt_120px": round(float(areas[diam > 120].sum() / areas.sum()), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/hackathon-data")
    ap.add_argument("--out", default="inventory.csv")
    ap.add_argument("--skip-organs", default="", help="comma list, e.g. leaf: its deflate masks inflate to "
                    "16-19 GB in RAM, and a test organ's size stats shouldn't guide tuning")
    a = ap.parse_args()
    skip = set(filter(None, a.skip_organs.split(",")))

    rows = []
    for s in find_samples(a.root):
        if s.organ in skip:
            continue
        row = {"organ": s.organ, "sample": s.name, "stains": "+".join(sorted(s.channels))}
        if s.channels:
            first = next(iter(s.channels.values()))
            row["img_shape"] = "x".join(map(str, tiff_shape(first)[0]))
        if s.mask is not None:
            try:
                row.update(mask_stats(s.mask))
            except Exception as e:  # keep going on odd files
                row["note"] = f"error: {e}"
        else:
            row["note"] = "no mask (inference only)"
        rows.append(row)
        print(row, flush=True)

    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ("organ", "sample"), k))
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {a.out} ({len(rows)} samples)")


if __name__ == "__main__":
    main()
