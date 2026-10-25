"""Hint at which masks are raw Cellpose output, WITHOUT running any model or looking at scores.

python mask_provenance.py --root ~/hackathon-data --organs callus --out mask_provenance.csv

Cellpose renumbers its masks so label ids increase in raster order of each cell's first pixel.
raster_order = fraction of consecutive ids (sorted by id) whose first pixel also comes later in
raster order: ~1.0 for raw Cellpose output, ~0.5 for ids assigned in drawing order. A high score
is NOT proof (skimage.measure.label also numbers in raster order); a low score does show the mask
was not saved straight from Cellpose. id_gaps = share of unused ids below the max id.

First pixels are found strip by strip with int64 labels, the same method as the team's
mask_qc.py; np.unique(return_index=True) on the whole uint16/uint32 array gave wrong first
indices in this env (every unsigned mask scored exactly 1.0), so it is not used.
"""
import argparse
import csv

import numpy as np
import tifffile

from data_io import find_samples, open_lazy, tiff_shape

STRIP = 500


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/hackathon-data")
    ap.add_argument("--organs", default="callus")
    ap.add_argument("--out", default="mask_provenance.csv")
    a = ap.parse_args()
    organs = set(a.organs.split(","))
    rows = []
    for s in find_samples(a.root):
        if s.organ not in organs or s.mask is None or len(tiff_shape(s.mask)[0]) != 2:
            continue
        m = open_lazy(s.mask)
        m = m if m is not None else tifffile.imread(s.mask)
        H, W = m.shape
        L = max(int(np.asarray(m[y:y + STRIP]).max()) for y in range(0, H, STRIP)) + 1
        first = np.full(L, -1, np.int64)
        for y0 in range(0, H, STRIP):
            flat = np.asarray(m[y0:y0 + STRIP]).astype(np.int64).ravel()
            u, idx = np.unique(flat, return_index=True)
            new = first[u] < 0
            first[u[new]] = y0 * W + idx[new]
        ids = np.flatnonzero(first[1:] >= 0) + 1
        r = {"sample": s.name, "dtype": str(m.dtype), "n_cells": len(ids), "max_id": int(ids.max()),
             "id_gaps": round(1 - len(ids) / ids.max(), 3),
             "raster_order": round(float((np.diff(first[ids]) > 0).mean()), 3)}
        rows.append(r)
        print(r, flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
