"""Leaf experiment step 1 (user approved reading leaf, 2026-10-25 03:30): cell statistics, the leaf eval set and the
callus reference cell size. CPU only, no model, no scores.

python leaf_stats.py --root $D --out runs_leaf

Per leaf (masks streamed in 6,000-row bands with data_io's strip reader; 16-19 GB decoded each):
  cell count, area quantiles (native px^2), median equivalent diameter, labelled fraction per 6,000 x 6,000 block.
Eval set: blocks with >= 20% labelled pixels, 12 per leaf drawn with seed 2026 (fixed before any model sees them);
  their masks are saved renumbered to runs_leaf/gt_blocks/leaf_<k>_y<y>_x<x>.npz.
Callus reference: median equivalent diameter of the TRAIN callus masks (9, 3, 4) at native resolution; the leaf factor
  = training leaf's median diameter / (callus median / 3), i.e. leaf cells the size callus cells have at 3x.
"""
import argparse
import json
from pathlib import Path

import fastremap
import numpy as np
import tifffile

from data_io import _StripBands

BLOCK, MIN_COV, N_EVAL, SEED = 6000, 0.2, 12, 2026


def diam(areas):
    return 2 * np.sqrt(areas / np.pi)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", default="runs_leaf")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "gt_blocks").mkdir(parents=True, exist_ok=True)
    res = {"block": BLOCK, "min_cov": MIN_COV, "n_eval": N_EVAL, "seed": SEED}
    ca = []
    for n in (9, 3, 4):
        m = tifffile.memmap(f"{a.root}/callus/masks/callus_{n}_masks.tif", mode="r")
        ar = np.zeros(1, np.int64)
        for y in range(0, m.shape[0], 2000):
            b = np.bincount(np.asarray(m[y:y + 2000]).ravel())
            ar = np.pad(ar, (0, max(0, len(b) - len(ar)))); ar[:len(b)] += b
        ca.append(ar[1:][ar[1:] > 0])
    ca = np.concatenate(ca)
    res["callus_train"] = {"n_cells": int(len(ca)), "median_area": float(np.median(ca)),
                           "median_diam_native": float(np.median(diam(ca))), "median_diam_at_3x": float(np.median(diam(ca)) / 3)}
    print(res["callus_train"], flush=True)
    rng = np.random.default_rng(SEED)
    for k in (1, 2):
        r = _StripBands(Path(f"{a.root}/leaf/masks/leaf_{k}_masks.tif"))
        H, W = r.shape
        ar = np.zeros(1, np.int64)
        cov = np.zeros((H // BLOCK, W // BLOCK))
        for by in range(H // BLOCK):
            band = r.rows(by * BLOCK, BLOCK)
            b = np.bincount(band.ravel())
            ar = np.pad(ar, (0, max(0, len(b) - len(ar)))); ar[:len(b)] += b
            for bx in range(W // BLOCK):
                cov[by, bx] = (band[:, bx * BLOCK:(bx + 1) * BLOCK] > 0).mean()
            print(f"leaf_{k} band {by + 1}/{H // BLOCK}", flush=True)
        areas = ar[1:][ar[1:] > 0]
        ok = np.argwhere(cov >= MIN_COV)
        pick = ok[np.sort(rng.choice(len(ok), min(N_EVAL, len(ok)), replace=False))]
        blocks = []
        for by, bx in pick:
            g = np.ascontiguousarray(r.rows(by * BLOCK, BLOCK)[:, bx * BLOCK:(bx + 1) * BLOCK])
            g = fastremap.renumber(g, preserve_zero=True)[0].astype(np.uint32)
            np.savez_compressed(out / "gt_blocks" / f"leaf_{k}_y{by * BLOCK}_x{bx * BLOCK}.npz", a=g)
            blocks.append({"y": int(by * BLOCK), "x": int(bx * BLOCK), "cov": round(float(cov[by, bx]), 3),
                           "n_cells": int(g.max())})
        d = float(np.median(diam(areas)))
        res[f"leaf_{k}"] = {"shape": [int(H), int(W)], "n_cells": int(len(areas)), "max_label": int(len(ar) - 1),
                            "area_q": {q: float(np.percentile(areas, q)) for q in (5, 25, 50, 75, 95)},
                            "median_diam_native": d, "factor_match_callus_3x": d / res["callus_train"]["median_diam_at_3x"],
                            "labelled_fraction": float((cov * BLOCK * BLOCK).sum() / (H * W)),
                            "blocks_ge_min_cov": int(len(ok)), "eval_blocks": blocks}
        print({kk: v for kk, v in res[f"leaf_{k}"].items() if kk != "eval_blocks"}, flush=True)
    json.dump(res, open(out / "stats.json", "w"), indent=1)
    print(f"-> {out}/stats.json")


if __name__ == "__main__":
    main()
