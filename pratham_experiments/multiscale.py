"""Merge a fine-scale prediction (small cells) with a coarse-scale one (large cells) on the same crops.

python multiscale.py --fine preds/crops_callus_ds2/pilot_real_only --coarse preds/crops_callus_ds3/pilot_real_only \
    --out preds/crops_callus_ds3/ms_ds2_ds3_k3_c0.6 --k 3 --cover 0.6
python evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/ms_ds2_ds3_k3_c0.6

make_crops cuts every scale from the same native grid, so crop <stem> at ds2 and at ds3 cover the
same tissue. The fine prediction is resized (nearest neighbour) onto the coarse crop's pixel grid,
then merged with merge.merge_two_pass (fine = the 'small' pass, coarse = the 'large' pass).
Tune --k / --cover on VAL only.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

from merge import merge_two_pass


def resize_labels(lab, shape):
    rows = (np.arange(shape[0]) * lab.shape[0] / shape[0]).astype(int)
    cols = (np.arange(shape[1]) * lab.shape[1] / shape[1]).astype(int)
    return lab[rows][:, cols]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fine", required=True, help="prediction folder at the finer scale (small cells)")
    ap.add_argument("--coarse", required=True, help="prediction folder at the coarser scale (large cells)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--cover", type=float, default=0.6)
    ap.add_argument("--inside-frac", type=float, default=0.5)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    from guard import Split, find_split, gate_test_access
    for d in (a.fine, a.coarse):
        crops = json.load(open(Path(d) / "config.json"))["crops"]
        gate_test_access(crops, Split(find_split(crops)), a.final, what=f"multiscale merge {a.out}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    json.dump({**vars(a), "method": "merge_two_pass(fine resized to coarse grid, coarse)"},
              open(out / "config.json", "w"), indent=2)
    n = 0
    for c in sorted(Path(a.coarse).glob("*_pred.tif")):
        f = Path(a.fine) / c.name
        if not f.exists():
            print(f"missing fine prediction for {c.name}")
            continue
        coarse = tifffile.imread(c)
        fine = resize_labels(tifffile.imread(f), coarse.shape)
        merged = merge_two_pass(fine, coarse, k=a.k, cover=a.cover, inside_frac=a.inside_frac)
        tifffile.imwrite(out / c.name, merged.astype(np.int32), compression="zlib")
        n += 1
    print(f"merged {n} crops -> {out}")


if __name__ == "__main__":
    main()
