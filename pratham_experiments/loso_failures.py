"""Failure cells on TRAIN specimens from leave-one-specimen-out (LOSO) models: the targets for failure-targeted
synthetic data (phase 5). TRAIN only: a model trained on two train specimens predicts the third one.

python loso_failures.py --pairs crops_sub/c4=preds_loso/c93_on_c4 crops_sub/c3=preds_loso/c94_on_c3 \
    crops_sub/c9=preds_loso/c34_on_c9 --out runs_realism/loso --w-miss 5

Per ground-truth cell (labels as realism_stats.measure_cells numbers them): matched at IoU >= 0.5 (one-to-one,
Hungarian) or not; unmatched cells are typed: merged (the prediction covering most of it covers >= 50% of
another GT cell too), missed (nothing covers >= 50% of it), partial (the rest). Writes
<out>_weights.csv (crop, label, weight: w_miss for unmatched cells, 1 otherwise; render_cal.py --cell-weights),
<out>_cells.csv (per-cell features + outcome) and <out>_summary.md (miss rate by size, features missed vs found).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from guard import Split, find_split
from realism_stats import measure_cells
from render import check_train_only
from seg_metrics import iou_from_overlap, match, overlap_matrix, relabel

SIZE = (("small", 0, 5000), ("medium", 5000, 100000), ("large", 100000, np.inf))   # native px² (ds3 area x 9)


def outcomes(gt, pred):
    ov = overlap_matrix(gt, pred)
    iou = iou_from_overlap(ov)
    gi, _ = match(iou, 0.5)
    n = gt.max()
    out = np.array(["found"] * (n + 1), dtype=object)
    un = np.setdiff1d(np.arange(1, n + 1), gi + 1)
    area_g = ov.sum(1)
    cover = ov[:, 1:] / np.maximum(area_g[:, None], 1)            # fraction of each GT cell inside each pred
    for g in un:
        if cover.shape[1] == 0 or cover[g].max() < 0.5:
            out[g] = "missed"
            continue
        p = int(cover[g].argmax())
        others = np.flatnonzero(cover[:, p] >= 0.5)
        out[g] = "merged" if len(set(others) - {0, g}) else "partial"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", nargs="+", required=True, help="train_crop_folder=pred_folder ...")
    ap.add_argument("--w-miss", type=float, default=5.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows = []
    for spec in a.pairs:
        crops, preds = spec.split("=", 1)
        check_train_only(crops, Split(find_split(crops)), "LOSO crop folder")
        for f in sorted(Path(crops).glob("*_img.tif")):
            m = f.with_name(f.name.replace("_img.tif", "_img_masks.tif"))
            pf = Path(preds) / f.name.replace("_img.tif", "_pred.tif")
            if not pf.exists():
                continue
            img, mask = tifffile.imread(f), tifffile.imread(m)
            gt, pred = relabel(mask), relabel(tifffile.imread(pf))
            oc = outcomes(gt, pred)
            c = measure_cells(img, mask, keep_edge=True)
            d = pd.DataFrame(c)
            d["outcome"] = oc[d["label"].astype(int)]
            d.insert(0, "crop", f.name.replace("_img.tif", ""))
            rows.append(d)
    d = pd.concat(rows, ignore_index=True)
    d["native_area"] = d["area"] * 9
    d["size"] = pd.cut(d["native_area"], [s[1] for s in SIZE] + [np.inf], labels=[s[0] for s in SIZE], right=False)
    d["weight"] = np.where(d["outcome"] == "found", 1.0, a.w_miss)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    d[["crop", "label", "weight"]].to_csv(f"{a.out}_weights.csv", index=False)
    d.to_csv(f"{a.out}_cells.csv", index=False)
    L = ["# LOSO failures on TRAIN specimens (model trained on the other two train specimens)", "",
         "| size | GT cells | found | missed | merged | partial | not found % |", "|---|---|---|---|---|---|---|"]
    for s, _, _ in SIZE:
        x = d[d["size"] == s]
        vc = x["outcome"].value_counts()
        L.append(f"| {s} | {len(x)} | " + " | ".join(str(int(vc.get(k, 0))) for k in ("found", "missed", "merged", "partial"))
                 + f" | {100 * (1 - vc.get('found', 0) / max(len(x), 1)):.0f} |")
    feats = ["native_area", "ecc", "solidity", "neighbours", "interior_dapi", "interior_polyt", "ridge_dapi", "ridge_polyt",
             "cv_polyt", "gap_polyt"]
    L += ["", "Medium cells, median: not found vs found", "", "| feature | not found | found |", "|---|---|---|"]
    med = d[d["size"] == "medium"]
    for f_ in feats:
        L.append(f"| {f_} | {med.loc[med['outcome'] != 'found', f_].median():.3g} | {med.loc[med['outcome'] == 'found', f_].median():.3g} |")
    Path(f"{a.out}_summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
