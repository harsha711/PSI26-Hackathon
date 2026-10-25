"""Score a predictions folder against GT crops.

python evaluate.py --gt crops/val --pred preds/cpsam_ch0_d0 [--valid-dilate 25]

Writes <pred>/metrics_per_crop.csv and <pred>/summary.json, and appends one row to
results.csv (the experiment log: one line per run, so you can sort and compare).

Summary numbers are computed by POOLING TP/FP/FN over all crops (each cell counts
once), plus the per-sample mean so one huge sample can't dominate.
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile

from seg_metrics import IOU_THRESHOLDS, SIZE_BINS, evaluate_pair, valid_region_from_gt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True, help="folder with *_img_masks.tif")
    ap.add_argument("--pred", required=True, help="folder with *_pred.tif")
    ap.add_argument("--valid-dilate", type=int, default=25,
                    help="ignore preds outside the labelled area (GT dilated by N px); -1 = off")
    ap.add_argument("--area-scale", type=float, default=0, help="0 = infer from manifest downsample")
    ap.add_argument("--log", default="results.csv")
    ap.add_argument("--note", default="")
    ap.add_argument("--split", default=None)
    ap.add_argument("--final", action="store_true", help="required to score on TEST (logged)")
    a = ap.parse_args()

    from guard import Split, find_split, gate_test_access, heldout_kind
    sp = Split(a.split or find_split(a.gt))
    gate_test_access(a.gt, sp, a.final, what=f"evaluate {a.pred}")
    kind = heldout_kind(a.gt, sp)

    gt_dir, pred_dir = Path(a.gt), Path(a.pred)
    manifest = gt_dir.parent / "manifest.csv"
    ds = {}
    if manifest.exists():
        man = pd.read_csv(manifest)
        ds = dict(zip(man["crop"], man["downsample"]))

    rows = []
    for g in sorted(gt_dir.glob("*_img_masks.tif")):
        stem = g.name.replace("_img_masks.tif", "")
        p = pred_dir / f"{stem}_pred.tif"
        if not p.exists():
            print(f"missing prediction for {stem}")
            continue
        gt, pred = tifffile.imread(g), tifffile.imread(p)
        valid = valid_region_from_gt(gt, a.valid_dilate) if a.valid_dilate >= 0 else None
        scale = a.area_scale or float(ds.get(stem, 1)) ** 2
        r = evaluate_pair(gt, pred, valid=valid, area_scale=scale)
        r["crop"] = stem
        r["sample"] = stem.rsplit("_y", 1)[0]
        r["organ"] = r["sample"].rsplit("_", 1)[0]
        rows.append(r)

    if not rows:
        raise SystemExit("nothing scored - check folder names")
    df = pd.DataFrame(rows)
    df.to_csv(pred_dir / "metrics_per_crop.csv", index=False)

    def pooled(d):
        s = {}
        for t in IOU_THRESHOLDS:
            k = f"{t:.2f}".rstrip("0").rstrip(".")
            tp, fp, fn = d[f"TP@{k}"].sum(), d[f"FP@{k}"].sum(), d[f"FN@{k}"].sum()
            s[f"AP@{k}"] = tp / (tp + fp + fn) if tp + fp + fn else np.nan
            s[f"F1@{k}"] = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else np.nan
            for name in SIZE_BINS:
                tb, fb, nb = (d[f"{c}@{k}_{name}"].sum() for c in ("TP", "FP", "FN"))
                s[f"AP@{k}_{name}"] = tb / (tb + fb + nb) if tb + fb + nb else np.nan
                s[f"recall@{k}_{name}"] = tb / (tb + nb) if tb + nb else np.nan
        for name in SIZE_BINS:
            s[f"n_gt_{name}"] = int(d[f"n_gt_{name}"].sum())
        s["n_merges"], s["n_splits"] = int(d["n_merges"].sum()), int(d["n_splits"].sum())
        s["mean_matched_IoU"] = float(np.nanmean(d["mean_matched_IoU"]))
        return s

    summary = {"run": pred_dir.name, "split": kind, "n_crops": len(df), "n_samples": df["sample"].nunique(), **pooled(df)}
    summary["AP@0.5_sample_mean"] = float(df.groupby("sample")["AP@0.5"].mean().mean())
    summary["per_organ_AP@0.5"] = {o: round(pooled(d)["AP@0.5"], 4) for o, d in df.groupby("organ")}
    json.dump(summary, open(pred_dir / "summary.json", "w"), indent=2, default=float)

    flat = {k: v for k, v in summary.items() if not isinstance(v, dict)}
    flat.update({f"AP@0.5_{o}": v for o, v in summary["per_organ_AP@0.5"].items()})
    flat["split"], flat["gt_dir"] = kind, str(gt_dir)
    flat["time"], flat["note"] = time.strftime("%Y-%m-%d %H:%M"), a.note
    new = not Path(a.log).exists()
    with open(a.log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(flat.keys()), extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(flat)

    print(json.dumps(summary, indent=2, default=lambda x: round(float(x), 4)))


if __name__ == "__main__":
    main()
