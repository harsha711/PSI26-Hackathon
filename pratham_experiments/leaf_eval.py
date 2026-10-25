"""Leaf experiment: score a checkpoint on the fixed leaf eval blocks (leaf_stats.py), strict team-evalkit scoring
(evalkit.overlap / evalkit.score: native resolution, every predicted cell counts, AP = TP / (TP + FP + FN)).

python leaf_eval.py --model <checkpoint | cpsam_v2> --tag NAME --leaves 1,2 --final

Leaf is the frozen split's test organ: --final is required (user approval 2026-10-25 03:30) and every run is
appended to logs/test_access.log. Per block the image is block-mean downsampled by f, Cellpose runs with
diameter=None, the prediction is scored at native resolution. Modes:
  f<k>          single pass at each factor in --factors (diagnostic sweep)
  two_pass_3_6  the team rule as on callus (3x + 6x, coarse cells >= 50,000 native px^2)
  two_pass_L    the same rule at (fL, 2 fL), threshold scaled by (fL / 3)^2; fL = the factor that gives the OTHER
                leaf's median cell the size callus cells have at 3x (the training leaf of the fold that tests this
                leaf), rounded to a divisor of 600. The pre-declared headline mode.
Writes runs_leaf/scores/<tag>/rows.jsonl and summary.json (pooled per leaf and over both).
"""
import argparse
import getpass
import json
import os
import time
from pathlib import Path

import numpy as np
import tifffile

import evalkit
from team_eval import team_two_pass

OK_F = (1, 2, 3, 4, 5, 6, 8, 10, 12)       # divisors of evalkit.STRIP (600) and of the 6,000 px block


def leaf_factor(stats, k):
    other = stats[f"leaf_{3 - k}"]["factor_match_callus_3x"]
    return min(OK_F, key=lambda f: abs(f - other))


def load(root, k, channels, y, x, B, f):
    chans = []
    for c in channels.split("+"):
        mm = tifffile.memmap(f"{root}/leaf/images/leaf_{k}_{c}.tif", mode="r")
        chans.append(evalkit.block_mean(np.asarray(mm[y:y + B, x:x + B]), f))
    return np.stack(chans, axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--channels", default="dapi+polyt")
    ap.add_argument("--leaves", default="1,2")
    ap.add_argument("--factors", default="2,3,4,6")
    ap.add_argument("--root", default="/gpfs_common/share01/nwiai/psi_hackathon/data/hackathon-data")
    ap.add_argument("--stats", default="runs_leaf/stats.json")
    ap.add_argument("--out", default="runs_leaf/scores")
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()
    if not a.final:
        raise SystemExit("leaf is a TEST organ: pass --final (user-approved leaf experiment) - the run is logged")
    leaves = [int(k) for k in a.leaves.split(",")]
    log = Path("logs/test_access.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{getpass.getuser()},{os.environ.get('SLURM_JOB_ID', '-')},"
                 f"leaf_eval {a.tag} leaf {leaves} (user-approved leaf experiment)\n")
    stats = json.load(open(a.stats))
    B = stats["block"]
    import torch
    from cellpose import models
    model = models.CellposeModel(gpu=True, pretrained_model=a.model, use_bfloat16=False)
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in leaves:
        fL = leaf_factor(stats, k)
        fs = sorted(set(int(f) for f in a.factors.split(",")) | {3, 6, fL} | ({2 * fL} if 2 * fL in OK_F else set()))
        for b in stats[f"leaf_{k}"]["eval_blocks"]:
            gt = np.load(f"runs_leaf/gt_blocks/leaf_{k}_y{b['y']}_x{b['x']}.npz")["a"]
            pred, sec = {}, {}
            for f in fs:
                x = load(a.root, k, a.channels, b["y"], b["x"], B, f)
                t = time.time()
                pred[f] = model.eval(x, channel_axis=-1, diameter=None)[0].astype(np.int64)
                sec[f] = time.time() - t
            modes = {f"f{f}": (pred[f], f, sec[f]) for f in fs if f in set(int(v) for v in a.factors.split(","))}
            modes["two_pass_3_6"] = (team_two_pass(pred[3], 3, pred[6], 50000, 0.5), 3, sec[3] + sec[6])
            if 2 * fL in pred:
                modes["two_pass_L"] = (team_two_pass(pred[fL], fL, pred[2 * fL], 50000 * (fL / 3) ** 2, 0.5), fL,
                                       sec[fL] + sec[2 * fL])
            else:
                modes["two_pass_L"] = (pred[fL], fL, sec[fL])
            for mode, (m, f, s) in modes.items():
                r = evalkit.score(evalkit.overlap(gt, m.astype(np.int64), f))
                r.update({"tag": a.tag, "leaf": k, "y": b["y"], "x": b["x"], "mode": mode, "factor": f,
                          "fL": fL, "infer_sec": round(s, 1)})
                rows.append(r)
            print(f"[{a.tag}] leaf_{k} y{b['y']} x{b['x']}: " + " ".join(
                f"{r['mode']} {r['all_AP50']:.3f}" for r in rows if r["leaf"] == k and r["y"] == b["y"] and r["x"] == b["x"]),
                flush=True)
    with open(out / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summ = {"tag": a.tag, "model": a.model}
    for g, ks in [(f"leaf_{k}", [k]) for k in leaves] + ([("leaf_1_2", leaves)] if len(leaves) > 1 else []):
        summ[g] = {m: evalkit.pooled([r for r in rows if r["mode"] == m and r["leaf"] in ks])
                   for m in sorted({r["mode"] for r in rows})}
        for m, p in summ[g].items():
            tp, fp, fn = (sum(r[f"all_{c}50"] for r in rows if r["mode"] == m and r["leaf"] in ks) for c in ("tp", "fp", "fn"))
            p.update(precision=round(tp / max(tp + fp, 1), 4), recall=round(tp / max(tp + fn, 1), 4), fp=fp)
            print(f"[{a.tag}] {g} {m:13s} AP50 {p['all_AP50']:.3f} AP75 {p['all_AP75']:.3f} P {p['precision']:.2f} "
                  f"R {p['recall']:.2f} S/M/L {p['small_recall50']:.2f}/{p['medium_recall50']:.2f}/{p['large_recall50']:.2f}",
                  flush=True)
    json.dump(summ, open(out / "summary.json", "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
