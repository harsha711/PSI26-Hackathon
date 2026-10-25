"""Sweep cellprob_threshold and a native-resolution min_size for one model and mode, VAL only, team evalkit.

python sweep_masks.py --model models/models/mesh_real_only --tag mesh_real_only --mode two_pass_3_6 --samples 1,6
python sweep_masks.py --summarize --tag mesh_real_only --mode two_pass_3_6

The network runs once per sample and factor (compute_masks=False); masks are rebuilt from the saved flows
for each cellprob_threshold with Cellpose's own dynamics (niter 200, flow_threshold 0.4, max_size_fraction
0.4, holes filled, no grid min_size), merged as in team_eval.py, and scored with evalkit. min_size is then
applied at native resolution by dropping predicted cells smaller than it (exact: their pixels become
background in the overlap table). Row "default" = cellprob 0 with Cellpose's grid min_size 15 per pass,
i.e. what team_eval.py scored; it must reproduce the saved summary.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np

import evalkit
from merge import merge_two_pass
from team_eval import team_two_pass, up

CELLPROB = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0)
MIN_SIZE = (0, 25, 50, 100, 150, 200, 300)          # native px, the requested range
MIN_SIZE_DIAG = (500, 1000, 2000)                   # beyond the range, diagnostic only
FACTORS = {"two_pass_3_6": (3, 6), "ms_2_3": (2, 3), "f2": (2,), "f3": (3,), "f6": (6,)}


def merged(mode, m):
    if mode == "two_pass_3_6":
        return team_two_pass(m[3], 3, m[6], 50000, 0.5), 3
    if mode == "ms_2_3":
        return merge_two_pass(m[2], up(m[3], m[2].shape), k=2, cover=0.8), 2
    f = int(mode[1:])
    return m[f], f


def drop_small(ov, min_size):
    """Overlap table with predicted cells < min_size native px moved to background."""
    area_p = ov.sum(0)
    cols = np.flatnonzero(area_p < min_size)
    cols = cols[cols > 0]
    if not len(cols):
        return ov
    ov = ov.copy()
    ov[:, 0] += ov[:, cols].sum(1)
    ov[:, cols] = 0
    return ov


def run(a):
    import torch
    from cellpose import dynamics, models
    model = models.CellposeModel(gpu=True, pretrained_model=a.model, use_bfloat16=False)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for n in [int(s) for s in a.samples.split(",")]:
        gt = evalkit.gt_native(n)
        flows = {}
        for f in FACTORS[a.mode]:
            x = evalkit.load_image(n, a.channels, f)
            _, fl, _ = model.eval(x, channel_axis=-1 if x.ndim == 3 else None, diameter=None, compute_masks=False)
            flows[f] = (fl[1], fl[2])
        rows = []

        def masks(cp, grid_min):
            m = {}
            for f, (dP, cellprob) in flows.items():
                r = dynamics.resize_and_compute_masks(dP, cellprob, niter=200, cellprob_threshold=cp, flow_threshold=0.4,
                                                      min_size=grid_min, max_size_fraction=0.4, resize=None,
                                                      device=model.device)
                m[f] = (r[0] if isinstance(r, tuple) else r).astype(np.uint32)
            return m

        ref = masks(0.0, 15)
        lab, g = merged(a.mode, ref)
        rows.append({"sample": n, "cellprob": 0.0, "min_size": "default", **evalkit.score(evalkit.overlap(gt, lab, g))})
        saved = glob.glob(f"runs_team/{a.tag}/preds/callus_{n}_f{FACTORS[a.mode][0]}.tif")
        if saved:
            import tifffile
            s = tifffile.imread(saved[0])
            print(f"callus_{n}: rebuilt default masks equal saved f{FACTORS[a.mode][0]} prediction on "
                  f"{(s == ref[FACTORS[a.mode][0]]).mean():.4f} of pixels", flush=True)
        for cp in CELLPROB:
            lab, g = merged(a.mode, masks(cp, 0))
            ov = evalkit.overlap(gt, lab, g)
            for ms in MIN_SIZE + MIN_SIZE_DIAG:
                rows.append({"sample": n, "cellprob": cp, "min_size": ms, **evalkit.score(drop_small(ov, ms))})
            r0 = rows[-len(MIN_SIZE + MIN_SIZE_DIAG)]
            print(f"callus_{n} cellprob {cp:+.1f}: AP50 {r0['all_AP50']:.3f} AP75 {r0['all_AP75']:.3f} "
                  f"pred {r0['n_pred']}", flush=True)
        with open(out / f"rows_callus_{n}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
        torch.cuda.empty_cache()


def summarize(a):
    rows = [json.loads(line) for f in sorted(glob.glob(f"{a.out}/rows_callus_*.jsonl")) for line in open(f)]
    have = sorted({r["sample"] for r in rows})
    print(f"samples scored: {have}")
    saved = {(r["sample"], r["mode"]): r for r in map(json.loads, open(f"runs_team/{a.tag}/rows.jsonl"))}
    for n in have:
        d = next(r for r in rows if r["sample"] == n and r["min_size"] == "default")
        s = saved.get((n, a.mode))
        print(f"reproduction callus_{n}: default AP50 {d['all_AP50']:.4f} vs team_eval {s['all_AP50'] if s else 'n/a'}")
    groups = {"val_1_2_6_10": [1, 2, 6, 10], "val_1_2": [1, 2], "diag_6_10": [6, 10]}
    keys = [("default", 0.0)] + [(ms, cp) for cp in CELLPROB for ms in MIN_SIZE + MIN_SIZE_DIAG]
    table = {}
    for g, ss in groups.items():
        if not set(ss) <= set(have):
            continue
        for ms, cp in keys:
            sel = [r for r in rows if r["sample"] in ss and r["min_size"] == ms and r["cellprob"] == cp]
            p = evalkit.pooled(sel)
            tp, fp = (sum(r[f"small_{c}50"] for r in sel) for c in ("tp", "fp"))
            table[(g, ms, cp)] = {**p, "small_tp50": tp, "small_fp50": fp}
    json.dump({f"{g}|{ms}|{cp}": v for (g, ms, cp), v in table.items()}, open(f"{a.out}/summary.json", "w"), indent=1)
    for g in groups:
        if (g, "default", 0.0) not in table:
            continue
        d = table[(g, "default", 0.0)]
        print(f"\n== {g}: default (cellprob 0, grid min_size 15) AP50 {d['all_AP50']:.4f} AP75 {d['all_AP75']:.4f} "
              f"small TP/FP {d['small_tp50']}/{d['small_fp50']}")
        print("AP@0.5 (rows cellprob, cols native min_size; * = beyond the requested 0-300 range)")
        print("cellprob " + " ".join(f"{ms:>6}" for ms in MIN_SIZE) + " " + " ".join(f"{str(ms) + '*':>6}" for ms in MIN_SIZE_DIAG))
        for cp in CELLPROB:
            print(f"{cp:+8.1f} " + " ".join(f"{table[(g, ms, cp)]['all_AP50']:6.3f}" for ms in MIN_SIZE + MIN_SIZE_DIAG))
        best = max(((ms, cp) for ms, cp in keys if ms != "default" and ms in MIN_SIZE),
                   key=lambda k: table[(g, k[0], k[1])]["all_AP50"])
        b = table[(g, best[0], best[1])]
        print(f"best in range: cellprob {best[1]:+.1f}, min_size {best[0]}: AP50 {b['all_AP50']:.4f} "
              f"AP75 {b['all_AP75']:.4f} small TP/FP {b['small_tp50']}/{b['small_fp50']} "
              f"recall S/M/L {b['small_recall50']:.2f}/{b['medium_recall50']:.2f}/{b['large_recall50']:.2f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--tag", required=True, help="team_eval tag of this model (for the reproduction check)")
    ap.add_argument("--channels", default="dapi+polyt")
    ap.add_argument("--mode", default="two_pass_3_6", choices=list(FACTORS))
    ap.add_argument("--samples", default="1,2,6,10")
    ap.add_argument("--out", default=None)
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--split", default=None)
    a = ap.parse_args()
    a.out = a.out or f"runs_team/sweep_{a.tag}_{a.mode}"
    from guard import LeakageError, Split, find_split
    sp = Split(a.split or find_split("."))
    if any(sp.split_of(f"callus_{s}") != "val" for s in a.samples.split(",")):
        raise LeakageError("sweep_masks.py runs on VAL samples only")
    summarize(a) if a.summarize else run(a)


if __name__ == "__main__":
    main()
