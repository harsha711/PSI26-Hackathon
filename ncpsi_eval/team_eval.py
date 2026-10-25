"""Score a model on whole callus samples with the TEAM evalkit (strict, native resolution).

python team_eval.py --model <checkpoint | cpsam_v2> --channels dapi+polyt --samples 1,2,6,10 --tag NAME --out runs_team

Same scoring as the team's `harsha` branch (evalkit.py, copied unchanged): the whole 12k sample is
block-mean downsampled by f, Cellpose runs with diameter=None, the prediction is upsampled back to
native resolution, and EVERY predicted cell counts (no ignore region, no edge exclusion).
AP = TP / (TP + FP + FN) at IoU 0.5 / 0.75; size bins in native px².

Modes reported per sample (one prediction per factor, re-used by the merges):
  single f   plain inference at each --factors value
  two_pass   team rule (merge_passes.py): coarse cells >= --area-thr native px² from f=6, fine cells
             from f=3 unless > --cover inside a kept coarse cell
  ms23       our rule (merge.py, k=2, cover=0.8, chosen on VAL): f=2 prediction merged onto f=3 (scored at f=2)

--channels lists stains in the order THIS model was trained on: our models 'dapi+polyt',
team models 'polyt+dapi'. TEST samples are refused unless --final (logged like guard.gate_test_access).
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import tifffile

import evalkit
from merge import merge_two_pass


def up(lab, shape):
    """Nearest-neighbour resize of a label image onto another grid of the same tissue."""
    rows = (np.arange(shape[0]) * lab.shape[0] / shape[0]).astype(int)
    cols = (np.arange(shape[1]) * lab.shape[1] / shape[1]).astype(int)
    return lab[rows][:, cols]


def team_two_pass(fine, ff, coarse, area_thr, cover):
    """merge_passes.merge from the team branch: coarse is first put on the fine grid."""
    import fastremap
    c = up(coarse, fine.shape)
    area_c = np.bincount(c.ravel()) * ff * ff
    big_lut = area_c >= area_thr
    big_lut[0] = False
    big = big_lut[c]
    fa = np.bincount(fine.ravel())
    inside = np.bincount(fine[big].ravel(), minlength=len(fa))
    drop = inside > cover * np.maximum(fa, 1)
    drop[0] = False
    out = fine.astype(np.uint32)
    out[drop[fine]] = 0
    fill = big & (out == 0)
    out[fill] = c[fill].astype(np.uint32) + int(out.max())
    return fastremap.renumber(out, preserve_zero=True)[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="checkpoint path, or cpsam / cpsam_v2 for stock")
    ap.add_argument("--channels", default="dapi+polyt", help="stain order the model was trained on")
    ap.add_argument("--samples", default="1,2")
    ap.add_argument("--factors", default="2,3,6")
    ap.add_argument("--bsize", type=int, default=None, help="tile size; cpdino only (default 384), cpsam is fixed at 256")
    ap.add_argument("--niter", type=int, default=None, help="dynamics iterations (default: Cellpose's 200 / rescale)")
    ap.add_argument("--area-thr", type=int, default=50000)
    ap.add_argument("--cover", type=float, default=0.5)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", default="runs_team")
    ap.add_argument("--split", default=None)
    ap.add_argument("--final", action="store_true")
    a = ap.parse_args()

    from guard import LeakageError, Split, find_split
    sp = Split(a.split or find_split("."))
    samples = [int(s) for s in a.samples.split(",")]
    held = [n for n in samples if sp.split_of(f"callus_{n}") == "test"]
    if held and not a.final:
        raise LeakageError(f"callus {held} are TEST samples. Choose on VAL; score test only for the final run (--final).")
    if held:
        log = Path("logs/test_access.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "a") as fh:
            fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{os.environ.get('USER')},"
                     f"{os.environ.get('SLURM_JOB_ID', '-')},team_eval {a.tag} {held}\n")

    import torch
    from cellpose import models
    model = models.CellposeModel(gpu=True, pretrained_model=a.model, use_bfloat16=False)
    factors = [int(f) for f in a.factors.split(",")]
    out = Path(a.out) / a.tag
    (out / "preds").mkdir(parents=True, exist_ok=True)
    json.dump({**vars(a), "model_resolved": str(getattr(model, "pretrained_model", a.model))},
              open(out / "config.json", "w"), indent=2)
    rows = []
    for n in samples:
        gt = evalkit.gt_native(n)
        preds = {}
        for f in factors:
            x = evalkit.load_image(n, a.channels, f)
            t = time.time()
            kw = {k: v for k, v in (("bsize", a.bsize), ("niter", a.niter)) if v is not None}
            p = model.eval(x, channel_axis=-1 if x.ndim == 3 else None, diameter=None, **kw)[0]
            torch.cuda.synchronize()
            preds[f] = p.astype(np.uint16 if p.max() < 65535 else np.uint32)
            tifffile.imwrite(out / "preds" / f"callus_{n}_f{f}.tif", preds[f], compression="zlib")
            rows.append({"tag": a.tag, "sample": n, "mode": f"f{f}", "infer_sec": round(time.time() - t, 1),
                         **evalkit.score(evalkit.overlap(gt, preds[f], f))})
        if 3 in preds and 6 in preds:
            m = team_two_pass(preds[3], 3, preds[6], a.area_thr, a.cover)
            rows.append({"tag": a.tag, "sample": n, "mode": "two_pass_3_6", **evalkit.score(evalkit.overlap(gt, m, 3))})
        if 2 in preds and 3 in preds:
            m = merge_two_pass(preds[2], up(preds[3], preds[2].shape), k=2, cover=0.8)
            rows.append({"tag": a.tag, "sample": n, "mode": "ms_2_3", **evalkit.score(evalkit.overlap(gt, m, 2))})
        for r in [r for r in rows if r["sample"] == n]:
            print(f"[{a.tag}] callus_{n} {r['mode']:13s} AP50 {r['all_AP50']:.3f} AP75 {r['all_AP75']:.3f} "
                  f"rec S/M/L {r['small_recall50']:.2f}/{r['medium_recall50']:.2f}/{r['large_recall50']:.2f} "
                  f"pred {r['n_pred']} gt {r['n_gt']}", flush=True)
    with open(out / "rows.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    groups = {"team_val_1_2": [1, 2], "val_1_2_6_10": [1, 2, 6, 10]}
    summary = {"tag": a.tag, "model": a.model, "channels": a.channels}
    for g, ss in groups.items():
        if set(ss) <= set(samples):
            summary[g] = {mode: evalkit.pooled([r for r in rows if r["mode"] == mode and r["sample"] in ss])
                          for mode in sorted({r["mode"] for r in rows})}
    json.dump(summary, open(out / "summary.json", "w"), indent=1)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
