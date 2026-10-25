"""Hazel job 2 (v3, team split): fine-tune Cellpose-SAM three ways, score on VAL 1,2.

Runs (fresh cpsam_v2 each, same budget, scale 3× = job1.train_f(), team channel = PolyT):
  ft_real   real DEV tiles (9,3,4) only             ≈ harsha's real_only_polyt (0.385 @3×)
  ft_synth  our synthetic v3 tiles only
  ft_mix    synthetic + real DEV (real oversampled to 1:1)
Scored on VAL exactly like the baselines and compared with the stock baseline by a paired
block bootstrap. TEST (5,7,8,11) is NOT touched: it runs once at the end, settings frozen.
Resumable: trained models and finished scores are reused on re-submit. Needs job 1 done.
"""
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import CHANNELS, OUT, QUICK, log, pooled, score_run, split_lists, train_f  # noqa: E402

NIMG = int(os.environ.get("PSI_NIMG", 16 if QUICK else 800))
BATCH = int(os.environ.get("PSI_BATCH", 2 if QUICK else 8))


def synth_tiles(limit=None):
    files = sorted(glob.glob(str(OUT / "synth" / "*_img.tif")))[:limit]
    xs = [tifffile.imread(f) for f in files]
    xs = [x[..., 0] for x in xs] if CHANNELS == "polyt" else xs      # channel 0 = PolyT
    return xs, [tifffile.imread(f.replace("_img.tif", "_img_masks.tif")) for f in files]


def train_budget(mdir, names, syn_x, syn_y):
    """Epochs per model, sized to ~PSI_MIN_PER_MODEL (18) minutes so four models + scoring fit the 1:55 limit.
    Saved in speedcheck.json and reused, so job 3's models get exactly the same budget."""
    epochs = int(os.environ.get("PSI_EPOCHS", 2 if QUICK else 30))
    sc = OUT / "speedcheck.json"
    if "PSI_EPOCHS" in os.environ or QUICK:
        return epochs
    if sc.exists():
        return json.loads(sc.read_text())["epochs"]
    if all((mdir / "models" / n).exists() for n in names):
        return epochs
    from psi import cp
    probe = 160
    _, _, secs = cp.finetune(syn_x[:200], syn_y[:200], "speedcheck", OUT / f"tmp_speed_{os.getpid()}", n_epochs=1,
                             nimg_per_epoch=probe, batch_size=BATCH, log=log)
    per_img = secs / probe
    epochs = int(np.clip(float(os.environ.get("PSI_MIN_PER_MODEL", 18)) * 60 / (per_img * NIMG), 5, 40))
    try:                                   # first job to finish its check sets the budget for every job
        with open(sc, "x") as fh:
            fh.write(json.dumps(dict(sec_per_img=per_img, epochs=epochs, nimg=NIMG, batch=BATCH)))
    except FileExistsError:
        time.sleep(2)
        epochs = json.loads(sc.read_text())["epochs"]
        log(f"speed check: another job set the budget first → {epochs} epochs × {NIMG} per model")
        return epochs
    log(f"speed check: {per_img * 1000:.0f} ms per training image → {epochs} epochs × {NIMG} per model")
    return epochs


def summary_table(runs, base, val, label="stock"):
    """One line per run: pooled AP, recall by size, paired-bootstrap ΔF1 vs `base` and a verdict.
    Runs whose VAL scores don't all exist yet are skipped (as is the whole table if `base` is missing)."""
    from psi import evaluate as ev
    if not all((OUT / "scores" / f"{base}__callus_{n}.json").exists() for n in val):
        log(f"(no {base} scores yet; table skipped)")
        return

    def load(run):
        res = {n: json.loads((OUT / "scores" / f"{run}__callus_{n}.json").read_text()) for n in val}
        return res, [np.load(OUT / "scores" / f"{run}__callus_{n}_blocks.npy") for n in val]
    rb, bb = load(base)
    for run in [base] + runs:
        if not all((OUT / "scores" / f"{run}__callus_{n}.json").exists() for n in val):
            continue
        r, b = load(run)
        signs = [np.sign(r[n]["iou0.5"]["F1"] - rb[n]["iou0.5"]["F1"]) for n in val]
        delta = ev.paired_bootstrap_delta(bb, b, n=500) if run != base else [0.0, 0.0]
        verdict = ("better" if delta[0] > 0 and all(s > 0 for s in signs) else
                   "worse" if delta[1] < 0 and all(s < 0 for s in signs) else "no clear difference")
        rec = np.nanmean([[x if x is not None else np.nan for x in v["iou0.5"]["recall_team_bins"]] for v in r.values()], 0)
        log(f"{run:<24} AP@0.5 {pooled(r, 'AP_strict'):.3f}  AP@0.75 {pooled(r, 'AP_strict', 'iou0.75'):.3f}  "
            f"recall S/M/L {np.round(rec, 2).tolist()}  ΔF1 vs {label} [{delta[0]:+.3f},{delta[1]:+.3f}] → {verdict}")


def main():
    from psi import cp
    dev, val, _ = split_lists()
    best_f = train_f()
    t = time.time()
    real_x, real_y = cp.real_tiles("callus", dev, f=best_f, channels=CHANNELS)
    syn_x, syn_y = synth_tiles(64 if QUICK else None)
    log(f"scale f={best_f}, channels {CHANNELS}; tiles: real {len(real_x)} (DEV {dev}), synthetic {len(syn_x)} "
        f"({time.time() - t:.0f}s)")
    k = max(len(syn_x) // max(len(real_x), 1), 1)
    data = {"ft_real": (real_x, real_y), "ft_synth": (syn_x, syn_y),
            "ft_mix": (syn_x + real_x * k, syn_y + real_y * k)}

    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    epochs = train_budget(mdir, data, syn_x, syn_y)

    for name, (x, y) in data.items():
        final = mdir / "models" / name
        if final.exists():
            log(f"{name}: model exists, skipping training")
        else:
            path, losses, secs = cp.finetune(x, y, name, mdir, n_epochs=epochs, nimg_per_epoch=NIMG,
                                             batch_size=BATCH, log=log)
            (OUT / f"train_{name}.json").write_text(json.dumps(dict(path=str(path), minutes=round(secs / 60, 1),
                                                                    losses=losses, n_tiles=len(x), epochs=epochs)))
        net = cp.model(path=final, gpu=True)
        score_run(net, f"{name}_{CHANNELS}_f{best_f}", val, best_f)
        del net

    log("================ JOB 2 SUMMARY (VAL", val, "; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    summary_table([f"{n}_{CHANNELS}_f{best_f}" for n in data], f"stock_{CHANNELS}_f{best_f}", val)
    log("harsha (same VAL, PolyT 3×): stock 0.150 · real_only_polyt 0.385 (two-pass 0.399)")
    log("JOB2_DONE")


if __name__ == "__main__":
    main()
