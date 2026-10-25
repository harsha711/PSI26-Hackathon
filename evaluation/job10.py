"""Hazel job 10 (v3, team split): replicate the first synthetic win, and add DAPI. Menus (PSI_EXP), each one submit:

  rep1, rep2, rep3   the 3 % replication. Job 8 found synthetic pretraining lifts 3 real crops from 0.277 to 0.337
                     (+0.060, one run, the TOP crop of each DEV sample). Each menu draws a different random 3 % pick
                     (1 random team crop per DEV sample, seed k) and trains the pair on exactly those crops:
                       v2_r03_s{k}        real only, fresh cpsam_v2
                       v2_d2bg_r03_s{k}   start from job 7's v2_d2bg (synthetic only), then the same crops
  both               PolyT + DAPI (run with PSI_CHANNELS=both). Teammates measured +0.02 for two channels (Harsha
                     0.385 → 0.403, Pratham 0.420 → 0.444). r3_tiles_both = recipe v2 on both channels. Scored on VAL
                     at plain 3× and with the best inference (2×3×6 merge, cellprob 1, flow 0.4, isolation gap 2),
                     next to r3_tiles (PolyT) re-scored the same way so every pair has strict-metric blocks. Writes the
                     card final_candidates/samarth_v2_both/card.json (VAL number filled in) for job 9.

Pre-registered (RESULTS E20, written 2026-10-24 ~15:50, before any job 10 result):
  replication: "synthetic pretraining helps at 3 %" holds if the mean Δ over the 4 pairs (job 8's top-crop pair +
               seeds 1-3) is > 0.02 AP AND at least 3 of 4 pairs are positive. Each pair also gets its strict CI.
  both:        adopt PolyT+DAPI for our candidate if best-inference Δ (both − PolyT) > 0 AND its strict ΔF1 CI excludes 0;
               otherwise keep samarth_v2 (PolyT) and report the difference.
Resumable: finished models and scores are reused on re-submit. TEST is NOT touched.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import CHANNELS, OUT, QUICK, log, pooled, score_pred, score_run, split_lists, strict_delta_ci, train_f  # noqa: E402
from job2 import BATCH, NIMG, summary_table, synth_tiles, train_budget  # noqa: E402
from job4 import SCALE_SETS, MS_KEY  # noqa: E402
from job6 import load  # noqa: E402
from job7 import crops  # noqa: E402

EXP = os.environ.get("PSI_EXP", "rep1")
MDIR = OUT / "models"
PRE = MDIR / "models" / "v2_d2bg"
BEST = dict(cellprob_threshold=1.0, flow_threshold=0.4)
GAP = 2
MS = SCALE_SETS[MS_KEY]
NF = 0.02
FINAL = Path(os.environ.get("PSI_FINAL_DIR", "/gpfs_common/share01/nwiai/psi_hackathon/final_candidates"))


def train(name, x, y, f, epochs, init=None, channels=CHANNELS):
    from psi import cp
    final = MDIR / "models" / name
    if final.exists():
        log(f"{name}: model exists, skipping training")
    else:
        log(f"{name}: {len(x)} crops, {epochs} epochs × {NIMG}, batch {BATCH}, min_train_masks 1, channels {channels}"
            + (f", starting from {Path(init).name}" if init else ", fresh cpsam_v2"))
        path, losses, secs = cp.finetune(x, y, name, MDIR, n_epochs=epochs, nimg_per_epoch=NIMG, batch_size=BATCH,
                                         lr=1e-5, wd=0.1, log=log, min_train_masks=1, init=init)
        (OUT / f"train_{name}.json").write_text(json.dumps(dict(path=str(path), minutes=round(secs / 60, 1),
                                                                losses=losses, n_tiles=len(x), epochs=epochs,
                                                                channels=channels, recipe="v2",
                                                                init=str(init) if init else None)))
    _, val, _ = split_lists()
    net = cp.model(path=final, gpu=True)
    score_run(net, f"{name}_{channels}_f{f}", val, f, channels)
    del net


# ---------------------------------------------------------------- replication
def rep(k, f, epochs):
    if not PRE.exists():
        log(f"rep{k} needs job 7 synth's v2_d2bg ({PRE}); not found → nothing to do")
        return
    per = crops(f, {})
    rng = np.random.default_rng(k)
    xs, ys = [], []
    for n, (x, y) in per.items():
        if not x:
            continue
        i = int(rng.integers(len(x)))
        xs.append(x[i])
        ys.append(y[i])
        log(f"seed {k}: callus_{n} crop {i} of {len(x)} ({len(np.unique(y[i])) - 1} cells)")
    train(f"v2_r03_s{k}", xs, ys, f, epochs)
    train(f"v2_d2bg_r03_s{k}", xs, ys, f, epochs, init=PRE)


def rep_summary(f, val):
    pairs = [("v2_low03", "v2_d2bg_low03", "top crops (job 8)")] + \
            [(f"v2_r03_s{k}", f"v2_d2bg_r03_s{k}", f"random pick, seed {k}") for k in (1, 2, 3)]
    r = lambda n: f"{n}_{CHANNELS}_f{f}"
    log("-- synthetic pretraining at 3 % annotation, paired on the same crops (Δ = synthetic→real − real only)")
    deltas = []
    for a, b, what in pairs:
        ra, rb = load(r(a), val), load(r(b), val)
        if not (ra and rb):
            log(f"   {what:<22} not scored yet ({a} / {b})")
            continue
        apa, apb = pooled(ra, "AP_strict"), pooled(rb, "AP_strict")
        ci = strict_delta_ci(r(a), r(b), val)
        deltas.append(apb - apa)
        log(f"   {what:<22} real only {apa:.3f} → synthetic→real {apb:.3f}  Δ {apb - apa:+.3f}  strict ΔF1 CI "
            + (f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "n/a (scored before strict blocks existed)"))
    if deltas:
        m, pos = float(np.mean(deltas)), sum(d > 0 for d in deltas)
        ok = len(deltas) == 4 and m > NF and pos >= 3
        log(f"RULE replication: {len(deltas)} of 4 pairs scored, mean Δ {m:+.3f} AP, {pos} positive → "
            + ("REPLICATES" if ok else "not yet" if len(deltas) < 4 else "DOES NOT REPLICATE"))


# ---------------------------------------------------------------- both channels
def best_inference(net, run, channels, f):
    """2×3×6 merge with tuned thresholds + isolation filter (job 8 clean's setting), scored on VAL."""
    from psi import cp, io
    _, val, _ = split_lists()
    for n in val:
        if (OUT / "scores" / f"{run}__callus_{n}.json").exists():
            continue
        d, p, m = io.load_sample("callus", n)
        t = time.time()
        preds = [cp.segment(net, p, d, f=s, channels=channels, **BEST)[0] for s in MS]
        pred = cp.drop_isolated(cp.merge_scales(preds, MS), GAP, 3)
        score_pred(run, n, m, pred, MS_KEY + "_tuned", channels, time.time() - t)
        del d, p, m, preds, pred


def both(f, epochs):
    from psi import cp
    _, val, _ = split_lists()
    if CHANNELS != "both":
        log("menu 'both' must run with PSI_CHANNELS=both (job10_both.sbatch sets it) → nothing to do")
        return
    per = crops(f, {})
    xs = [x for n in per for x in per[n][0]]
    ys = [y for n in per for y in per[n][1]]
    log(f"r3_tiles_both: {len(xs)} team crops, input [PolyT, DAPI]")
    train("r3_tiles_both", xs, ys, f, epochs, channels="both")
    for name, ch in (("r3_tiles", "polyt"), ("r3_tiles_both", "both")):
        path = MDIR / "models" / name
        if not path.exists():
            log(f"{name} not found; skipped")
            continue
        net = cp.model(path=path, gpu=True)
        score_run(net, f"j10_{name}_3x", val, f, ch)
        best_inference(net, f"j10_{name}_best", ch, f)
        del net
    res = load("j10_r3_tiles_both_best", val)
    if res and not QUICK:
        ap = round(pooled(res, "AP_strict"), 3)
        d = FINAL / "samarth_v2_both"
        card = dict(name="samarth_v2_both", owner="samarth", model=str(MDIR / "models" / "r3_tiles_both"),
                    channels="both", channel_order="polyt_dapi", inference="merge", scales=list(MS),
                    cellprob_threshold=BEST["cellprob_threshold"], flow_threshold=BEST["flow_threshold"],
                    isolation_gap=GAP, val_ap_expected=ap,
                    notes="recipe v2 (team crops + batch 8), PolyT+DAPI, 2x3x6 merge, job 8 clean's tuned inference")
        if not (d / "card.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            (d / "card.json").write_text(json.dumps(card, indent=1))
            log(f"wrote card {d / 'card.json'} (val_ap_expected {ap})")
        else:
            log(f"card {d / 'card.json'} exists; not overwritten")


def both_summary(val):
    runs = ["j10_r3_tiles_3x", "j10_r3_tiles_both_3x", "j10_r3_tiles_best", "j10_r3_tiles_both_best"]
    summary_table(runs[1:], runs[0], val, label="r3_tiles PolyT 3×")
    for a, b, what in (("j10_r3_tiles_3x", "j10_r3_tiles_both_3x", "plain 3×"),
                       ("j10_r3_tiles_best", "j10_r3_tiles_both_best", "best inference")):
        ra, rb = load(a, val), load(b, val)
        if not (ra and rb):
            continue
        apa, apb = pooled(ra, "AP_strict"), pooled(rb, "AP_strict")
        ci = strict_delta_ci(a, b, val)
        line = f"PolyT {apa:.3f} → PolyT+DAPI {apb:.3f}  Δ {apb - apa:+.3f}  strict ΔF1 CI " + \
               (f"[{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "n/a")
        if what == "best inference":
            ok = ci is not None and apb > apa and ci[0] > 0
            log(f"RULE both channels ({what}): {line} → " + ("ADOPT samarth_v2_both" if ok else "keep samarth_v2 (PolyT)"))
        else:
            log(f"   {what}: {line}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not ((OUT / "best_f.json").exists() and (OUT / "split_callus.json").exists()):
        log("job 1's baselines aren't finished; job 10 needs them.")
        sys.exit(1)
    t = time.time()
    f = train_f()
    _, val, _ = split_lists()
    log(f"job 10 menu {EXP}; recipe v2, scale {f}×, channels {CHANNELS}, VAL {val}")
    MDIR.mkdir(parents=True, exist_ok=True)
    sx, sy = synth_tiles(200)              # only used if the shared speed check hasn't run
    epochs = train_budget(MDIR, ["x"], sx, sy)
    del sx, sy
    log(f"================ JOB 10 ({EXP}) ================")
    if EXP.startswith("rep"):
        rep(int(EXP[3:]), f, epochs)
        log(f"================ JOB 10 SUMMARY ({EXP}; VAL {val}; strict AP@0.5) ================")
        rep_summary(f, val)
    else:
        both(f, epochs)
        log(f"================ JOB 10 SUMMARY ({EXP}; VAL {val}; strict AP@0.5) ================")
        both_summary(val)
    log(f"JOB10_DONE ({EXP}, {(time.time() - t) / 60:.0f} min)")
