"""Hazel job 8 (v3, team split): narrow on wins after job 6 (recipe v2 = r3_tiles, 0.401). Three menus (PSI_EXP),
each one Job Composer submit, independent of each other and of job 7 (except two comparison rows):

  clean   no training. Inference settings for r3_tiles, tuned on SPARE 6,10 (never used so far), applied once
          to VAL: cellprob ∈ {-1,0,1} × flow ∈ {0.4,0.6} × isolation filter gap ∈ {off,2,5} working px
          (drop predicted cells with no other cell within the gap: every annotated callus cell touches a
          neighbour). The chosen setting is applied to r3_tiles at plain 3× and to its 2×3×6 merge.
  zero    no human labels at all (self-training). Teacher = stock cpsam_v2 2×3×6 merge + isolation filter on
          the DEV *images* (annotations ignored) → pseudo-label crops → st1 (fresh cpsam_v2, recipe v2);
          round 2: st1 at 3× + filter → st2.
  less    how little annotation is enough: v2_low03 (1 top crop per DEV sample, ≈3 %) · v2_scat10 (10 % of each
          sample's crops at random = scattered, vs job 7's strip v2_low10) · v2_low03_st (teacher v2_low03 pseudo-
          labels all of DEV, true labels kept in the annotated crop → student).

Pseudo-label crops (zero, less): 256-px windows, stride 128, ≥ 50 % covered by pseudo cells (30 % if that gives
< 16 crops), ≥ 3 cells. Team crops use ≥ 20 % of complete annotation; pseudo-labels miss cells, so denser windows. Pseudo-label quality
vs the real DEV masks is logged as a diagnostic only, never used to choose anything.

Pre-registered (RESULTS E13, written 2026-10-24 before any job 8 result):
  nf = job 7's |v2_rep − r3_tiles| AP, at least 0.02 (amended 12:55 before results: Adit's properly seeded repeats
       vary 0.017-0.035; our "reordered tiles" repeats underestimate training noise because Cellpose reseeds per epoch).
  clean: the SPARE-best setting is adopted only if its VAL ΔF1 vs the default has a CI excluding 0.
  zero:  "self-training works with zero labels" if st1 or st2 beats stock ms236 by > nf AP with ΔF1 CI excluding 0.
  less:  scattered beats strip if v2_scat10 − v2_low10 > nf AP and CI excludes 0; "3 % is enough" if the ΔF1 CI of
         v2_low03 vs r3_tiles lies above −0.02; self-training helps if v2_low03_st − v2_low03 > nf AP, CI excludes 0;
         synthetic pretraining helps at 3 % if v2_d2bg_low03 − v2_low03 > nf AP, CI excludes 0 (needs job 7 synth).
Resumable: finished models, pseudo-labels and scores are reused on re-submit. TEST is NOT touched.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import CHANNELS, OUT, QUICK, log, pooled, score_pred, score_run, split_lists, train_f  # noqa: E402
from job2 import BATCH, NIMG, summary_table, synth_tiles, train_budget  # noqa: E402
from job4 import MS_KEY, SCALE_SETS  # noqa: E402
from job6 import TEAM_TILES, diagnostic, load  # noqa: E402
from job7 import BASE, crops, r  # noqa: E402

EXP = os.environ.get("PSI_EXP", "clean")
CPROB, FLOW, GAPS = (-1.0, 0.0, 1.0), (0.4, 0.6), (None, 2, 5)
DEFAULT = (0.0, 0.4, None)                 # Cellpose's defaults, no filter
GAP = 2                                    # isolation filter used on pseudo-labels (fixed before results)
COVERS = (0.5, 0.3)                        # pseudo-crop coverage ladder: next step only if < MIN_CROPS crops
MIN_CROPS = 16
PSIZE = 256                                # pseudo crops: Cellpose trains on 256-px windows anyway
MS = SCALE_SETS[MS_KEY]
NF_MIN = 0.02                              # training noise floor (amended 12:55, before any job 8 result)
MDIR = OUT / "models"
PSEUDO = OUT / "pseudo"


def tag(s):
    c, fl, g = s
    return f"cp{c:+.0f}_fl{fl}_g{g if g is not None else 'off'}"


def segment_merged(net, p, d, scales, **kw):
    from psi import cp
    preds = [cp.segment(net, p, d, f=g, channels=CHANNELS, **kw)[0] for g in scales]
    return preds[0] if len(scales) == 1 else cp.merge_scales(preds, scales)


# ---------------------------------------------------------------- clean
def clean(f):
    from psi import cp, io
    dev, val, spare = split_lists()
    tune = spare or dev                     # QUICK: no SPARE on the Mac → callus_9, logged
    if not spare:
        log(f"QUICK: no SPARE samples here → tuning on DEV {dev} (Hazel tunes on SPARE 6,10)")
    path = MDIR / "models" / BASE
    if not path.exists():
        log(f"clean skipped: {BASE} (job 6) not found")
        return None
    net = cp.model(path=path, gpu=True)
    grid = [(c, fl, g) for c in CPROB for fl in FLOW for g in GAPS]
    for n in tune:
        d = p = m = None
        for c in CPROB:
            for fl in FLOW:
                runs = [f"{BASE}_{CHANNELS}_tune_{tag((c, fl, g))}" for g in GAPS]
                if all((OUT / "scores" / f"{x}__callus_{n}.json").exists() for x in runs):
                    continue
                if d is None:
                    d, p, m = io.load_sample("callus", n)
                pred, secs = cp.segment(net, p, d, f=f, channels=CHANNELS, cellprob_threshold=c, flow_threshold=fl)
                for g, run in zip(GAPS, runs):
                    score_pred(run, n, m, cp.drop_isolated(pred, g, f), f, CHANNELS, secs)
        del d, p, m
    ap = {s: pooled({n: json.loads((OUT / "scores" / f"{BASE}_{CHANNELS}_tune_{tag(s)}__callus_{n}.json").read_text())
                     for n in tune}, "AP_strict") for s in grid}
    best = max(ap, key=ap.get)
    log(f"tuning on {tune} (pooled strict AP): default {tag(DEFAULT)} {ap[DEFAULT]:.3f} · best {tag(best)} {ap[best]:.3f}")
    for s in sorted(ap, key=ap.get, reverse=True)[:6]:
        log(f"   {tag(s):<22} {ap[s]:.3f}")
    (OUT / "clean_choice.json").write_text(json.dumps(dict(best=best, tag=tag(best), tune=tune,
                                                           ap={tag(s): v for s, v in ap.items()})))
    # VAL, once: plain 3× and the 2×3×6 merge, default vs chosen
    score_run(net, r(BASE), val, f)
    c, fl, g = best
    for n in val:
        runs = {"plain": f"{BASE}_{CHANNELS}_tuned", "ms": f"{BASE}_{CHANNELS}_{MS_KEY}_tuned",
                "ms_def": f"{BASE}_{CHANNELS}_{MS_KEY}"}
        if all((OUT / "scores" / f"{x}__callus_{n}.json").exists() for x in runs.values()):
            continue
        d, p, m = io.load_sample("callus", n)
        t = time.time()
        tuned = {s: cp.segment(net, p, d, f=s, channels=CHANNELS, cellprob_threshold=c, flow_threshold=fl)[0] for s in MS}
        score_pred(runs["plain"], n, m, cp.drop_isolated(tuned[f], g, f), f, CHANNELS, time.time() - t)
        score_pred(runs["ms"], n, m, cp.drop_isolated(cp.merge_scales([tuned[s] for s in MS], MS), g, f),
                   MS_KEY, CHANNELS, time.time() - t)
        if not (OUT / "scores" / f"{runs['ms_def']}__callus_{n}.json").exists():
            score_pred(runs["ms_def"], n, m, segment_merged(net, p, d, MS), MS_KEY, CHANNELS, time.time() - t)
        del d, p, m, tuned
    return best


# ---------------------------------------------------------------- pseudo-labels
def pseudo_label(net, teacher, n, scales, f):
    """Working-scale pseudo-label mask for DEV image n (cached); annotations are not used."""
    from psi import cp, io
    fp = PSEUDO / f"{teacher}_{n}.npy"
    if fp.exists():
        return np.load(fp)
    d, p, _ = io.load_sample("callus", n)
    full = cp.drop_isolated(segment_merged(net, p, d, scales), GAP, f)
    w = io.down_mask(full, f)
    PSEUDO.mkdir(parents=True, exist_ok=True)
    np.save(fp, w)
    return w


def pseudo_quality(teacher, n, pm, f):
    """Diagnostic only: pseudo-labels vs the real DEV annotation at working scale."""
    from psi import evaluate as ev, io
    _, _, m = io.load_sample("callus", n)
    sc, _ = ev.score_arrays(io.down_mask(m, f), pm, [1e9, 2e9])
    s = sc["iou0.5"]
    log(f"   pseudo-labels {teacher} callus_{n} vs real masks (diagnostic): P {s['P']:.2f} R {s['R']:.2f} "
        f"({len(np.unique(pm)) - 1} pseudo cells)")


def pseudo_crops(n, pm, f, keep=None, cover=COVERS[0]):
    """256-px windows (stride 128) from DEV image n with pseudo-labels pm, ≥ `cover` covered, ≥ 3 cells.
    keep = (y, x, size, true working mask): that window gets the true labels instead (less menu)."""
    from psi import cp, evaluate as ev, io
    d, p, _ = io.load_sample("callus", n)
    P, D = io.down_image(p, f), io.down_image(d, f)
    del d, p
    H, W = min(P.shape[0], pm.shape[0]), min(P.shape[1], pm.shape[1])
    pm = pm[:H, :W].copy()
    if keep is not None:
        y, x, s, tm = keep
        pm[y:y + s, x:x + s] = np.where(tm > 0, tm + pm.max() + 1, 0)
    size = PSIZE
    xs, ys = [], []
    for y in range(0, H - size + 1, size // 2):
        for x in range(0, W - size + 1, size // 2):
            mm = pm[y:y + size, x:x + size]
            if (mm > 0).mean() < cover or len(np.unique(mm)) - 1 < 3:
                continue
            xs.append(cp.stack(P[y:y + size, x:x + size], D[y:y + size, x:x + size], CHANNELS))
            ys.append(ev.relabel(mm)[0].astype(np.uint16))
    log(f"   pseudo crops callus_{n}: {len(xs)} ({size} px, stride {size // 2}, ≥ {cover:.0%} covered, ≥ 3 cells)")
    return xs, ys


def train(name, x, y, f, epochs, init=None):
    from psi import cp
    final = MDIR / "models" / name
    if final.exists():
        log(f"{name}: model exists, skipping training")
    elif not x:
        log(f"{name} skipped: no training crops")
        return False
    else:
        log(f"{name}: {len(x)} crops, {epochs} epochs × {NIMG}, batch {BATCH}, min_train_masks 1")
        path, losses, secs = cp.finetune(x, y, name, MDIR, n_epochs=epochs, nimg_per_epoch=NIMG, batch_size=BATCH,
                                         lr=1e-5, wd=0.1, log=log, min_train_masks=1, init=init)
        (OUT / f"train_{name}.json").write_text(json.dumps(dict(path=str(path), minutes=round(secs / 60, 1),
                                                                losses=losses, n_tiles=len(x), epochs=epochs,
                                                                recipe="v2", init=str(init) if init else None)))
    _, val, _ = split_lists()
    net = cp.model(path=final, gpu=True)
    score_run(net, r(name), val, f)
    del net
    return True


def self_train(student, teacher, net, scales, f, epochs, keep=None):
    dev, _, _ = split_lists()
    if (MDIR / "models" / student).exists():
        return train(student, [], [], f, epochs)
    pms = {}
    for n in dev:
        pms[n] = pseudo_label(net, teacher, n, scales, f)
        pseudo_quality(teacher, n, pms[n], f)
    for cover in COVERS:
        xs, ys = [], []
        for n in dev:
            x, y = pseudo_crops(n, pms[n], f, keep.get(n) if keep else None, cover)
            xs += x
            ys += y
        if len(xs) >= MIN_CROPS:
            break
        log(f"   only {len(xs)} pseudo crops at ≥ {cover:.0%} coverage (< {MIN_CROPS})"
            + (" → next coverage step" if cover != COVERS[-1] else " → training on what there is"))
    return train(student, xs, ys, f, epochs)


# ---------------------------------------------------------------- menus
def zero(f, epochs):
    from psi import cp
    stock = cp.model(gpu=True)
    log(f"zero labels: teacher = stock cpsam_v2 {MS_KEY} merge + isolation filter (gap {GAP}) on DEV images")
    self_train("st1", f"stock_{MS_KEY}", stock, MS, f, epochs)
    del stock
    if (MDIR / "models" / "st1").exists():
        t = cp.model(path=MDIR / "models" / "st1", gpu=True)
        self_train("st2", "st1", t, (f,), f, epochs)


def less(f, epochs):
    from psi import cp
    per = crops(f, {})
    low03 = ([x[0] for x, _ in per.values() if x], [y[0] for x, y in per.values() if x])
    rng = np.random.default_rng(0)
    sx, sy = [], []
    for n, (x, y) in per.items():
        k = max(int(round(0.10 * len(x))), 1)
        pick = sorted(rng.choice(len(x), k, replace=False).tolist()) if x else []
        sx += [x[i] for i in pick]
        sy += [y[i] for i in pick]
        log(f"scattered 10 % of callus_{n}: crops {pick} of {len(x)}")
    train("v2_low03", *low03, f, epochs)
    train("v2_scat10", sx, sy, f, epochs)
    if (MDIR / "models" / "v2_low03").exists():
        keep = {}
        dev, _, _ = split_lists()
        p = {k: v for k, v in TEAM_TILES.items() if k != "min_train_masks"}
        for n in dev:
            x, y, where = cp.real_tiles("callus", [n], f=f, channels=CHANNELS, pos=True, **p)
            if not x and QUICK:
                x, y, where = cp.real_tiles("callus", [n], f=f, channels=CHANNELS, pos=True,
                                            **dict(p, size=256, stride=256))
            if x:
                keep[n] = (where[0][1], where[0][2], y[0].shape[0], y[0])
        t = cp.model(path=MDIR / "models" / "v2_low03", gpu=True)
        self_train("v2_low03_st", "v2_low03", t, (f,), f, epochs, keep)
    # two-stage (Harsha's cal_then_real: synthetic-only pretraining → real) at 3 % annotation: starts from job 7
    # synth's v2_d2bg; skipped until that model exists (re-submit job8_less after job 7 synth finishes)
    pre = MDIR / "models" / "v2_d2bg"
    if pre.exists():
        train("v2_d2bg_low03", *low03, f, epochs, init=pre)
    else:
        log("v2_d2bg_low03 skipped: job 7 synth's v2_d2bg is not trained yet → re-submit job8_less afterwards")


# ---------------------------------------------------------------- summary
def verdict(new, base, val):
    from psi import evaluate as ev
    a, b = load(base, val), load(new, val)
    if not (a and b):
        return None
    blocks = lambda run: [np.load(OUT / "scores" / f"{run}__callus_{s}_blocks.npy") for s in val]
    ci = ev.paired_bootstrap_delta(blocks(base), blocks(new), n=1000)
    return pooled(b, "AP_strict") - pooled(a, "AP_strict"), ci


def rule(label, new, base, val, kind, nf):
    v = verdict(new, base, val)
    if v is None:
        log(f"RULE {label}: {new} or {base} not scored yet")
        return
    d, ci = v
    ok = (ci[0] > -0.02) if kind == "equiv" else (d > nf and ci[0] > 0) if kind == "gain" else ci[0] > 0
    word = {"equiv": ("ENOUGH", "measurable loss"), "gain": ("YES", "no clear gain"), "adopt": ("ADOPT", "keep default")}[kind]
    log(f"RULE {label}: {new} − {base} = {d:+.3f} AP (nf {nf:.3f}), ΔF1 CI [{ci[0]:+.3f},{ci[1]:+.3f}] → "
        + (word[0] if ok else word[1]))


def summary(f, best):
    _, val, _ = split_lists()
    log(f"================ JOB 8 SUMMARY ({EXP}; recipe v2; VAL {val}; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    v = verdict(r("v2_rep"), r(BASE), val)
    nf = max(abs(v[0]), NF_MIN) if v else NF_MIN
    log(f"noise floor nf = {nf:.3f} (floor {NF_MIN}: properly seeded repeats vary 0.017-0.035, Adit/Harsha)"
        + ("" if v else "; job 7's v2_rep not scored yet"))
    if EXP == "clean":
        if best is not None:
            log(f"chosen on SPARE: {tag(best)}")
        runs = [f"{BASE}_{CHANNELS}_tuned", f"{BASE}_{CHANNELS}_{MS_KEY}", f"{BASE}_{CHANNELS}_{MS_KEY}_tuned"]
        summary_table(runs, r(BASE), val, label=f"{BASE} default")
        rule("clean (plain)", f"{BASE}_{CHANNELS}_tuned", r(BASE), val, "adopt", nf)
        rule("clean (merge)", f"{BASE}_{CHANNELS}_{MS_KEY}_tuned", f"{BASE}_{CHANNELS}_{MS_KEY}", val, "adopt", nf)
        diagnostic([r(BASE)] + runs, val)
        cands = [r(BASE)] + runs
        aps = {c: pooled(load(c, val), "AP_strict") for c in cands if load(c, val)}
        if aps:
            top = max(aps, key=aps.get)
            log(f"FINAL CANDIDATE (best VAL, to freeze for TEST): {top} AP {aps[top]:.3f}")
    elif EXP == "zero":
        summary_table([r(n) for n in ("ft_d2", "st1", "st2")] + [f"stock_{CHANNELS}_{MS_KEY}"], r("stock"), val)
        log(f"-- vs the teacher (stock {MS_KEY})")
        summary_table([r("st1"), r("st2")], f"stock_{CHANNELS}_{MS_KEY}", val, label=f"stock {MS_KEY}")
        for n in ("st1", "st2"):
            rule("zero labels", r(n), f"stock_{CHANNELS}_{MS_KEY}", val, "gain", nf)
        diagnostic([r(n) for n in ("stock", "ft_d2", "st1", "st2")], val)
    else:
        summary_table([r(n) for n in (BASE, "v2_low10", "v2_low03", "v2_scat10", "v2_low03_st", "v2_d2bg_low03")],
                      r("stock"), val)
        log(f"-- vs {BASE} (all DEV crops)")
        summary_table([r(n) for n in ("v2_low10", "v2_scat10", "v2_low03", "v2_low03_st", "v2_d2bg_low03")], r(BASE), val,
                      label=BASE)
        rule("scattered vs strip", r("v2_scat10"), r("v2_low10"), val, "gain", nf)
        rule("3 % enough", r("v2_low03"), r(BASE), val, "equiv", nf)
        rule("self-training on 3 %", r("v2_low03_st"), r("v2_low03"), val, "gain", nf)
        rule("synthetic pretraining at 3 %", r("v2_d2bg_low03"), r("v2_low03"), val, "gain", nf)
        diagnostic([r(n) for n in (BASE, "v2_low10", "v2_low03", "v2_scat10", "v2_low03_st")], val)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not ((OUT / "best_f.json").exists() and (OUT / "split_callus.json").exists()):
        log("job 1's baselines aren't finished; job 8 needs them.")
        sys.exit(1)
    t = time.time()
    f = train_f()
    log(f"job 8 menu {EXP}; recipe v2, scale {f}×, {CHANNELS}")
    best = None
    if EXP == "clean":
        best = clean(f)
    else:
        MDIR.mkdir(parents=True, exist_ok=True)
        sx, sy = synth_tiles(200)              # only used if the shared speed check hasn't run
        epochs = train_budget(MDIR, ["st1", "st2"] if EXP == "zero" else ["v2_low03", "v2_scat10", "v2_low03_st"],
                              sx, sy)
        del sx, sy
        (zero if EXP == "zero" else less)(f, epochs)
    summary(f, best)
    log(f"JOB8_DONE ({EXP}, {(time.time() - t) / 60:.0f} min)")
