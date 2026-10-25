"""Hazel job 6 (v3, team split): recipe test. Why is our real-only 0.341 when the team's is ~0.38?

A 2×2 on real DEV 9,3,4 only, scored on VAL 1,2 at 3× (TEST untouched):
                       our tiles                          team tiles
                       (256 px, stride 192, ≥90 % ann.,   (512 px, stride 512, ≥20 % ann.,
                        ≥5 cells, min_train_masks 5)       ≥3 cells, min_train_masks 1)
  our optimizer        ft_real (job 2, reused)            r3_tiles
  (batch 8, speedcheck.json epochs × 800)
  team optimizer       r4_train                           r2_team  (harsha's recipe, expect ~0.38)
  (batch 1, 30 epochs × 100)

Diagnostic for the main hypothesis (RESULTS E08): our recall matches the team's, so the gap should
be predictions in unannotated tissue, which the strict team metric counts as errors. For each model
the job prints strict AP, ignore-rule AP, their gap, and how many predictions landed outside the
annotation ('ignored' in the score files).

Pre-registered rule (RESULTS E09, written before results): recipe v2 = the arm with the highest pooled
strict AP among {ft_real, r2_team, r3_tiles, r4_train}; it replaces ft_real only if the paired-bootstrap
95 % CI of ΔF1 vs ft_real excludes 0; ties within 0.005 AP go to the faster arm. → OUT/recipe_v2.json
Resumable: trained models and finished scores are reused on re-submit.
"""
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import CHANNELS, OUT, QUICK, log, pooled, score_run, split_lists, train_f  # noqa: E402
from job2 import BATCH, NIMG, summary_table, synth_tiles, train_budget  # noqa: E402

OUR_TILES = dict(size=256, stride=192, min_fg=0.9, min_cells=5, min_train_masks=5)
TEAM_TILES = dict(size=512, stride=512, min_fg=0.2, min_cells=3, min_train_masks=1)
TEAM_OPT = dict(batch_size=1, n_epochs=2 if QUICK else 30, nimg_per_epoch=8 if QUICK else 100)
ARMS = {"r2_team": ("team", "team"), "r3_tiles": ("team", "ours"), "r4_train": ("ours", "team")}
TIE = 0.005


def tiles(kind, f, cache):
    """Real DEV tiles for one selection rule (cached across arms)."""
    from psi import cp
    if kind in cache:
        return cache[kind]
    dev, _, _ = split_lists()
    p = dict(OUR_TILES if kind == "ours" else TEAM_TILES)
    p.pop("min_train_masks")
    x, y = cp.real_tiles("callus", dev, f=f, channels=CHANNELS, **p)
    if not x and QUICK and kind == "team":     # the Mac's tiny callus_9 at 6× may have no 512 windows
        p.update(size=256, stride=256)
        log("QUICK: no 512-px team crops at this scale → 256-px windows with the team's other rules")
        x, y = cp.real_tiles("callus", dev, f=f, channels=CHANNELS, **p)
    cells = [len(np.unique(m)) - 1 for m in y]
    fg = [float((m > 0).mean()) for m in y]
    log(f"{kind} tiles {p}: {len(x)} tiles, cells/tile median {int(np.median(cells)) if cells else 0} "
        f"(total {sum(cells)}), annotated fraction median {np.median(fg) if fg else 0:.2f}")
    cache[kind] = (x, y, p)
    return cache[kind]


def train_arms(f, val):
    from psi import cp
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    epochs = None
    cache = {}
    for name, (tk, opt) in ARMS.items():
        final = mdir / "models" / name
        if final.exists():
            log(f"{name}: model exists, skipping training")
        else:
            x, y, p = tiles(tk, f, cache)
            if opt == "ours":
                if epochs is None:
                    sx, sy = synth_tiles(200)          # only used if the shared speed check hasn't run
                    epochs = train_budget(mdir, list(ARMS), sx, sy)
                    del sx, sy
                o = dict(batch_size=BATCH, n_epochs=epochs, nimg_per_epoch=NIMG)
            else:
                o = dict(TEAM_OPT)
            mtm = (OUR_TILES if tk == "ours" else TEAM_TILES)["min_train_masks"]
            est = o["n_epochs"] * o["nimg_per_epoch"] * (0.1 if o["batch_size"] > 1 else 0.15) / 60
            log(f"{name}: {tk} tiles ({len(x)}) + {opt} optimizer {o}, min_train_masks {mtm}; "
                f"rough L40S estimate {est:.0f} min")
            path, losses, secs = cp.finetune(x, y, name, mdir, lr=1e-5, wd=0.1, log=log, min_train_masks=mtm, **o)
            (OUT / f"train_{name}.json").write_text(json.dumps(dict(
                path=str(path), minutes=round(secs / 60, 1), losses=losses, n_tiles=len(x), tiles=tk,
                tile_params=p, optimizer=o, min_train_masks=mtm)))
        net = cp.model(path=final, gpu=True)
        score_run(net, f"{name}_{CHANNELS}_f{f}", val, f)
        del net


def load(run, val):
    files = [OUT / "scores" / f"{run}__callus_{n}.json" for n in val]
    if not all(p.exists() for p in files):
        return None
    return {n: json.loads(p.read_text()) for n, p in zip(val, files)}


def diagnostic(runs, val):
    """Strict vs ignore-rule AP and predictions outside the annotation, pooled over VAL."""
    log(f"-- where the errors are (pooled VAL; 'outside' = unmatched predictions with < 50 % of their "
        f"pixels on annotated tissue, counted as errors only by the strict metric)")
    log(f"{'run':<22}{'strict AP':>10}{'ignore AP':>10}{'gap':>7}{'outside':>9}{'FP in':>7}{'FN':>7}"
        f"{'TP':>7}{'P strict':>9}{'R':>6}")
    for run in runs:
        r = load(run, val)
        if r is None:
            log(f"{run:<22} (no scores)")
            continue
        s = lambda k: sum(v["iou0.5"][k] for v in r.values())
        tp, fp, fn, fpa, ign = s("TP"), s("FP"), s("FN"), s("FP_all"), s("ignored")
        strict, ignore = tp / max(tp + fpa + fn, 1), tp / max(tp + fp + fn, 1)
        log(f"{run:<22}{strict:>10.3f}{ignore:>10.3f}{ignore - strict:>7.3f}{ign:>9}{fp:>7}{fn:>7}{tp:>7}"
            f"{tp / max(tp + fpa, 1):>9.3f}{tp / max(tp + fn, 1):>6.3f}")


def decide(f, val):
    from psi import evaluate as ev
    r = lambda n: f"{n}_{CHANNELS}_f{f}"
    cands = ["ft_real"] + list(ARMS)
    ap, mins = {}, {}
    for n in cands:
        res = load(r(n), val)
        if res is None:
            continue
        ap[n] = pooled(res, "AP_strict")
        t = OUT / f"train_{n}.json"
        mins[n] = json.loads(t.read_text()).get("minutes", 1e9) if t.exists() else 1e9
    if "ft_real" not in ap:
        log("recipe decision skipped: ft_real (job 2) scores missing")
        return
    best = max(ap, key=ap.get)
    tied = [n for n in ap if ap[best] - ap[n] <= TIE]
    best = min(tied, key=lambda n: mins[n])
    blocks = lambda n: [np.load(OUT / "scores" / f"{r(n)}__callus_{s}_blocks.npy") for s in val]
    ci = [0.0, 0.0] if best == "ft_real" else ev.paired_bootstrap_delta(blocks("ft_real"), blocks(best), n=1000)
    chosen = best if best != "ft_real" and ci[0] > 0 else "ft_real"
    reason = ("ft_real is best" if best == "ft_real" else
              f"{best} best (AP {ap[best]:.3f} vs ft_real {ap['ft_real']:.3f}); ΔF1 CI [{ci[0]:+.3f},{ci[1]:+.3f}] "
              + ("excludes 0 → adopted" if chosen == best else "includes 0 → keep ft_real"))
    tk, opt = ("ours", "ours") if chosen == "ft_real" else ARMS[chosen]
    out = dict(chosen=chosen, best_by_ap=best, tied=tied, ap=ap, ci_vs_ft_real=ci, reason=reason,
               tiles=OUR_TILES if tk == "ours" else TEAM_TILES,
               optimizer=(dict(batch_size=BATCH, nimg_per_epoch=NIMG, n_epochs="speedcheck.json")
                          if opt == "ours" else TEAM_OPT))
    (OUT / "recipe_v2.json").write_text(json.dumps(out, indent=1))
    log(f"RECIPE V2 → {chosen}: {reason}")
    d = lambda n: f"{ap[n] - ap['ft_real']:+.3f}" if n in ap else "n/a"
    log(f"reading: tile effect r3_tiles − ft_real {d('r3_tiles')} · optimizer effect r4_train − ft_real "
        f"{d('r4_train')} · both r2_team − ft_real {d('r2_team')} · reproduction r2_team "
        f"{ap.get('r2_team', float('nan')):.3f} vs team 0.371–0.388")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not ((OUT / "best_f.json").exists() and (OUT / "split_callus.json").exists()):
        log("job 1's baselines aren't finished; job 6 needs them.")
        sys.exit(1)
    t = time.time()
    _, val, _ = split_lists()
    f = train_f()
    log(f"job 6 recipe test: scale {f}×, {CHANNELS}, VAL {val}; team optimizer {TEAM_OPT}")
    train_arms(f, val)
    r = lambda n: f"{n}_{CHANNELS}_f{f}"
    log(f"================ JOB 6 SUMMARY (VAL {val}; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    summary_table([r(n) for n in ["ft_real"] + list(ARMS)], r("stock"), val)
    log("-- vs our current recipe (ft_real)")
    summary_table([r(n) for n in ARMS], r("ft_real"), val, label="ft_real")
    diagnostic([r(n) for n in ["stock", "ft_real"] + list(ARMS)], val)
    decide(f, val)
    log(f"JOB6_DONE ({(time.time() - t) / 60:.0f} min)")
