"""Hazel job 4 (v3, team split): menu of follow-up fine-tune experiments. Pick one with PSI_EXP
(one .sbatch per menu, so each is a single Job Composer submit; menus can run in parallel).

  ablate_a   which generator layers matter? Repaint job 1's saved synthetic masks tile by tile
             (same per-tile seed) with one layer group off, then synthetic-only fine-tunes:
               abl_full (control: all layers, tile-rendered) · abl_no_rim · abl_no_nuclei · abl_no_clutter
  ablate_b   abl_no_optics (blur + camera + regime) · abl_no_brightness (tissue field + per-cell variation)
             · abl_no_wild (p_wild = 0) · rep_synth (job 2's ft_synth data in a different tile order:
             the noise floor; Cellpose re-seeds every epoch, so a plain re-run would be identical)
  lowdata    does synthetic data cut how much annotation you need? Real DEV tiles reduced to the
             top 10 % / 25 % of each sample (a contiguous strip, like annotating one region):
               low10_real · low10_mix · low25_real · low25_mix   (mix = synthetic + real oversampled 1:1)
  fair       rep_synth2 (a third ft_synth draw), then multi-scale inference (2×+3×+6× and 2×+6× merged)
             for stock, ft_real, ft_mix and ft_d2mix, each compared with the same model at plain 3×.
             Submit after jobs 2 and 3 have finished: models that don't exist yet are skipped.
             Then size-based fusion (pre-registered 2026-10-24, before any fused result): "small" = the
             team bin, native area < 5,000 px². Start from a BASE prediction, place its non-small cells,
             then ft_d2's small cells (ft_d2 at plain 3×) on free pixels (drop a cell if > 20 % is taken,
             as in merge_scales), then the base's own small cells where still free. Bases: ft_real at
             plain 3× (ft_real_polyt_fuse_d2small) and ft_real's 2×+3×+6× merge
             (ft_real_polyt_ms236_fuse_d2small). Fusion only counts if it beats ft_real's own ms236
             merge with a paired CI excluding 0 (merging any two predictions can help by itself).
             (ft_real_eq was dropped: the step-cap fix landed before job 2's ft_real ever trained.)

Every model: fresh cpsam_v2, job 2's exact budget (speedcheck.json) and exactly that many images
(sampled with replacement if there are fewer tiles), PolyT at 3×, scored on VAL 1,2.
Knobs: PSI_ABL_MODE=auto (default) trains the ablation arms synthetic-only, unless job 2's ft_synth is
not ≥ 0.03 AP above stock, then on synthetic + real (synth-only arms would all sit near zero);
=synth / =mix force it. PSI_SYN_DIR=synth_d2 uses the learned painter's tiles in the lowdata mixes.
Pre-registered reading rule (research/notes/2026-10-24-0300-skeptic-job4-redteam.md): a difference only
counts if it is bigger than the spread of the three ft_synth draws (ft_synth, rep_synth, rep_synth2)
AND its paired CI excludes 0; otherwise "no clear difference". One run per point; VAL is 2 samples.
Resumable: finished renders, models and scores are reused. TEST is NOT touched.
"""
import glob
import json
import os
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import CHANNELS, OUT, QUICK, log, pooled, score_pred, score_run, split_lists, train_f  # noqa: E402
from job2 import BATCH, NIMG, summary_table, synth_tiles, train_budget  # noqa: E402

EXP = os.environ.get("PSI_EXP", "ablate_a")
ABL_MODE = os.environ.get("PSI_ABL_MODE", "auto")
SYN_DIR = os.environ.get("PSI_SYN_DIR", "synth")

# repaint variants: layers switched off, p_wild
VARIANTS = {
    "abl_full": ((), 0.2),
    "abl_no_rim": (("cytoplasm_rim",), 0.2),
    "abl_no_nuclei": (("nuclei",), 0.2),
    "abl_no_clutter": (("texture", "inclusions", "debris"), 0.2),
    "abl_no_optics": (("blur", "camera", "regime"), 0.2),
    "abl_no_brightness": (("tissue_field", "per_cell_var"), 0.2),
    "abl_no_wild": ((), 0.0),
}
MENUS = {
    "ablate_a": ["abl_full", "abl_no_rim", "abl_no_nuclei", "abl_no_clutter"],
    "ablate_b": ["abl_no_optics", "abl_no_brightness", "abl_no_wild", "rep_synth"],
    "lowdata": ["low10_real", "low10_mix", "low25_real", "low25_mix"],
    "fair": ["rep_synth2"],
}
SCALE_SETS = {"ms236": (2, 3, 6), "ms26": (2, 6)}
MS_KEY = "ms236"          # ft_real's full merge: the base for fusion and its honest control
if QUICK:   # Mac dry run at 6×: a one-scale "merge" must reproduce the plain 6× score exactly
    SCALE_SETS = {"ms6": (6,), "ms36": (3, 6)}
    MS_KEY = "ms36"


# ---------------------------------------------------------------- repainting
def _paint(args):
    from psi import render
    i, f, dst, off, p_wild = args
    stem = Path(f).name.replace("_img_masks.tif", "")
    if (dst / f"{stem}_img.tif").exists():
        return
    m = tifffile.imread(f)
    cfg = render.default_cfg(p_wild=p_wild)
    for k in off:
        cfg["layers"][k] = False
    res = render.render(m.astype(np.int32), cfg, np.random.default_rng([7, i]))   # same seed in every variant
    tifffile.imwrite(dst / f"{stem}_img_masks.tif", m)
    tifffile.imwrite(dst / f"{stem}_img.tif", np.stack([res["polyt"], res["dapi"]], -1).astype(np.float32))


def repaint(name):
    off, p_wild = VARIANTS[name]
    dst = OUT / "ablate" / name
    dst.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(OUT / "synth" / "*_img_masks.tif")))[:64 if QUICK else None]
    t = time.time()
    workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 4))
    with get_context("fork" if sys.platform == "linux" else "spawn").Pool(workers) as pool:
        pool.map(_paint, [(i, f, dst, off, p_wild) for i, f in enumerate(files)], chunksize=16)
    log(f"{name}: repainted {len(files)} tiles (off={list(off) or '-'}, p_wild={p_wild}) in {time.time() - t:.0f}s")
    return load_dir(dst)


def load_dir(d, limit=None):
    files = sorted(glob.glob(str(d / "*_img.tif")))[:limit]
    xs = [tifffile.imread(f) for f in files]
    xs = [x[..., 0] for x in xs] if CHANNELS == "polyt" else xs
    return xs, [tifffile.imread(f.replace("_img.tif", "_img_masks.tif")) for f in files]


# ---------------------------------------------------------------- real data
def real_strip(frac, f):
    """Top `frac` of each DEV sample's annotated tiles (raster order = a contiguous strip)."""
    from psi import cp
    dev, _, _ = split_lists()
    xs, ys = [], []
    for n in dev:
        x, y = cp.real_tiles("callus", [n], f=f, channels=CHANNELS)
        k = max(int(round(frac * len(x))), 1)
        xs += x[:k]
        ys += y[:k]
        log(f"strip {frac:.0%} of callus_{n}: {k} of {len(x)} tiles, {sum(len(np.unique(m)) - 1 for m in y[:k])} cells")
    return xs, ys


def mix(syn, real):
    k = max(len(syn[0]) // max(len(real[0]), 1), 1)
    return syn[0] + real[0] * k, syn[1] + real[1] * k


# ---------------------------------------------------------------- arms
def arm_data(name, f, cache):
    if name in VARIANTS:
        syn = repaint(name)
        if ABL_MODE != "mix":
            return syn
        if "real" not in cache:
            from psi import cp
            dev, _, _ = split_lists()
            cache["real"] = cp.real_tiles("callus", dev, f=f, channels=CHANNELS)
        return mix(syn, cache["real"])
    if name in ("rep_synth", "rep_synth2"):     # job 2's ft_synth tiles, reshuffled
        x, y = synth_tiles(64 if QUICK else None)
        order = np.random.default_rng(2 if name == "rep_synth" else 3).permutation(len(x))
        return [x[i] for i in order], [y[i] for i in order]
    frac = {"low10": 0.10, "low25": 0.25}[name.split("_")[0]]
    if frac not in cache:
        cache[frac] = real_strip(frac, f)
    real = cache[frac]
    if name.endswith("_real"):
        return real
    if "syn" not in cache:
        cache["syn"] = load_dir(OUT / SYN_DIR, 64 if QUICK else None)
    return mix(cache["syn"], real)


def run_name(name, f):
    tag = "_mixmode" if name in VARIANTS and ABL_MODE == "mix" else ""
    tag += f"_{SYN_DIR}" if name.startswith("low") and name.endswith("_mix") and SYN_DIR != "synth" else ""
    return f"{name}{tag}_{CHANNELS}_f{f}"


def resolve_abl_mode(f, val):
    """auto → synth-only unless job 2's ft_synth is not clearly above stock (rule fixed before results)."""
    global ABL_MODE
    if ABL_MODE != "auto":
        return
    def ap(run):
        files = [OUT / "scores" / f"{run}__callus_{n}.json" for n in val]
        return pooled({n: json.loads(x.read_text()) for n, x in zip(val, files)}, "AP_strict") \
            if all(x.exists() for x in files) else None
    a_syn, a_stock = ap(f"ft_synth_{CHANNELS}_f{f}"), ap(f"stock_{CHANNELS}_f{f}")
    if a_syn is None or a_stock is None:
        ABL_MODE = "synth"
        log("ablation mode: synth (job 2's ft_synth score not found)")
    else:
        ABL_MODE = "synth" if a_syn >= a_stock + 0.03 else "mix"
        log(f"ablation mode: {ABL_MODE} (ft_synth {a_syn:.3f} vs stock {a_stock:.3f}; synth-only needs ≥ +0.03)")


def multiscale(f, val, names=("ft_real", "ft_mix", "ft_d2mix"), stock=True):
    """Plain 3× vs merged scales for each available model; stock + any finished fine-tunes."""
    from psi import cp, io
    models = {"stock": None} if stock else {}
    missing = []
    for n in names:
        if (OUT / "models" / "models" / n).exists():
            models[n] = OUT / "models" / "models" / n
        else:
            missing.append(n)
    log(f"multi-scale merge for {list(models)}: sets {SCALE_SETS}"
        + (f"; NOT FOUND (re-submit job4_fair once they're trained): {missing}" if missing else ""))
    for name, path in models.items():
        net = cp.model(path=path, gpu=True)
        score_run(net, f"{name}_{CHANNELS}_f{f}", val, f)        # the plain 3× reference
        for n in val:
            todo = [k for k in SCALE_SETS if not (OUT / "scores" / f"{name}_{CHANNELS}_{k}__callus_{n}.json").exists()]
            if not todo:
                continue
            d, p, m = io.load_sample("callus", n)
            preds = {g: cp.segment(net, p, d, f=g, channels=CHANNELS)[0]
                     for g in sorted({g for k in todo for g in SCALE_SETS[k]})}
            for k in todo:
                t = time.time()
                pred = cp.merge_scales([preds[g] for g in SCALE_SETS[k]], SCALE_SETS[k])
                score_pred(f"{name}_{CHANNELS}_{k}", n, m, pred, k, CHANNELS, time.time() - t)
            del d, p, m, preds
        del net


def fusion_runs():
    return [f"ft_real_{CHANNELS}_fuse_d2small", f"ft_real_{CHANNELS}_{MS_KEY}_fuse_d2small"]


def fusion(f, val):
    """Size-based fusion: ft_real (plain f×, and its MS_KEY merge) + ft_d2's small cells (rule in the docstring)."""
    from psi import cp, io
    from psi.evaluate import TEAM_AREA_BINS
    mm = OUT / "models" / "models"
    missing = [n for n in ("ft_real", "ft_d2") if not (mm / n).exists()]
    if missing:
        log(f"fusion skipped: model(s) {missing} not found (re-submit job4_fair once jobs 2 and 3 are done)")
        return
    plain, merged = fusion_runs()
    for n in val:
        if all((OUT / "scores" / f"{r}__callus_{n}.json").exists() for r in (plain, merged)):
            continue
        t0 = time.time()
        d, p, m = io.load_sample("callus", n)
        net = cp.model(path=mm / "ft_real", gpu=True)
        scales = sorted(set(SCALE_SETS[MS_KEY]) | {f})
        preds = {g: cp.segment(net, p, d, f=g, channels=CHANNELS)[0] for g in scales}
        del net
        net = cp.model(path=mm / "ft_d2", gpu=True)
        donor = cp.segment(net, p, d, f=f, channels=CHANNELS)[0]
        del net
        t_seg = time.time() - t0
        base_ms = cp.merge_scales([preds[g] for g in SCALE_SETS[MS_KEY]], SCALE_SETS[MS_KEY])
        if QUICK:   # sanity: an empty donor must give back the base exactly (same cells, relabelled)
            same = cp.fuse_by_size(preds[f], np.zeros_like(donor))
            ok = ((same > 0) == (preds[f] > 0)).all() and len(np.unique(same)) == len(np.unique(preds[f]))
            log(f"fusion sanity (empty donor reproduces base): {ok}")
        for run, base in ((plain, preds[f]), (merged, base_ms)):
            t = time.time()
            fused = cp.fuse_by_size(base, donor, small_area=TEAM_AREA_BINS[0])
            score_pred(run, n, m, fused, f"fuse_{f}", CHANNELS, time.time() - t)
        log(f"fusion callus_{n}: segmentation {t_seg:.0f}s, total {time.time() - t0:.0f}s")
        del d, p, m, preds, donor, base_ms


def main():
    from psi import cp
    names = MENUS[EXP]
    _, val, _ = split_lists()
    f = train_f()
    if EXP.startswith("ablate"):
        resolve_abl_mode(f, val)
    log(f"job 4 menu {EXP}: {names} (ablation mode {ABL_MODE}, lowdata synthetic {SYN_DIR}); scale {f}×, {CHANNELS}")
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    syn_x, syn_y = synth_tiles(200)        # only used if job 2's speed check hasn't run
    epochs = train_budget(mdir, [run_name(n, f) for n in names], syn_x, syn_y)
    del syn_x, syn_y
    cache = {}
    for name in names:
        run = run_name(name, f)
        final = mdir / "models" / run
        if final.exists():
            log(f"{run}: model exists, skipping training")
        else:
            x, y = arm_data(name, f, cache)
            log(f"{run}: {len(x)} training tiles")
            path, losses, secs = cp.finetune(x, y, run, mdir, n_epochs=epochs, nimg_per_epoch=NIMG,
                                             batch_size=BATCH, log=log)
            (OUT / f"train_{run}.json").write_text(json.dumps(dict(path=str(path), minutes=round(secs / 60, 1),
                                                                   losses=losses, n_tiles=len(x), epochs=epochs)))
            del x, y
        net = cp.model(path=final, gpu=True)
        score_run(net, run, val, f)
        del net
    if EXP == "fair":
        multiscale(f, val)
        fusion(f, val)

    log(f"================ JOB 4 SUMMARY ({EXP}; VAL {val}; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    ref = [f"{n}_{CHANNELS}_f{f}" for n in ("ft_real", "ft_synth", "ft_mix")]
    summary_table(ref + [run_name(n, f) for n in names], f"stock_{CHANNELS}_f{f}", val)
    log("-- noise floor: the ft_synth draws vs ft_synth (their spread is the bar every other difference must beat)")
    summary_table([f"rep_synth_{CHANNELS}_f{f}", f"rep_synth2_{CHANNELS}_f{f}"], f"ft_synth_{CHANNELS}_f{f}", val,
                  label="ft_synth")
    if EXP.startswith("ablate"):
        full = run_name("abl_full", f)
        log("-- each ablation vs the repainted control (a drop = that layer helps); ft_synth row = tile vs section rendering")
        summary_table([f"ft_synth_{CHANNELS}_f{f}"] + [run_name(n, f) for n in VARIANTS if n != "abl_full"], full, val,
                      label="abl_full")
    if EXP == "fair":
        for name in ("stock", "ft_real", "ft_mix", "ft_d2mix"):
            log(f"-- multi-scale, {name}: merged vs the same model at plain {f}× (keep only if the CI excludes 0)")
            summary_table([f"{name}_{CHANNELS}_{k}" for k in SCALE_SETS], f"{name}_{CHANNELS}_f{f}", val,
                          label=f"{name} {f}×")
        log(f"-- size-based fusion (ft_d2's small cells into ft_real), vs ft_real at plain {f}×")
        summary_table(fusion_runs(), f"ft_real_{CHANNELS}_f{f}", val, label=f"ft_real {f}×")
        log(f"-- the honest control: fusion vs ft_real's own {MS_KEY} merge")
        summary_table(fusion_runs(), f"ft_real_{CHANNELS}_{MS_KEY}", val, label=f"ft_real {MS_KEY}")
        log(f"read: fusion counts only if it beats ft_real {MS_KEY} with a CI excluding 0 (pre-registered); "
            "the small-recall column is the target")
    log({"ablate_a": "read: each abl_no_* vs abl_full; abl_full vs ft_synth must be within the noise floor first",
         "ablate_b": "read: needs ablate_a's abl_full for the per-layer table; rep_synth sets the noise floor",
         "lowdata": "read: low*_mix vs low*_real at the same real budget; 'less annotation' only if low10_mix ≥ low25_real "
                    "with a CI excluding 0",
         "fair": "read: rep_synth2 vs ft_synth = the noise floor; multi-scale rows vs the same model at plain 3×"}[EXP])
    log("JOB4_DONE")


if __name__ == "__main__":
    main()
