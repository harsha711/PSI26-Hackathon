"""Hazel job 7 (v3, team split): finals under recipe v2 = job 6's r3_tiles (team 512-px crops that include
background, ≥20 % annotated, ≥3 cells, min_train_masks 1 + our optimizer: batch 8, speedcheck.json epochs × 800).
Job 6 showed background-free training tiles make the model draw cells on empty slide (415 → 100 such errors,
AP 0.341 → 0.401). Every earlier synthetic set had the same flaw (≥80 % tissue tiles; the painter only saw
≥90 %-annotated tiles). Two menus (PSI_EXP), each one Job Composer submit, can run side by side:

  real    real DEV only, no dependencies beyond jobs 1/6:
            v2_rep    r3_tiles' crops in a different order: the noise floor under recipe v2
            v2_low10  the top 10 % of each DEV sample's crops (raster order = one contiguous strip)
            v2_low25  the top 25 %
            + multi-scale (2×3×6, 2×6) for r3_tiles vs r3_tiles at plain 3×
  synth   background-aware learned-painter data:
            painter_bg  retrain the pix2pix painter on DEV tiles that include background (≥20 % annotated)
            size_rule   cell size for the new set from job 5 (pre-registered, below)
            synth_bg    1,600 mesh sections, 2 tiles each; half the tiles cut at the section edge
                        (20-80 % tissue, the rest empty slide), the other half ≥80 % tissue
            paint_bg    the new painter paints every synth_bg mask → synth_d2bg
            v2_d2bg        synthetic only
            v2_d2bg_low10  start from v2_d2bg, fine-tune on the 10 % strip (vs v2_low10: the headline)
            v2_d2bg_real   start from v2_d2bg, fine-tune on all crops (vs r3_tiles: the team question)

Pre-registered (RESULTS E12, written 2026-10-24 before any job 7 result):
  noise floor nf = max(|AP v2_rep − AP r3_tiles|, 0.01).
  size_rule: size_mult 0.853 (job 5's fit) if ft_d2v4 beats ft_d2 by > 0.01 pooled strict AP with the paired
             ΔF1 CI excluding 0; else 1.0 (also 1.0 if job 5's scores are missing when the step runs).
  "a 10 % strip is enough": the ΔF1 CI of v2_low10 vs r3_tiles lies above −0.02 (equivalence margin).
  "synthetic data helps": ΔAP > nf AND the paired ΔF1 CI excludes 0 (v2_d2bg_low10 vs v2_low10;
             v2_d2bg_real vs r3_tiles).
  mechanism check: predictions outside the annotation, v2_d2bg vs job 3's ft_d2 (same painter recipe,
             old tiles; confounded by painter minutes 30 vs 40 and tile rule, so read as direction only).
Resumable: finished steps, models and scores are reused on re-submit. TEST is NOT touched.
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
from job1 import CHANNELS, MESHES, OUT, QUICK, log, pooled, split_lists, step, score_run, train_f  # noqa: E402
from job2 import BATCH, NIMG, summary_table, synth_tiles, train_budget  # noqa: E402
from job4 import SCALE_SETS, multiscale  # noqa: E402
from job5 import load_tiles  # noqa: E402
from job6 import TEAM_TILES, diagnostic, load  # noqa: E402

EXP = os.environ.get("PSI_EXP", "real")
STATUS7 = OUT / "status_job7_synth.json"
D2BG = OUT / "d2bg"
SYN_BG = OUT / "synth_bg"
SYN_D2BG = OUT / "synth_d2bg"
MENUS = {"real": ["v2_rep", "v2_low10", "v2_low25"],
         "synth": ["v2_d2bg", "v2_d2bg_low10", "v2_d2bg_real"]}
INIT = {"v2_d2bg_low10": "v2_d2bg", "v2_d2bg_real": "v2_d2bg"}
BASE = "r3_tiles"           # job 6's recipe-v2 model (all DEV crops)


def r(n):
    f = train_f()
    return f"{n}_{CHANNELS}_f{f}"


def crops(f, cache):
    """Team crops per DEV sample, in raster order: {sample: (xs, ys)}."""
    from psi import cp
    if "crops" in cache:
        return cache["crops"]
    dev, _, _ = split_lists()
    p = {k: v for k, v in TEAM_TILES.items() if k != "min_train_masks"}
    out = {}
    for n in dev:
        x, y = cp.real_tiles("callus", [n], f=f, channels=CHANNELS, **p)
        if not x and QUICK:            # the Mac's tiny callus_9 at 6× may have no 512 windows (as in job 6)
            x, y = cp.real_tiles("callus", [n], f=f, channels=CHANNELS, **dict(p, size=256, stride=256))
        out[n] = (x, y)
    cache["crops"] = out
    return out


def arm_data(name, f, cache):
    per = crops(f, cache)
    if name in ("v2_rep", "v2_d2bg_real"):
        xs = [x for n in per for x in per[n][0]]
        ys = [y for n in per for y in per[n][1]]
        if name == "v2_rep":           # same crops, different order (Cellpose re-seeds per epoch)
            idx = np.random.default_rng(1).permutation(len(xs))
            xs, ys = [xs[i] for i in idx], [ys[i] for i in idx]
        return xs, ys
    if name == "v2_d2bg":
        return load_tiles(SYN_D2BG, 64 if QUICK else None)
    frac = {"low10": 0.10, "low25": 0.25}[name.split("_")[-1]]
    xs, ys, cells, total = [], [], 0, 0
    for n, (x, y) in per.items():
        k = max(int(round(frac * len(x))), 1)
        xs += x[:k]
        ys += y[:k]
        c = [len(np.unique(m)) - 1 for m in y]
        cells += sum(c[:k])
        total += sum(c)
        log(f"strip {frac:.0%} of callus_{n}: {k} of {len(x)} crops")
    log(f"{name}: {len(xs)} crops, {cells} of {total} annotated cells ({cells / max(total, 1):.0%} of the annotation)")
    return xs, ys


def train_arm(name, f, cache, epochs):
    from psi import cp
    mdir = OUT / "models"
    final = mdir / "models" / name
    if final.exists():
        log(f"{name}: model exists, skipping training")
    else:
        init = INIT.get(name)
        if init and not (mdir / "models" / init).exists():
            log(f"{name} skipped: its starting model {init} is not trained")
            return
        x, y = arm_data(name, f, cache)
        log(f"{name}: {len(x)} tiles, {epochs} epochs × {NIMG}, batch {BATCH}, min_train_masks 1"
            + (f", starting from {init}" if init else ", fresh cpsam_v2"))
        path, losses, secs = cp.finetune(x, y, name, mdir, n_epochs=epochs, nimg_per_epoch=NIMG, batch_size=BATCH,
                                         lr=1e-5, wd=0.1, log=log, min_train_masks=1,
                                         init=mdir / "models" / init if init else None)
        (OUT / f"train_{name}.json").write_text(json.dumps(dict(path=str(path), minutes=round(secs / 60, 1),
                                                                losses=losses, n_tiles=len(x), epochs=epochs,
                                                                init=init, recipe="v2")))
        del x, y
    _, val, _ = split_lists()
    net = cp.model(path=final, gpu=True)
    score_run(net, r(name), val, f)
    del net


# ---------------------------------------------------------------- synth menu: data
@step("painter_bg", STATUS7)
def painter_bg():
    from psi import p2p
    dev, _, _ = split_lists()
    kw = dict(min_fg=0.2, min_cells=3)
    tr, ho = p2p.pairs(dev, log=log, **kw)
    if len(tr) < 400:
        log(f"only {len(tr)} painter tiles (< 400) → re-cutting with stride 128 (overlapping windows)")
        tr, ho = p2p.pairs(dev, stride=128, log=log, **kw)
    fg = [float((m > 0).mean()) for _, m in tr]
    log(f"painter data: {len(tr)} train tiles, {len(ho)} held out; annotated fraction p10/50/90 "
        f"{np.round(np.percentile(fg, [10, 50, 90]), 2).tolist()} (job 3's painter: all ≥ 0.90)")
    D2BG.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(D2BG / "heldout.npz", x=np.stack([x for x, _ in ho]), m=np.stack([m for _, m in ho]))
    X, C = p2p.to_arrays(tr)
    del tr
    p2p.train(X, C, D2BG, minutes=float(os.environ.get("PSI_P2P_MIN", 1 if QUICK else 30)),
              batch=4 if QUICK else 16, log=log)


@step("size_rule", STATUS7)
def size_rule():
    from psi import evaluate as ev
    _, val, _ = split_lists()
    k, why = 1.0, "job 5's ft_d2v4 / ft_d2 scores missing → 1.0"
    a, b = load(r("ft_d2"), val), load(r("ft_d2v4"), val)
    fit = OUT / "size_fit.json"
    if a and b and fit.exists():
        blocks = lambda n: [np.load(OUT / "scores" / f"{r(n)}__callus_{s}_blocks.npy") for s in val]
        ci = ev.paired_bootstrap_delta(blocks("ft_d2"), blocks("ft_d2v4"), n=1000)
        d = pooled(b, "AP_strict") - pooled(a, "AP_strict")
        win = d > 0.01 and ci[0] > 0
        k = json.loads(fit.read_text())["size_mult"] if win else 1.0
        why = f"ft_d2v4 − ft_d2 = {d:+.3f} AP, ΔF1 CI [{ci[0]:+.3f},{ci[1]:+.3f}] → {'smaller cells' if win else 'keep size'}"
    (OUT / "size_rule_job7.json").write_text(json.dumps(dict(size_mult=k, why=why)))
    log(f"size rule: size_mult {k:.3f} ({why})")


@step("synth_bg", STATUS7)
def synth_bg():
    from psi import make_dataset
    k = json.loads((OUT / "size_rule_job7.json").read_text())["size_mult"]
    made = make_dataset.build([(str(p), w) for p, w in MESHES], n=16 if QUICK else 1600, out=SYN_BG, seed=7,
                              tiles=2, workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), log=log,
                              size_mult=k, min_tissue=0.2, min_cells=3, edge_share=0.5)
    fg = [float((tifffile.imread(p) > 0).mean()) for p in sorted(glob.glob(str(SYN_BG / "*_img_masks.tif")))]
    log(f"synth_bg: {len(made)} tiles (size_mult {k:.3f}); tissue fraction p10/50/90 "
        f"{np.round(np.percentile(fg, [10, 50, 90]), 2).tolist()}, share of edge tiles (< 0.8) "
        f"{np.mean(np.array(fg) < 0.8):.2f}")


@step("paint_bg", STATUS7)
def paint_bg():
    """Paint every synth_bg mask with the background-aware painter (same recipe as job5.d2_v4)."""
    from psi import analyze, p2p
    G = p2p.load_generator(D2BG / "p2p_G.pt")
    rng = np.random.default_rng(2)
    SYN_D2BG.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted(glob.glob(str(SYN_BG / "*_img_masks.tif")))
            if not (SYN_D2BG / Path(p).name.replace("_img_masks.tif", "_img.tif")).exists()]
    t = time.time()
    for i in range(0, len(todo), 64):
        chunk = todo[i:i + 64]
        masks = [tifffile.imread(p) for p in chunk]
        for p, m, img in zip(chunk, masks, p2p.paint(G, masks, rng)):
            stem = Path(p).name.replace("_img_masks.tif", "")
            meta = json.loads((SYN_BG / f"{stem}.json").read_text())
            (SYN_D2BG / f"{stem}.json").write_text(json.dumps(dict(painter="pix2pix_bg", source=f"synth_bg/{stem}",
                                                                   index=meta["index"], mesh=meta.get("mesh"))))
            tifffile.imwrite(SYN_D2BG / f"{stem}_img_masks.tif", m)
            tifffile.imwrite(SYN_D2BG / f"{stem}_img.tif", img)     # written last: marks the tile complete
    log(f"painted {len(todo)} synth_bg tiles with the background-aware painter ({time.time() - t:.0f}s); audit vs real:")
    analyze.main(str(SYN_D2BG))


# ---------------------------------------------------------------- summaries
def verdict(new, base, val):
    from psi import evaluate as ev
    a, b = load(r(base), val), load(r(new), val)
    if not (a and b):
        return None
    blocks = lambda n: [np.load(OUT / "scores" / f"{r(n)}__callus_{s}_blocks.npy") for s in val]
    ci = ev.paired_bootstrap_delta(blocks(base), blocks(new), n=1000)
    return pooled(b, "AP_strict") - pooled(a, "AP_strict"), ci


def noise_floor(val):
    v = verdict("v2_rep", BASE, val)
    if v is None:
        log("noise floor: v2_rep not scored yet (job7_real) → using 0.01")
        return 0.01
    log(f"noise floor under recipe v2: |v2_rep − {BASE}| = {abs(v[0]):.3f} AP → nf = {max(abs(v[0]), 0.01):.3f}")
    return max(abs(v[0]), 0.01)


def summary(val):
    log(f"================ JOB 7 SUMMARY ({EXP}; recipe v2; VAL {val}; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    nf = noise_floor(val)
    if EXP == "real":
        summary_table([r(n) for n in [BASE] + MENUS["real"]], r("stock"), val)
        log(f"-- vs {BASE} (all DEV crops)")
        summary_table([r(n) for n in MENUS["real"]], r(BASE), val, label=BASE)
        for n in ("v2_low10", "v2_low25"):
            v = verdict(n, BASE, val)
            if v:
                ok = v[1][0] > -0.02
                log(f"RULE annotation: {n} − {BASE} = {v[0]:+.3f} AP, ΔF1 CI [{v[1][0]:+.3f},{v[1][1]:+.3f}] → "
                    + ("ENOUGH (CI above −0.02)" if ok else "measurable loss (CI reaches below −0.02)"))
        log(f"-- multi-scale, {BASE}: merged vs plain 3× (keep only if the CI excludes 0)")
        summary_table([f"{BASE}_{CHANNELS}_{k}" for k in SCALE_SETS], r(BASE), val, label=f"{BASE} 3×")
        diagnostic([r(n) for n in ["ft_real", BASE] + MENUS["real"]], val)
    else:
        s = OUT / "size_rule_job7.json"
        if s.exists():
            log(f"size rule: {json.loads(s.read_text())}")
        summary_table([r(n) for n in ["ft_d2", BASE, "v2_low10"] + MENUS["synth"]], r("stock"), val)
        log("-- synthetic only: background-aware painter + edge tiles vs job 3's ft_d2 (old tiles; direction only)")
        summary_table([r("v2_d2bg")], r("ft_d2"), val, label="ft_d2")
        log("-- the headline: synthetic pretraining + a 10 % strip vs the 10 % strip alone")
        summary_table([r("v2_d2bg_low10")], r("v2_low10"), val, label="v2_low10")
        log(f"-- the team question: synthetic pretraining + all crops vs all crops ({BASE})")
        summary_table([r("v2_d2bg_real"), r("v2_d2bg_low10")], r(BASE), val, label=BASE)
        for new, base in (("v2_d2bg_low10", "v2_low10"), ("v2_d2bg_real", BASE)):
            v = verdict(new, base, val)
            if v:
                ok = v[0] > nf and v[1][0] > 0
                log(f"RULE synthetic: {new} − {base} = {v[0]:+.3f} AP (nf {nf:.3f}), ΔF1 CI "
                    f"[{v[1][0]:+.3f},{v[1][1]:+.3f}] → " + ("HELPS" if ok else "no clear help"))
        diagnostic([r(n) for n in ["ft_d2", "ft_real", BASE, "v2_low10"] + MENUS["synth"]], val)
    log("read: 'outside' = cells drawn off the annotation (empty slide / debris); recipe v2 cut it 415 → 100 in job 6")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not ((OUT / "best_f.json").exists() and (OUT / "split_callus.json").exists()):
        log("job 1's baselines aren't finished; job 7 needs them.")
        sys.exit(1)
    t = time.time()
    _, val, _ = split_lists()
    f = train_f()
    log(f"job 7 menu {EXP}: {MENUS[EXP]}; recipe v2 (team crops + our optimizer), scale {f}×, {CHANNELS}, VAL {val}")
    if EXP == "synth":
        painter_bg()
        size_rule()
        synth_bg()
        paint_bg()
        if not glob.glob(str(SYN_D2BG / "*_img.tif")):
            log("no synth_d2bg tiles → synthetic arms skipped")
            MENUS["synth"] = []
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    sx, sy = synth_tiles(200)              # only used if the shared speed check hasn't run
    epochs = train_budget(mdir, MENUS[EXP], sx, sy)
    del sx, sy
    cache = {}
    for name in MENUS[EXP]:
        train_arm(name, f, cache, epochs)
    if EXP == "real":
        if (mdir / "models" / BASE).exists():
            multiscale(f, val, names=(BASE,), stock=False)
        else:
            log(f"multi-scale skipped: {BASE} (job 6) not found")
    summary(val)
    log(f"JOB7_DONE ({EXP}, {(time.time() - t) / 60:.0f} min)")
