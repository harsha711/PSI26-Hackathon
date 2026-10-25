"""Hazel job 5 (v3, team split): small-cell synthetic set (synth_v4) — fix the cell-size overshoot.

Question: every team result says small cells are the weak spot (recall ~0.12), and our synth_v3
cells are too big (per-cell median ~52 vs real ~38 working px, fewer small cells). Does a
size-matched synthetic set help where real data is thin: small cells, and ft_mix vs ft_real?

Steps (resumable; state in $PSI_OUT/v3/status_job5.json)
  1. size_fit   per-cell size of real DEV cells (9,3,4) at 3× vs v3-style sections (masks only)
                → size_mult = real median / synthetic median (clipped to 0.5-1.2), saved
  2. synth_v4   job 1's exact recipe (same meshes, seed 3, 1600 sections) with every cell × size_mult,
                so the ONLY change from synth_v3 is cell size; + the same audit table
  3. d2_v4      job 3's learned painter (v3/d2/p2p_G.pt) paints every synth_v4 mask → synth_d2_v4 + audit
                (skipped with a log line if the painter is missing)
  4. ft4        ft_synth4 (synth_v4 only), ft_mix4 (synth_v4 + real DEV 1:1), ft_d2v4 (synth_d2_v4 only),
                job 2's exact budget
  5. summary    vs stock, and the pairs that answer the question:
                ft_synth4 vs ft_synth · ft_mix4 vs ft_mix · ft_mix4 vs ft_real (small-cell recall column)
                ft_d2v4 vs ft_d2 (cell size, learned painter) · ft_d2v4 vs ft_synth4 (painter, size-matched
                masks) · ft_d2v4 vs ft_real
Needs job 1 (meshes, baselines), job 3 (painter) and, for the pairs, jobs 2-3. TEST is NOT touched.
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
from job1 import CHANNELS, DATA, MESHES, OUT, QUICK, load_status, log, score_run, split_lists, step, train_f  # noqa: E402
from job2 import BATCH, NIMG, summary_table, train_budget  # noqa: E402

STATUS5 = OUT / "status_job5.json"
SYN4 = OUT / "synth_v4"
SYN_D2V4 = OUT / "synth_d2_v4"
PAINTER = OUT / "d2" / "p2p_G.pt"
SMALL = 26.6          # team "small" bin (< 5,000 native px²) as working-scale eq. diameter at io.F = 3×


def pct(e):
    return np.round(np.percentile(e, [5, 25, 50, 75, 95]), 1).tolist()


@step("size_fit", STATUS5)
def size_fit():
    from psi import geometry, io, make_dataset
    dev, _, _ = split_lists()
    f = io.F            # the scale the generator is calibrated to (not the training scale, which QUICK changes)
    real = []
    for n in dev:
        m = tifffile.imread(DATA / f"callus/masks/callus_{n}_masks.tif").astype(np.int64)
        a = np.bincount(m.ravel())[1:]
        real.append(np.sqrt(4 * a[a >= 300] / np.pi) / f)
        del m
    real = np.concatenate(real)
    meshes = make_dataset.load_meshes([(str(p), w) for p, w in MESHES], log=log)
    names = list(meshes)
    w = np.array([wt for _, wt in MESHES], float)
    w /= w.sum()
    rng = np.random.default_rng(5)
    syn, n_sec = [], 0
    while n_sec < (20 if QUICK else 300):
        V, F, L, base = meshes[names[rng.choice(len(names), p=w)]]
        s = geometry.sample_section(V, F, L, rng, base=base)
        if s is None:
            continue
        n_sec += 1
        a = np.bincount(s[0].ravel())[1:]
        syn.append(np.sqrt(4 * a[a >= 300 / f ** 2] / np.pi))
    syn = np.concatenate(syn)
    k = float(np.clip(np.median(real) / np.median(syn), 0.5, 1.2))
    res = dict(size_mult=k, real_pct=pct(real), real_small=float((real < SMALL).mean()), real_n=len(real),
               v3_pct=pct(syn), v3_small=float((syn < SMALL).mean()), v4_pct_expected=pct(syn * k),
               v4_small_expected=float((syn * k < SMALL).mean()))
    (OUT / "size_fit.json").write_text(json.dumps(res, indent=1))
    log(f"per-cell eq. diameter at {f}× (p5/25/50/75/95): real DEV {res['real_pct']} (small {res['real_small']:.2f}) · "
        f"synth v3 {res['v3_pct']} (small {res['v3_small']:.2f})")
    log(f"→ size_mult {k:.3f}; synth v4 expected {res['v4_pct_expected']} (small {res['v4_small_expected']:.2f})")


@step("synth_v4", STATUS5)
def synth_v4():
    from psi import analyze, make_dataset
    k = json.loads((OUT / "size_fit.json").read_text())["size_mult"]
    made = make_dataset.build([(str(p), w) for p, w in MESHES], n=16 if QUICK else 1600, out=SYN4, seed=3, tiles=2,
                              workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), log=log, size_mult=k)
    log(f"synthetic v4 tiles: {len(made)} (size_mult {k:.3f})")
    analyze.main(str(SYN4))


@step("d2_v4", STATUS5)
def d2_v4():
    """Paint every synth_v4 mask with job 3's learned painter (same recipe as job3.d2_render)."""
    from psi import analyze, p2p
    G = p2p.load_generator(PAINTER)
    rng = np.random.default_rng(2)
    SYN_D2V4.mkdir(parents=True, exist_ok=True)
    todo = [p for p in sorted(glob.glob(str(SYN4 / "*_img_masks.tif")))
            if not (SYN_D2V4 / Path(p).name.replace("_img_masks.tif", "_img.tif")).exists()]
    t = time.time()
    for i in range(0, len(todo), 64):
        chunk = todo[i:i + 64]
        masks = [tifffile.imread(p) for p in chunk]
        for p, m, img in zip(chunk, masks, p2p.paint(G, masks, rng)):
            stem = Path(p).name.replace("_img_masks.tif", "")
            meta = json.loads((SYN4 / f"{stem}.json").read_text())
            (SYN_D2V4 / f"{stem}.json").write_text(json.dumps(dict(painter="pix2pix", source=f"synth_v4/{stem}",
                                                                   index=meta["index"], mesh=meta.get("mesh"))))
            tifffile.imwrite(SYN_D2V4 / f"{stem}_img_masks.tif", m)
            tifffile.imwrite(SYN_D2V4 / f"{stem}_img.tif", img)     # written last: marks the tile complete
    log(f"painted {len(todo)} synth_v4 tiles with the learned painter ({time.time() - t:.0f}s); audit vs real:")
    analyze.main(str(SYN_D2V4))


def load_tiles(d, limit=None):
    files = sorted(glob.glob(str(d / "*_img.tif")))[:limit]
    xs = [tifffile.imread(p) for p in files]
    xs = [x[..., 0] for x in xs] if CHANNELS == "polyt" else xs
    return xs, [tifffile.imread(p.replace("_img.tif", "_img_masks.tif")) for p in files]


@step("ft4", STATUS5)
def ft4():
    from psi import cp
    dev, val, _ = split_lists()
    f = train_f()
    real_x, real_y = cp.real_tiles("callus", dev, f=f, channels=CHANNELS)
    syn_x, syn_y = load_tiles(SYN4, 64 if QUICK else None)
    k = max(len(syn_x) // max(len(real_x), 1), 1)
    data = {"ft_synth4": (syn_x, syn_y), "ft_mix4": (syn_x + real_x * k, syn_y + real_y * k)}
    if load_status(STATUS5).get("d2_v4") == "done":
        data["ft_d2v4"] = load_tiles(SYN_D2V4, 64 if QUICK else None)
    else:
        log("ft_d2v4 skipped: the learned-painter tiles (step d2_v4) are not done")
    log(f"scale f={f}, channels {CHANNELS}; tiles: real {len(real_x)} (DEV {dev}), synth_v4 {len(syn_x)}, "
        f"synth_d2_v4 {len(data['ft_d2v4'][0]) if 'ft_d2v4' in data else 0}")
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    epochs = train_budget(mdir, data, syn_x, syn_y)
    sc = OUT / "speedcheck.json"
    if sc.exists():
        todo = [n for n in data if not (mdir / "models" / n).exists()]
        est = len(todo) * epochs * NIMG * json.loads(sc.read_text())["sec_per_img"] / 60
        log(f"training estimate: {len(todo)} model(s) × {epochs} epochs × {NIMG} ≈ {est:.0f} min "
            f"(+ ~2-4 min per model for flows and scoring)")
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
        score_run(net, f"{name}_{CHANNELS}_f{f}", val, f)
        del net


def summary():
    _, val, _ = split_lists()
    f = train_f()
    r = lambda n: f"{n}_{CHANNELS}_f{f}"
    log("================ JOB 5 SUMMARY (VAL", val, "; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    if (OUT / "size_fit.json").exists():
        s = json.loads((OUT / "size_fit.json").read_text())
        log(f"size_mult {s['size_mult']:.3f}: cell size p5/25/50/75/95 real {s['real_pct']} · v3 {s['v3_pct']} · "
            f"v4 {s['v4_pct_expected']} (small-cell share real {s['real_small']:.2f}, v3 {s['v3_small']:.2f}, "
            f"v4 {s['v4_small_expected']:.2f})")
    summary_table([r(n) for n in ("ft_real", "ft_synth", "ft_mix", "ft_d2", "ft_synth4", "ft_mix4", "ft_d2v4")],
                  r("stock"), val)
    log("-- size fix, synthetic only (same sections, only cell size changed)")
    summary_table([r("ft_synth4")], r("ft_synth"), val, label="ft_synth")
    log("-- size fix, with real data")
    summary_table([r("ft_mix4")], r("ft_mix"), val, label="ft_mix")
    log("-- the team question: does synthetic + real beat real-only? (bar: noise ±0.01-0.02 AP)")
    summary_table([r("ft_mix4"), r("ft_mix")], r("ft_real"), val, label="ft_real")
    log("-- learned painter on size-matched masks: cell-size effect (same painter)")
    summary_table([r("ft_d2v4")], r("ft_d2"), val, label="ft_d2")
    log("-- painter effect on size-matched masks (same masks)")
    summary_table([r("ft_d2v4")], r("ft_synth4"), val, label="ft_synth4")
    log("-- vs real-only")
    summary_table([r("ft_d2v4"), r("ft_d2")], r("ft_real"), val, label="ft_real")
    log("read: the recall S column is the target; a gain only counts if the CI excludes 0")
    log("status:", load_status(STATUS5))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if not ((OUT / "best_f.json").exists() and (OUT / "split_callus.json").exists()):
        log("job 1's baselines aren't finished; job 5 needs them.")
        sys.exit(1)
    t = time.time()
    size_fit()
    synth_v4()
    if PAINTER.exists():
        d2_v4()
    else:
        log(f"d2_v4 skipped: learned painter {PAINTER} not found (job 3)")
    ft4()
    summary()
    log(f"JOB5_DONE ({(time.time() - t) / 60:.0f} min)")
