"""Hazel job 1 (v3, team split): data prep + stock-Cellpose baselines + difficulty probe.
Resumable: finished steps are skipped (state in $PSI_OUT/v3/status_job1.json).

Team split (harsha:pipeline/splits.json): DEV 9,3,4 · VAL 1,2 · TEST 5,7,8,11 (never opened here) · SPARE 6,10.
Steps
  1. preflight (imports, GPU)
  2. meshes: convert + calibrate (callus, leaf, im, sam, root); envelope labels (callus 525) dropped
  3. synthetic set v3 (~3,000 tiles, callus-weighted) + audit vs real DEV tiles
  4. measure DEV + SPARE samples (fitting targets; VAL/TEST untouched)
  5. size-bin edges from DEV + SPARE ground truth
  6. baselines on VAL 1,2: stock PolyT at f = 2,3,4,6 (PolyT 3× must reproduce harsha's 0.150)
     and stock PolyT+DAPI at 3× (harsha: 0.158) → best f for job 2
  7. difficulty probe: stock AP on real DEV tiles vs our synthetic tiles
     (harsha: real 0.155, his synthetic 0.34-0.35, naive 0.53-0.71; lower synthetic = harder = closer to real)
"""
import glob
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

OUT = Path(os.environ["PSI_OUT"]) / "v3"
DATA = Path(os.environ["PSI_DATA"])
STATUS = OUT / "status_job1.json"
T0 = time.time()
QUICK = os.environ.get("PSI_QUICK") == "1"   # local dry run: tiny sizes, only files that exist
CHANNELS = os.environ.get("PSI_CHANNELS", "polyt")   # team headline channel


def log(*a):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


def load_status(status=STATUS):
    return json.loads(status.read_text()) if status.exists() else {}


def step(name, status=STATUS):
    def wrap(fn):
        def run():
            st = load_status(status)
            if st.get(name) == "done":
                log(f"== {name}: already done, skipping")
                return
            log(f"== {name}: start")
            try:
                fn()
                st = load_status(status); st[name] = "done"
                log(f"== {name}: done")
            except Exception:
                st = load_status(status); st[name] = "failed"
                log(f"== {name}: FAILED\n{traceback.format_exc()}")
            status.write_text(json.dumps(st, indent=1))
        return run
    return wrap


def split_lists():
    from psi import splits
    if QUICK:   # only callus 9 (DEV) and 1 (VAL) exist on the Mac
        return [9], [1], []
    return splits.DEV, splits.VAL, splits.SPARE


MESHES = ([(DATA / "callus/3d/callus.ply", 0.55)]
          + [(DATA / f"leaf/3d/leaf_{i}.ply", 0.05) for i in range(1, 5)]
          + [(p, 0.15 / 6) for p in sorted(glob.glob(str(DATA / "im/3d/im_tip_*.ply")))[:6]]
          + [(DATA / f"sam/3d/sam_{i}.ply", 0.03) for i in (1, 2)]
          + [(DATA / "root/3d/root.ply", 0.04)])
if QUICK:
    MESHES = [(p, w) for p, w in MESHES if Path(p).exists()] or [(DATA / "3d/tutorial.ply", 1.0)]


@step("preflight")
def preflight():
    import torch, cellpose, skimage, trimesh, shapely  # noqa: F401
    log("torch", torch.__version__, "cuda", torch.cuda.is_available(),
        torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
    log("cpus", os.environ.get("SLURM_CPUS_PER_TASK"), "data", DATA, "exists", DATA.exists(), "channels", CHANNELS)


@step("meshes")
def meshes():
    from psi import geometry
    info = {}
    for path, w in MESHES:
        t = time.time()
        V, F, L = geometry.load_mesh(path)
        base = geometry.calibrate(V, F, L)
        info[Path(path).stem] = dict(faces=int(len(F)), cells=int(len(np.unique(L))), base=round(base, 3),
                                     extent=[round(float(x), 1) for x in (V.max(0) - V.min(0))], weight=w)
        log(f"{Path(path).stem}: {info[Path(path).stem]} ({time.time() - t:.0f}s)")
    (OUT / "meshes.json").write_text(json.dumps(info, indent=1))


@step("synth_v3")
def synth():
    from psi import make_dataset, analyze
    out = OUT / "synth"
    made = make_dataset.build([(str(p), w) for p, w in MESHES], n=16 if QUICK else 1600, out=out, seed=3, tiles=2,
                              workers=int(os.environ.get("SLURM_CPUS_PER_TASK", 8)), log=log)
    log(f"synthetic tiles: {len(made)}")
    analyze.main(str(out))      # audit vs real tiles of callus 9 (DEV) and 1


@step("measure")
def measure_all():
    from psi import measure
    dev, _, spare = split_lists()
    measure.main([x for n in dev + spare for x in ("callus", str(n))])


@step("size_bins")
def size_bins():
    import tifffile
    dev, val, spare = split_lists()
    eqd = []
    for n in dev + spare:
        m = tifffile.imread(DATA / f"callus/masks/callus_{n}_masks.tif").astype(np.int64)
        a = np.bincount(m.ravel())[1:]
        eqd.append(np.sqrt(4 * a[a >= 300] / np.pi))
        del m
    edges = [float(x) for x in np.percentile(np.concatenate(eqd), [100 / 3, 200 / 3])]
    (OUT / "split_callus.json").write_text(json.dumps(dict(dev=dev, val=val, spare=spare, test="never opened here",
                                                           size_edges_fullres=edges), indent=1))
    log("size-bin edges (full-res eq. diameter, DEV+SPARE):", [round(e, 1) for e in edges])


def score_pred(run, n, m, pred, f, channels=CHANNELS, secs=0.0):
    """Score one full-res prediction of callus_n; save the scores and bootstrap blocks."""
    from psi import evaluate as ev
    edges = json.loads((OUT / "split_callus.json").read_text())["size_edges_fullres"]
    sc, cells = ev.score_arrays(m, pred, edges)
    sc.update(run=run, sample=n, f=f, channels=channels, seconds=round(secs, 1))
    f_json = OUT / "scores" / f"{run}__callus_{n}.json"
    f_json.parent.mkdir(parents=True, exist_ok=True)
    np.save(OUT / "scores" / f"{run}__callus_{n}_blocks.npy", ev.block_counts(cells))   # lenient (ignore rule), as before
    np.save(OUT / "scores" / f"{run}__callus_{n}_blocks_strict.npy", ev.block_counts(cells, strict=True))
    f_json.write_text(json.dumps(sc))           # written last: marks the score complete
    s = sc["iou0.5"]
    log(f"{run} callus_{n}: AP {s['AP_strict']:.3f} (ignore-rule AP {s['AP']:.3f}) F1 {s['F1']:.3f} "
        f"P {s['P']:.3f} R {s['R']:.3f} recall S/M/L(team bins) {s['recall_team_bins']} "
        f"AP@0.75 {sc['iou0.75']['AP_strict']:.3f} merges {sc['merges']} ({secs:.0f}s)")
    return sc


def blocks(run, samples, strict=False):
    """Saved bootstrap blocks of `run` for each sample, or None if any file is missing (strict blocks exist only
    for runs scored after 2026-10-24 ~14:00, when score_pred started saving them)."""
    suffix = "_blocks_strict.npy" if strict else "_blocks.npy"
    files = [OUT / "scores" / f"{run}__callus_{n}{suffix}" for n in samples]
    return [np.load(p) for p in files] if all(p.exists() for p in files) else None


def strict_delta_ci(base, new, samples, n=1000):
    """Paired block-bootstrap 95 % CI of STRICT F1(new) − F1(base) (every unmatched prediction counts, i.e. the
    team metric; strict F1 and strict AP move together: AP = F1 / (2 − F1)). None if strict blocks are missing."""
    from psi import evaluate as ev
    a, b = blocks(base, samples, strict=True), blocks(new, samples, strict=True)
    return ev.paired_delta_strict(a, b, n=n) if a is not None and b is not None else None


def score_run(net, run, samples, f, channels=CHANNELS):
    """Segment + score each sample; save per-sample scores and bootstrap blocks."""
    from psi import cp, io
    res = {}
    for n in samples:
        f_json = OUT / "scores" / f"{run}__callus_{n}.json"
        if f_json.exists():
            res[n] = json.loads(f_json.read_text())
            continue
        d, p, m = io.load_sample("callus", n)
        pred, secs = cp.segment(net, p, d, f=f, channels=channels)
        res[n] = score_pred(run, n, m, pred, f, channels, secs)
        del d, p, m, pred
    return res


def train_f():
    """Scale for fine-tuning and scoring in jobs 2-3: fixed at 3× (PSI_TRAIN_F overrides), not job 1's
    "best" f. Decided 2026-10-24, before any fine-tuned result: job 1's sweep put f=2 (0.152) and f=3
    (0.150) within noise, the synthetic tiles are calibrated to 3×, and harsha's references are at 3×.
    QUICK runs only have the f=6 baseline, so they keep job 1's pick."""
    if QUICK:
        return json.loads((OUT / "best_f.json").read_text())["best_f"]
    return int(os.environ.get("PSI_TRAIN_F", 3))


def pooled(res, key="F1", iou="iou0.5"):
    tp = sum(r[iou]["TP"] for r in res.values())
    fn = sum(r[iou]["FN"] for r in res.values())
    if key == "AP_strict":   # team metric: every unmatched prediction counts
        fp = sum(r[iou]["FP_all"] for r in res.values())
        return tp / max(tp + fp + fn, 1)
    fp = sum(r[iou]["FP"] for r in res.values())
    return 2 * tp / max(2 * tp + fp + fn, 1)


@step("baselines")
def baselines():
    from psi import cp
    _, val, _ = split_lists()
    net = cp.model(gpu=True)
    sweep = {f: score_run(net, f"stock_{CHANNELS}_f{f}", val, f) for f in ((6,) if QUICK else (2, 3, 4, 6))}
    best = max(sweep, key=lambda f: pooled(sweep[f], "AP_strict"))
    log("VAL pooled AP@0.5 by scale:", {f: round(pooled(v, "AP_strict"), 4) for f, v in sweep.items()}, "→ best f =", best)
    (OUT / "best_f.json").write_text(json.dumps(dict(best_f=best, channels=CHANNELS,
                                                     val_ap={f: pooled(v, "AP_strict") for f, v in sweep.items()})))
    if not QUICK:
        score_run(net, "stock_polyt+dapi_f3", val, 3, "both")   # harsha: 0.158


def probe_ap(net, xs, ys):
    """Stock-style AP@0.5/0.75 (team metric) pooled over tiles."""
    from cellpose import metrics
    preds = [net.eval(x, channel_axis=-1 if x.ndim == 3 else None, diameter=None, batch_size=32)[0] for x in xs]
    _, tp, fp, fn = metrics.average_precision(list(ys[:len(xs)]), preds, threshold=[0.5, 0.75])
    return dict(n_tiles=len(xs), AP50=float(tp[:, 0].sum() / max((tp[:, 0] + fp[:, 0] + fn[:, 0]).sum(), 1)),
                AP75=float(tp[:, 1].sum() / max((tp[:, 1] + fp[:, 1] + fn[:, 1]).sum(), 1)))


@step("probe")
def probe():
    """Is our synthetic data as hard as real? Stock AP on real DEV tiles vs synthetic tiles."""
    import tifffile
    from psi import cp
    dev, _, _ = split_lists()
    net = cp.model(gpu=True)
    real_x, real_y = cp.real_tiles("callus", dev, f=3, channels=CHANNELS)
    files = sorted(glob.glob(str(OUT / "synth" / "*_img.tif")))
    pick = np.random.default_rng(0).permutation(len(files))[:20 if QUICK else 300]
    syn_x, syn_y = [], []
    for i in pick:
        im = tifffile.imread(files[i])
        syn_x.append(im[..., 0] if CHANNELS == "polyt" else im)
        syn_y.append(tifffile.imread(files[i].replace("_img.tif", "_img_masks.tif")))
    out = {}
    for name, (xs, ys) in (("real_dev", (real_x[:20 if QUICK else 300], real_y)), ("synth_v3", (syn_x, syn_y))):
        out[name] = probe_ap(net, xs, ys)
        log(f"probe {name}: {out[name]}")
    (OUT / "probe.json").write_text(json.dumps(out, indent=1))


def summary():
    from psi import evaluate as ev
    _, val, _ = split_lists()
    log("================ JOB 1 SUMMARY (VAL", val, "; team metric AP@0.5 = TP/(TP+FP+FN)) ================")
    runs = sorted({Path(f).name.split("__")[0] for f in glob.glob(str(OUT / "scores" / "*.json"))})
    for run in runs:
        files = [OUT / "scores" / f"{run}__callus_{n}.json" for n in val]
        if not all(f.exists() for f in files):
            continue
        res = {n: json.loads(f.read_text()) for n, f in zip(val, files)}
        blocks = [np.load(OUT / "scores" / f"{run}__callus_{n}_blocks.npy") for n in val]
        ci = ev.bootstrap_f1(blocks, n=500)
        rec = np.nanmean([[x if x is not None else np.nan for x in r["iou0.5"]["recall_team_bins"]] for r in res.values()], 0)
        log(f"{run:<22} AP@0.5 {pooled(res, 'AP_strict'):.3f}  AP@0.75 {pooled(res, 'AP_strict', 'iou0.75'):.3f}  "
            f"F1 {pooled(res):.3f} [{ci[0]:.3f},{ci[1]:.3f}]  recall S/M/L {np.round(rec, 2).tolist()}")
    if (OUT / "probe.json").exists():
        log("difficulty probe:", (OUT / "probe.json").read_text().replace("\n", " "))
    log("status:", load_status())


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for fn in (preflight, meshes, synth, measure_all, size_bins, baselines, probe):
        fn()
    summary()
    log("JOB1_DONE")
