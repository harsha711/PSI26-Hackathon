"""Hazel job 3 (v3, team split): D2, the learned painter (pix2pix).

Question: same cell shapes (job 1's mesh-sliced masks), different painter. Does a painter
learned from real images beat our rule-based one (ft_d2 vs ft_synth, ft_d2mix vs ft_mix)?
Caveat: the painter learned from real DEV images, so ft_d2 is not "synthetic-only";
the fair comparison is ft_real (same real data).

Steps (resumable; state in $PSI_OUT/v3/status_job3.json)
  1. p2p_train    painter on real DEV 9,3,4 tiles (does NOT need job 1)
  2. p2p_check    held-out DEV rows: train vs held-out L1 (memorizing?), stats, side-by-side figure
  -- stops cleanly here if job 1's synthetic set isn't finished; re-submit later --
  3. d2_render    paint every job-1 mask → v3/synth_d2/ + the same audit table D1 got
  4. d2_probe     stock AP on D2 tiles (job 1: real DEV ~0.16, synth_v3 for comparison)
  5. d2_finetune  ft_d2 (D2 only), ft_d2mix (D2 + real DEV 1:1), job 2's exact budget, scored on VAL 1,2
TEST (5,7,8,11) is NOT touched.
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
from job1 import CHANNELS, OUT, QUICK, load_status, log, probe_ap, score_run, split_lists, step, train_f  # noqa: E402
from job2 import NIMG, BATCH, synth_tiles, summary_table, train_budget  # noqa: E402

STATUS3 = OUT / "status_job3.json"
D2 = OUT / "d2"
SYN_D2 = OUT / "synth_d2"
MIN_TILES = 400


def dev_pairs():
    from psi import p2p
    dev, _, _ = split_lists()
    tr, ho = p2p.pairs(dev, log=log)
    if len(tr) < MIN_TILES:
        log(f"only {len(tr)} painter tiles (< {MIN_TILES}) → re-cutting with stride 128 (overlapping windows)")
        tr, ho = p2p.pairs(dev, stride=128, log=log)
    return tr, ho


@step("p2p_train", STATUS3)
def p2p_train():
    from psi import p2p
    tr, ho = dev_pairs()
    D2.mkdir(parents=True, exist_ok=True)
    pick = np.random.default_rng(0).permutation(len(tr))[:64]
    for name, ps in (("heldout", ho), ("trainsample", [tr[i] for i in pick])):
        np.savez_compressed(D2 / f"{name}.npz", x=np.stack([x for x, _ in ps]), m=np.stack([m for _, m in ps]))
    X, C = p2p.to_arrays(tr)
    del tr
    log(f"painter data: {X.shape[0]} train tiles, {len(ho)} held out")
    p2p.train(X, C, D2, minutes=float(os.environ.get("PSI_P2P_MIN", 1 if QUICK else 40)),
              batch=4 if QUICK else 16, log=log)


@step("p2p_check", STATUS3)
def p2p_check():
    """Does the painter generalize to masks it never saw, and do its images look real?"""
    from psi import analyze, p2p, viz
    G = p2p.load_generator(D2 / "p2p_G.pt")
    rng = np.random.default_rng(1)
    out = {}
    for name in ("trainsample", "heldout"):
        z = np.load(D2 / f"{name}.npz")
        X, C = p2p.to_arrays(list(zip(z["x"], z["m"])))
        Y = np.stack(p2p.run_G(G, C)).transpose(0, 3, 1, 2) * 2 - 1
        out[f"L1_{name}"] = float(np.abs(Y - X).mean())
    log(f"painter L1 with the true brightness ranks: train {out['L1_trainsample']:.4f} · held-out "
        f"{out['L1_heldout']:.4f} (held-out much worse = it memorized its tiles)")
    z = np.load(D2 / "heldout.npz")
    painted = p2p.paint(G, list(z["m"]), rng)
    real_s = [s for s in (analyze.tile_stats(x[..., 0], x[..., 1], m) for x, m in zip(z["x"], z["m"])) if s]
    d2_s = [s for s in (analyze.tile_stats(y[..., 0], y[..., 1], m) for y, m in zip(painted, z["m"])) if s]
    R, S = analyze.summarize(real_s), analyze.summarize(d2_s)
    log(f"{'held-out DEV (p10/med/p90)':<22}{'REAL':>26}{'D2 painted':>26}")
    for k in ("n_cells", "cell_cv", "edge_contrast", "wall_over_in10", "nuc_frac", "dapi_polyt_corr"):
        log(f"{k:<22}{' / '.join(f'{v:6.2f}' for v in R[k]):>26}{' / '.join(f'{v:6.2f}' for v in S[k]):>26}")
    out.update(real={k: R[k].tolist() for k in R}, d2={k: S[k].tolist() for k in S})
    (D2 / "check.json").write_text(json.dumps(out, indent=1))
    true_c = p2p.to_arrays(list(zip(z["x"][:4], z["m"][:4])))[1]
    recon = p2p.run_G(G, true_c)
    rows = []
    for i in range(min(4, len(z["m"]))):
        x, m = z["x"][i], z["m"][i]
        rows += [(x[..., 1], x[..., 0], m, f"real held-out {i}"),
                 (recon[i][..., 1], recon[i][..., 0], m, f"D2 true ranks {i}"),
                 (painted[i][..., 1], painted[i][..., 0], m, f"D2 random ranks {i}")]
    (OUT / "figs").mkdir(parents=True, exist_ok=True)
    viz.side_by_side(rows, [], str(OUT / "figs" / "d2_heldout.png"))
    log(f"figure → {OUT / 'figs' / 'd2_heldout.png'}")


@step("d2_render", STATUS3)
def d2_render():
    from psi import analyze, p2p
    G = p2p.load_generator(D2 / "p2p_G.pt")
    rng = np.random.default_rng(2)
    SYN_D2.mkdir(parents=True, exist_ok=True)
    todo = [f for f in sorted(glob.glob(str(OUT / "synth" / "*_img_masks.tif")))
            if not (SYN_D2 / Path(f).name.replace("_img_masks.tif", "_img.tif")).exists()]
    t = time.time()
    for i in range(0, len(todo), 64):
        chunk = todo[i:i + 64]
        masks = [tifffile.imread(f) for f in chunk]
        for f, m, img in zip(chunk, masks, p2p.paint(G, masks, rng)):
            stem = Path(f).name.replace("_img_masks.tif", "")
            meta = json.loads((OUT / "synth" / f"{stem}.json").read_text())
            (SYN_D2 / f"{stem}.json").write_text(json.dumps(dict(painter="pix2pix", source=stem, index=meta["index"],
                                                                 mesh=meta.get("mesh"))))
            tifffile.imwrite(SYN_D2 / f"{stem}_img_masks.tif", m)
            tifffile.imwrite(SYN_D2 / f"{stem}_img.tif", img)     # written last: marks the tile complete
    log(f"painted {len(todo)} tiles ({time.time() - t:.0f}s); audit of D2 tiles vs real:")
    analyze.main(str(SYN_D2))


@step("d2_probe", STATUS3)
def d2_probe():
    from psi import cp
    files = sorted(glob.glob(str(SYN_D2 / "*_img.tif")))
    pick = np.random.default_rng(0).permutation(len(files))[:20 if QUICK else 300]
    xs = [tifffile.imread(files[i]) for i in pick]
    xs = [x[..., 0] for x in xs] if CHANNELS == "polyt" else xs
    ys = [tifffile.imread(files[i].replace("_img.tif", "_img_masks.tif")) for i in pick]
    res = probe_ap(cp.model(gpu=True), xs, ys)
    (D2 / "probe_d2.json").write_text(json.dumps(res, indent=1))
    prev = json.loads((OUT / "probe.json").read_text()) if (OUT / "probe.json").exists() else {}
    log(f"probe synth_d2: {res}")
    log(f"  job 1 for comparison: real_dev {prev.get('real_dev')} · synth_v3 {prev.get('synth_v3')}")


@step("d2_finetune", STATUS3)
def d2_finetune():
    from psi import cp
    dev, val, _ = split_lists()
    best_f = train_f()
    real_x, real_y = cp.real_tiles("callus", dev, f=best_f, channels=CHANNELS)
    files = sorted(glob.glob(str(SYN_D2 / "*_img.tif")))[:64 if QUICK else None]
    d2_x = [tifffile.imread(f) for f in files]
    d2_x = [x[..., 0] for x in d2_x] if CHANNELS == "polyt" else d2_x
    d2_y = [tifffile.imread(f.replace("_img.tif", "_img_masks.tif")) for f in files]
    log(f"scale f={best_f}, channels {CHANNELS}; tiles: real {len(real_x)} (DEV {dev}), D2 {len(d2_x)}")
    k = max(len(d2_x) // max(len(real_x), 1), 1)
    data = {"ft_d2": (d2_x, d2_y), "ft_d2mix": (d2_x + real_x * k, d2_y + real_y * k)}
    mdir = OUT / "models"
    mdir.mkdir(parents=True, exist_ok=True)
    syn_x, syn_y = synth_tiles(200)        # only used if job 2's speed check hasn't run yet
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


def summary():
    _, val, _ = split_lists()
    best_f = train_f()
    log("================ JOB 3 SUMMARY (VAL", val, "; AP@0.5 = TP/(TP+FP+FN), team metric) ================")
    summary_table([f"{n}_{CHANNELS}_f{best_f}" for n in ("ft_real", "ft_synth", "ft_mix", "ft_d2", "ft_d2mix")],
                  f"stock_{CHANNELS}_f{best_f}", val)
    log("pairs to read: ft_d2 vs ft_synth (painter, same masks) · ft_d2mix vs ft_mix · ft_d2 vs ft_real (same real data)")
    if (D2 / "check.json").exists():
        c = json.loads((D2 / "check.json").read_text())
        log(f"painter L1 train {c['L1_trainsample']:.4f} / held-out {c['L1_heldout']:.4f}")
    if (D2 / "probe_d2.json").exists():
        log("difficulty probe synth_d2:", (D2 / "probe_d2.json").read_text().replace("\n", " "))
    log("status:", load_status(STATUS3))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    p2p_train()
    if load_status(STATUS3).get("p2p_train") != "done":
        log("painter training did not finish (see above); re-submit job 3 to resume from its checkpoint")
        sys.exit(1)
    p2p_check()
    if load_status().get("synth_v3") != "done":
        log("job 1 hasn't finished its synthetic set yet. The painter is saved; re-submit job 3 once job 1 "
            "is done and it continues from here.")
        log("JOB3_WAITING_FOR_JOB1")
        sys.exit(0)
    d2_render()
    d2_probe()
    if not ((OUT / "best_f.json").exists() and (OUT / "split_callus.json").exists()):
        log("job 1's baselines aren't finished yet; re-submit job 3 once job 1 is done.")
        log("JOB3_WAITING_FOR_JOB1")
        sys.exit(0)
    d2_finetune()
    summary()
    log("JOB3_DONE")
