"""Build a synthetic training set in parallel (one worker per core).

Run:  .venv/bin/python -m psi.make_dataset --meshes data/3d/tutorial.ply:1 --n 500 --out outputs/synth/v1
      (several meshes: --meshes callus.ply:0.6,leaf_1.ply:0.1,...  weights = share of sections)
Writes <id>_img.tif (H,W,2 float32: [PolyT, DAPI]) + <id>_img_masks.tif (uint16)
+ <id>.json (seed, mesh, section geometry, render params, layer switches) — Cellpose's
training naming. Image i is fully determined by (--seed, i), so any image can be
regenerated exactly, whatever the number of workers.
Each mesh gets a size factor from geometry.calibrate so every tissue's cells land on
the calibrated working-scale size distribution.
"""
import argparse
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np
import tifffile

from . import geometry, render

_MESHES = {}   # name → (V, F, L, base)


def load_meshes(specs, log=print):
    """specs: list of (path, weight). Loads (cached .npz) and calibrates each mesh once."""
    out = {}
    for path, _ in specs:
        t = time.time()
        V, F, L = geometry.load_mesh(path)
        base = geometry.calibrate(V, F, L)
        out[Path(path).stem] = (V, F, L, base)
        log(f"mesh {Path(path).stem}: {len(F):,} faces, {len(np.unique(L)):,} cells, size factor {base:.2f} "
            f"({time.time() - t:.0f}s)")
    return out


def _init(specs):
    global _MESHES
    if not _MESHES:                     # spawn start method (macOS): reload in each worker
        _MESHES = load_meshes(specs, log=lambda *_: None)


def _one(args):
    i, seed, out, cfg, size, tiles_per_section, names, weights, size_mult = args
    rng = np.random.default_rng([seed, i])
    mesh = names[rng.choice(len(names), p=weights)]
    V, F, L, base = _MESHES[mesh]
    for _ in range(20):                       # retry until a section yields usable tiles
        s = geometry.sample_section(V, F, L, rng, base=base * size_mult)
        if s is None:
            continue
        mask, meta = s
        res = render.render(mask, cfg, rng)
        made = []
        H, W = mask.shape
        tries = 0
        while len(made) < tiles_per_section and tries < tiles_per_section * 8 and H >= size and W >= size:
            tries += 1
            y, x = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
            m = mask[y:y + size, x:x + size]
            # ≥ 80 % tissue: real annotated crops are ~fully covered (v1 audit: 87 % vs ~100 %)
            if (m > 0).mean() < 0.8 or len(np.unique(m)) - 1 < 5:
                continue
            name = f"s{seed}_{i:05d}_{len(made)}"
            img = np.stack([res["polyt"][y:y + size, x:x + size], res["dapi"][y:y + size, x:x + size]], -1)
            _, relab = np.unique(m, return_inverse=True)
            tifffile.imwrite(out / f"{name}_img.tif", img.astype(np.float32))
            tifffile.imwrite(out / f"{name}_img_masks.tif", relab.reshape(m.shape).astype(np.uint16))
            p = {k: (v if not isinstance(v, (np.floating, np.integer)) else v.item()) for k, v in res["params"].items()}
            (out / f"{name}.json").write_text(json.dumps(dict(seed=seed, index=i, mesh=mesh, crop=[int(y), int(x)],
                                                              section=meta, params=p, layers=cfg["layers"])))
            made.append(name)
        if made:
            return made
    return []


def build(specs, n, out, seed=0, tiles=2, size=256, off=(), p_wild=0.2, workers=None, log=print, size_mult=1.0):
    """Generate the dataset; returns the list of tile names. Reusable from job scripts.
    size_mult scales every cell (after per-mesh calibration); it draws no extra random numbers,
    so the same seed gives the same sections and render parameters, only resized."""
    global _MESHES
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    cfg = render.default_cfg(p_wild=p_wild)
    for k in off:
        cfg["layers"][k] = False
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    names = [Path(p).stem for p, _ in specs]
    w = np.array([wt for _, wt in specs], float)
    w /= w.sum()
    (out / "config.json").write_text(json.dumps(dict(meshes=specs, n=n, seed=seed, tiles=tiles, size=size,
                                                     p_wild=p_wild, size_mult=size_mult, cfg=cfg), indent=1))
    t = time.time()
    # fork (Linux) shares the already-loaded meshes with every worker; macOS falls back to spawn + reload
    ctx = mp.get_context("fork" if hasattr(os, "fork") and os.uname().sysname == "Linux" else "spawn")
    if ctx.get_start_method() == "fork":
        _MESHES = load_meshes(specs, log)
    jobs = [(i, seed, out, cfg, size, tiles, names, w, size_mult) for i in range(n)]
    with ctx.Pool(workers, initializer=_init, initargs=(specs,)) as pool:
        made = [m for ms in pool.imap_unordered(_one, jobs, chunksize=4) for m in ms]
    log(f"{len(made)} tiles from {n} sections in {time.time() - t:.0f}s with {workers} workers → {out}")
    return made


def parse_meshes(s):
    out = []
    for part in s.split(","):
        path, _, wt = part.partition(":")
        out.append((path, float(wt or 1)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", default="data/3d/tutorial.ply:1")
    ap.add_argument("--n", type=int, default=500, help="number of sections (each gives up to --tiles tiles)")
    ap.add_argument("--tiles", type=int, default=2)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="outputs/synth/v1")
    ap.add_argument("--off", default="", help="comma-separated layers to switch off (ablation)")
    ap.add_argument("--p_wild", type=float, default=0.2)
    ap.add_argument("--workers", type=int, default=None)
    a = ap.parse_args()
    build(parse_meshes(a.meshes), a.n, a.out, a.seed, a.tiles, a.size,
          [k for k in a.off.split(",") if k], a.p_wild, a.workers)


if __name__ == "__main__":
    main()
