"""Fit generator parameters to real TRAIN images by approximate Bayesian computation (rejection ABC).

For each organ: draw parameter sets from the preset's (wide) prior ranges, render
synthetic images from real train-mask crops, measure the distance between
synthetic and real statistics of the SAME crop, and keep the closest fraction.
The accepted draws form the calibrated parameter distribution used for training data.

  python scripts/calibrate.py callus --n 600 --keep 0.15
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_image, load_mask, normalize
from stats import image_stats
from synth import render, sample_params

ap = argparse.ArgumentParser()
ap.add_argument("organ")
ap.add_argument("--n", type=int, default=600)
ap.add_argument("--keep", type=float, default=0.15)
ap.add_argument("--crop", type=int, default=512)
ap.add_argument("--crops_per_sample", type=int, default=3)
ap.add_argument("--preset", default="", help="generator preset to fit (default: the organ name)")
ap.add_argument("--texture_weight", type=float, default=0.0, help="weight of the in-cell speckle statistic (v2: 0.3)")
ap.add_argument("--out", default="", help="default: results/calibrated_<preset>.json")
args = ap.parse_args()
PRESET = args.preset or args.organ

cfg = SPLITS[args.organ]
S = args.crop


def make_crops():
    rng = np.random.default_rng(0)
    crops = []
    for s in cfg["train"]:
        m = load_mask(args.organ, s, cfg["factor"])
        imgs = {c: normalize(load_image(args.organ, s, c, cfg["factor"])) for c in cfg["channels"]}
        for _ in range(200):
            if sum(c[0] == s for c in crops) >= args.crops_per_sample:
                break
            y, x = rng.integers(0, m.shape[0] - S), rng.integers(0, m.shape[1] - S)
            mc = m[y:y + S, x:x + S]
            if (mc > 0).mean() < 0.5:
                continue
            real = {c: image_stats(imgs[c][y:y + S, x:x + S], mc) for c in cfg["channels"]}
            crops.append((s, mc.copy(), real))
    return crops


def distance(a, b):
    d = np.abs(np.array(a["radial"]) - np.array(b["radial"])).mean()
    d += 0.3 * abs(np.log(a["cell_cv"] + 1e-3) - np.log(b["cell_cv"] + 1e-3))
    d += 0.2 * abs(np.log(a["sharpness"] + 1e-5) - np.log(b["sharpness"] + 1e-5))
    d += 0.5 * np.abs(np.cumsum(a["hist"]) - np.cumsum(b["hist"])).mean() / 20
    if np.isfinite(a["bg_ratio"]) and np.isfinite(b["bg_ratio"]):
        d += 0.5 * abs(a["bg_ratio"] - b["bg_ratio"])
    d += args.texture_weight * abs(np.log(a["texture"] + 1e-4) - np.log(b["texture"] + 1e-4))
    return float(d)


def trial(i):
    rng = np.random.default_rng(1000 + i)
    s, mc, real = CROPS[rng.integers(len(CROPS))]
    p = sample_params(PRESET, rng)
    syn, m2, _ = render(mc, PRESET, cfg["channels"], rng, params=p)
    dist = np.mean([distance(image_stats(normalize(syn[c]), m2), real[c]) for c in cfg["channels"]])
    return float(dist), p


CROPS = make_crops()
print(f"{args.organ}: {len(CROPS)} real train crops", flush=True)
with Pool(24) as pool:
    results = []
    for k, r in enumerate(pool.imap_unordered(trial, range(args.n), chunksize=4), 1):
        results.append(r)
        if k % 100 == 0:
            ds = sorted(x[0] for x in results)
            print(f"  {k}/{args.n} trials, best={ds[0]:.3f} keep-threshold={ds[int(len(ds) * args.keep)]:.3f}", flush=True)

results.sort(key=lambda x: x[0])
accepted = results[: max(1, int(len(results) * args.keep))]
prior_d = np.array([r[0] for r in results])
print(f"distance: prior median={np.median(prior_d):.3f}  accepted median={np.median([a[0] for a in accepted]):.3f}")
Path("results").mkdir(exist_ok=True)
json.dump({"organ": args.organ, "preset": PRESET, "texture_weight": args.texture_weight, "n": args.n, "keep": args.keep,
           "prior_distances": prior_d.round(4).tolist(),
           "accepted": [{"distance": d, "params": p} for d, p in accepted]},
          open(args.out or f"results/calibrated_{PRESET}.json", "w"), indent=1)
