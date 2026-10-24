"""Head-to-head realism: v1 vs v2 calibrated generator, scored with the SAME statistics (incl. texture) on dev crops."""
import json, sys
from multiprocessing import Pool
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_image, load_mask, normalize
from stats import image_stats
from synth import render

cfg, S = SPLITS["callus"], 512
CAL = {"callus": json.load(open("results/calibrated_callus.json"))["accepted"],
       "callus2": json.load(open("results/calibrated_callus2.json"))["accepted"]}
rng0 = np.random.default_rng(7)
CROPS = []
for s in cfg["train"]:
    m = load_mask("callus", s, cfg["factor"])
    imgs = {c: normalize(load_image("callus", s, c, cfg["factor"])) for c in cfg["channels"]}
    while sum(c[0] == s for c in CROPS) < 6:
        y, x = rng0.integers(0, m.shape[0] - S), rng0.integers(0, m.shape[1] - S)
        mc = m[y:y + S, x:x + S]
        if (mc > 0).mean() >= 0.5:
            CROPS.append((s, mc.copy(), {c: image_stats(imgs[c][y:y + S, x:x + S], mc) for c in cfg["channels"]}))


def dist(a, b):
    d = np.abs(np.array(a["radial"]) - np.array(b["radial"])).mean()
    d += 0.3 * abs(np.log(a["cell_cv"] + 1e-3) - np.log(b["cell_cv"] + 1e-3))
    d += 0.2 * abs(np.log(a["sharpness"] + 1e-5) - np.log(b["sharpness"] + 1e-5))
    d += 0.5 * np.abs(np.cumsum(a["hist"]) - np.cumsum(b["hist"])).mean() / 20
    if np.isfinite(a["bg_ratio"]) and np.isfinite(b["bg_ratio"]):
        d += 0.5 * abs(a["bg_ratio"] - b["bg_ratio"])
    return d + 0.3 * abs(np.log(a["texture"] + 1e-4) - np.log(b["texture"] + 1e-4))


def job(k):
    preset, i = k
    rng = np.random.default_rng(i)
    s, mc, real = CROPS[i % len(CROPS)]
    p = dict(CAL[preset][rng.integers(len(CAL[preset]))]["params"], p_gap=0.0)
    syn, m2, _ = render(mc, preset, cfg["channels"], rng, params=p)
    st = {c: image_stats(normalize(syn[c]), m2) for c in cfg["channels"]}
    return preset, np.mean([dist(st[c], real[c]) for c in cfg["channels"]]), np.mean([st[c]["texture"] / real[c]["texture"] for c in cfg["channels"]])


with Pool(24) as pool:
    res = pool.map(job, [(p, i) for p in CAL for i in range(180)])
for p in CAL:
    d = np.array([r[1] for r in res if r[0] == p]); t = np.array([r[2] for r in res if r[0] == p])
    print(f"{p:8s} distance to real (same metric) median {np.median(d):.3f}  | texture synthetic/real median {np.median(t):.2f}")
