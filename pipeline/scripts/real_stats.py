"""Calibration targets: realism statistics of real TRAIN images (per organ and channel)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_image, load_mask, normalize
from stats import image_stats

organs = sys.argv[1:] or ["callus", "im", "nodule"]
out = {}
for organ in organs:
    cfg = SPLITS[organ]
    for s in cfg["train"]:
        m = load_mask(organ, s, cfg["factor"])
        ys, xs = np.nonzero(m)
        pad = 40
        sl = (slice(max(ys.min() - pad, 0), ys.max() + pad), slice(max(xs.min() - pad, 0), xs.max() + pad))
        for ch in cfg["channels"]:
            st = image_stats(normalize(load_image(organ, s, ch, cfg["factor"]))[sl], m[sl])
            out[f"{organ}/{ch}/{s}"] = st
            print(f"{organ:7s} {ch:13s} {s:10s} radial={st['radial']} cv={st['cell_cv']:.2f} "
                  f"bg={st['bg_ratio']:.2f} sharp={st['sharpness']:.4f}", flush=True)
Path("results").mkdir(exist_ok=True)
prev = json.load(open("results/real_stats.json")) if Path("results/real_stats.json").exists() else {}
json.dump({**prev, **out}, open("results/real_stats.json", "w"), indent=1)
