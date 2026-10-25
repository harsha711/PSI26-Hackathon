"""Real vs synthetic from the SAME mask crop (train samples only), plus radial profiles."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_image, load_mask, normalize
from stats import radial_profile
from synth import render

import json
CAL = {o: json.load(open(f"results/calibrated_{o}.json"))["accepted"] for o in ["callus", "im", "nodule"]}

S = 512
items = [("callus", "callus_1"), ("callus", "callus_6"), ("im", "im_2"), ("im", "im_9"), ("nodule", "nodule_1")]
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0)
rows = sum(len(SPLITS[o]["channels"]) for o, _ in items)
fig, axes = plt.subplots(rows, 4, figsize=(20, 5 * rows))
r = 0
for organ, s in items:
    cfg = SPLITS[organ]
    m = load_mask(organ, s, cfg["factor"])
    dens = ndi.uniform_filter((m > 0).astype(np.float32), S)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    y0, x0 = min(max(cy - S // 2, 0), m.shape[0] - S), min(max(cx - S // 2, 0), m.shape[1] - S)
    sl = (slice(y0, y0 + S), slice(x0, x0 + S))
    crop = m[sl]
    best = CAL[organ][rng.integers(min(10, len(CAL[organ])))]["params"]  # one of the 10 closest calibrated draws
    syn, syn_mask, _ = render(crop, organ, cfg["channels"], rng, params=dict(best, p_gap=0))
    for ch in cfg["channels"]:
        real = normalize(load_image(organ, s, ch, cfg["factor"]))[sl]
        fake = normalize(syn[ch])
        ax = axes[r]
        ax[0].imshow(real, cmap="gray"); ax[0].set_title(f"REAL {s} {ch}")
        ax[1].imshow(fake, cmap="gray"); ax[1].set_title(f"SYNTHETIC from same mask")
        ax[2].imshow(crop % 20 + (crop > 0), cmap="tab20", interpolation="nearest"); ax[2].set_title("mask")
        ax[3].plot(radial_profile(real, crop), "k-o", label="real")
        ax[3].plot(radial_profile(fake, syn_mask), "r-o", label="synthetic")
        ax[3].set_xlabel("depth bin (0 = wall, 9 = centre)"); ax[3].set_title("radial intensity profile"); ax[3].legend()
        for a in ax[:3]:
            a.axis("off")
        r += 1
plt.tight_layout(); plt.savefig(f"results/side_by_side_calibrated.png", dpi=55)
