"""Grid of synthetic samples: fake DAPI | fake PolyT | mask outlines, one row per image.

python plot_synth.py synth/mesh_plant_ds3 figs/mesh_preview.png --n 4
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from skimage.segmentation import find_boundaries


def show(x):
    lo, hi = np.percentile(x, [1, 99.5])
    return np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)


folder, out = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[sys.argv.index("--n") + 1]) if "--n" in sys.argv else 4
files = sorted(folder.glob("*_img.tif"))
files = [files[i] for i in np.linspace(0, len(files) - 1, min(n, len(files))).astype(int)]
fig, ax = plt.subplots(len(files), 3, figsize=(12, 4.1 * len(files)))
ax = np.atleast_2d(ax)
for r, f in enumerate(files):
    img, m = tifffile.imread(f), tifffile.imread(str(f).replace("_img.tif", "_img_masks.tif"))
    for c, (im, t) in enumerate([(show(img[0]), "fake DAPI"), (show(img[1]), "fake PolyT"),
                                 (find_boundaries(m, mode="inner"), f"mask ({m.max()} cells)")]):
        ax[r, c].imshow(im, cmap="gray", interpolation="lanczos")
        ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        ax[r, c].set_title(t if r else f"{t}", fontsize=11)
    ax[r, 0].set_ylabel(f.name.replace("_img.tif", ""), fontsize=9)
fig.tight_layout()
Path(out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(out, dpi=80)
print(f"-> {out}")
