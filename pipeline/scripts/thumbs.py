"""Quick-look thumbnails: PolyT, DAPI and manual-mask outlines for a few samples."""
import sys
import numpy as np, tifffile, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries

D = "/ephemeral/hackathon-data/callus"
samples = sys.argv[1:] or ["callus_3", "callus_4"]
fig, axes = plt.subplots(len(samples), 3, figsize=(15, 5 * len(samples)))
for row, s in zip(np.atleast_2d(axes), samples):
    f = 8
    p = tifffile.imread(f"{D}/images/{s}_polyt.tif")[::f, ::f].astype(float)
    d = tifffile.imread(f"{D}/images/{s}_dapi.tif")[::f, ::f].astype(float)
    m = tifffile.imread(f"{D}/masks/{s}_masks.tif")[::f, ::f]
    norm = lambda x: np.clip((x - np.percentile(x, 1)) / (np.percentile(x, 99.5) - np.percentile(x, 1)), 0, 1)
    ov = np.dstack([norm(p)] * 3); ov[find_boundaries(m)] = (1, 0, 1)
    for ax, im, t in zip(row, [norm(p), norm(d), ov], ["PolyT", "DAPI", "mask outlines on PolyT"]):
        ax.imshow(im, cmap="gray"); ax.set_title(f"{s} {t}"); ax.axis("off")
plt.tight_layout(); plt.savefig("results/thumbs.png", dpi=70)
