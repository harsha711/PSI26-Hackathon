"""Close-up crops at evaluation scale: each channel plus manual-mask outlines, densest 384px window."""
import sys
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import load_image, load_mask, normalize

S = 384
items = [("callus", "callus_1", ["polyt", "dapi"], 4), ("callus", "callus_6", ["polyt", "dapi"], 4),
         ("im", "im_2", ["dapi"], 2), ("im", "im_9", ["dapi"], 2), ("nodule", "nodule_1", ["dapi_cellwall"], 1)]
fig, axes = plt.subplots(len(items), 3, figsize=(15, 5 * len(items)))
for row, (organ, s, chans, f) in zip(axes, items):
    m = load_mask(organ, s, f)
    dens = ndi.uniform_filter((m > 0).astype(np.float32), S)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    y0, x0 = max(cy - S // 2, 0), max(cx - S // 2, 0)
    sl = (slice(y0, y0 + S), slice(x0, x0 + S))
    ims = [normalize(load_image(organ, s, c, f))[sl] for c in chans]
    ov = np.dstack([ims[0]] * 3); ov[find_boundaries(m[sl])] = (1, 0, 1)
    panels = ims + [ov] + [np.zeros((S, S))] * (2 - len(ims))
    for ax, im, t in zip(row, panels, [*chans, "mask on " + chans[0], ""]):
        ax.imshow(im, cmap="gray"); ax.set_title(f"{s} f={f} {t}" if t else ""); ax.axis("off")
plt.tight_layout(); plt.savefig("results/crops.png", dpi=60)
