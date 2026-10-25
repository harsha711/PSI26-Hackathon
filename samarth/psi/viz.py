"""Real vs synthetic side-by-sides (same display scaling) for critique and slides."""
from pathlib import Path

import numpy as np
from skimage.segmentation import find_boundaries

from . import io

SAMPLES = Path(__file__).resolve().parent.parent / "outputs" / "samples"


def disp(img, lo=1, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-9), 0, 1)


def real_crop(dapi, polyt, mask, rng, size=384, min_cells=8):
    """Random working-scale crop of a real sample with enough annotated cells."""
    H, W = mask.shape
    for _ in range(200):
        y, x = rng.integers(0, H - size), rng.integers(0, W - size)
        m = mask[y:y + size, x:x + size]
        if (m > 0).mean() > 0.6 and len(np.unique(m)) > min_cells:
            return dapi[y:y + size, x:x + size], polyt[y:y + size, x:x + size], m
    raise RuntimeError("no crop found")


def panel(ax_row, dapi, polyt, mask, title):
    D, P = disp(dapi), disp(polyt)
    rgb = np.dstack([D, P, D])
    over = np.dstack([P] * 3)
    over[find_boundaries(mask, mode="inner")] = [1, 0, 1]
    for ax, im, t in zip(ax_row, (rgb, D, P, over), ("DAPI+PolyT", "DAPI", "PolyT", "PolyT + mask")):
        ax.imshow(im, cmap="gray" if im.ndim == 2 else None)
        ax.set_title(f"{title}: {t}", fontsize=9)
        ax.axis("off")


def side_by_side(real, synth, path):
    """real/synth: lists of (dapi, polyt, mask, title). One row per item."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = real + synth
    fig, axes = plt.subplots(len(rows), 4, figsize=(16, 4 * len(rows)))
    for ax_row, (d, p, m, t) in zip(np.atleast_2d(axes), rows):
        panel(ax_row, d, p, m, t)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def load_real_working(organ, n):
    d, p, m = io.load_sample(organ, n)
    return io.down_image(d), io.down_image(p), io.down_mask(m)
