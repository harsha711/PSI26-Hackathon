"""Image statistics that describe how fluorescence is distributed relative to cell geometry.

Computed identically for real and synthetic images so they can be compared:
  - radial profile: mean intensity vs. normalized depth into the cell
    (0 = at the wall, 1 = cell centre). Wall-like stains peak at 0,
    nuclear stains peak towards 1.
  - between-cell heterogeneity: coefficient of variation of per-cell means.
  - background ratio: median outside-tissue intensity / median in-cell intensity.
  - sharpness: fraction of spectral energy above a fixed spatial frequency.
  - texture: mean |Laplacian of Gaussian| inside cells / mean in-cell intensity (speckle).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

N_BINS = 10


def cell_depth(mask):
    """Per-pixel distance to the cell's own boundary, and the same normalized by the cell's max depth."""
    inner = (mask > 0) & ~find_boundaries(mask, mode="inner")
    d = ndi.distance_transform_edt(inner)
    dmax = ndi.maximum(d, mask, np.arange(mask.max() + 1))
    rel = np.where(mask > 0, d / np.maximum(dmax[mask], 1), 0)
    return d, rel


def radial_profile(img, mask, rel=None):
    if rel is None:
        rel = cell_depth(mask)[1]
    inside = mask > 0
    bins = np.minimum((rel[inside] * N_BINS).astype(int), N_BINS - 1)
    s = np.bincount(bins, img[inside], N_BINS)
    n = np.bincount(bins, minlength=N_BINS)
    prof = s / np.maximum(n, 1)
    return prof / max(prof.mean(), 1e-8)


def image_stats(img, mask):
    """img: float image normalized to [0, 1]; mask: label image of the same shape."""
    ids = np.unique(mask[mask > 0])
    means = ndi.mean(img, mask, ids)
    tissue = ndi.binary_dilation(mask > 0, iterations=10)
    bg = img[~tissue]
    f = np.abs(np.fft.rfft2(img - img.mean())) ** 2
    fy = np.fft.fftfreq(img.shape[0])[:, None]
    fx = np.fft.rfftfreq(img.shape[1])[None, :]
    hi = np.hypot(fy, fx) > 0.15
    inside = mask > 0
    lap = np.abs(ndi.gaussian_laplace(img, 1.0))
    return {
        # fine-scale texture inside cells (speckle) relative to in-cell brightness
        "texture": float(lap[inside].mean() / max(img[inside].mean(), 1e-8)),
        "radial": radial_profile(img, mask).round(3).tolist(),
        "cell_cv": float(np.std(means) / max(np.mean(means), 1e-8)),
        "bg_ratio": float(np.median(bg) / max(np.median(img[mask > 0]), 1e-8)) if bg.size > 100 else float("nan"),
        "sharpness": float(f[hi].sum() / f.sum()),
        "hist": np.histogram(img, bins=20, range=(0, 1), density=True)[0].round(3).tolist(),
    }
