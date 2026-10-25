"""Loading real samples and moving them to the working scale.

Working scale: real images are downsampled by an integer factor F so the
median cell is ~30-45 px across, the range Cellpose-SAM was trained on
(AGENTS.md trap 1). F=3 turns callus_9's ~114 px median into ~38 px.
"""
import os
from pathlib import Path

import numpy as np
import tifffile

# PSI_DATA overrides the data root (Hazel: .../psi_hackathon/data/hackathon-data)
DATA = Path(os.environ.get("PSI_DATA", Path(__file__).resolve().parent.parent / "data"))
F = 3  # working-scale downsample factor (full-res px per working px)


def load_sample(organ, n, root=DATA):
    """Return (dapi, polyt, mask) at full resolution for e.g. ('callus', 9)."""
    base = Path(root) / organ
    dapi = tifffile.imread(base / "images" / f"{organ}_{n}_dapi.tif")
    polyt = tifffile.imread(base / "images" / f"{organ}_{n}_polyt.tif")
    mask = tifffile.imread(base / "masks" / f"{organ}_{n}_masks.tif").astype(np.int32)
    return dapi, polyt, mask


def down_image(img, f=F):
    """Block-mean downsample (float32). Crops to a multiple of f."""
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3), dtype=np.float32)


def down_mask(mask, f=F):
    """Nearest-neighbour downsample of a label mask (block centre pixel)."""
    h, w = (mask.shape[0] // f) * f, (mask.shape[1] // f) * f
    return mask[f // 2:h:f, f // 2:w:f]


def normalize(img, lo=1, hi=99.5):
    """Percentile-normalize to roughly [0, 1] (same rule for real and synthetic)."""
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-9), 0, None).astype(np.float32)


def read_transcripts(path):
    """Return x, y arrays (image pixel grid: x = column, y = row)."""
    xs, ys = [], []
    with open(path) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        ix, iy = hdr.index("x"), hdr.index("y")
        for line in f:
            p = line.split("\t")
            xs.append(float(p[ix]))
            ys.append(float(p[iy]))
    return np.asarray(xs), np.asarray(ys)
