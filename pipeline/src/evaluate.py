"""Shared data loading and scoring for real-image evaluation.

All evaluation happens on images downscaled by an integer factor so that cell
diameters land in the range Cellpose is trained for (~30 px median).
"""
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.morphology import disk
from skimage.segmentation import relabel_sequential

DATA = Path("/ephemeral/hackathon-data")
CACHE = Path("/ephemeral/work/cache")
SPLITS = json.load(open(Path(__file__).resolve().parent.parent / "splits.json"))


def _block_mean(img, f):
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean(axis=(1, 3), dtype=np.float32)


def transcript_density(organ, sample, factor, shape, sigma=1.5):
    """Smoothed count image of ALL detected transcripts (unfiltered file: no mask information)."""
    import pandas as pd

    path = next((DATA / organ / "data").glob(f"{sample}_transcripts_*[!d].txt"))
    tx = pd.read_csv(path, sep="\t", usecols=["x", "y"])
    yi = np.clip((tx.y.values / factor).astype(int), 0, shape[0] - 1)
    xi = np.clip((tx.x.values / factor).astype(int), 0, shape[1] - 1)
    counts = np.zeros(shape, np.float32)
    np.add.at(counts, (yi, xi), 1)
    return ndi.gaussian_filter(counts, sigma)


def load_image(organ, sample, channel, factor):
    """Raw image for one channel, block-mean downscaled, cached as float32.

    channel "tx" is the transcript density image on the same grid.
    """
    out = CACHE / f"{sample}_{channel}_f{factor}.npy"
    if out.exists():
        return np.load(out)
    if channel == "tx":
        img = transcript_density(organ, sample, factor, load_mask(organ, sample, factor).shape)
        CACHE.mkdir(parents=True, exist_ok=True)
        np.save(out, img)
        return img
    path = DATA / organ / "images" / f"{sample}_{channel}.tif"
    if path.stat().st_size > 4e9:  # leaf images (~9 GB): memory-map and downscale in row chunks
        mm = tifffile.memmap(path)
        rows = 2048 // factor * factor
        img = np.concatenate([_block_mean(np.asarray(mm[y:y + rows], np.float32), factor)
                              for y in range(0, (mm.shape[0] // factor) * factor, rows)])
    else:
        img = tifffile.imread(path)
        if img.ndim == 3:  # nodule_1 is stored as RGB; merge to one channel
            img = img.max(axis=-1)
        img = _block_mean(img.astype(np.float32), factor) if factor > 1 else img.astype(np.float32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(out, img)
    return img


def load_mask(organ, sample, factor):
    """Manual mask, nearest-neighbour downscaled and relabelled 1..N."""
    out = CACHE / f"{sample}_masks_f{factor}.npy"
    if out.exists():
        return np.load(out)
    m = tifffile.imread(DATA / organ / "masks" / f"{sample}_masks.tif").astype(np.int64)
    m = m[: (m.shape[0] // factor) * factor : factor, : (m.shape[1] // factor) * factor : factor]
    m = relabel_sequential(m)[0].astype(np.int32)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.save(out, m)
    return m


def normalize(img, p_low=1, p_high=99.5):
    lo, hi = np.percentile(img[img > 0] if (img > 0).mean() > 0.01 else img, [p_low, p_high])
    return np.clip((img - lo) / (hi - lo + 1e-8), 0, 1).astype(np.float32)


def model_input(organ, sample, channels, factor):
    """Normalized HxW (one channel) or HxWxC (several) array for Cellpose."""
    chans = [normalize(load_image(organ, sample, c, factor)) for c in channels]
    return chans[0] if len(chans) == 1 else np.stack(chans, axis=-1)


def annotated_envelope(mask):
    """Tissue region covered by the manual annotation (gaps between cells closed, holes filled)."""
    return ndi.binary_fill_holes(ndi.binary_closing(mask > 0, structure=disk(5)))


def restrict_to_envelope(pred, envelope, min_frac=0.5):
    """Drop predicted cells that lie mostly outside the annotated region.

    Annotations do not always cover all tissue, so predictions there can be
    neither confirmed nor refuted and are excluded from scoring.
    """
    ids = np.arange(pred.max() + 1)
    inside = ndi.sum(envelope, pred, ids)
    total = ndi.sum(np.ones_like(envelope), pred, ids)
    keep = (inside / np.maximum(total, 1)) >= min_frac
    keep[0] = False
    out = np.where(keep[pred], pred, 0)
    return relabel_sequential(out)[0]


def score(gt, pred, thresholds=(0.5, 0.75)):
    """Instance-matching scores at each IoU threshold (Cellpose's matching)."""
    from cellpose import metrics

    pred = restrict_to_envelope(pred, annotated_envelope(gt))
    ap, tp, fp, fn = metrics.average_precision([gt], [pred], threshold=list(thresholds))
    res = {"n_gt": int(gt.max()), "n_pred": int(pred.max())}
    for i, t in enumerate(thresholds):
        tp_, fp_, fn_ = tp[0, i], fp[0, i], fn[0, i]
        res[f"AP@{t}"] = float(ap[0, i])
        res[f"F1@{t}"] = float(2 * tp_ / max(2 * tp_ + fp_ + fn_, 1))
        res[f"precision@{t}"] = float(tp_ / max(tp_ + fp_, 1))
        res[f"recall@{t}"] = float(tp_ / max(tp_ + fn_, 1))
    return res
