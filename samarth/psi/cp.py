"""Thin Cellpose wrappers: segment a full-res sample at a chosen scale; fine-tune on tiles."""
import os
import time
from pathlib import Path

import numpy as np

from . import evaluate as ev
from . import io


def model(path=None, gpu=True):
    from cellpose import models
    return models.CellposeModel(gpu=gpu, pretrained_model=str(path) if path else "cpsam_v2")


def stack(polyt, dapi, channels="both"):
    """Model input. 'both' = H×W×2 [PolyT, DAPI] (same order as synthetic tiles)."""
    if channels == "both":
        return np.stack([polyt, dapi], -1).astype(np.float32)
    return (polyt if channels == "polyt" else dapi).astype(np.float32)


def segment(net, polyt, dapi, f=io.F, channels="both", batch_size=32, **kw):
    """Predict at 1/f scale, return a FULL-resolution label mask (nearest upsampling)."""
    if f == 1:
        P, D = polyt, dapi
    else:
        P, D = io.down_image(polyt, f), io.down_image(dapi, f)
    x = stack(P, D, channels)
    t = time.time()
    masks = net.eval(x, channel_axis=-1 if x.ndim == 3 else None, diameter=None,
                     batch_size=batch_size, **kw)[0]
    secs = time.time() - t
    full = masks if f == 1 else ev.upsample_nearest(masks.astype(np.int32), polyt.shape)
    return full.astype(np.int32), secs


def real_tiles(organ, samples, size=256, stride=192, min_fg=0.9, f=io.F, channels="both", pos=False):
    """Working-scale training tiles from real samples, keeping only (almost) fully annotated
    windows so unlabelled cells are not taught as background. pos=True also returns each
    tile's (sample, y, x) at working scale."""
    imgs, masks, where = [], [], []
    for n in samples:
        d, p, m = io.load_sample(organ, n)
        D, P, M = io.down_image(d, f), io.down_image(p, f), io.down_mask(m, f)
        del d, p, m
        H, W = M.shape
        for y in range(0, H - size + 1, stride):
            for x in range(0, W - size + 1, stride):
                mm = M[y:y + size, x:x + size]
                if (mm > 0).mean() < min_fg or len(np.unique(mm)) - 1 < 5:
                    continue
                imgs.append(stack(P[y:y + size, x:x + size], D[y:y + size, x:x + size], channels))
                masks.append(ev.relabel(mm)[0].astype(np.uint16))
                where.append((n, y, x))
    return (imgs, masks, where) if pos else (imgs, masks)


def merge_scales(masks, fs, target=35.0, max_overlap=0.2):
    """Merge full-res label masks predicted at several scales into one. Every predicted cell is
    ranked by how close its working-scale diameter is to Cellpose's comfort zone (~`target` px),
    so small cells come from fine scales and big ones from coarse scales. Cells are placed
    best-first on free pixels; a cell is dropped if more than `max_overlap` of it is taken."""
    from skimage.measure import regionprops
    cands = []
    for k, (m, f) in enumerate(zip(masks, fs)):
        for r in regionprops(m):
            cands.append((abs(np.log(np.sqrt(4 * r.area / np.pi) / f / target)), k, r.label, r.slice))
    cands.sort(key=lambda c: c[0])
    out = np.zeros(masks[0].shape, np.int32)
    nxt = 1
    for _, k, lab, sl in cands:
        cell = masks[k][sl] == lab
        region = out[sl]
        if (region[cell] > 0).mean() > max_overlap:
            continue
        region[cell & (region == 0)] = nxt
        nxt += 1
    return out


def fuse_by_size(base, donor, small_area=5000, max_overlap=0.2):
    """Fuse two full-res label masks by cell size: the base model's non-small cells first, then the
    donor's small cells (native area < small_area, the team "small" bin) on free pixels, then the
    base's own small cells wherever still free. A cell is dropped if more than `max_overlap` of it
    is taken. An empty donor reproduces the base exactly (same cells, relabelled)."""
    from skimage.measure import regionprops
    out = np.zeros(base.shape, np.int32)
    nxt = 1
    rb, rd = regionprops(base), regionprops(donor)
    order = ([(base, r) for r in rb if r.area >= small_area] + [(donor, r) for r in rd if r.area < small_area]
             + [(base, r) for r in rb if r.area < small_area])
    for m, r in order:
        cell = m[r.slice] == r.label
        region = out[r.slice]
        if (region[cell] > 0).mean() > max_overlap:
            continue
        region[cell & (region == 0)] = nxt
        nxt += 1
    return out


def finetune(imgs, masks, name, save_dir, n_epochs=30, nimg_per_epoch=800, batch_size=8,
             lr=1e-5, wd=0.1, log=print):
    """Fine-tune fresh cpsam_v2 on tiles. Returns (model_path, train_losses, seconds).
    Every run sees exactly n_epochs × nimg_per_epoch images: Cellpose samples with replacement
    when there are fewer tiles. (Before 2026-10-24 this was capped at the tile count, so small
    real-only sets trained fewer steps.)
    Cellpose writes its checkpoint every 10 epochs, so training goes to `<name>_partial` and is renamed
    to `<name>` only at the end: `models/<name>` existing always means a finished model."""
    from cellpose import models, train
    Path(save_dir).mkdir(parents=True, exist_ok=True)     # cellpose only makes the last folder level
    net = models.CellposeModel(gpu=True, pretrained_model="cpsam_v2")
    t = time.time()
    tmp, tl, _ = train.train_seg(net.net, train_data=imgs, train_labels=masks,
                                 channel_axis=-1 if imgs[0].ndim == 3 else None,
                                 batch_size=batch_size, learning_rate=lr, weight_decay=wd,
                                 n_epochs=n_epochs, nimg_per_epoch=nimg_per_epoch,
                                 save_path=str(save_dir), save_every=10, model_name=f"{name}_partial",
                                 min_train_masks=5)
    path = Path(save_dir) / "models" / name
    os.replace(tmp, path)
    secs = time.time() - t
    log(f"trained {name}: {len(imgs)} tiles, {n_epochs} epochs × {nimg_per_epoch} imgs "
        f"(= {n_epochs * nimg_per_epoch // batch_size} steps), "
        f"batch {batch_size}: {secs / 60:.1f} min, final loss {float(np.mean(tl[-3:])):.4f}")
    return path, [float(x) for x in tl], secs
