"""Thin Cellpose wrappers: segment a full-res sample at a chosen scale; fine-tune on tiles."""
import time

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


def real_tiles(organ, samples, size=256, stride=192, min_fg=0.9, f=io.F, channels="both"):
    """Working-scale training tiles from real samples, keeping only (almost) fully annotated
    windows so unlabelled cells are not taught as background."""
    imgs, masks = [], []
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
    return imgs, masks


def finetune(imgs, masks, name, save_dir, n_epochs=30, nimg_per_epoch=800, batch_size=8,
             lr=1e-5, wd=0.1, log=print):
    """Fine-tune fresh cpsam_v2 on tiles. Returns (model_path, train_losses, seconds)."""
    from cellpose import models, train
    net = models.CellposeModel(gpu=True, pretrained_model="cpsam_v2")
    t = time.time()
    path, tl, _ = train.train_seg(net.net, train_data=imgs, train_labels=masks,
                                  channel_axis=-1 if imgs[0].ndim == 3 else None,
                                  batch_size=batch_size, learning_rate=lr, weight_decay=wd,
                                  n_epochs=n_epochs, nimg_per_epoch=min(nimg_per_epoch, max(len(imgs), 8)),
                                  save_path=str(save_dir), save_every=10, model_name=name, min_train_masks=5)
    secs = time.time() - t
    log(f"trained {name}: {len(imgs)} tiles, {n_epochs} epochs × {nimg_per_epoch} imgs, "
        f"batch {batch_size}: {secs / 60:.1f} min, final loss {float(np.mean(tl[-3:])):.4f}")
    return path, [float(x) for x in tl], secs
