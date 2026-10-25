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


def segment_working(net, polyt, dapi, f=io.F, channels="both", batch_size=32, **kw):
    """Predict at 1/f scale and return the WORKING-scale label mask (int32) + seconds. `segment` = this + upsampling."""
    if f == 1:
        P, D = polyt, dapi
    else:
        P, D = io.down_image(polyt, f), io.down_image(dapi if dapi is not None else polyt, f)
    x = stack(P, D, channels)
    t = time.time()
    masks = net.eval(x, channel_axis=-1 if x.ndim == 3 else None, diameter=None,
                     batch_size=batch_size, **kw)[0]
    return masks.astype(np.int32), time.time() - t


def segment(net, polyt, dapi, f=io.F, channels="both", batch_size=32, **kw):
    """Predict at 1/f scale, return a FULL-resolution label mask (nearest upsampling)."""
    masks, secs = segment_working(net, polyt, dapi, f, channels, batch_size, **kw)
    full = masks if f == 1 else ev.upsample_nearest(masks, polyt.shape)
    return full.astype(np.int32), secs


def real_tiles(organ, samples, size=256, stride=192, min_fg=0.9, f=io.F, channels="both", pos=False, min_cells=5):
    """Working-scale training tiles from real samples, keeping only (almost) fully annotated
    windows so unlabelled cells are not taught as background. pos=True also returns each
    tile's (sample, y, x) at working scale. Team crops (harsha train_arms.py):
    size=512, stride=512, min_fg=0.2, min_cells=3."""
    imgs, masks, where = [], [], []
    for n in samples:
        d, p, m = io.load_sample(organ, n)
        D, P, M = io.down_image(d, f), io.down_image(p, f), io.down_mask(m, f)
        del d, p, m
        H, W = M.shape
        for y in range(0, H - size + 1, stride):
            for x in range(0, W - size + 1, stride):
                mm = M[y:y + size, x:x + size]
                if (mm > 0).mean() < min_fg or len(np.unique(mm)) - 1 < min_cells:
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


def merge_twopass(fine, coarse, ff, area_thr, cover=0.5):
    """Team two-pass merge (harsha:pipeline/merge_passes.py `merge`, replicated). `fine` = label mask on the fine
    pass's grid (e.g. 3×), `coarse` = the coarse pass (e.g. 6×) already resampled onto that grid (nearest),
    `ff` = the fine downsample factor, `area_thr` in NATIVE px². Rule: keep coarse cells with native area ≥ area_thr;
    drop fine cells lying > `cover` of their area inside a kept coarse cell; keep the other fine cells; fill kept
    coarse cells wherever no fine cell remains. Returns consecutive labels on the fine grid."""
    area_c = np.bincount(coarse.ravel()) * ff * ff
    big_lut = area_c >= area_thr
    big_lut[0] = False
    big = big_lut[coarse]
    fa = np.bincount(fine.ravel())
    inside = np.bincount(fine[big].ravel(), minlength=len(fa))
    drop = inside > cover * np.maximum(fa, 1)
    drop[0] = False
    out = fine.astype(np.int64)
    out[drop[fine]] = 0
    fill = big & (out == 0)
    out[fill] = coarse[fill].astype(np.int64) + int(out.max())
    return ev.relabel(out)[0]


def merge_ds2ds3(small, large, k=2, cover=0.8, inside_frac=0.5):
    """Pratham's two-pass merge (pratham:ncpsi_eval/merge.py `merge_two_pass`, replicated). `small` = the finer
    pass (ds2) resampled onto the coarser pass's grid, `large` = the coarser pass (ds3), same shape.
      1. start from the large-pass cells;
      2. a large cell holding ≥ k small cells (each > inside_frac inside it) that together cover ≥ `cover` of its
         area is treated as a false merge: drop it and keep the small ones;
      3. otherwise keep the large cell and drop the small cells lying mostly inside it;
      4. add every remaining small cell on pixels not taken by a kept large cell.
    Pratham's VAL choice: k=2, cover=0.8."""
    small = small.astype(np.int64)
    large = large.astype(np.int64)
    ns, nl = int(small.max()) + 1, int(large.max()) + 1
    ov = np.bincount((large * ns + small).ravel(), minlength=nl * ns).reshape(nl, ns)
    area_s, area_l = ov.sum(0), ov.sum(1)
    frac_small_inside = ov / np.maximum(area_s[None, :], 1)
    contained = frac_small_inside[1:, 1:] > inside_frac
    covered = (ov[1:, 1:] * contained).sum(1) / np.maximum(area_l[1:], 1)
    drop_large = (contained.sum(1) >= k) & (covered >= cover)
    keep_large_ids = np.flatnonzero(~drop_large) + 1
    lut = np.zeros(nl, np.int32)
    lut[keep_large_ids] = np.arange(1, len(keep_large_ids) + 1)
    out = lut[large]
    kept = np.zeros(nl, bool)
    kept[keep_large_ids] = True
    inside_kept = (frac_small_inside[kept][:, 1:] > inside_frac).any(0) if kept.any() else np.zeros(ns - 1, bool)
    keep_small_ids = np.flatnonzero(~inside_kept) + 1
    nxt = int(out.max())
    lut_s = np.zeros(ns, np.int32)
    lut_s[keep_small_ids] = np.arange(nxt + 1, nxt + 1 + len(keep_small_ids))
    s_lab = lut_s[small]
    free = out == 0
    out[free] = s_lab[free]
    return ev.relabel(out)[0]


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
             lr=1e-5, wd=0.1, log=print, min_train_masks=5, init=None):
    """Fine-tune fresh cpsam_v2 (or the model at `init`, e.g. a synthetic-pretrained one) on tiles.
    Returns (model_path, train_losses, seconds).
    Every run sees exactly n_epochs × nimg_per_epoch images: Cellpose samples with replacement
    when there are fewer tiles. (Before 2026-10-24 this was capped at the tile count, so small
    real-only sets trained fewer steps.)
    Cellpose writes its checkpoint every 10 epochs, so training goes to `<name>_partial` and is renamed
    to `<name>` only at the end: `models/<name>` existing always means a finished model."""
    from cellpose import models, train
    Path(save_dir).mkdir(parents=True, exist_ok=True)     # cellpose only makes the last folder level
    net = models.CellposeModel(gpu=True, pretrained_model=str(init) if init else "cpsam_v2")
    t = time.time()
    tmp, tl, _ = train.train_seg(net.net, train_data=imgs, train_labels=masks,
                                 channel_axis=-1 if imgs[0].ndim == 3 else None,
                                 batch_size=batch_size, learning_rate=lr, weight_decay=wd,
                                 n_epochs=n_epochs, nimg_per_epoch=nimg_per_epoch,
                                 save_path=str(save_dir), save_every=10, model_name=f"{name}_partial",
                                 min_train_masks=min_train_masks)
    path = Path(save_dir) / "models" / name
    os.replace(tmp, path)
    secs = time.time() - t
    log(f"trained {name}: {len(imgs)} tiles, {n_epochs} epochs × {nimg_per_epoch} imgs "
        f"(= {n_epochs * nimg_per_epoch // batch_size} steps), "
        f"batch {batch_size}: {secs / 60:.1f} min, final loss {float(np.mean(tl[-3:])):.4f}")
    return path, [float(x) for x in tl], secs


def isolated_labels(mask, gap):
    """Labels with no other label within `gap` px. Every annotated callus cell touches a neighbour
    (1,885 / 1,885 on callus_1), so a lone prediction is almost surely debris or a false alarm."""
    from skimage.segmentation import expand_labels
    e = expand_labels(mask, int(np.ceil(gap / 2))) if gap > 0 else mask
    touch = set()
    for a, b in ((e[:, 1:], e[:, :-1]), (e[1:, :], e[:-1, :])):
        k = (a != b) & (a > 0) & (b > 0)
        touch.update(np.unique(a[k]).tolist())
        touch.update(np.unique(b[k]).tolist())
    labs = np.unique(mask)
    return np.array([l for l in labs[labs > 0] if l not in touch], dtype=mask.dtype)


def drop_isolated(mask, gap, f=1):
    """Remove isolated cells. With f > 1 the neighbour test runs on a 1/f nearest-downsampled copy
    (gap in those px) and the labels found are removed from the full mask."""
    if gap is None:
        return mask
    iso = isolated_labels(io.down_mask(mask, f) if f > 1 else mask, gap)
    out = mask.copy()
    out[np.isin(out, iso)] = 0
    return out

