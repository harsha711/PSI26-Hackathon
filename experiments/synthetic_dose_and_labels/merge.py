"""Merge a native-scale (small cells) and a downscaled (large cells) Cellpose prediction.

This rule is OUR proposal, not a published method -- tune k / cover on VAL only.

  1. Start from the large-pass masks.
  2. A large mask that contains >= k small-pass masks which together cover >= `cover`
     of its area is probably a false merge of real small cells -> drop it, keep the small ones.
  3. Otherwise keep the large mask and drop small masks lying mostly (>50%) inside it.
  4. Add every remaining small mask that doesn't overlap a kept large mask.
"""
import numpy as np


def merge_two_pass(small: np.ndarray, large: np.ndarray, k: int = 3, cover: float = 0.6,
                   inside_frac: float = 0.5) -> np.ndarray:
    small = small.astype(np.int64)
    large = large.astype(np.int64)
    ns, nl = int(small.max()) + 1, int(large.max()) + 1
    ov = np.bincount((large * ns + small).ravel(), minlength=nl * ns).reshape(nl, ns)
    area_s = ov.sum(0)
    area_l = ov.sum(1)
    frac_small_inside = ov / np.maximum(area_s[None, :], 1)       # (nl, ns) fraction of small j inside large i

    contained = frac_small_inside[1:, 1:] > inside_frac           # small j lies mostly in large i
    n_contained = contained.sum(1)
    covered = (ov[1:, 1:] * contained).sum(1) / np.maximum(area_l[1:], 1)
    drop_large = (n_contained >= k) & (covered >= cover)

    out = np.zeros(small.shape, np.int32)
    keep_large_ids = np.flatnonzero(~drop_large) + 1
    lut = np.zeros(nl, np.int32)
    lut[keep_large_ids] = np.arange(1, len(keep_large_ids) + 1)
    out = lut[large]

    # small masks to keep: not mostly inside a kept large mask
    kept_large_mask = np.zeros(nl, bool); kept_large_mask[keep_large_ids] = True
    inside_kept = (frac_small_inside[kept_large_mask][:, 1:] > inside_frac).any(0) if kept_large_mask.any() \
        else np.zeros(ns - 1, bool)
    keep_small_ids = np.flatnonzero(~inside_kept) + 1
    nxt = int(out.max())
    lut_s = np.zeros(ns, np.int32)
    lut_s[keep_small_ids] = np.arange(nxt + 1, nxt + 1 + len(keep_small_ids))
    s_lab = lut_s[small]
    free = out == 0
    out[free] = s_lab[free]          # small masks never overwrite a kept large mask
    return out
