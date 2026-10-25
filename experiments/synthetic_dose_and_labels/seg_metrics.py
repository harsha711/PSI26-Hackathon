"""Instance-segmentation metrics for the NCPSI hackathon.

Only needs numpy + scipy, so it runs in the /opt/cellpose env as-is.

AP convention (same as cellpose.metrics.average_precision, NOT COCO mAP):
    AP(t) = TP / (TP + FP + FN), one-to-one matching at IoU >= t (Hungarian).

Extras the default Cellpose metric doesn't give you:
  * size-binned recall / AP (so giant-cell gains aren't hidden by many small cells)
  * split / merge counts
  * crop-border handling (cells cut by the crop edge are not scored)
  * "valid region" handling for masks that don't cover the whole sample
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment

IOU_THRESHOLDS = (0.5, 0.75, 0.9)
# Native-resolution area bins in pixels (freeze these before looking at test results).
SIZE_BINS = {"small": (0, 5_000), "medium": (5_000, 100_000), "large": (100_000, np.inf)}


def relabel(mask: np.ndarray) -> np.ndarray:
    """Make labels 0..N consecutive (int32)."""
    mask = np.asarray(mask)
    ids, inv = np.unique(mask, return_inverse=True)
    if ids[0] != 0:
        ids = np.concatenate([[0], ids])
        inv = inv + 1
    return inv.reshape(mask.shape).astype(np.int32)


def overlap_matrix(gt: np.ndarray, pred: np.ndarray):
    """Pixel overlap counts between every GT and predicted label (dense, incl. background row/col 0)."""
    ng, npr = int(gt.max()) + 1, int(pred.max()) + 1
    flat = gt.ravel().astype(np.int64) * npr + pred.ravel().astype(np.int64)
    counts = np.bincount(flat, minlength=ng * npr).reshape(ng, npr)
    return counts


def iou_from_overlap(ov: np.ndarray) -> np.ndarray:
    area_g = ov.sum(1, keepdims=True)
    area_p = ov.sum(0, keepdims=True)
    union = area_g + area_p - ov
    with np.errstate(divide="ignore", invalid="ignore"):
        iou = np.where(union > 0, ov / union, 0.0)
    return iou[1:, 1:]  # drop background


def match(iou: np.ndarray, thr: float):
    """Hungarian one-to-one matching; returns (gt_idx, pred_idx) pairs with IoU >= thr (0-based, no bg)."""
    if iou.size == 0:
        return np.array([], int), np.array([], int)
    # Maximize total IoU among candidate pairs; non-candidates get 0.
    cand = np.where(iou >= thr, iou, 0.0)
    r, c = linear_sum_assignment(-cand)
    keep = cand[r, c] >= thr
    return r[keep], c[keep]


def border_labels(mask: np.ndarray) -> np.ndarray:
    edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
    return np.unique(edge[edge > 0])


def valid_region_from_gt(gt: np.ndarray, dilate_px: int = 25) -> np.ndarray:
    """Area the annotator actually labelled: GT cells, dilated a bit, holes filled.

    Use this when a mask doesn't cover the whole sample, so predictions in
    un-annotated tissue are not counted as false positives.
    """
    fg = gt > 0
    if dilate_px > 0:
        fg = ndi.binary_dilation(fg, iterations=dilate_px)
    return ndi.binary_fill_holes(fg)


def evaluate_pair(
    gt: np.ndarray,
    pred: np.ndarray,
    thresholds=IOU_THRESHOLDS,
    size_bins=SIZE_BINS,
    ignore_border: bool = True,
    valid: np.ndarray | None = None,
    min_valid_frac: float = 0.5,
    area_scale: float = 1.0,
) -> dict:
    """Score one predicted label image against one GT label image.

    area_scale: multiply pixel areas by this before binning, e.g. 4.0 if you
    evaluate on 2x-downsampled crops but want bins in native-resolution pixels.
    """
    gt, pred = relabel(gt), relabel(pred)
    if gt.shape != pred.shape:
        raise ValueError(f"shape mismatch {gt.shape} vs {pred.shape}")

    ov = overlap_matrix(gt, pred)
    iou = iou_from_overlap(ov)
    area_g = ov[1:].sum(1)
    area_p = ov[:, 1:].sum(0)
    ng, npr = len(area_g), len(area_p)

    # ---- which objects are scored ----
    keep_g = np.ones(ng, bool)
    keep_p = np.ones(npr, bool)
    if valid is not None:
        inside = np.bincount(pred[valid].ravel(), minlength=npr + 1)[1:]
        keep_p &= inside >= min_valid_frac * np.maximum(area_p, 1)
    if ignore_border:
        bg_ids = border_labels(gt) - 1
        bp_ids = border_labels(pred) - 1
        keep_g[bg_ids] = False
        keep_p[bp_ids] = False

    out = {"n_gt": int(keep_g.sum()), "n_pred": int(keep_p.sum())}
    sizes_g = area_g * area_scale
    sizes_p = area_p * area_scale

    for t in thresholds:
        # Match on ALL objects (so a border-cut pred can still "explain" a GT and vice versa),
        # then only count kept objects.
        gi, pi = match(iou, t)
        matched_g = np.zeros(ng, bool); matched_g[gi] = True
        matched_p = np.zeros(npr, bool); matched_p[pi] = True
        # A pair counts as TP if the GT is kept; a kept pred matched to a dropped GT is neutral.
        tp = int((keep_g[gi]).sum())
        fn = int((keep_g & ~matched_g).sum())
        fp = int((keep_p & ~matched_p).sum())
        denom = tp + fp + fn
        key = f"{t:.2f}".rstrip("0").rstrip(".")
        out[f"AP@{key}"] = tp / denom if denom else np.nan
        out[f"F1@{key}"] = 2 * tp / (2 * tp + fp + fn) if denom else np.nan
        out[f"precision@{key}"] = tp / (tp + fp) if (tp + fp) else np.nan
        out[f"recall@{key}"] = tp / (tp + fn) if (tp + fn) else np.nan
        out[f"TP@{key}"], out[f"FP@{key}"], out[f"FN@{key}"] = tp, fp, fn

        # ---- size-binned (GT size for TP/FN, pred size for FP) ----
        for name, (lo, hi) in size_bins.items():
            g_in = keep_g & (sizes_g >= lo) & (sizes_g < hi)
            p_in = keep_p & (sizes_p >= lo) & (sizes_p < hi)
            tp_b = int(g_in[gi].sum())
            fn_b = int((g_in & ~matched_g).sum())
            fp_b = int((p_in & ~matched_p).sum())
            d = tp_b + fp_b + fn_b
            out[f"n_gt_{name}"] = int(g_in.sum())
            out[f"TP@{key}_{name}"], out[f"FP@{key}_{name}"], out[f"FN@{key}_{name}"] = tp_b, fp_b, fn_b
            out[f"AP@{key}_{name}"] = tp_b / d if d else np.nan
            out[f"recall@{key}_{name}"] = tp_b / (tp_b + fn_b) if (tp_b + fn_b) else np.nan

    # ---- split / merge diagnostics ----
    # merge: a pred that covers >50% of each of >=2 GT cells
    frac_of_gt = ov[1:, 1:] / np.maximum(area_g[:, None], 1)
    frac_of_pred = ov[1:, 1:] / np.maximum(area_p[None, :], 1)
    merges = ((frac_of_gt > 0.5).sum(0) >= 2) & keep_p
    # split: a GT that contains >=2 preds each lying >50% inside it
    splits = ((frac_of_pred > 0.5).sum(1) >= 2) & keep_g
    out["n_merges"] = int(merges.sum())
    out["n_splits"] = int(splits.sum())

    # ---- mean matched IoU (boundary quality of what you did find) ----
    gi, pi = match(iou, 0.5)
    sel = keep_g[gi]
    out["mean_matched_IoU"] = float(iou[gi[sel], pi[sel]].mean()) if sel.any() else np.nan
    return out
