"""Score predicted masks against real masks: eval-protocol v1.0.

Rules (see .claude/skills/eval-protocol/SKILL.md):
  - score at FULL resolution (predictions made at a smaller scale are upsampled, nearest)
  - match true↔pred cells at IoU ≥ t (same convention as cellpose.metrics; unique for t ≥ 0.5)
  - an unmatched prediction is a false positive only if ≥ 50 % of its pixels lie on
    annotated cells (mask > 0); otherwise it is ignored (it may be an unlabelled cell)
  - predicted AND true objects under 300 px (full res) are dropped (slivers / edge-cut cells)
  - report P, R, F1, AP(=TP/(TP+FP+FN)), recall per size bin, merges/splits
  - uncertainty: bootstrap over 2048-px spatial blocks
"""
import numpy as np

MIN_PRED_PX = 300
FG_FRAC = 0.5
BLOCK = 2048
TEAM_AREA_BINS = [5_000, 100_000]  # native px² small/medium/large edges used in harsha's evalkit.py


def upsample_nearest(mask, shape):
    """Upsample a label mask to `shape` by index lookup (no interpolation)."""
    ry = (np.arange(shape[0]) * mask.shape[0] // shape[0]).clip(0, mask.shape[0] - 1)
    rx = (np.arange(shape[1]) * mask.shape[1] // shape[1]).clip(0, mask.shape[1] - 1)
    return mask[ry[:, None], rx[None, :]]


def relabel(m):
    """Labels → 0..n consecutive (int32)."""
    u, inv = np.unique(m, return_inverse=True)
    return inv.reshape(m.shape).astype(np.int32), len(u) - (1 if u[0] == 0 else 0)


def _drop_small(m):
    m = m.copy()
    size = np.bincount(m.ravel())
    small = np.flatnonzero(size < MIN_PRED_PX)
    small = small[small > 0]
    if len(small):
        m[np.isin(m, small)] = 0
    return relabel(m)[0]


def overlap_table(true, pred, rows=1500):
    """Pixel counts for every (true label, pred label) pair, computed in row bands."""
    nt, npd = int(true.max()) + 1, int(pred.max()) + 1
    table = np.zeros(nt * npd, np.int64)
    for r in range(0, true.shape[0], rows):
        k = true[r:r + rows].astype(np.int64).ravel() * npd + pred[r:r + rows].ravel()
        table += np.bincount(k, minlength=nt * npd)
    return table.reshape(nt, npd)


def match(table, thr):
    """Return arrays (true_ids, pred_ids) of matched pairs with IoU ≥ thr (thr ≥ 0.5 → unique)."""
    inter = table[1:, 1:].astype(np.float64)
    at = table[1:, :].sum(1)[:, None]
    ap = table[:, 1:].sum(0)[None, :]
    iou = inter / np.maximum(at + ap - inter, 1)
    ti, pj = np.nonzero(iou >= thr)
    assert thr < 0.5 or (len(np.unique(ti)) == len(ti) and len(np.unique(pj)) == len(pj)), "non-unique match"
    return ti + 1, pj + 1


def score_arrays(true, pred, size_edges, thr=(0.5, 0.75)):
    """Core scoring of one full-resolution pair. Returns dict + per-cell records for bootstrapping."""
    true, pred = _drop_small(true), _drop_small(pred)
    T = overlap_table(true, pred)
    t_area = T[1:, :].sum(1)
    p_area = T[:, 1:].sum(0)
    on_fg = (p_area - T[0, 1:]) / np.maximum(p_area, 1)           # fraction of pred on annotated cells
    t_eqd = np.sqrt(4 * t_area / np.pi)
    t_bin = np.digitize(t_eqd, size_edges)                          # 0 small, 1 medium, 2 large
    t_team = np.digitize(t_area, TEAM_AREA_BINS)                    # harsha's bins, comparable to his tables
    out = {}
    for t in thr:
        ti, pj = match(T, t)
        tp_true = np.zeros(len(t_area), bool); tp_true[ti - 1] = True
        tp_pred = np.zeros(len(p_area), bool); tp_pred[pj - 1] = True
        fp_pred = (~tp_pred) & (on_fg >= FG_FRAC)
        TP, FN, FP = int(tp_true.sum()), int((~tp_true).sum()), int(fp_pred.sum())
        fp_all = int((~tp_pred).sum())   # strict: every unmatched prediction is an error
        out[f"iou{t}"] = dict(TP=TP, FP=FP, FN=FN, FP_all=fp_all, ignored=int(((~tp_pred) & (on_fg < FG_FRAC)).sum()),
                              P=TP / max(TP + FP, 1), R=TP / max(TP + FN, 1),
                              F1=2 * TP / max(2 * TP + FP + FN, 1), AP=TP / max(TP + FP + FN, 1),
                              AP_strict=TP / max(TP + fp_all + FN, 1),
                              recall_by_bin=[float(tp_true[t_bin == b].mean()) if (t_bin == b).any() else None
                                             for b in range(3)],
                              # team bins (harsha evalkit): native px² <5k / 5k-100k / >100k
                              recall_team_bins=[float(tp_true[t_team == b].mean()) if (t_team == b).any() else None
                                                for b in range(3)])
        if t == thr[0]:
            # fp_pred: ignore-rule FPs (lenient); fp_all_pred: every unmatched prediction (strict team metric)
            cells = dict(tp_true=tp_true, fp_pred=fp_pred, fp_all_pred=~tp_pred)
    # merges: one pred covering ≥ 2 true cells, each > 30 % of that true cell; splits: the reverse
    frac_t = T[1:, 1:] / np.maximum(t_area[:, None], 1)
    frac_p = T[1:, 1:] / np.maximum(p_area[None, :], 1)
    out["merges"] = int(((frac_t > 0.3).sum(0) >= 2).sum())
    out["splits"] = int(((frac_p > 0.3).sum(1) >= 2).sum())
    out["n_true"], out["n_pred"] = int(len(t_area)), int(len(p_area))
    out["count_rel_error"] = (len(p_area) - len(t_area)) / max(len(t_area), 1)
    fg_t, fg_p = true > 0, pred > 0
    out["fg_dice"] = float(2 * (fg_t & fg_p).sum() / max(fg_t.sum() + fg_p.sum(), 1))
    # per-block counts for bootstrap (true cells by centroid block, preds by centroid block)
    cells.update(true_block=_centroid_blocks(true, len(t_area)), pred_block=_centroid_blocks(pred, len(p_area)),
                 n_blocks=int(np.ceil(true.shape[0] / BLOCK)) * int(np.ceil(true.shape[1] / BLOCK)))
    return out, cells


def _centroid_blocks(lab, n, rows=1500):
    sy = np.zeros(n + 1); sx = np.zeros(n + 1); c = np.zeros(n + 1)
    W = lab.shape[1]
    nbx = int(np.ceil(W / BLOCK))
    cols = np.arange(W)
    for r in range(0, lab.shape[0], rows):
        b = lab[r:r + rows]
        rr = np.arange(r, r + b.shape[0])[:, None]
        sy += np.bincount(b.ravel(), weights=np.broadcast_to(rr, b.shape).ravel(), minlength=n + 1)
        sx += np.bincount(b.ravel(), weights=np.broadcast_to(cols, b.shape).ravel(), minlength=n + 1)
        c += np.bincount(b.ravel(), minlength=n + 1)
    cy, cx = sy[1:] / np.maximum(c[1:], 1), sx[1:] / np.maximum(c[1:], 1)
    return (cy // BLOCK).astype(int) * nbx + (cx // BLOCK).astype(int)


def block_counts(cells, strict=False):
    """Per-block TP, FN, FP at IoU 0.5 → arrays for bootstrap.

    strict=False (default, unchanged since job 2): FP = ignore-rule false positives only (≥ 50 % on annotated
    tissue), and blocks with no cell at all are dropped. A CI built from these is a CI of LENIENT F1: it cannot
    see cells drawn on empty background.
    strict=True: FP = every unmatched prediction (the team metric), and ALL blocks of the image grid are kept
    (row k = the same 2048-px block in every run of that sample), so two runs' arrays stay aligned even when one
    of them draws cells in blocks that have no annotated cell. Use `paired_delta_strict` for CIs."""
    if strict and "fp_all_pred" not in cells:
        raise ValueError("cells come from an old score_arrays without fp_all_pred; re-score for strict blocks")
    nb = int(max(cells["true_block"].max(initial=0), cells["pred_block"].max(initial=0))) + 1
    if strict:
        nb = max(nb, int(cells.get("n_blocks", 0)))
    tp = np.bincount(cells["true_block"], weights=cells["tp_true"], minlength=nb)
    fn = np.bincount(cells["true_block"], weights=~cells["tp_true"], minlength=nb)
    fp = np.bincount(cells["pred_block"], weights=cells["fp_all_pred" if strict else "fp_pred"], minlength=nb)
    if strict:
        return np.stack([tp, fn, fp], 1)
    keep = (tp + fn + fp) > 0
    return np.stack([tp[keep], fn[keep], fp[keep]], 1)


def bootstrap_f1(blocks_per_sample, n=1000, seed=0):
    """Stratified block bootstrap (resample blocks within each sample) → 95 % CI of pooled F1."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        tot = np.zeros(3)
        for b in blocks_per_sample:
            tot += b[rng.integers(0, len(b), len(b))].sum(0)
        tp, fn, fp = tot
        vals.append(2 * tp / max(2 * tp + fp + fn, 1))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_bootstrap_delta(blocks_a, blocks_b, n=1000, seed=0):
    """CI of F1(b) − F1(a) when both runs are scored on the same samples (same block indices)."""
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ta, tb = np.zeros(3), np.zeros(3)
        for a, b in zip(blocks_a, blocks_b):
            m = min(len(a), len(b))
            idx = rng.integers(0, m, m)
            ta += a[idx].sum(0); tb += b[idx].sum(0)
        f = lambda t: 2 * t[0] / max(2 * t[0] + t[1] + t[2], 1)
        vals.append(f(tb) - f(ta))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def paired_delta_strict(blocks_a, blocks_b, n=1000, seed=0):
    """CI of strict F1(b) − F1(a) from two runs' STRICT block arrays (block_counts(strict=True)), one array per
    sample in the same sample order. Blocks are aligned by grid position; blocks empty in both runs carry no
    information and are dropped before the paired bootstrap."""
    A, B = [], []
    for a, b in zip(blocks_a, blocks_b):
        m = max(len(a), len(b))
        a = np.vstack([a, np.zeros((m - len(a), 3))]) if len(a) < m else a
        b = np.vstack([b, np.zeros((m - len(b), 3))]) if len(b) < m else b
        keep = (a.sum(1) + b.sum(1)) > 0
        A.append(a[keep]); B.append(b[keep])
    return paired_bootstrap_delta(A, B, n=n, seed=seed)
