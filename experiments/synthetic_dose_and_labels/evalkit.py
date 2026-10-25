"""Shared evaluation helpers for real callus samples.

Team evalkit, copied unchanged from the `harsha` branch (pipeline/evalkit.py, commit 8141049) except that
ROOT and CACHE can be set with PSI_CALLUS_ROOT / PSI_EVAL_CACHE (Hazel paths). Used by team_eval.py.


- load_image / load_mask: block-mean / nearest downsampling straight from memory-mapped TIFFs
- overlap + score: native-resolution instance matching (AP = TP / (TP + FP + FN), as in
  cellpose.metrics.average_precision), overall and per cell-size bin
- run_eval: run a Cellpose model on samples x factors and append scored rows to a JSONL file
"""
import json
import os
import time

import numpy as np
import tifffile

ROOT = os.environ.get('PSI_CALLUS_ROOT', '/srv/hackathon-data/callus')
CACHE = os.environ.get('PSI_EVAL_CACHE', os.path.expanduser('~/psi_work/cache'))  # downsampled arrays; the VM disk is slow and shared
BINS = [('small', 0, 5_000), ('medium', 5_000, 100_000), ('large', 100_000, np.inf)]  # native px^2
THS = (0.5, 0.75)
STRIP = 600  # rows; divisible by 1, 2, 3, 4, 6, 8, 12


def _cached(path, make, compressed=False):
    """Load path if it exists, else build it with make() and save atomically."""
    if os.path.exists(path):
        return np.load(path)['a'] if compressed else np.load(path)
    arr = make()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}' + ('.npz' if compressed else '.npy')
    if compressed:
        np.savez_compressed(tmp, a=arr)
    else:
        np.save(tmp, arr)
    os.replace(tmp, path)
    return arr


def _subsample_rows(mm, f):
    """mm[f//2::f, f//2::f] read in contiguous row strips (sequential IO instead of strided)."""
    rows = []
    for y in range(0, mm.shape[0], STRIP):
        rows.append(np.asarray(mm[y:y + STRIP])[f // 2::f, f // 2::f])
    return np.ascontiguousarray(np.concatenate(rows))


def block_mean(mm, f):
    H, W = mm.shape
    if f == 1:
        return np.asarray(mm, dtype=np.float32)
    out = np.empty((H // f, W // f), np.float32)
    for y in range(0, H, STRIP):
        blk = np.asarray(mm[y:y + STRIP], dtype=np.float32)
        r = blk.shape[0] // f
        out[y // f:y // f + r] = blk.reshape(r, f, W // f, f).mean(axis=(1, 3))
    return out


def mask_memmap(n, root=ROOT):
    return tifffile.memmap(f'{root}/masks/callus_{n}_masks.tif', mode='r')


def load_image(n, channels, f, root=ROOT):
    """channels: 'polyt', 'dapi' or 'polyt+dapi' -> (H/f, W/f) or (H/f, W/f, C) float32 (cached)"""
    x = [_cached(f'{CACHE}/img_callus_{n}_{c}_f{f}.npy',
                 lambda c=c: block_mean(tifffile.memmap(f'{root}/images/callus_{n}_{c}.tif', mode='r'), f))
         for c in channels.split('+')]
    return np.stack(x, axis=-1) if len(x) > 1 else x[0]


def load_mask(n, f, root=ROOT):
    """nearest-neighbour downsampled mask (cached)"""
    return _cached(f'{CACHE}/msk_callus_{n}_f{f}.npy', lambda: _subsample_rows(mask_memmap(n, root), f))


def gt_native(n, root=ROOT):
    """full-resolution ground truth for scoring, from a compressed cache (uint16 when labels fit)"""
    def make():
        mm = mask_memmap(n, root)
        m = np.empty(mm.shape, np.int64 if mm.dtype.itemsize > 4 else np.int32)
        for y in range(0, mm.shape[0], STRIP):
            m[y:y + STRIP] = mm[y:y + STRIP]
        return m.astype(np.uint16) if m.max() < 65535 else m
    return _cached(f'{CACHE}/gt_callus_{n}.npz', make, compressed=True)


def overlap(gt_mm, pred, f):
    """(1 + max gt label) x (1 + max pred label) pixel counts at native resolution;
    pred is at 1/f resolution and is upsampled by nearest neighbour strip by strip."""
    gmax = max(int(gt_mm[y:y + STRIP].max()) for y in range(0, gt_mm.shape[0], STRIP))
    pmax = int(pred.max())
    nb = (gmax + 1) * (pmax + 1)
    ov = np.zeros(nb, np.int64)
    for y in range(0, gt_mm.shape[0], STRIP):
        g = np.asarray(gt_mm[y:y + STRIP]).astype(np.int64)
        p = pred[y // f:(y + STRIP) // f]
        if f > 1:
            p = np.repeat(np.repeat(p, f, axis=0), f, axis=1)
        ov += np.bincount((g * (pmax + 1) + p).ravel(), minlength=nb)
    return ov.reshape(gmax + 1, pmax + 1)


def score(ov):
    area_t, area_p = ov.sum(axis=1)[1:], ov.sum(axis=0)[1:]
    has_t, has_p = area_t > 0, area_p > 0
    inter = ov[1:, 1:]
    it, ip = np.nonzero(inter)
    iou = inter[it, ip] / (area_t[it] + area_p[ip] - inter[it, ip])
    r = {'n_gt': int(has_t.sum()), 'n_pred': int(has_p.sum())}
    for th in THS:  # th >= 0.5 makes matches one-to-one, so thresholding is exact matching
        k = int(th * 100)
        sel = iou >= th
        mt = np.zeros(len(area_t), bool)
        mp = np.zeros(len(area_p), bool)
        mt[it[sel]] = True
        mp[ip[sel]] = True
        groups = [('all', has_t, has_p)] + [
            (name, has_t & (area_t >= lo) & (area_t < hi), has_p & (area_p >= lo) & (area_p < hi))
            for name, lo, hi in BINS]
        for name, bt, bp in groups:
            tp, fn, fp = int((mt & bt).sum()), int((bt & ~mt).sum()), int((bp & ~mp).sum())
            r[f'{name}_tp{k}'], r[f'{name}_fp{k}'], r[f'{name}_fn{k}'] = tp, fp, fn
            r[f'{name}_AP{k}'] = round(tp / max(tp + fp + fn, 1), 4)
            r[f'{name}_recall{k}'] = round(tp / max(tp + fn, 1), 4)
    return r


def pooled(rows):
    """AP / recall from counts summed over rows (e.g. over samples)."""
    out = {}
    for name in ['all'] + [b[0] for b in BINS]:
        for k in (50, 75):
            tp, fp, fn = (sum(r[f'{name}_{c}{k}'] for r in rows) for c in ('tp', 'fp', 'fn'))
            out[f'{name}_AP{k}'] = round(tp / max(tp + fp + fn, 1), 4)
            out[f'{name}_recall{k}'] = round(tp / max(tp + fn, 1), 4)
    return out


def run_eval(model, samples, channels, factors, out_dir, tag, eval_kwargs=None, save_preds=True):
    """Run model.eval on each sample x factor, score at native resolution, append rows to results.jsonl."""
    import torch
    os.makedirs(f'{out_dir}/preds', exist_ok=True)
    eval_kwargs = {'diameter': None, **(eval_kwargs or {})}
    rows = []
    for n in samples:
        gt_mm = gt_native(n)
        for f in factors:
            x = load_image(n, channels, f)
            t = time.time()
            pred = model.eval(x, channel_axis=-1 if x.ndim == 3 else None, **eval_kwargs)[0]
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = time.time() - t
            pred = pred.astype(np.uint16 if pred.max() < 65535 else np.uint32)
            if save_preds:
                tifffile.imwrite(f'{out_dir}/preds/{tag}_callus_{n}_{channels}_f{f}.tif', pred, compression='zlib')
            r = {'tag': tag, 'sample': n, 'channels': channels, 'factor': f, 'infer_sec': round(dt, 1)}
            r.update(score(overlap(gt_mm, pred, f)))
            rows.append(r)
            with open(f'{out_dir}/results.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"[{tag}] callus_{n} {channels} f={f} AP50={r['all_AP50']:.3f} AP75={r['all_AP75']:.3f} "
                  f"recall50 S/M/L={r['small_recall50']:.2f}/{r['medium_recall50']:.2f}/{r['large_recall50']:.2f} "
                  f"pred={r['n_pred']} gt={r['n_gt']} {dt:.0f}s", flush=True)
    return rows
