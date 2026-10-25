"""Follow-up to err_analysis.py on VALIDATION 1+2: why are 492 GT cells missed, and do cheap post-processing fixes help?

1. features of missed vs matched GT cells (network cell probability and PolyT under them) and pred/GT area ratio
2. grow every adit_v1 cell by k px into free pixels (skimage expand_labels) -> AP
3. recovery pass: add cells found at a lower cellprob threshold (3x / 2x) that lie >= 80% on free pixels -> AP

usage (from ~/psi_work, after err_analysis.py): ~/venvs/psi/bin/python -I scripts/err_analysis2.py
"""
import itertools
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch
from skimage.segmentation import expand_labels

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402
from err_analysis import MODEL, AUG, OUT, to_grid  # noqa: E402


def masks_cpt(n, f, cpt):
    path = f'{OUT}/m_callus_{n}_f{f}_cpt{cpt}.npy'
    if not os.path.exists(path):
        a = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f{f}_aug{AUG}.npz')
        m = dynamics.resize_and_compute_masks(a['dP'].astype(np.float32), a['cellprob'].astype(np.float32), niter=200,
                                              cellprob_threshold=cpt, flow_threshold=0.4, resize=None, min_size=15,
                                              max_size_fraction=0.4, device=torch.device('cuda'))
        np.save(path, m.astype(np.int32))
    return np.load(path).astype(np.int64)


def base(n):
    return np.load(f'{OUT}/callus_{n}.npz')['m'].astype(np.int64)


def add_free(out, p, cover=0.8):
    area = np.bincount(p.ravel())
    on_bg = np.bincount(p[out == 0].ravel(), minlength=len(area))
    keep = on_bg >= cover * np.maximum(area, 1)
    keep[0] = False
    sel = keep[p] & (out == 0)
    out = out.copy()
    out[sel] = p[sel] + out.max() + 1
    return out, int(keep.sum())


def job(cfg):
    kind, a, b = cfg
    rows, extra = [], 0
    for n in (1, 2):
        m = base(n)
        if kind == 'grow':
            m = expand_labels(m, a)
        elif kind == 'recover':
            p = masks_cpt(n, a, b)
            if a != 2:
                p = to_grid(p, m.shape)
            m, k = add_free(m, p)
            extra += k
        elif kind == 'recover+grow':
            p = to_grid(masks_cpt(n, 3, b), m.shape)
            m, k = add_free(m, p)
            extra += k
            m = expand_labels(m, a)
        rows.append(evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)))
    s = evalkit.pooled(rows)
    per = [round(r['all_tp50'] / max(r['all_tp50'] + r['all_fp50'] + r['all_fn50'], 1), 3) for r in rows]
    return dict(kind=kind, a=a, b=b, added=extra, per_sample=per, **s)


def gt_features():
    for n in (1, 2):
        m = base(n)
        gt2 = evalkit.load_mask(n, 2).astype(np.int64)
        cp = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f2_aug{AUG}.npz')['cellprob'].astype(np.float32)
        img = evalkit.load_image(n, 'polyt', 2).astype(np.float32)
        lo, hi = np.percentile(img, [1, 99])
        img = (img - lo) / max(hi - lo, 1e-6)
        ov = evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)
        area_t, area_p = ov.sum(1)[1:], ov.sum(0)[1:]
        inter = ov[1:, 1:].astype(np.float64)
        iou = inter / np.maximum(area_t[:, None] + area_p[None, :] - inter, 1)
        mt = (iou >= 0.5).any(1) & (area_t > 0)
        cover = inter.sum(1) / np.maximum(area_t, 1)
        missed = (area_t > 0) & ~mt & (cover < 0.3)
        k = gt2.max() + 1
        c = np.bincount(gt2.ravel(), minlength=k)[1:]
        mcp = np.bincount(gt2.ravel(), weights=cp.ravel(), minlength=k)[1:] / np.maximum(c, 1)
        fcp = np.bincount(gt2.ravel(), weights=(cp > 0).ravel().astype(float), minlength=k)[1:] / np.maximum(c, 1)
        mim = np.bincount(gt2.ravel(), weights=img.ravel(), minlength=k)[1:] / np.maximum(c, 1)
        L = min(len(mt), len(mcp))
        mt, missed, mcp, fcp, mim = mt[:L], missed[:L], mcp[:L], fcp[:L], mim[:L]
        for name, sel in (('matched', mt), ('missed', missed)):
            print(f'  sample {n} {name:8s} n={sel.sum():4d}  cellprob median {np.median(mcp[sel]):6.2f} '
                  f'[p10 {np.percentile(mcp[sel], 10):6.2f}, p90 {np.percentile(mcp[sel], 90):6.2f}]  '
                  f'share of pixels with cellprob>0 {np.median(fcp[sel]):.2f}  PolyT {np.median(mim[sel]):.2f}', flush=True)
        it, ip = np.nonzero(iou >= 0.5)
        ratio = area_p[ip] / area_t[it]
        print(f'  sample {n} matched pairs: pred/GT area median {np.median(ratio):.2f} '
              f'[p10 {np.percentile(ratio, 10):.2f}, p90 {np.percentile(ratio, 90):.2f}]', flush=True)


if __name__ == '__main__':
    print('GT CELL FEATURES (2x grid)', flush=True)
    gt_features()
    cpts = [-1.0, -2.0, -3.0]
    for n in (1, 2):
        for f in (2, 3):
            for c in cpts:
                masks_cpt(n, f, c)
    grid = ([('grow', k, 0) for k in (1, 2, 3, 5, 8)] + [('recover', f, c) for f in (2, 3) for c in cpts]
            + [('recover+grow', k, c) for k in (2, 3) for c in (-1.0, -2.0)])
    with Pool(8) as pool:
        for r in pool.imap_unordered(job, grid):
            with open(f'{OUT}/postproc.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"[{r['kind']:12s} a={r['a']} b={r['b']}] added={r['added']:4d} AP50={r['all_AP50']:.3f} "
                  f"AP75={r['all_AP75']:.3f} per-sample {r['per_sample']}", flush=True)
