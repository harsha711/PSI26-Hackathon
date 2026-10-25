"""Error analysis of the adit_v1 prediction on VALIDATION 1+2: where are the AP@0.5 points lost?

Rebuilds adit_v1 (cpdino real5, TTA, 3-scale merge) from saved flows, tags every output cell with its source scale,
matches against the native-resolution ground truth, and sorts every FN and FP into a cause:
  FN: missed (no prediction on it), merged (its prediction also covers other GT cells), split (>= 2 predictions),
      boundary (one prediction, IoU < 0.5)
  FP: background (mostly on unlabelled GT pixels), merge (covers >= 2 GT cells), fragment (inside one GT cell),
      boundary (rest)
then prints the AP if each cause were fixed, plus per-cell features of TP vs FP (for cheap filtering rules).

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/err_analysis.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402

MODEL, GIANT, COVER, AUG = 'i_dino_real5_e100', 50000, 0.8, 1
OUT = 'runs_infer/err_analysis'


def masks(n, f):
    a = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f{f}_aug{AUG}.npz')
    return dynamics.resize_and_compute_masks(a['dP'].astype(np.float32), a['cellprob'].astype(np.float32), niter=200,
                                             cellprob_threshold=0.0, flow_threshold=0.4, resize=None, min_size=15,
                                             max_size_fraction=0.4, device=torch.device('cuda')).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def merge_tagged(p3, p6, p2):
    """final_select.merge (adit_v1), plus the source scale of every output label"""
    area_c = np.bincount(p6.ravel()) * 4
    big_lut = area_c >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    o6 = out.max() + 1
    fill = big & (out == 0)
    out[fill] = p6[fill] + o6
    o2 = out.max() + 1
    area2 = np.bincount(p2.ravel())
    on_bg = np.bincount(p2[out == 0].ravel(), minlength=len(area2))
    keep = on_bg >= COVER * np.maximum(area2, 1)
    keep[0] = False
    sel = keep[p2] & (out == 0)
    out[sel] = p2[sel] + o2
    lab = np.arange(out.max() + 1)
    src = np.where(lab >= o2, 2, np.where(lab >= o6, 6, 3))
    return out, src


def analyse(n):
    os.makedirs(OUT, exist_ok=True)
    path = f'{OUT}/callus_{n}.npz'
    if not os.path.exists(path):
        p2 = masks(n, 2)
        m, src = merge_tagged(to_grid(masks(n, 3), p2.shape), to_grid(masks(n, 6), p2.shape), p2)
        np.savez_compressed(path, m=m.astype(np.int32), src=src)
    d = np.load(path)
    m, src = d['m'].astype(np.int64), d['src']
    cp = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f2_aug{AUG}.npz')['cellprob'].astype(np.float32)
    img = evalkit.load_image(n, 'polyt', 2).astype(np.float32)
    lo, hi = np.percentile(img, [1, 99])
    img = (img - lo) / max(hi - lo, 1e-6)
    gt2 = evalkit.load_mask(n, 2)

    ov = evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)
    area_t, area_p = ov.sum(axis=1)[1:], ov.sum(axis=0)[1:]
    has_t, has_p = area_t > 0, area_p > 0
    inter = ov[1:, 1:].astype(np.float64)
    iou = inter / np.maximum(area_t[:, None] + area_p[None, :] - inter, 1)
    mt = (iou >= 0.5).any(1) & has_t
    mp = (iou >= 0.5).any(0) & has_p
    # GT cell "inside" a prediction: > 50% of the GT cell lies in it
    gin = inter / np.maximum(area_t[:, None], 1) > 0.5
    n_gt_in_p = gin.sum(0)
    cov_t = inter / np.maximum(area_t[:, None], 1)  # share of each GT cell covered by each pred
    n_p_on_t = (cov_t > 0.2).sum(1)
    pred_cover = cov_t.sum(1)  # share of the GT cell under any prediction
    best_p = iou.argmax(1)

    fn_cause = np.full(len(area_t), '', object)
    for t in np.nonzero(has_t & ~mt)[0]:
        if pred_cover[t] < 0.3:
            fn_cause[t] = 'missed'
        elif n_gt_in_p[best_p[t]] >= 2:
            fn_cause[t] = 'merged'
        elif n_p_on_t[t] >= 2:
            fn_cause[t] = 'split'
        else:
            fn_cause[t] = 'boundary'
    bg_frac = ov[0, 1:] / np.maximum(area_p, 1)
    in_one = inter.max(0) / np.maximum(area_p, 1)
    fp_cause = np.full(len(area_p), '', object)
    for p in np.nonzero(has_p & ~mp)[0]:
        if bg_frac[p] > 0.7:
            fp_cause[p] = 'background'
        elif n_gt_in_p[p] >= 2:
            fp_cause[p] = 'merge'
        elif in_one[p] > 0.7:
            fp_cause[p] = 'fragment'
        else:
            fp_cause[p] = 'boundary'

    # per-prediction features on the 2x grid
    labs = np.arange(1, m.max() + 1)
    cnt = np.bincount(m.ravel(), minlength=m.max() + 1)[1:]
    mean_cp = np.bincount(m.ravel(), weights=cp.ravel(), minlength=m.max() + 1)[1:] / np.maximum(cnt, 1)
    mean_img = np.bincount(m.ravel(), weights=img.ravel(), minlength=m.max() + 1)[1:] / np.maximum(cnt, 1)
    dist_gt = ndi.distance_transform_edt(gt2 == 0) * 2  # native px to the nearest labelled GT pixel
    com = ndi.center_of_mass(np.ones_like(m), m, labs)
    d_gt = np.array([dist_gt[int(y), int(x)] if np.isfinite(y) else np.nan for y, x in com])
    # unlabelled tissue: GT background pixels that the network calls cell
    gt_bg = gt2 == 0
    rows = dict(sample=n, n_gt=int(has_t.sum()), n_pred=int(has_p.sum()), tp=int(mt.sum()),
                fn=int((has_t & ~mt).sum()), fp=int((has_p & ~mp).sum()),
                gt_fg_frac=float((~gt_bg).mean()), pred_fg_on_gt_bg=float(((m > 0) & gt_bg).sum() / max((m > 0).sum(), 1)))
    for c in ('missed', 'merged', 'split', 'boundary'):
        rows[f'fn_{c}'] = int((fn_cause == c).sum())
    for c in ('background', 'merge', 'fragment', 'boundary'):
        rows[f'fp_{c}'] = int((fp_cause == c).sum())
    for s in (2, 3, 6):
        sel = has_p & (src[1:] == s)
        rows[f'src{s}_tp'], rows[f'src{s}_fp'] = int((sel & mp).sum()), int((sel & ~mp).sum())
    bins = [0, 1000, 2500, 5000, 20000, 100000, np.inf]
    rows['gt_hist'] = np.histogram(area_t[has_t], bins)[0].tolist()
    rows['gt_hist_matched'] = np.histogram(area_t[has_t & mt], bins)[0].tolist()
    rows['fn_by_size_cause'] = {c: np.histogram(area_t[fn_cause == c], bins)[0].tolist()
                                for c in ('missed', 'merged', 'split', 'boundary')}
    feats = dict(area=area_p, mean_cp=mean_cp, mean_img=mean_img, d_gt=d_gt, src=src[1:], tp=mp, fp_cause=fp_cause,
                 has=has_p)
    gtf = dict(area=area_t, has=has_t, matched=mt, fn_cause=fn_cause, pred_cover=pred_cover,
               best_iou=iou.max(1))
    return rows, feats, gtf


if __name__ == '__main__':
    allr, allf, allg = [], [], []
    for n in (1, 2):
        r, f, g = analyse(n)
        print(json.dumps(r), flush=True)
        allr.append(r)
        allf.append(f)
        allg.append(g)
    S = {k: sum(r[k] for r in allr) for k in allr[0] if isinstance(allr[0][k], int) and k != 'sample'}
    tp, fp, fn = S['tp'], S['fp'], S['fn']
    ap = lambda t, p, f: t / max(t + p + f, 1)  # noqa: E731
    print(f'\nPOOLED  GT={S["n_gt"]} pred={S["n_pred"]}  TP={tp} FP={fp} FN={fn}  AP50={ap(tp, fp, fn):.3f}')
    print('FN causes:', {c: S[f'fn_{c}'] for c in ('missed', 'merged', 'split', 'boundary')})
    print('FP causes:', {c: S[f'fp_{c}'] for c in ('background', 'merge', 'fragment', 'boundary')})
    print('by source scale (TP/FP):', {s: (S[f'src{s}_tp'], S[f'src{s}_fp']) for s in (2, 3, 6)})
    print('GT size hist [0,1k,2.5k,5k,20k,100k,inf]:', np.sum([r['gt_hist'] for r in allr], 0).tolist(),
          ' matched:', np.sum([r['gt_hist_matched'] for r in allr], 0).tolist())
    for c in ('missed', 'merged', 'split', 'boundary'):
        print(f'  FN {c:9s} by size:', np.sum([r['fn_by_size_cause'][c] for r in allr], 0).tolist())
    print('\nWHAT-IF (AP50 if this were fixed perfectly):')
    print(f'  drop all background FPs:          {ap(tp, fp - S["fp_background"], fn):.3f}')
    print(f'  drop all fragment FPs:            {ap(tp, fp - S["fp_fragment"], fn):.3f}')
    print(f'  merged FNs found (merge FPs gone): {ap(tp + S["fn_merged"], fp - S["fp_merge"], fn - S["fn_merged"]):.3f}')
    print(f'  missed FNs found:                 {ap(tp + S["fn_missed"], fp, fn - S["fn_missed"]):.3f}')
    print(f'  boundary FNs fixed:               {ap(tp + S["fn_boundary"], fp - S["fp_boundary"], fn - S["fn_boundary"]):.3f}')
    for r in allr:
        print(f"  sample {r['sample']}: GT labels cover {r['gt_fg_frac']:.2f} of the image; "
              f"{r['pred_fg_on_gt_bg']:.2f} of predicted cell pixels lie on unlabelled GT pixels")
    # TP vs FP features (pooled)
    F = {k: np.concatenate([f[k] for f in allf]) for k in allf[0]}
    h = F['has']
    print('\nPRED FEATURES (median [p10, p90])  TP vs background-FP vs other-FP:')
    for k in ('area', 'mean_cp', 'mean_img', 'd_gt'):
        for name, sel in (('TP', h & F['tp']), ('bgFP', h & (F['fp_cause'] == 'background')),
                          ('otherFP', h & ~F['tp'] & (F['fp_cause'] != 'background'))):
            v = F[k][sel]
            v = v[np.isfinite(v)]
            if len(v):
                print(f'  {k:8s} {name:8s} n={len(v):5d}  {np.median(v):9.2f} [{np.percentile(v, 10):9.2f}, '
                      f'{np.percentile(v, 90):9.2f}]')
    # one-feature filter rules: AP if predictions below a cut are dropped (per sample, to check consistency)
    print('\nFILTER RULES (drop predictions with feature < cut): pooled AP50, then sample 1 / sample 2')
    for k, cuts in (('mean_cp', [0.5, 1, 1.5, 2, 2.5, 3, 4]), ('mean_img', [0.02, 0.05, 0.08, 0.1, 0.15, 0.2]),
                    ('area', [100, 200, 400, 800, 1500])):
        for cut in cuts:
            res = []
            for f in allf:
                hh = f['has']
                drop = hh & (f[k] < cut)
                t = int((hh & f['tp'] & ~drop).sum())
                p_ = int((hh & ~f['tp'] & ~drop).sum())
                res.append((t, p_))
            fns = [r['fn'] for r in allr]
            fn_new = [fn_i + (r['tp'] - t) for fn_i, r, (t, _) in zip(fns, allr, res)]
            per = [ap(t, p_, f_) for (t, p_), f_ in zip(res, fn_new)]
            pooled_ap = ap(sum(t for t, _ in res), sum(p_ for _, p_ in res), sum(fn_new))
            print(f'  {k:8s} < {cut:7.2f}: {pooled_ap:.3f}   ({per[0]:.3f} / {per[1]:.3f})')
    np.savez(f'{OUT}/features.npz', **{k: np.concatenate([f[k] for f in allf]) for k in allf[0]})
