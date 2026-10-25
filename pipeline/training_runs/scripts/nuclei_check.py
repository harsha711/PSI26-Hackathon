"""Do DAPI nuclei mark single cells? (VALIDATION 1+2, analysis only)

Detect nuclei as local maxima of the smoothed DAPI image (2x grid), then count nuclei per GT cell (matched vs missed)
and per adit_v1 prediction (TP vs merge-FP). If GT cells mostly hold <= 1 nucleus while merged predictions hold >= 2,
nuclei can seed a split; if missed cells hold one, nuclei can seed new cells.

usage (from ~/psi_work, after err_analysis.py): ~/venvs/psi/bin/python -I scripts/nuclei_check.py
"""
import os
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from err_analysis2 import base  # noqa: E402


def nuclei(n, sigma, md, thr_scale):
    d = evalkit.load_image(n, 'dapi', 2).astype(np.float32)
    lo, hi = np.percentile(d, [1, 99.8])
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    s = ndi.gaussian_filter(d, sigma)
    t = threshold_otsu(s[::4, ::4]) * thr_scale
    return peak_local_max(s, min_distance=md, threshold_abs=t, exclude_border=False)


def counts(lab, pk):
    c = np.bincount(lab[pk[:, 0], pk[:, 1]], minlength=lab.max() + 1)
    return c[1:]


if __name__ == '__main__':
    for sigma, md, ts in ((2, 6, 1.0), (3, 8, 1.0), (2, 6, 0.7), (4, 12, 1.0)):
        print(f'== nuclei: sigma {sigma}, min distance {md} px (2x grid), threshold {ts} x Otsu', flush=True)
        for n in (1, 2):
            m = base(n)
            gt2 = evalkit.load_mask(n, 2).astype(np.int64)
            pk = nuclei(n, sigma, md, ts)
            ov = evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)
            area_t, area_p = ov.sum(1)[1:], ov.sum(0)[1:]
            inter = ov[1:, 1:].astype(np.float64)
            iou = inter / np.maximum(area_t[:, None] + area_p[None, :] - inter, 1)
            mt, mp = (iou >= 0.5).any(1) & (area_t > 0), (iou >= 0.5).any(0) & (area_p > 0)
            missed = (area_t > 0) & ~mt & (inter.sum(1) / np.maximum(area_t, 1) < 0.3)
            n_gt_in_p = (inter / np.maximum(area_t[:, None], 1) > 0.5).sum(0)
            merge_fp = (area_p > 0) & ~mp & (n_gt_in_p >= 2)
            cg = counts(gt2, pk)
            cp_ = counts(m, pk)
            L, P = min(len(cg), len(mt)), min(len(cp_), len(mp))
            on_gt = (gt2[pk[:, 0], pk[:, 1]] > 0).mean()
            line = f'  callus_{n}: {len(pk)} nuclei ({on_gt:.0%} inside GT cells, GT cells {int((area_t > 0).sum())})'
            for name, c, sel in (('GT matched', cg[:L], mt[:L]), ('GT missed', cg[:L], missed[:L]),
                                 ('pred TP', cp_[:P], mp[:P]), ('pred merge-FP', cp_[:P], merge_fp[:P])):
                v = c[sel]
                line += (f'\n     {name:13s} n={sel.sum():4d}  nuclei 0/1/2/3+: {(v == 0).mean():.2f} {(v == 1).mean():.2f} '
                         f'{(v == 2).mean():.2f} {(v >= 3).mean():.2f}')
            print(line, flush=True)
