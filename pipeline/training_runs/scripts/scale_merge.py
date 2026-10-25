"""Do extra 4x / 5x passes recover missed cells? (VALIDATION 1+2)

adit_v1 merge (3x cells, 6x giants, 2x cells on free pixels) with the 2x pass limited to cells >= MIN2 native px^2,
plus cells from 4x and/or 5x passes inserted before the 2x pass when they lie >= COVER on free pixels.

usage (from ~/psi_work, after infer_sweep.py flows --factors 4,5 --augment 1): ~/venvs/psi/bin/python -I scripts/scale_merge.py
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from err_analysis import OUT, to_grid  # noqa: E402
from err_analysis3 import masks_ft  # noqa: E402

GIANT = 50000


def add_free(out, p, cover, min_area):
    area = np.bincount(p.ravel())
    on_bg = np.bincount(p[out == 0].ravel(), minlength=len(area))
    keep = (on_bg >= cover * np.maximum(area, 1)) & (area * 4 >= min_area)  # 2x grid -> native px^2
    keep[0] = False
    sel = keep[p] & (out == 0)
    out[sel] = p[sel] + out.max() + 1
    return out


def build(n, extra, cover, min_extra, min2):
    p2 = masks_ft(n, 2, 0.4)
    g = {f: to_grid(masks_ft(n, f, 0.4), p2.shape) for f in (3, 6) + tuple(extra)}
    p3, p6 = g[3], g[6]
    area_c = np.bincount(p6.ravel()) * 4
    big_lut = area_c >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    fill = big & (out == 0)
    out[fill] = p6[fill] + out.max() + 1
    for f in extra:
        out = add_free(out, g[f], cover, min_extra)
    return add_free(out, p2, 0.8, min2)


def job(cfg):
    extra, cover, min_extra, min2 = cfg
    rows = [evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), build(n, extra, cover, min_extra, min2).astype(np.uint32), 2))
            for n in (1, 2)]
    s = evalkit.pooled(rows)
    per = [round(q['all_tp50'] / max(q['all_tp50'] + q['all_fp50'] + q['all_fn50'], 1), 3) for q in rows]
    return dict(extra=list(extra), cover=cover, min_extra=min_extra, min2=min2, per_sample=per, **s)


if __name__ == '__main__':
    for n in (1, 2):
        for f in (2, 3, 4, 5, 6):
            masks_ft(n, f, 0.4)
    grid = [((), 0.8, 0, 0), ((), 0.8, 0, 4000)]
    grid += [(e, c, me, 4000) for e in ((4,), (5,), (4, 5)) for c in (0.8, 0.5) for me in (0, 8000)]
    with Pool(8) as pool:
        for r in pool.imap_unordered(job, grid):
            with open(f'{OUT}/scale_merge.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"[scales 3,6+{r['extra']}+2] cover={r['cover']} min_extra={r['min_extra']} min2={r['min2']}: "
                  f"AP50={r['all_AP50']:.3f} AP75={r['all_AP75']:.3f} recall S/M/L={r['small_recall50']:.2f}/"
                  f"{r['medium_recall50']:.2f}/{r['large_recall50']:.2f} per-sample {r['per_sample']}", flush=True)
