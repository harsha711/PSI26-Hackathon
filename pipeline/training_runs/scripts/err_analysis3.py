"""Are the 492 missed GT cells (high cell probability, no mask) removed by Cellpose's flow-quality check?

Recompute 3x / 2x masks of the adit_v1 model with flow_threshold off (0) or looser (0.8, 1.2), report how many missed
GT cells they cover, and score adit_v1 + every such cell lying >= COVER on free pixels.

usage (from ~/psi_work, after err_analysis.py): ~/venvs/psi/bin/python -I scripts/err_analysis3.py
"""
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import dynamics  # noqa: E402
from err_analysis import MODEL, AUG, OUT, to_grid  # noqa: E402
from err_analysis2 import add_free, base  # noqa: E402

FTS = [0.0, 0.8, 1.2]


def masks_ft(n, f, ft):
    path = f'{OUT}/m_callus_{n}_f{f}_ft{ft}.npy'
    if not os.path.exists(path):
        a = np.load(f'runs_infer/flows/{MODEL}_callus_{n}_polyt_f{f}_aug{AUG}.npz')
        m = dynamics.resize_and_compute_masks(a['dP'].astype(np.float32), a['cellprob'].astype(np.float32), niter=200,
                                              cellprob_threshold=0.0, flow_threshold=ft, resize=None, min_size=15,
                                              max_size_fraction=0.4, device=torch.device('cuda'))
        np.save(path, m.astype(np.int32))
    return np.load(path).astype(np.int64)


def job(cfg):
    f, ft, cover = cfg
    rows, extra = [], 0
    for n in (1, 2):
        m = base(n)
        p = masks_ft(n, f, ft)
        if f != 2:
            p = to_grid(p, m.shape)
        m, k = add_free(m, p, cover)
        extra += k
        rows.append(evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 2)))
    s = evalkit.pooled(rows)
    per = [round(r['all_tp50'] / max(r['all_tp50'] + r['all_fp50'] + r['all_fn50'], 1), 3) for r in rows]
    tp, fp, fn = (sum(r[f'all_{c}50'] for r in rows) for c in ('tp', 'fp', 'fn'))
    return dict(f=f, ft=ft, cover=cover, added=extra, tp=tp, fp=fp, fn=fn, per_sample=per, **s)


if __name__ == '__main__':
    for n in (1, 2):
        for f in (2, 3):
            for ft in FTS + [0.4]:
                m = masks_ft(n, f, ft)
                print(f'callus_{n} f={f} ft={ft}: {m.max()} cells', flush=True)
    grid = [(f, ft, c) for f in (3, 2) for ft in FTS for c in (0.8, 0.6)]
    with Pool(8) as pool:
        for r in pool.imap_unordered(job, grid):
            with open(f'{OUT}/ft_recover.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"[recover f={r['f']} ft={r['ft']} cover={r['cover']}] added={r['added']:4d} TP={r['tp']} FP={r['fp']} "
                  f"FN={r['fn']} AP50={r['all_AP50']:.3f} AP75={r['all_AP75']:.3f} per-sample {r['per_sample']}",
                  flush=True)
