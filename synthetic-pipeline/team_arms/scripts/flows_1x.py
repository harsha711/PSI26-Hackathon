"""adit_v3 network outputs at FULL resolution (1x) for validation, in overlapping tiles so it fits in ~2 GB of RAM.

Cellpose evaluates a whole 12,000 x 12,000 image in one go (~14 GB of tile buffers), too much for the 16 GB team VM.
Here the image is normalized once with Cellpose's default percentiles (1st-99th, whole image), cut into 4 x 4 tiles with
a 256 px margin, evaluated with normalize=False, and the tile centres are stitched. Saved in the infer_sweep.py format:
runs_infer/flows/adit_v3_callus_<n>_polyt_f1_aug0.npz (dP, cellprob as float16).
usage (from ~/psi_work): ~/venvs/dino/bin/python -I scripts/flows_1x.py
"""
import os
import time

import numpy as np
import tifffile
import torch
from cellpose import models

MODEL = '/tmp/psi26_models/final_candidates/adit_v3/model.pt'
ROOT = '/srv/hackathon-data/callus/images'
G, MARGIN = 4, 256

net = models.CellposeModel(gpu=True, pretrained_model=MODEL, use_bfloat16=False)
for n in (1, 2):
    out_path = f'runs_infer/flows/adit_v3_callus_{n}_polyt_f1_aug0.npz'
    if os.path.exists(out_path):
        continue
    t = time.time()
    mm = tifffile.memmap(f'{ROOT}/callus_{n}_polyt.tif', mode='r')
    H, W = mm.shape
    lo, hi = np.percentile(np.asarray(mm[::8, ::8], np.float32), [1, 99])
    dP = np.zeros((2, H, W), np.float16)
    cp = np.zeros((H, W), np.float16)
    ys, xs = np.linspace(0, H, G + 1).astype(int), np.linspace(0, W, G + 1).astype(int)
    for i in range(G):
        for j in range(G):
            y0, y1, x0, x1 = ys[i], ys[i + 1], xs[j], xs[j + 1]
            Y0, Y1, X0, X1 = max(y0 - MARGIN, 0), min(y1 + MARGIN, H), max(x0 - MARGIN, 0), min(x1 + MARGIN, W)
            x = (np.asarray(mm[Y0:Y1, X0:X1], np.float32) - lo) / max(hi - lo, 1e-6)
            _, flows, _ = net.eval(x, diameter=None, normalize=False, augment=False, compute_masks=False)
            sy, sx = slice(y0 - Y0, y1 - Y0), slice(x0 - X0, x1 - X0)
            dP[:, y0:y1, x0:x1] = flows[1][:, sy, sx]
            cp[y0:y1, x0:x1] = flows[2][sy, sx]
            del flows
            torch.cuda.empty_cache()
    np.savez(out_path, dP=dP, cellprob=cp)
    print(f'[flows] adit_v3 callus_{n} f=1 aug=0 tiled {G}x{G}: {time.time() - t:.0f}s', flush=True)
