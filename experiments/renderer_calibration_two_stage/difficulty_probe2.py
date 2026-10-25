"""Difficulty probe v2: difficulty_probe.py plus a choice of input channels (polyt, dapi, polyt+dapi).

How well does STOCK Cellpose-SAM segment synthetic crops vs real development crops? If it scores far higher on a
synthetic set than on real crops, that set is too easy (or unrealistic in a way that matters). Crop-level AP, same
crop size and scale for every set. Synthetic files are (2, H, W) [PolyT, DAPI]; real crops come from
evalkit.load_image (PolyT first for polyt+dapi), so both sides use the same channel order.
Real crops are drawn with the same seed and rule as difficulty_probe.py, so `polyt/real_dev` must reproduce its
0.155 (a check on this script).

usage (on the VM, in tmux, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/difficulty_probe2.py --channels polyt,polyt+dapi,dapi \
      --sets data/synth_v2b_tissue,data/synth_v2b_sections,data/synth_cal_tissue,data/synth_cal_sections \
      --n 40 --out runs/difficulty_probe_cal.json
"""
import argparse
import glob
import json
import os
import sys

import fastremap
import numpy as np
import tifffile
from cellpose import metrics, models

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--sets', required=True)
p.add_argument('--channels', default='polyt', help='comma-separated list of polyt, dapi, polyt+dapi')
p.add_argument('--real-dev', default='9,3,4')
p.add_argument('--factor', type=int, default=3)
p.add_argument('--crop', type=int, default=512)
p.add_argument('--n', type=int, default=40)
p.add_argument('--out', required=True)
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
IDX = {'polyt': [0], 'dapi': [1], 'polyt+dapi': [0, 1]}  # channel indices in the synthetic (2, H, W) files


def real_crops(ch):
    rng = np.random.default_rng(args.seed)  # same crops for every channel set, and as difficulty_probe.py
    X, Y = [], []
    for n in [int(s) for s in args.real_dev.split(',')]:
        img, msk = evalkit.load_image(n, ch, args.factor), evalkit.load_mask(n, args.factor)
        S = args.crop
        for y in range(0, msk.shape[0] - S + 1, S):
            for x in range(0, msk.shape[1] - S + 1, S):
                m = msk[y:y + S, x:x + S]
                if (m > 0).mean() >= 0.2 and len(fastremap.unique(m)) > 3:
                    X.append(img[y:y + S, x:x + S])
                    Y.append(fastremap.renumber(m.astype(np.uint32), preserve_zero=True)[0])
    keep = sorted(rng.choice(len(X), size=min(args.n, len(X)), replace=False))
    return [np.ascontiguousarray(X[i]) for i in keep], [Y[i] for i in keep]


def synth_set(d, ch):
    files = sorted(glob.glob(os.path.join(d, '*_img.tif')))[:args.n]
    X = []
    for f in files:
        x = tifffile.imread(f)[IDX[ch]].astype(np.float32)
        X.append(x[0] if len(IDX[ch]) == 1 else np.moveaxis(x, 0, -1))
    Y = [tifffile.imread(f[:-len('_img.tif')] + '_masks.tif').astype(np.int32) for f in files]
    return X, Y


model = models.CellposeModel(gpu=True, use_bfloat16=False)
out = {}
for ch in args.channels.split(','):
    sets = {'real_dev': real_crops(ch)}
    for d in [s for s in args.sets.split(',') if s]:
        if glob.glob(os.path.join(d, '*_img.tif')):
            sets[os.path.basename(d.rstrip('/'))] = synth_set(d, ch)
    for name, (X, Y) in sets.items():
        P = [model.eval(x, diameter=None, channel_axis=-1 if x.ndim == 3 else None)[0].astype(np.int32) for x in X]
        ap, tp, fp, fn = metrics.average_precision([y.astype(np.int32) for y in Y], P, threshold=[0.5, 0.75])
        T, Fp, Fn = tp.sum(0), fp.sum(0), fn.sum(0)
        out[f'{ch}/{name}'] = {'n_crops': len(X), 'mean_crop_AP50': round(float(ap[:, 0].mean()), 3),
                               'pooled_AP50': round(float(T[0] / max(T[0] + Fp[0] + Fn[0], 1)), 3),
                               'pooled_AP75': round(float(T[1] / max(T[1] + Fp[1] + Fn[1], 1)), 3),
                               'cells_per_crop': round(float(np.mean([y.max() for y in Y])), 1),
                               'pred_per_crop': round(float(np.mean([pp.max() for pp in P])), 1)}
        print(ch, name, out[f'{ch}/{name}'], flush=True)
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out + '.tmp', 'w') as fh:  # rewrite after every set, so a partial run still leaves results
            json.dump({'args': vars(args), 'results': out}, fh, indent=1)
        os.replace(args.out + '.tmp', args.out)
