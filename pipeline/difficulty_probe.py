"""Difficulty probe: how well does STOCK Cellpose-SAM segment synthetic crops vs real development crops?

If stock Cellpose scores far higher on a synthetic set than on real crops, that set is too easy (or
unrealistic in a way that matters); similar scores suggest similar difficulty. Crop-level AP, same
crop size and scale for every set.

usage (on the VM, in tmux, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/difficulty_probe.py --sets data/synth_tissue,data/synth_sections,data/naive_tissue \
      --real-dev 9,3,4 --n 40 --out runs/difficulty_probe.json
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
p.add_argument('--sets', default='data/synth_tissue,data/synth_sections,data/naive_tissue,data/naive_sections')
p.add_argument('--real-dev', default='9,3,4')
p.add_argument('--factor', type=int, default=3)
p.add_argument('--crop', type=int, default=512)
p.add_argument('--n', type=int, default=40)
p.add_argument('--out', default='runs/difficulty_probe.json')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
rng = np.random.default_rng(args.seed)


def real_crops():
    X, Y = [], []
    for n in [int(s) for s in args.real_dev.split(',')]:
        img, msk = evalkit.load_image(n, 'polyt', args.factor), evalkit.load_mask(n, args.factor)
        S = args.crop
        for y in range(0, msk.shape[0] - S + 1, S):
            for x in range(0, msk.shape[1] - S + 1, S):
                m = msk[y:y + S, x:x + S]
                if (m > 0).mean() >= 0.2 and len(fastremap.unique(m)) > 3:
                    X.append(img[y:y + S, x:x + S])
                    Y.append(fastremap.renumber(m.astype(np.uint32), preserve_zero=True)[0])
    keep = sorted(rng.choice(len(X), size=min(args.n, len(X)), replace=False))
    return [X[i] for i in keep], [Y[i] for i in keep]


def synth_set(d):
    files = sorted(glob.glob(os.path.join(d, '*_img.tif')))[:args.n]
    X = [tifffile.imread(f)[0].astype(np.float32) for f in files]  # channel 0 = polyt
    Y = [tifffile.imread(f[:-len('_img.tif')] + '_masks.tif').astype(np.int32) for f in files]
    return X, Y


model = models.CellposeModel(gpu=True, use_bfloat16=False)
sets = {'real_dev': real_crops()}
for d in [s for s in args.sets.split(',') if s]:
    if glob.glob(os.path.join(d, '*_img.tif')):
        sets[os.path.basename(d.rstrip('/'))] = synth_set(d)
out = {}
for name, (X, Y) in sets.items():
    P = [model.eval(x, diameter=None)[0].astype(np.int32) for x in X]
    ap, tp, fp, fn = metrics.average_precision([y.astype(np.int32) for y in Y], P, threshold=[0.5, 0.75])
    T, Fp, Fn = tp.sum(0), fp.sum(0), fn.sum(0)
    out[name] = {'n_crops': len(X), 'mean_crop_AP50': round(float(ap[:, 0].mean()), 3),
                 'pooled_AP50': round(float(T[0] / max(T[0] + Fp[0] + Fn[0], 1)), 3),
                 'pooled_AP75': round(float(T[1] / max(T[1] + Fp[1] + Fn[1], 1)), 3),
                 'cells_per_crop': round(float(np.mean([y.max() for y in Y])), 1),
                 'pred_per_crop': round(float(np.mean([pp.max() for pp in P])), 1)}
    print(name, out[name], flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, 'w') as fh:
    json.dump({'args': vars(args), 'results': out}, fh, indent=1)
