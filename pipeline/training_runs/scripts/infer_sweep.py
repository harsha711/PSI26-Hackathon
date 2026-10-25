"""Inference-side improvements on VALIDATION: thresholds, test-time augmentation, seed ensembles, 3-scale merge.

Stage 1 (GPU, once per model x sample x factor x augment): save the network outputs (flow field dP, cell probability).
Stage 2 (cheap): rebuild masks from the saved outputs for every threshold pair, alone or averaged over several
models (ensemble), and score each at native resolution with the team's evalkit.

usage (from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/infer_sweep.py flows --model real_only_polyt=runs/real_only_polyt/models/real_only_polyt \
      --samples 1,2 --factors 2,3,6 --augment 0,1
  ~/venvs/psi/bin/python -I scripts/infer_sweep.py sweep --members real_only_polyt --samples 1,2 --factors 2,3,6 --augment 0,1
  ~/venvs/psi/bin/python -I scripts/infer_sweep.py sweep --members real_only_polyt,real_only_polyt_s1,real_only_polyt_s2 \
      --name ens_real_only --samples 1,2 --factors 3 --augment 0
Rows go to runs_infer/sweep.jsonl; masks for --save-thr pairs go to runs_infer/preds/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import tifffile
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402
from cellpose import dynamics, models  # noqa: E402

OUT = 'runs_infer'
CPT = [-2.0, -1.0, -0.5, 0.0, 0.5, 1.0]
FT = [0.3, 0.4, 0.6, 0.8]

p = argparse.ArgumentParser()
p.add_argument('stage', choices=['flows', 'sweep'])
p.add_argument('--model', action='append', default=[], help='flows: NAME=PATH (PATH "stock" = stock cpsam)')
p.add_argument('--members', default='', help='sweep: comma-separated model names; >1 = ensemble (averaged outputs)')
p.add_argument('--name', default='', help='sweep: tag for an ensemble (default: the single member name)')
p.add_argument('--channels', default='polyt')
p.add_argument('--samples', default='1,2')
p.add_argument('--factors', default='3')
p.add_argument('--augment', default='0')
p.add_argument('--cpt', default=','.join(map(str, CPT)))
p.add_argument('--ft', default=','.join(map(str, FT)))
p.add_argument('--bsize', type=int, default=0, help='flows: inference tile size (0 = model default; cpdino allows e.g. 768)')
p.add_argument('--tile-norm', type=int, default=0, help='flows: normalize in blocks of this many px (0 = whole image)')
p.add_argument('--suffix', default='', help='flows: appended to the model name in output files, e.g. __tn512')
p.add_argument('--save-thr', default='', help='sweep: "cpt:ft;cpt:ft" pairs whose masks are written for merging')
p.add_argument('--pre', choices=['none', 'clahe', 'gauss'], default='none',
               help='flows: preprocessing after percentile normalization (CLAHE, or Gaussian sigma 1 px); use with --suffix')
args = p.parse_args()

samples = [int(s) for s in args.samples.split(',')]
factors = [int(f) for f in args.factors.split(',')]
augs = [int(a) for a in args.augment.split(',')]
os.makedirs(f'{OUT}/flows', exist_ok=True)
os.makedirs(f'{OUT}/preds', exist_ok=True)


def flow_path(name, n, f, aug):
    return f'{OUT}/flows/{name}_callus_{n}_{args.channels}_f{f}_aug{aug}.npz'


def preprocess(x, f):
    """percentile normalization (1, 99.8), then CLAHE (tiles of ~1536 native px) or a mild Gaussian (sigma 1 px)"""
    if args.pre == 'none':
        return x
    import cv2
    lo, hi = np.percentile(x, [1, 99.8])
    x = np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    if args.pre == 'gauss':
        return cv2.GaussianBlur(x, (0, 0), 1.0)
    tile = max(1536 // f, 64)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(x.shape[1] // tile, 1), max(x.shape[0] // tile, 1)))
    return clahe.apply((x * 65535).astype(np.uint16)).astype(np.float32) / 65535


if args.stage == 'flows':
    for spec in args.model:
        name, path = spec.split('=', 1)
        model = (models.CellposeModel(gpu=True, use_bfloat16=False) if path == 'stock'
                 else models.CellposeModel(gpu=True, pretrained_model=path, use_bfloat16=False))
        for n in samples:
            for f in factors:
                x = preprocess(evalkit.load_image(n, args.channels, f), f)
                for aug in augs:
                    out = flow_path(name + args.suffix, n, f, aug)
                    if os.path.exists(out):
                        continue
                    t = time.time()
                    kw = {'bsize': args.bsize} if args.bsize else {}
                    if args.tile_norm:
                        kw['normalize'] = {**models.normalize_default, 'tile_norm_blocksize': args.tile_norm}
                    _, flows, _ = model.eval(x, channel_axis=-1 if x.ndim == 3 else None, diameter=None,
                                             augment=bool(aug), compute_masks=False, **kw)
                    np.savez(out, dP=flows[1].astype(np.float16), cellprob=flows[2].astype(np.float16))
                    print(f'[flows] {name}{args.suffix} callus_{n} f={f} aug={aug} {time.time() - t:.0f}s', flush=True)
        del model
        torch.cuda.empty_cache()
    sys.exit(0)

members = args.members.split(',')
tag = args.name or members[0]
cpts = [float(c) for c in args.cpt.split(',')]
fts = [float(v) for v in args.ft.split(',')]
save = {tuple(float(v) for v in pair.split(':')) for pair in args.save_thr.split(';') if pair}
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
done = set()  # rows already scored (resumable)
if os.path.exists(f'{OUT}/sweep.jsonl'):
    for line in open(f'{OUT}/sweep.jsonl'):
        r = json.loads(line)
        done.add((r['tag'], r['sample'], r['factor'], r['augment'], r['cpt'], r['ft']))
for n in samples:
    gt_mm = evalkit.mask_memmap(n)
    for f in factors:
        for aug in augs:
            if all((tag, n, f, aug, c, ft) in done for c in cpts for ft in fts) and not save:
                continue
            arrs = [np.load(flow_path(m, n, f, aug)) for m in members]
            dP = np.mean([a['dP'].astype(np.float32) for a in arrs], axis=0)
            cp = np.mean([a['cellprob'].astype(np.float32) for a in arrs], axis=0)
            for c in cpts:
                for ft in fts:
                    if (tag, n, f, aug, c, ft) in done and (c, ft) not in save:
                        continue
                    pred = dynamics.resize_and_compute_masks(dP, cp, niter=200, cellprob_threshold=c, flow_threshold=ft,
                                                             resize=None, min_size=15, max_size_fraction=0.4, device=dev)
                    pred = pred.astype(np.uint32)
                    r = {'tag': tag, 'members': members, 'sample': n, 'channels': args.channels, 'factor': f,
                         'augment': aug, 'cpt': c, 'ft': ft}
                    r.update(evalkit.score(evalkit.overlap(gt_mm, pred, f)))
                    with open(f'{OUT}/sweep.jsonl', 'a') as fh:
                        fh.write(json.dumps(r) + '\n')
                    if (c, ft) in save:
                        tifffile.imwrite(f'{OUT}/preds/{tag}_aug{aug}_c{c}_t{ft}_callus_{n}_{args.channels}_f{f}.tif',
                                         pred, compression='zlib')
            print(f'[sweep] {tag} callus_{n} f={f} aug={aug} done', flush=True)
