"""Render synthetic training pairs from label masks with a frozen renderer module.

Mask sources: a glob of label-mask TIFFs (recursive-division tissues, mesh sections) or the real
development masks (--real-dev), which gives a same-geometry control. Masks and renderer lengths
are brought to the training scale: tissue/section masks are made at the 4x working scale, so for
3x training use --mask-zoom 1.3333 --px-scale 1.3333; real masks are loaded at --factor directly.

usage (on the VM, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/build_synth_dataset.py --renderer render_v1 \
      --masks 'tissue/masks/tissue_*.tif' --mask-zoom 1.3333 --px-scale 1.3333 --out data/synth_tissue
  ~/venvs/psi/bin/python -I scripts/build_synth_dataset.py --renderer render_v1 \
      --real-dev 9,3,4 --factor 3 --px-scale 1.3333 --out data/synth_realgeom
  add --naive for the ablation renderer (same seed -> same mask crops, only the appearance differs)
Writes {id}_img.tif (uint16, (2, H, W) = [polyt, dapi]), {id}_masks.tif (uint32) and manifest.jsonl.
"""
import argparse
import glob
import importlib
import json
import os
import sys
import time

import fastremap
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--renderer', default='render_v1', help='renderer module in the scripts dir')
p.add_argument('--masks', default='', help='glob of label-mask TIFFs')
p.add_argument('--mask-zoom', type=float, default=1.0, help='nearest-neighbour zoom for --masks files')
p.add_argument('--real-dev', default='', help='use real development masks instead, e.g. 9,3,4')
p.add_argument('--factor', type=int, default=3, help='downsampling factor for --real-dev masks')
p.add_argument('--px-scale', type=float, default=1.0, help='renderer length scale (1 = 4x working scale)')
p.add_argument('--out', required=True)
p.add_argument('--n', type=int, default=300)
p.add_argument('--per-source', type=int, default=6, help='crops taken from each loaded mask')
p.add_argument('--crop', type=int, default=512)
p.add_argument('--min-cells', type=int, default=5)
p.add_argument('--min-fg', type=float, default=0.3)
p.add_argument('--naive', action='store_true')
p.add_argument('--seed', type=int, default=0)
args = p.parse_args()
render = importlib.import_module(args.renderer)
os.makedirs(args.out, exist_ok=True)
rng = np.random.default_rng(args.seed)


def zoom_nearest(m, z):
    if z == 1.0:
        return m
    H, W = m.shape
    rows = np.minimum((np.arange(int(round(H * z))) / z).astype(np.int64), H - 1)
    cols = np.minimum((np.arange(int(round(W * z))) / z).astype(np.int64), W - 1)
    return m[rows][:, cols]


if args.real_dev:
    pool = {f'callus_{s}@f{args.factor}': evalkit.load_mask(int(s), args.factor) for s in args.real_dev.split(',')}
    names = sorted(pool)
    load = pool.__getitem__
else:
    names = sorted(glob.glob(args.masks))
    assert names, f'no masks match {args.masks}'

    def load(path):
        return zoom_nearest(tifffile.imread(path), args.mask_zoom)


def pick_crop(m, size):
    H, W = m.shape
    if H <= size and W <= size:
        return m, (0, 0, H, W)
    for _ in range(50):
        y = int(rng.integers(0, max(H - size, 0) + 1))
        x = int(rng.integers(0, max(W - size, 0) + 1))
        c = m[y:y + size, x:x + size]
        if (c > 0).mean() >= args.min_fg and len(fastremap.unique(c)) - 1 >= args.min_cells:
            return c, (y, x, size, size)
    return None, None


t0 = time.time()
done = 0
meta = {'renderer': args.renderer, 'px_scale': args.px_scale, 'mask_zoom': args.mask_zoom, 'naive': args.naive}
with open(os.path.join(args.out, 'manifest.jsonl'), 'a') as man:
    while done < args.n:
        src = names[int(rng.integers(len(names)))]
        m_src = load(src)
        for _ in range(args.per_source):
            if done >= args.n:
                break
            crop, box = pick_crop(m_src, args.crop)
            if crop is None:
                break
            mask = fastremap.renumber(np.ascontiguousarray(crop).astype(np.uint32), preserve_zero=True)[0]
            if mask.max() < args.min_cells:
                continue
            r = np.random.default_rng([args.seed, done])
            if args.naive:
                dapi, polyt = render.render_naive(mask, r)
                params = {}
            else:
                dapi, polyt, params = render.render(mask, r, render.sample_params(r, px_scale=args.px_scale))
            sid = f'{os.path.basename(args.out.rstrip("/"))}_{done:05d}'
            tifffile.imwrite(os.path.join(args.out, f'{sid}_img.tif'),
                             np.stack([polyt, dapi]).astype(np.uint16), compression='zlib')
            tifffile.imwrite(os.path.join(args.out, f'{sid}_masks.tif'), mask, compression='zlib')
            man.write(json.dumps({'id': sid, 'source': os.path.basename(str(src)), 'box': box,
                                  'n_cells': int(mask.max()), 'seed': [args.seed, done], **meta, 'params': params},
                                 default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
            done += 1
            if done % 50 == 0:
                print(f'{done}/{args.n} pairs, {time.time() - t0:.0f}s', flush=True)
print(f'wrote {done} pairs to {args.out} in {time.time() - t0:.0f}s', flush=True)
