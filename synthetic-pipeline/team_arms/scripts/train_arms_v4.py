"""Fine-tune Cellpose-SAM on synthetic and/or real development crops, then score on validation samples.

v4 (H100): v3 plus --boundary-weight W: pixels on boundaries between touching cells (found from the training flow
field, where neighbouring flow vectors point away from each other) count (1 + W) times in the flow and cell-probability
losses, to teach the network to separate neighbours (the main error left: merged small cells).
v3 (H100): v2 plus channel 'polyt+tx' (PolyT + transcript density, see evalkit_tx.py); synthetic pairs may hold
a third image channel [polyt, dapi, tx].
v2 (H100): identical to train_arms.py plus --init-model, to fine-tune from a previous run's weights
(synthetic pretraining -> real fine-tuning), and a nonzero --seed that also offsets cellpose's per-epoch
np.random.seed, for genuine replicate runs. With no --init-model and --seed 0 it runs exactly as train_arms.py.

Playbook arms: 1 = real only, 2 = synthetic only, 3 = synthetic + real, 5 = naive synthetic + real.
Same starting model, crop size, schedule and evaluation for every arm.

usage (on the VM, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/train_arms.py --name real_only --real-dev 9,3,4
  ~/venvs/psi/bin/python -I scripts/train_arms.py --name synth_plus_real \
      --synth data/synth_tissue:300 --synth data/synth_sections:300 --real-dev 9,3,4
Synthetic pair folders hold {id}_img.tif (uint16, (2, H, W) = [polyt, dapi]) and {id}_masks.tif.
"""
import argparse
import glob
import json
import os
import resource
import sys
import time

import cv2
import fastremap
import numpy as np
import tifffile
import torch
from cellpose import dynamics, models, train, transforms

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402
import evalkit_tx  # noqa: E402,F401  (adds the 'tx' channel to evalkit.load_image)

CH_INDEX = {'polyt': 0, 'dapi': 1, 'tx': 2}
_labels_to_flows = dynamics.labels_to_flows


def _labels_to_flows_nocopy(labels, *a, **k):
    """train_seg re-runs labels_to_flows on our precomputed flows, and cellpose's 'flows precomputed' branch
    returns labels[n].astype(np.float32) -- a full copy even for float32 (~2.7 GB at 687 pairs). Same values, no copy."""
    if labels and all(x.ndim == 3 and x.shape[0] > 1 and x.dtype == np.float32 for x in labels):
        return labels
    return _labels_to_flows(labels, *a, **k)


dynamics.labels_to_flows = _labels_to_flows_nocopy

p = argparse.ArgumentParser()
p.add_argument('--name', required=True)
p.add_argument('--channels', default='polyt', choices=['polyt', 'dapi', 'polyt+dapi', 'polyt+tx'])
p.add_argument('--synth', action='append', default=[], help='DIR[:N] of synthetic pairs (repeatable)')
p.add_argument('--synth-zoom', type=float, default=1.0, help='resize synthetic pairs, e.g. 4/3 to go from 4x to 3x scale')
p.add_argument('--real-dev', default='', help='DEV samples used as real training crops, e.g. 9,3,4')
p.add_argument('--real-max', type=int, default=0, help='cap on the number of real crops (0 = all)')
p.add_argument('--boundary-weight', type=float, default=0.0, help='v4: extra loss weight on touching-cell boundaries')
p.add_argument('--min-train-masks', type=int, default=1, help='v3: 0 keeps crops without cells (pure background)')
p.add_argument('--min-fg', type=float, default=0.2,
               help='v3: min annotated fraction of a real crop; lower keeps tissue-edge / background crops (fewer false cells)')
p.add_argument('--real-frac', type=float, default=None,
               help='expected fraction of real crops among sampled training images (default: uniform over all pairs)')
p.add_argument('--factor', type=int, default=3, help='downsampling factor for real crops and validation')
p.add_argument('--crop', type=int, default=512)
p.add_argument('--epochs', type=int, default=40)
p.add_argument('--nimg-per-epoch', type=int, default=100)
p.add_argument('--lr', type=float, default=1e-5)
p.add_argument('--val', default='1,2')
p.add_argument('--eval-factors', default='', help='default: --factor')
p.add_argument('--out', default='runs')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--init-model', default='', help='v2: start from these weights instead of stock cpsam (e.g. a synthetic-only model)')
p.add_argument('--dry-run', action='store_true', help='load data, print counts and exit (no GPU needed)')
p.add_argument('--skip-eval', action='store_true', help='train only (smoke tests)')
p.add_argument('--wait-hours', type=float, default=3.0, help='max wait for synthetic sets still being built')
args = p.parse_args()

# v3 parallel lanes: arms listed in scripts/lane_<X>.txt belong to the chain started with LANE=<X>; other chains skip them.
for lane_file in glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'lane_*.txt')):
    lane = os.path.basename(lane_file)[5:-4]
    if args.name in open(lane_file).read().split() and os.environ.get('LANE') != lane:
        print(f'[{args.name}] skipped here: owned by parallel lane {lane}', flush=True)
        sys.exit(0)
# cellpose silently falls back to stock weights when a model path is missing (e.g. its pretraining run was killed):
# that would mislabel a real-only run as "pretrained", so stop instead.
if args.init_model and args.init_model not in models.MODEL_NAMES and not os.path.exists(args.init_model):
    sys.exit(f'[{args.name}] --init-model {args.init_model} not found (did its pretraining run fail?); not training')

# v3 on H100: TF32 matrix multiplies (fp32 storage, 10-bit mantissa inside matmuls), ~1.5x faster per step measured;
# recorded in config.json. PSI_STRICT_FP32=1 restores full fp32 (as on hack04's T4, where TF32 does not exist).
args.tf32 = os.environ.get('PSI_STRICT_FP32') != '1'


def boundary_map(lbl, dtype):
    """1 on foreground pixels next to a different touching cell: unit flow vectors of neighbours diverge (dv > 1)."""
    v = lbl[:, -2:].float()
    u = v / (v.norm(dim=1, keepdim=True) + 1e-6)
    fg = lbl[:, -3] > 0.5
    dy = (u[:, 0, 1:, :] - u[:, 0, :-1, :]) > 1.0
    dx = (u[:, 1, :, 1:] - u[:, 1, :, :-1]) > 1.0
    dy = dy & fg[:, 1:, :] & fg[:, :-1, :]
    dx = dx & fg[:, :, 1:] & fg[:, :, :-1]
    b = torch.zeros_like(fg)
    b[:, 1:, :] |= dy
    b[:, :-1, :] |= dy
    b[:, :, 1:] |= dx
    b[:, :, :-1] |= dx
    b = torch.nn.functional.max_pool2d(b[:, None].float(), 3, 1, 1)[:, 0]  # widen to ~3 px
    return b.to(dtype)


def _loss_fn_seg_boundary(lbl, y, device):
    """cellpose.train._loss_fn_seg with per-pixel weights 1 + W * boundary, normalised to mean 1."""
    w = 1.0 + args.boundary_weight * boundary_map(lbl, y.dtype)
    w = w / w.mean()
    veci = 5. * lbl[:, -2:]
    loss = (w[:, None] * (y[:, -3:-1] - veci) ** 2).mean() / 2.
    loss2 = torch.nn.functional.binary_cross_entropy_with_logits(y[:, -1], (lbl[:, -3] > 0.5).to(y.dtype), weight=w)
    return loss + loss2


if args.boundary_weight > 0:
    train._loss_fn_seg = _loss_fn_seg_boundary
torch.backends.cuda.matmul.allow_tf32 = args.tf32
torch.backends.cudnn.allow_tf32 = args.tf32

rng = np.random.default_rng(args.seed)
torch.manual_seed(args.seed)
if args.seed:  # v2: cellpose's train_seg calls np.random.seed(iepoch) every epoch, so --seed alone barely changes
    _np_seed = np.random.seed  # the crop order/augmentation; offset it so seeds give genuine replicates (seed 0 = original)
    np.random.seed = lambda s=None: _np_seed(None if s is None else s + 1000 * args.seed)
from cellpose import io as cpio  # noqa: E402
cpio.logger_setup()  # epoch losses to stdout and ~/.cellpose/run.log (progress for status.py)
out_dir = os.path.join(args.out, args.name)
os.makedirs(out_dir, exist_ok=True)


def pick_channels(img2):
    """(2, H, W) [polyt, dapi] -> (H, W) or (H, W, 2) float32"""
    if args.channels == 'polyt+dapi':
        return np.moveaxis(img2[:2], 0, -1).astype(np.float32)
    if args.channels == 'polyt+tx':
        return np.moveaxis(img2[[0, 2]], 0, -1).astype(np.float32)
    return img2[CH_INDEX[args.channels]].astype(np.float32)


NORM = {**models.normalize_default, 'normalize': True}


def to_cellpose(img):
    """(H, W) or (H, W, C) -> normalized (3, H, W) float32, exactly what train_seg's _reshape_norm makes.
    Done one image at a time: train_seg would hold the raw, padded and normalized lists at once (OOM on 15 GB)."""
    td = img[None] if img.ndim == 2 else np.moveaxis(img, -1, 0)
    td = np.concatenate((td, np.zeros((3 - td.shape[0], *td.shape[1:]), td.dtype)), axis=0)
    return transforms.normalize_img(td, normalize=NORM, axis=0).astype(np.float32, copy=False)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def real_crops(samples, f, size, min_fg=0.2, min_cells=3):
    X, Y = [], []
    for n in samples:
        img = evalkit.load_image(n, args.channels, f)
        msk = evalkit.load_mask(n, f)
        H, W = msk.shape
        for y in range(0, H - size + 1, size):
            for x in range(0, W - size + 1, size):
                m = msk[y:y + size, x:x + size]
                if (m > 0).mean() < min_fg:
                    continue
                m = fastremap.renumber(m.astype(np.uint32), preserve_zero=True)[0]
                if m.max() < min_cells:
                    continue
                X.append(np.ascontiguousarray(img[y:y + size, x:x + size]))
                Y.append(m)
    return X, Y


def wait_for(spec):
    """Block until a synthetic set has at least N finished pairs (manifest lines are written last)."""
    d, _, n = spec.partition(':')
    need, t = int(n or 1), time.time()
    while True:
        man = os.path.join(d, 'manifest.jsonl')
        have = sum(1 for _ in open(man)) if os.path.exists(man) else 0
        if have >= need:
            return
        if time.time() - t > args.wait_hours * 3600:
            sys.exit(f'timed out waiting for {spec}: {have}/{need} pairs')
        print(f'waiting for {spec}: {have}/{need} pairs', flush=True)
        time.sleep(60)


def synth_pairs(spec, zoom):
    """First N pairs (sorted ids) so every arm sees the same set; flows cached as {id}_flows.npy."""
    d, _, n = spec.partition(':')
    files = sorted(glob.glob(os.path.join(d, '*_img.tif')))
    if n:
        files = files[:int(n)]
    X, Y, todo = [], [], []
    for fimg in files:
        stem = fimg[:-len('_img.tif')]
        img = pick_channels(tifffile.imread(fimg))
        if zoom == 1.0 and os.path.exists(stem + '_flows.npy'):
            X.append(img)
            Y.append(np.load(stem + '_flows.npy'))
            continue
        msk = tifffile.imread(stem + '_masks.tif').astype(np.uint32)
        if zoom != 1.0:
            h, w = msk.shape
            size = (int(round(w * zoom)), int(round(h * zoom)))
            img = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
            msk = cv2.resize(msk.astype(np.float32), size, interpolation=cv2.INTER_NEAREST).astype(np.uint32)
            msk = fastremap.renumber(msk, preserve_zero=True)[0]
        X.append(img)
        Y.append(msk)
        todo.append((len(Y) - 1, stem + '_flows.npy' if zoom == 1.0 else None))
    if todo:
        flows = dynamics.labels_to_flows([Y[i] for i, _ in todo], device=torch.device('cuda'))
        for (i, path), fl in zip(todo, flows):
            Y[i] = fl.astype(np.float32)
            # not saved: GPU recompute takes ~20 s per 600 pairs, writing 2.4 GB to this disk ~10 min
    return X, Y


for spec in args.synth:
    wait_for(spec)
t0 = time.time()
X, Y, sources = [], [], {}
for spec in args.synth:
    x, y = synth_pairs(spec, args.synth_zoom)
    assert x, f'no pairs found for {spec}'
    X += x
    Y += y
    sources[spec] = len(x)
n_synth = len(X)
if args.real_dev:
    # default (min-fg 0.2) keeps the original filter exactly (>= 3 cells); lower values admit edge / background crops
    min_cells = 3 if args.min_fg >= 0.2 else (1 if args.min_fg > 0 else 0)
    x, y = real_crops([int(s) for s in args.real_dev.split(',')], args.factor, args.crop, min_fg=args.min_fg, min_cells=min_cells)
    if args.real_max and len(x) > args.real_max:
        keep = sorted(rng.choice(len(x), size=args.real_max, replace=False))
        x, y = [x[i] for i in keep], [y[i] for i in keep]
    # every label must be in the same (flows) format: train_seg only checks the first one
    y = [fl.astype(np.float32) for fl in dynamics.labels_to_flows(y, device=torch.device('cuda'))]
    X += x
    Y += y
    sources[f'real_dev:{args.real_dev}@f{args.factor}'] = len(x)
assert X, 'no training data'
for i in range(len(X)):
    X[i] = to_cellpose(X[i])
n_real = len(X) - n_synth
train_probs = None
if args.real_frac is not None and n_real and n_synth:
    train_probs = np.where(np.arange(len(X)) >= n_synth, args.real_frac / n_real, (1 - args.real_frac) / n_synth)
    train_probs = train_probs / train_probs.sum()
print(f'training pairs: {sources} (loaded in {time.time() - t0:.0f}s, peak RAM {peak_rss_gb():.1f} GB); '
      f'real fraction per epoch: {args.real_frac if train_probs is not None else round(n_real / len(X), 3)}', flush=True)

config = {**vars(args), 'sources': sources, 'n_train': len(X)}
if args.dry_run:
    shapes = sorted({(x.shape, x.dtype.name) for x in X}, key=str)
    cells = [int(y[0].max()) for y in Y]
    print(f'dry run: {len(X)} pairs, shapes {shapes[:4]}, cells/crop min {min(cells)} '
          f'median {int(np.median(cells))} max {max(cells)}', flush=True)
    sys.exit(0)
with open(f'{out_dir}/config.json', 'w') as fh:
    json.dump(config, fh, indent=1)

model = (models.CellposeModel(gpu=True, pretrained_model=args.init_model, use_bfloat16=False) if args.init_model
         else models.CellposeModel(gpu=True, use_bfloat16=False))
torch.cuda.reset_peak_memory_stats()
t = time.time()
path, tr_loss, _ = train.train_seg(
    model.net,     train_data=X, train_labels=Y, train_probs=train_probs, channel_axis=0,
    normalize={'normalize': False},  # a dict: normalize=False would also overwrite models.normalize_default, used by eval
    n_epochs=args.epochs, nimg_per_epoch=args.nimg_per_epoch, batch_size=1,
    learning_rate=args.lr, weight_decay=0.1, min_train_masks=args.min_train_masks,
    save_path=out_dir, model_name=args.name, save_every=args.epochs)  # final save only: the disk is slow
train_sec = time.time() - t
print(f'trained in {train_sec / 60:.1f} min, peak GPU {torch.cuda.max_memory_allocated() / 1e9:.1f} GB, '
      f'peak RAM {peak_rss_gb():.1f} GB, '
      f'loss {tr_loss[0]:.3f} -> {tr_loss[-1]:.3f}; saved {path}', flush=True)
del model, X, Y
torch.cuda.empty_cache()
if args.skip_eval:
    sys.exit(0)

model = models.CellposeModel(gpu=True, pretrained_model=str(path), use_bfloat16=False)
factors = [int(f) for f in (args.eval_factors or str(args.factor)).split(',')]
val = [int(s) for s in args.val.split(',')]
rows = evalkit.run_eval(model, val, args.channels, factors, out_dir, tag=args.name)
summary = {**config, 'model_path': str(path), 'train_min': round(train_sec / 60, 1),
           'train_loss': [round(float(v), 4) for v in tr_loss],
           'val': {f'f{f}': evalkit.pooled([r for r in rows if r['factor'] == f]) for f in factors}}
with open(f'{out_dir}/summary.json', 'w') as fh:
    json.dump(summary, fh, indent=1)
for f in factors:
    s = summary['val'][f'f{f}']
    print(f"[{args.name}] VAL {val} f={f}: AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} "
          f"recall50 S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}", flush=True)
