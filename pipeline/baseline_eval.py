"""Zero-shot Cellpose-SAM baseline on real callus samples.

Runs the stock model (default settings, fp32) on each sample x input channel(s) x downsampling
factor, then scores at native resolution against the provided mask: AP / precision / recall at
IoU 0.5 and 0.75, overall and per cell-size bin. Memory-light: images and masks are read as
memmaps and scored in row strips.

usage: python -I baseline_eval.py <callus_root> <out_dir> <samples> <channels> <factors>
  e.g. baseline_eval.py /srv/hackathon-data/callus baseline 9,1,2 polyt,dapi,polyt+dapi 2,3,4,6,8
"""
import json
import os
import sys
import time

import numpy as np
import tifffile
import torch
from cellpose import metrics, models, version

ROOT, OUT = sys.argv[1], sys.argv[2]
SAMPLES = [int(s) for s in sys.argv[3].split(',')]
CHANNELS = sys.argv[4].split(',')
FACTORS = [int(f) for f in sys.argv[5].split(',')]
BINS = [('small', 0, 5_000), ('medium', 5_000, 100_000), ('large', 100_000, np.inf)]  # native px^2
THS = (0.5, 0.75)
STRIP = 600  # rows; divisible by every factor used
os.makedirs(f'{OUT}/preds', exist_ok=True)


def block_mean(mm, f):
    H, W = mm.shape
    out = np.empty((H // f, W // f), np.float32)
    for y in range(0, H, STRIP):
        blk = np.asarray(mm[y:y + STRIP], dtype=np.float32)
        r = blk.shape[0] // f
        out[y // f:y // f + r] = blk.reshape(r, f, W // f, f).mean(axis=(1, 3))
    return out


def overlap(gt_mm, pred, f):
    """(1+max gt label) x (1+max pred label) pixel-count matrix at native resolution."""
    gmax = max(int(gt_mm[y:y + STRIP].max()) for y in range(0, gt_mm.shape[0], STRIP))
    pmax = int(pred.max())
    nb = (gmax + 1) * (pmax + 1)
    ov = np.zeros(nb, np.int64)
    for y in range(0, gt_mm.shape[0], STRIP):
        g = np.asarray(gt_mm[y:y + STRIP]).astype(np.int64)
        p = pred[y // f:(y + STRIP) // f]
        if f > 1:
            p = np.repeat(np.repeat(p, f, axis=0), f, axis=1)
        ov += np.bincount((g * (pmax + 1) + p).ravel(), minlength=nb)
    return ov.reshape(gmax + 1, pmax + 1)


def score(ov):
    area_t, area_p = ov.sum(axis=1)[1:], ov.sum(axis=0)[1:]
    has_t, has_p = area_t > 0, area_p > 0
    inter = ov[1:, 1:]
    it, ip = np.nonzero(inter)
    iou = inter[it, ip] / (area_t[it] + area_p[ip] - inter[it, ip])
    r = {'n_gt': int(has_t.sum()), 'n_pred': int(has_p.sum())}
    for th in THS:  # th >= 0.5 makes matches one-to-one, so thresholding is exact matching
        k = int(th * 100)
        sel = iou >= th
        mt = np.zeros(len(area_t), bool)
        mp = np.zeros(len(area_p), bool)
        mt[it[sel]] = True
        mp[ip[sel]] = True
        groups = [('all', has_t, has_p)] + [
            (name, has_t & (area_t >= lo) & (area_t < hi), has_p & (area_p >= lo) & (area_p < hi))
            for name, lo, hi in BINS]
        for name, bt, bp in groups:
            tp, fn, fp = int((mt & bt).sum()), int((bt & ~mt).sum()), int((bp & ~mp).sum())
            r[f'{name}_tp{k}'], r[f'{name}_fp{k}'], r[f'{name}_fn{k}'] = tp, fp, fn
            r[f'{name}_AP{k}'] = round(tp / max(tp + fp + fn, 1), 4)
            r[f'{name}_recall{k}'] = round(tp / max(tp + fn, 1), 4)
    return r


# self-test of the scorer against cellpose.metrics on a shifted crop
gt0 = np.ascontiguousarray(tifffile.memmap(f'{ROOT}/masks/callus_{SAMPLES[0]}_masks.tif', mode='r')[4000:6400, 4000:6400])
pr0 = np.roll(gt0, 9, axis=1)
ref = metrics.average_precision([gt0.astype(np.int32)], [pr0.astype(np.int32)], threshold=list(THS))[0][0]
mine = score(overlap(gt0, pr0.astype(np.int64), 1))
assert np.allclose(ref, [mine['all_AP50'], mine['all_AP75']], atol=1e-3), (ref, mine)
print('scorer self-test ok', ref.round(4).tolist(), flush=True)

model = models.CellposeModel(gpu=True, use_bfloat16=False)
meta = {'cellpose': version, 'model': 'default cpsam_v2', 'use_bfloat16': False, 'diameter': None,
        'flow_threshold': 0.4, 'cellprob_threshold': 0.0, 'normalize': 'cellpose default (per-image 1-99 pct)',
        'downsample': 'block mean by factor f; predictions upsampled by nearest for scoring',
        'scoring': 'native resolution vs provided mask; bins on native px^2: ' + str(BINS)}
with open(f'{OUT}/meta.json', 'w') as fh:
    json.dump(meta, fh, indent=1, default=str)

for ch in CHANNELS:
    for n in SAMPLES:
        gt_mm = tifffile.memmap(f'{ROOT}/masks/callus_{n}_masks.tif', mode='r')
        ims = [tifffile.memmap(f'{ROOT}/images/callus_{n}_{c}.tif', mode='r') for c in ch.split('+')]
        for f in FACTORS:
            x = [block_mean(im, f) for im in ims]
            x = np.stack(x, axis=-1) if len(x) > 1 else x[0]
            torch.cuda.synchronize()
            t = time.time()
            pred = model.eval(x, diameter=None, channel_axis=-1 if x.ndim == 3 else None)[0]
            torch.cuda.synchronize()
            dt = time.time() - t
            pred = pred.astype(np.uint16 if pred.max() < 65535 else np.uint32)
            tifffile.imwrite(f'{OUT}/preds/callus_{n}_{ch}_f{f}.tif', pred, compression='zlib')
            r = {'sample': n, 'channels': ch, 'factor': f, 'infer_sec': round(dt, 1)}
            r.update(score(overlap(gt_mm, pred, f)))
            with open(f'{OUT}/results.jsonl', 'a') as fh:
                fh.write(json.dumps(r) + '\n')
            print(f"callus_{n} {ch:10s} f={f}  AP50={r['all_AP50']:.3f} AP75={r['all_AP75']:.3f}  "
                  f"recall50 S/M/L={r['small_recall50']:.2f}/{r['medium_recall50']:.2f}/{r['large_recall50']:.2f}  "
                  f"pred={r['n_pred']} gt={r['n_gt']}  {dt:.0f}s", flush=True)

# pooled summary (sum counts over samples)
rows = [json.loads(l) for l in open(f'{OUT}/results.jsonl')]
print('\npooled over samples', SAMPLES)
for ch in CHANNELS:
    for f in FACTORS:
        sel = [r for r in rows if r['channels'] == ch and r['factor'] == f and r['sample'] in SAMPLES]
        if not sel:
            continue
        out = []
        for name in ['all'] + [b[0] for b in BINS]:
            tp, fp, fn = (sum(r[f'{name}_{k}50'] for r in sel) for k in ('tp', 'fp', 'fn'))
            out.append(f'{name} AP50={tp / max(tp + fp + fn, 1):.3f} rec={tp / max(tp + fn, 1):.2f}')
        tp, fp, fn = (sum(r[f'all_{k}75'] for r in sel) for k in ('tp', 'fp', 'fn'))
        print(f'{ch:10s} f={f}  ' + ' | '.join(out) + f' | all AP75={tp / max(tp + fp + fn, 1):.3f}', flush=True)
print('done', flush=True)
