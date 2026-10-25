"""Self-contained inference for candidate adit_v3 (see card.txt); same pipeline as adit_v2.

PolyT image -> instance mask at NATIVE resolution, with the frozen 4-scale merge:
  1. block-mean downscale PolyT by 3, 6, 4 and 2; run the model at each scale on two inputs, the plain image and a
     CLAHE version (percentile normalization 1-99.8, then CLAHE clip 2.0, tiles of ~1536 native px), with
     diameter=None, default normalization and test-time augmentation (Cellpose augment=True, flipped tiles averaged);
     the flow fields and cell probabilities of all runs are averaged before mask building;
  2. on the 2x grid: keep the 3x cells; replace 3x cells lying mostly (> 50%) inside 6x cells of >= 50,000 native px^2
     with those 6x cells;
  3. add every 4x cell that lies >= 80% on pixels where no cell was kept;
  4. add every 2x cell of >= 4,000 native px^2 that lies >= 80% on pixels where no cell was kept;
  5. upsample the merged mask to native resolution (nearest neighbour).
Mask building: cellprob_threshold 0.0, flow_threshold 0.4, niter 200, min_size 15, max_size_fraction 0.4.

usage:
  python predict.py --polyt callus_1_polyt.tif --out callus_1_pred.tif [--models model.pt[,model2.pt,...]]
Requires Cellpose 4.2.1.1 and dinov3 (Python >= 3.11) for Cellpose-DINO weights.
"""
import argparse
import os

import cv2
import numpy as np
import tifffile
import torch
from cellpose import dynamics, models

GIANT, COVER, MIN2, STRIP = 50000, 0.8, 4000, 600
HERE = os.path.dirname(os.path.abspath(__file__))


def block_mean(path, f):
    """Same downsampling as the team evalkit: f x f block means, read in row strips."""
    mm = tifffile.memmap(path, mode='r')
    H, W = mm.shape
    out = np.empty((H // f, W // f), np.float32)
    for y in range(0, (H // f) * f, STRIP):
        blk = np.asarray(mm[y:y + STRIP], dtype=np.float32)
        r = blk.shape[0] // f
        out[y // f:y // f + r] = blk[:r * f, :(W // f) * f].reshape(r, f, W // f, f).mean(axis=(1, 3))
    return out, (H, W)


def preprocess(x, f, pre):
    """'none', or percentile normalization (1, 99.8) then CLAHE (tiles of ~1536 native px) / Gaussian sigma 1 px"""
    if pre == 'none':
        return x
    lo, hi = np.percentile(x, [1, 99.8])
    x = np.clip((x.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
    if pre == 'gauss':
        return cv2.GaussianBlur(x, (0, 0), 1.0)
    tile = max(1536 // f, 64)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(x.shape[1] // tile, 1), max(x.shape[0] // tile, 1)))
    return clahe.apply((x * 65535).astype(np.uint16)).astype(np.float32) / 65535


def predict_scale(nets, imgs, dev, tta):
    if len(nets) * len(imgs) == 1:
        return nets[0].eval(imgs[0], diameter=None, augment=tta)[0].astype(np.int64)
    outs = [net.eval(img, diameter=None, augment=tta, compute_masks=False)[1] for net in nets for img in imgs]
    dP = np.mean([o[1] for o in outs], axis=0)
    cp = np.mean([o[2] for o in outs], axis=0)
    return dynamics.resize_and_compute_masks(dP, cp, niter=200, cellprob_threshold=0.0, flow_threshold=0.4,
                                             resize=None, min_size=15, max_size_fraction=0.4,
                                             device=dev).astype(np.int64)


def to_grid(m, shape):
    return cv2.resize(m.astype(np.float32), (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(np.int64)


def add_free(out, p, min_area):
    """add the cells of p lying >= COVER on pixels where out has no cell and covering >= min_area native px^2"""
    a = np.bincount(p.ravel())
    on_bg = np.bincount(p[out == 0].ravel(), minlength=len(a))
    keep = (on_bg >= COVER * np.maximum(a, 1)) & (a * 4 >= min_area)  # 2x grid -> native px^2
    keep[0] = False
    sel = keep[p] & (out == 0)
    out[sel] = p[sel] + out.max() + 1
    return out


def merge(p3, p6, p4, p2):
    area6 = np.bincount(p6.ravel()) * 4  # 2x grid -> native px^2
    big_lut = area6 >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    fill = big & (out == 0)
    out[fill] = p6[fill] + out.max() + 1
    out = add_free(out, p4, 0)
    return add_free(out, p2, MIN2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--polyt', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--models', default=os.path.join(HERE, 'model.pt'), help='comma-separated weight files')
    p.add_argument('--pre', default='none,clahe', help='comma-separated input variants averaged per scale: none, clahe, gauss')
    p.add_argument('--no-tta', action='store_true', help='disable test-time augmentation (not the frozen setting)')
    args = p.parse_args()
    # Mac copy: the only change from Adit's frozen predict.py is this device choice (adds Apple GPU / MPS)
    use_mps = os.environ.get('PSI_FORCE_CPU') != '1' and torch.backends.mps.is_available()
    dev = torch.device('cuda' if torch.cuda.is_available() else 'mps' if use_mps else 'cpu')
    nets = [models.CellposeModel(gpu=dev.type != 'cpu', device=dev, pretrained_model=m, use_bfloat16=False)
            for m in args.models.split(',')]
    preds, native = {}, None
    for f in (2, 3, 4, 6):
        img, native = block_mean(args.polyt, f)
        preds[f] = predict_scale(nets, [preprocess(img, f, v) for v in args.pre.split(',')], dev, tta=not args.no_tta)
    p2 = preds[2]
    merged = merge(*(to_grid(preds[f], p2.shape) for f in (3, 6, 4)), p2)
    full = np.zeros(native, np.uint32)
    up = np.repeat(np.repeat(merged.astype(np.uint32), 2, axis=0), 2, axis=1)
    full[:up.shape[0], :up.shape[1]] = up
    tifffile.imwrite(args.out, full, compression='zlib')
    print(f'{args.out}: {len(np.unique(merged)) - 1} cells, shape {full.shape}')


if __name__ == '__main__':
    main()
