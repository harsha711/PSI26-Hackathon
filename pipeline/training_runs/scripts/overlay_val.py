"""Validation overlays for slides: manual mask vs stock vs fine-tuned predictions on the same crop (3x scale).

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/overlay_val.py
Fine-tuned predictions are read from runs/<arm>/preds; stock predictions are computed once and cached.
"""
import os
import sys

import matplotlib
import numpy as np
import tifffile

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402

F, S = 3, 700
ARMS = [('stock', 'stock Cellpose'), ('h100_ours_synth_only_polyt', 'ours: synthetic only'),
        ('real_only_polyt', 'real only'), ('h100_ours_synth_plus_real_polyt', 'ours: synthetic + real')]


def pred(arm, n):
    if arm == 'stock':
        path = f'runs/stock_h100/preds/stock_callus_{n}_polyt_f{F}.tif'
        if not os.path.exists(path):
            from cellpose import models
            os.makedirs(os.path.dirname(path), exist_ok=True)
            m = models.CellposeModel(gpu=True, use_bfloat16=False).eval(evalkit.load_image(n, 'polyt', F), diameter=None)[0]
            tifffile.imwrite(path, m.astype(np.uint32), compression='zlib')
        return tifffile.imread(path)
    return tifffile.imread(f'runs/{arm}/preds/{arm}_callus_{n}_polyt_f{F}.tif')


def outline(img, mask, color):
    lo, hi = np.percentile(img, [1, 99.5])
    g = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1)
    rgb = np.dstack([g] * 3)
    rgb[find_boundaries(mask, mode='inner')] = color
    return rgb


samples = [1, 2]
fig, axes = plt.subplots(len(samples), len(ARMS) + 1, figsize=(4.2 * (len(ARMS) + 1), 4.4 * len(samples)))
for row, n in zip(axes, samples):
    img, gt = evalkit.load_image(n, 'polyt', F), evalkit.load_mask(n, F)
    dens = ndi.uniform_filter((gt > 0).astype(np.float32), S)
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    y0, x0 = min(max(cy - S // 2, 0), gt.shape[0] - S), min(max(cx - S // 2, 0), gt.shape[1] - S)
    sl = (slice(y0, y0 + S), slice(x0, x0 + S))
    row[0].imshow(outline(img[sl], gt[sl], (1, 0, 1)))
    row[0].set_title(f'callus_{n} (val): manual mask', fontsize=10)
    for ax, (arm, label) in zip(row[1:], ARMS):
        p = pred(arm, n)
        ax.imshow(outline(img[sl], p[sl], (0, 1, 1)))
        ax.set_title(f'{label}: {len(np.unique(p[sl])) - 1} cells', fontsize=10)
for ax in axes.ravel():
    ax.axis('off')
plt.tight_layout()
os.makedirs('figs', exist_ok=True)
plt.savefig('figs/overlay_val_h100.png', dpi=70)
print('wrote figs/overlay_val_h100.png')
