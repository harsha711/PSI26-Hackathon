"""Overlay ground-truth (green) and predicted (magenta) cell outlines on a real crop.

usage (on the VM, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/overlay_preds.py --sample 9 --channels polyt --box 4500,4500,2400 \
      --pred 'stock 2x=baseline/preds/callus_9_polyt_f2.tif:2' --pred 'stock 6x=baseline/preds/callus_9_polyt_f6.tif:6' \
      --out figs/overlay_callus9.png
--box is Y,X,SIZE in native pixels; panels are shown at --display px.
"""
import argparse
import os
import sys

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--sample', type=int, required=True)
p.add_argument('--channels', default='polyt', choices=['polyt', 'dapi'])
p.add_argument('--box', required=True)
p.add_argument('--pred', action='append', default=[], help="'label=path:factor' (repeatable)")
p.add_argument('--display', type=int, default=800)
p.add_argument('--out', required=True)
args = p.parse_args()

y0, x0, S = (int(v) for v in args.box.split(','))
step = max(S // args.display, 1)
D = S // step


def outline(lab):
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:] |= lab[1:] != lab[:-1]
    return b & ((lab > 0) | np.roll(lab > 0, 1, axis=0) | np.roll(lab > 0, 1, axis=1))


img = tifffile.memmap(f'{evalkit.ROOT}/images/callus_{args.sample}_{args.channels}.tif', mode='r')
crop = np.asarray(img[y0:y0 + D * step, x0:x0 + D * step], dtype=np.float32)
crop = crop.reshape(D, step, D, step).mean(axis=(1, 3))
lo, hi = np.percentile(crop, [1, 99.5])
gray = (np.clip((crop - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
gt = np.asarray(evalkit.mask_memmap(args.sample)[y0 + step // 2:y0 + D * step:step, x0 + step // 2:x0 + D * step:step])
gt_line = outline(gt)


def panel(title, pred_line=None):
    rgb = np.repeat(gray[..., None], 3, axis=2).copy()
    rgb[gt_line] = (60, 220, 60) if pred_line is None else (40, 140, 40)
    if pred_line is not None:
        rgb[pred_line] = (255, 60, 255)
    cv2.putText(rgb, title, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 0), 2)
    return rgb


panels = [panel('ground truth')]
for spec in args.pred:
    label, _, rest = spec.partition('=')
    path, _, f = rest.rpartition(':')
    f = int(f)
    pr = tifffile.imread(path)
    # nearest sample of the prediction at the display grid (native coords -> 1/f grid)
    ys = (y0 + step // 2 + np.arange(D) * step) // f
    xs = (x0 + step // 2 + np.arange(D) * step) // f
    sub = pr[np.clip(ys, 0, pr.shape[0] - 1)][:, np.clip(xs, 0, pr.shape[1] - 1)]
    panels.append(panel(label, outline(sub)))
sep = np.full((D, 6, 3), 255, np.uint8)
row = [panels[0]]
for pnl in panels[1:]:
    row += [sep, pnl]
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
cv2.imwrite(args.out, cv2.cvtColor(np.concatenate(row, axis=1), cv2.COLOR_RGB2BGR))
print('wrote', args.out, 'panel size', D)
