"""Presentation figures.

  python scripts/figures.py montage                    # synthetic training tiles by source
  python scripts/figures.py overlay A_stock B_synth_only C_synth_plus_real
                                                       # test-image predictions vs manual mask
"""
import csv, sys
from pathlib import Path

import matplotlib
import numpy as np
import tifffile

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from skimage.segmentation import find_boundaries

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, annotated_envelope, load_mask, model_input, normalize, restrict_to_envelope

W = Path("/ephemeral/work")


def outline(img, mask, color):
    rgb = np.dstack([img] * 3) if img.ndim == 2 else img.copy()
    rgb[find_boundaries(mask, mode="inner")] = color
    return rgb


def montage():
    rows = list(csv.DictReader(open(W / "datasets/synth_calibrated/manifest.csv")))
    rng = np.random.default_rng(1)
    groups = [("callus polyt, 3D section", lambda r: r["channel"] == "polyt" and not r["mask_source"].startswith("real")),
              ("callus polyt, real train mask", lambda r: r["channel"] == "polyt" and r["mask_source"].startswith("real")),
              ("callus dapi", lambda r: r["channel"] == "dapi" and r["preset"] == "callus"),
              ("im dapi, 3D section", lambda r: r["preset"] == "im" and not r["mask_source"].startswith("real")),
              ("nodule", lambda r: r["preset"] == "nodule")]
    fig, axes = plt.subplots(len(groups), 5, figsize=(20, 4.2 * len(groups)))
    for row, (title, keep) in zip(axes, groups):
        pick = [r for r in rows if keep(r)]
        for ax, r in zip(row, [pick[i] for i in rng.choice(len(pick), 5, replace=False)]):
            img = normalize(tifffile.imread(W / f"datasets/synth_calibrated/{r['name']}.tif").astype(np.float32))
            ax.imshow(img, cmap="gray")
            ax.set_title(f"{title}\n{r['mask_source'][:38]}", fontsize=8)
            ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/synthetic_montage.png", dpi=60)


def overlay(tags):
    from cellpose import models

    cases = [("callus", "callus_3", "polyt"), ("callus", "callus_11", "polyt"), ("im", "im_8", "dapi")]
    S = 600
    fig, axes = plt.subplots(len(cases), len(tags) + 1, figsize=(5 * (len(tags) + 1), 5 * len(cases)))
    for c, (organ, s, ch) in enumerate(cases):
        f = SPLITS[organ]["factor"]
        gt = load_mask(organ, s, f)
        x = model_input(organ, s, [ch], f)
        ys, xs = np.nonzero(gt)
        cy, cx = int(np.median(ys)), int(np.median(xs))
        sl = (slice(max(cy - S // 2, 0), cy + S // 2), slice(max(cx - S // 2, 0), cx + S // 2))
        axes[c, 0].imshow(outline(x[sl], gt[sl], (1, 0, 1)))
        axes[c, 0].set_title(f"{s} {ch}: manual mask")
        for k, tag in enumerate(tags, start=1):
            model = models.CellposeModel(gpu=True, pretrained_model="cpsam" if tag == "A_stock" else str(W / "models" / tag))
            pred = restrict_to_envelope(model.eval(x, diameter=None, batch_size=64)[0], annotated_envelope(gt))
            axes[c, k].imshow(outline(x[sl], pred[sl], (0, 1, 1)))
            axes[c, k].set_title(f"{tag}: {len(np.unique(pred[sl])) - 1} cells")
    for ax in axes.ravel():
        ax.axis("off")
    plt.tight_layout()
    plt.savefig("results/prediction_overlays.png", dpi=60)


if __name__ == "__main__":
    montage() if sys.argv[1] == "montage" else overlay(sys.argv[2:])
