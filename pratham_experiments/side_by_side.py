"""Side-by-side visual check: real TRAIN crop vs old renderer (v4) vs calibrated renderer (v5) on the SAME mask.

python side_by_side.py --crops crops_callus_ds3/train --out figs/sprint/side_by_side

One PNG per real crop. Top block: full crop; bottom block: a 256 px window (Cellpose's training patch size) centred
on the densest labelled region. Rows: real / v4 / v5; columns: DAPI, PolyT, composite (DAPI magenta, PolyT
green), composite + mask outlines (yellow). Each channel is scaled to its own 1st-99.5th percentile, as Cellpose
normalises it. TRAIN crops only (the renderers' guards refuse anything else).
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

import render as v4
import render_cal as v5

F32 = np.float32


def _n(x):
    lo, hi = np.percentile(x[::2, ::2], [1, 99.5])
    return np.clip((x.astype(F32) - lo) / max(float(hi - lo), 1e-6), 0, 1)


def panels(img, mask):
    d, p = _n(img[0]), _n(img[1])
    comp = np.stack([d, p, d], -1)
    ov = comp.copy()
    ov[find_boundaries(mask, mode="inner")] = [1, 1, 0]
    return [d, p, comp, ov]


def window(mask, size=256):
    """Top-left corner of the size x size window with the most labelled pixels."""
    H, W = mask.shape
    if H <= size or W <= size:
        return 0, 0
    dens = ndi.uniform_filter((mask > 0).astype(F32), size)
    h2 = size // 2
    sub = dens[h2:H - h2, h2:W - h2]
    y, x = np.unravel_index(np.argmax(sub), sub.shape)
    return int(y), int(x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", default="crops_callus_ds3/train")
    ap.add_argument("--out", default="figs/sprint/side_by_side")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from guard import Split, find_split
    v4.check_train_only(a.crops, Split(find_split(a.crops)), "crops")
    cal4, cal5 = v4.calibrate(a.crops), v5.calibrate(a.crops)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = ["DAPI", "PolyT", "composite", "composite + mask"]
    for k, m in enumerate(sorted(Path(a.crops).glob("*_img_masks.tif"))):
        rng = np.random.default_rng([a.seed, k])
        mask = tifffile.imread(m)
        real = tifffile.imread(str(m).replace("_img_masks.tif", "_img.tif"))
        old, _ = v4.render(mask, rng, cal4)
        new, p5 = v5.render_cal(mask, rng, cal5)
        y, x = window(mask)
        rows = [("REAL", real), ("OLD v4", old), ("NEW v5 calibrated", new)]
        fig, ax = plt.subplots(6, 4, figsize=(16, 24))
        for r, (lab, im) in enumerate(rows):
            full = panels(im, mask)
            zoom = panels(im[:, y:y + 256, x:x + 256], mask[y:y + 256, x:x + 256])
            for c in range(4):
                ax[r, c].imshow(full[c], cmap="gray" if full[c].ndim == 2 else None)
                ax[r + 3, c].imshow(zoom[c], cmap="gray" if zoom[c].ndim == 2 else None, interpolation="nearest")
                if c == 0:
                    ax[r, c].set_ylabel(f"{lab}\nfull crop", fontsize=13)
                    ax[r + 3, c].set_ylabel(f"{lab}\n256 px patch", fontsize=13)
            if r == 0:
                for c in range(4):
                    ax[0, c].set_title(cols[c], fontsize=14)
            ax[r, 3].add_patch(plt.Rectangle((x, y), 256, 256, fill=False, ec="cyan", lw=1.5))
        for a_ in ax.ravel():
            a_.set_xticks([]); a_.set_yticks([])
        name = m.name.replace("_img_masks.tif", "")
        fig.suptitle(f"{name}: real vs old v4 vs new v5 on the SAME mask   (v5 reference crop {p5['ref']}; "
                     f"cyan box = zoomed 256 px patch)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(out / f"{k:02d}_{name}.png", dpi=55)
        plt.close(fig)
        print(f"-> {out}/{k:02d}_{name}.png", flush=True)


if __name__ == "__main__":
    main()
