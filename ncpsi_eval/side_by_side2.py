"""More side-by-side figures for visual verification and slides.

python side_by_side2.py --out figs/sprint/side_by_side2

A) variants/<k>_<crop>.png: one real TRAIN crop and every renderer variant on its SAME mask:
   real | old v4 | v5 calibrated (all 3 specimens) | v5 hard-case | v5 failure-targeted (LOSO weights) |
   v5 calibrated on this crop's own specimen only. Columns: full crop, full crop + mask, 256 px patch
   (composite, DAPI, PolyT). 2 crops per train specimen.
B) val_predictions/callus_<n>_w<k>.png: VAL callus 1 and 2 (the team's val; evaluation only), 3 dense windows
   each at the 3x scale: image | hand-drawn ground truth | real-only model | real + 10% synthetic model.
   Predicted outlines green = matched to a ground-truth cell at IoU >= 0.5, red = no match (false positive);
   counts are for the window. Single 3x pass (the saved per-factor predictions), seed 0 of each model.
"""
import argparse
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

F32 = np.float32


def _n(x):
    lo, hi = np.percentile(x[::2, ::2], [1, 99.5])
    return np.clip((x.astype(F32) - lo) / max(float(hi - lo), 1e-6), 0, 1)


def comp(d, p):
    d, p = _n(d), _n(p)
    return np.stack([d, p, d], -1)


def outline(rgb, lab, color):
    out = rgb.copy()
    out[find_boundaries(lab, mode="inner")] = color
    return out


def densest(mask, size, k=1, step=64):
    H, W = mask.shape
    if H <= size or W <= size:
        return [(0, 0)]
    dens = ndi.uniform_filter((mask > 0).astype(F32), size)
    h2 = size // 2
    cand = sorted(((dens[y + h2, x + h2], y, x) for y in range(0, H - size, step) for x in range(0, W - size, step)),
                  reverse=True)
    picked = []
    for _, y, x in cand:
        if all(abs(y - a) >= size or abs(x - b) >= size for a, b in picked):
            picked.append((y, x))
        if len(picked) == k:
            break
    return picked


def variants(out, plt):
    import render as v4
    import render_cal as v5
    import pandas as pd
    crops = "crops_callus_ds3/train"
    cal4, cal5 = v4.calibrate(crops), v5.calibrate(crops)
    w = pd.read_csv("runs_realism/loso_weights.csv")
    calt = v5.calibrate(crops, {(r.crop, int(r.label)): float(r.weight) for r in w.itertuples()})
    own = {s: v5.calibrate(f"crops_sub/c{s}") for s in (3, 4, 9)}
    files = sorted(Path(crops).glob("*_img_masks.tif"))
    pick = []
    for s in ("callus_3", "callus_4", "callus_9"):
        fs = [f for f in files if f.name.startswith(s + "_")]
        pick += [fs[0], fs[len(fs) // 2]]
    rows_lab = ["REAL (hand-labelled)", "OLD v4", "v5 calibrated\n(all 3 specimens)", "v5 hard-case",
                "v5 failure-targeted", "v5 calibrated on\nown specimen only"]
    cols = ["full crop", "full crop + mask", "256 px patch", "patch DAPI", "patch PolyT"]
    (out / "variants").mkdir(parents=True, exist_ok=True)
    for k, m in enumerate(pick):
        mask = tifffile.imread(m)
        real = tifffile.imread(str(m).replace("_img_masks.tif", "_img.tif"))
        spec = int(m.name.split("_")[1])
        rng = lambda j: np.random.default_rng([29, k, j])
        ims = [real, v4.render(mask, rng(1), cal4)[0], v5.render_cal(mask, rng(2), cal5)[0],
               v5.render_cal(mask, rng(3), cal5, hard=1.0)[0], v5.render_cal(mask, rng(4), calt)[0],
               v5.render_cal(mask, rng(5), own[spec])[0]]
        (y, x), = densest(mask, 256)
        fig, ax = plt.subplots(6, 5, figsize=(17, 21))
        for r, im in enumerate(ims):
            c = comp(im[0], im[1])
            panels = [c, outline(c, mask, [1, 1, 0]), outline(c[y:y + 256, x:x + 256], mask[y:y + 256, x:x + 256], [1, 1, 0]),
                      _n(im[0, y:y + 256, x:x + 256]), _n(im[1, y:y + 256, x:x + 256])]
            for j, p in enumerate(panels):
                ax[r, j].imshow(p, cmap="gray" if p.ndim == 2 else None, interpolation="nearest" if j >= 2 else None)
                ax[r, j].set_xticks([]); ax[r, j].set_yticks([])
                if r == 0:
                    ax[r, j].set_title(cols[j], fontsize=14)
            ax[r, 0].set_ylabel(rows_lab[r], fontsize=13, color="#eb6834" if r >= 2 else "#0b0b0b")
            ax[r, 1].add_patch(plt.Rectangle((x, y), 256, 256, fill=False, ec="cyan", lw=1.5))
        name = m.name.replace("_img_masks.tif", "")
        fig.suptitle(f"{name}: every renderer on the SAME hand-drawn mask (composite: DAPI magenta, PolyT green; "
                     f"yellow = mask; cyan box = 256 px patch)", fontsize=13)
        fig.tight_layout(rect=(0, 0, 1, 0.985))
        fig.savefig(out / "variants" / f"{k:02d}_{name}.png", dpi=55)
        plt.close(fig)
        print(f"-> variants/{k:02d}_{name}.png", flush=True)


def val_predictions(out, plt):
    import evalkit
    from seg_metrics import iou_from_overlap, match, overlap_matrix, relabel
    models = [("real-only (100 ep, seed 0)", "fr_real_e100_s0"), ("real + 10% synthetic (seed 0)", "sp_cal10_c934_s0")]
    (out / "val_predictions").mkdir(parents=True, exist_ok=True)
    for n in (1, 2):
        img = np.asarray(evalkit.load_image(n, "dapi+polyt", 3))
        gt = np.asarray(evalkit.load_mask(n, 3))
        preds = [tifffile.imread(f"runs_team/{t}/preds/callus_{n}_f3.tif") for _, t in models]
        H = min([img.shape[0], gt.shape[0]] + [p.shape[0] for p in preds])
        W = min([img.shape[1], gt.shape[1]] + [p.shape[1] for p in preds])
        for k, (y, x) in enumerate(densest(gt[:H, :W], 768, k=3, step=128)):
            sl = (slice(y, y + 768), slice(x, x + 768))
            c = comp(img[sl][..., 0], img[sl][..., 1])
            g = relabel(gt[sl])
            panels = [(c, "image (DAPI magenta, PolyT green)"), (outline(c, g, [1, 1, 0]), f"ground truth ({g.max()} cells)")]
            for (lab, _), p in zip(models, preds):
                pr = relabel(p[sl])
                ov = overlap_matrix(g, pr)
                gi, pi = match(iou_from_overlap(ov), 0.5)
                ok = np.zeros(pr.max() + 1, bool)
                ok[pi + 1] = True
                b = find_boundaries(pr, mode="inner")
                im = c.copy()
                im[b & ok[pr]] = [0.1, 0.9, 0.2]
                im[b & ~ok[pr] & (pr > 0)] = [1.0, 0.15, 0.15]
                tp, fp, fn = len(gi), int(pr.max()) - len(gi), int(g.max()) - len(gi)
                panels.append((im, f"{lab}\nTP {tp}  FP {fp}  FN {fn}  window AP {tp / max(tp + fp + fn, 1):.2f}"))
            fig, ax = plt.subplots(1, 4, figsize=(24, 6.8))
            for a, (p, t) in zip(ax, panels):
                a.imshow(p)
                a.set_title(t, fontsize=13)
                a.axis("off")
            fig.suptitle(f"VAL callus {n}, window {k + 1} (3x scale, 768 px): green = correct cell (IoU >= 0.5), "
                         f"red = false positive; strict team evalkit counts", fontsize=13)
            fig.tight_layout(rect=(0, 0, 1, 0.94))
            fig.savefig(out / "val_predictions" / f"callus_{n}_w{k + 1}.png", dpi=60)
            plt.close(fig)
            print(f"-> val_predictions/callus_{n}_w{k + 1}.png", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figs/sprint/side_by_side2")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (val_predictions, variants):
        try:
            f(out, plt)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"FAILED {f.__name__}: {e!r}", flush=True)


if __name__ == "__main__":
    main()
