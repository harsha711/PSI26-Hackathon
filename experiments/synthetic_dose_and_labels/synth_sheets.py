"""Contact sheets for synthetic (or real) image/mask folders, for looking before training.

python synth_sheets.py --set cal_c934=synth/cal_c934 --out figs/sheets [--metrics preds_realism/stock_cal_c934]
python synth_sheets.py --compare real=crops_callus_ds3/train old=synth/mesh_plant_ds3 new=synth/cal_c934 \
    --out figs/sheets --n 8

--set: three sheets per folder, each tile = DAPI | PolyT | composite (DAPI magenta, PolyT green) with the mask
outlines in yellow: <name>_random.png (random images), <name>_representative.png and <name>_hard.png (images
whose stock-Cellpose AP@0.5 is nearest the set median / lowest; needs --metrics = an evaluate.py prediction
folder with metrics_per_crop.csv; without it, hard = most haze/hardest render settings). Also writes a few
full-resolution single panels (<name>_full_k.png).
--compare: one row per set, N random images each (real vs old vs new renderer at a glance).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import tifffile

F32 = np.float32


def _n(x):
    lo, hi = np.percentile(x[::2, ::2], [1, 99.5])
    return np.clip((x.astype(F32) - lo) / max(float(hi - lo), 1e-6), 0, 1)


def _outline(mask):
    from skimage.segmentation import find_boundaries
    return find_boundaries(mask, mode="inner")


def tile(img, mask, size=256, outlines=True):
    """(H, 3*size, 3) RGB tile: DAPI | PolyT | composite (+ outlines)."""
    from skimage.transform import resize
    d, p = _n(img[0]), _n(img[1])
    comp = np.stack([d, p, d], -1)
    if outlines:
        ol = _outline(mask)
        comp[ol] = [1, 1, 0]
    s = size / max(d.shape)
    shp = (max(1, int(d.shape[0] * s)), max(1, int(d.shape[1] * s)))
    parts = [np.repeat(resize(d, shp, anti_aliasing=True)[..., None], 3, -1),
             np.repeat(resize(p, shp, anti_aliasing=True)[..., None], 3, -1),
             resize(comp, shp + (3,), order=0 if outlines else 1)]
    out = np.zeros((size, 3 * size + 8, 3), F32)
    for k, q in enumerate(parts):
        out[:shp[0], k * (size + 4):k * (size + 4) + shp[1]] = q
    return out


def sheet(items, path, title, cols=2, size=256):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = int(np.ceil(len(items) / cols))
    fig, ax = plt.subplots(rows, cols, figsize=(cols * 9.5, rows * 3.3))
    ax = np.atleast_1d(ax).ravel()
    for a in ax:
        a.axis("off")
    for a, (label, img, mask) in zip(ax, items):
        a.imshow(tile(img, mask, size))
        a.set_title(label, fontsize=9)
    fig.suptitle(title + "   (each tile: DAPI | PolyT | composite + mask outlines)", fontsize=12)
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=60)
    plt.close(fig)
    print(f"-> {path}")


def full_panel(img, mask, path, label):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(22, 5.8))
    d, p = _n(img[0]), _n(img[1])
    comp = np.stack([d, p, d], -1)
    ov = comp.copy()
    ov[_outline(mask)] = [1, 1, 0]
    for a, im, t in zip(ax, [d, p, comp, ov], ["DAPI", "PolyT", "composite", "composite + mask"]):
        a.imshow(im, cmap="gray" if im.ndim == 2 else None)
        a.set_title(t)
        a.axis("off")
    fig.suptitle(label)
    fig.tight_layout()
    fig.savefig(path, dpi=55)
    plt.close(fig)


def pairs(folder):
    fs = sorted(Path(folder).glob("*_img.tif"))
    return [(f, f.with_name(f.name.replace("_img.tif", "_img_masks.tif"))) for f in fs
            if f.with_name(f.name.replace("_img.tif", "_img_masks.tif")).exists()]


def load(f, m):
    return tifffile.imread(f), tifffile.imread(m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default=None, help="name=folder")
    ap.add_argument("--compare", nargs="*", default=None, help="name=folder ...")
    ap.add_argument("--metrics", default=None, help="evaluate.py prediction folder (metrics_per_crop.csv)")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out)
    if a.set:
        name, folder = a.set.split("=", 1)
        ps = pairs(folder)
        pick = [ps[i] for i in rng.choice(len(ps), min(a.n, len(ps)), replace=False)]
        sheet([(f.name.replace("_img.tif", ""), *load(f, m)) for f, m in pick], out / f"{name}_random.png",
              f"{name}: {len(pick)} random of {len(ps)}")
        score = None
        if a.metrics and (Path(a.metrics) / "metrics_per_crop.csv").exists():
            import pandas as pd
            d = pd.read_csv(Path(a.metrics) / "metrics_per_crop.csv")
            col = next(c for c in ("AP@0.5", "ap50", "AP50") if c in d.columns)
            score = dict(zip(d["crop"], d[col]))
            what = "stock cpsam_v2 AP@0.5"
        elif (Path(folder) / "render_params.json").exists():
            prm = {r["crop"]: r for r in json.load(open(Path(folder) / "render_params.json"))}
            score = {k: -(r.get("haze", 0) + r.get("blur", 0) / 3) for k, r in prm.items()}
            what = "-(haze + blur/3) render setting"
        if score:
            keyed = [(score[f.name.replace("_img.tif", "")], f, m) for f, m in ps if f.name.replace("_img.tif", "") in score]
            keyed.sort(key=lambda t: t[0])
            k = min(a.n // 2, len(keyed))
            med = np.median([t[0] for t in keyed])
            rep = sorted(keyed, key=lambda t: abs(t[0] - med))[:k]
            sheet([(f"{f.name.replace('_img.tif', '')}  {what} {s:.2f}", *load(f, m)) for s, f, m in rep],
                  out / f"{name}_representative.png", f"{name}: representative ({what} nearest the median {med:.2f})")
            sheet([(f"{f.name.replace('_img.tif', '')}  {what} {s:.2f}", *load(f, m)) for s, f, m in keyed[:k]],
                  out / f"{name}_hard.png", f"{name}: hardest ({what} lowest)")
        for j, (f, m) in enumerate(pick[:3]):
            full_panel(*load(f, m), out / f"{name}_full_{j}.png", f"{name} {f.name}")
    if a.compare:
        rows = []
        for spec in a.compare:
            name, folder = spec.split("=", 1)
            ps = pairs(folder)
            for i in rng.choice(len(ps), min(a.n, len(ps)), replace=False):
                f, m = ps[i]
                rows.append((f"{name}: {f.name.replace('_img.tif', '')}", *load(f, m)))
        sheet(rows, out / ("compare_" + "_".join(s.split("=")[0] for s in a.compare) + ".png"),
              "real vs synthetic: " + " / ".join(s.split("=")[0] for s in a.compare), cols=2)


if __name__ == "__main__":
    main()
