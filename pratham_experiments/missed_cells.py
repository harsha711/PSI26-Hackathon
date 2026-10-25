"""Look at the ground-truth cells two models both miss (VAL only): overlays by size + what they share.

python missed_cells.py --a mesh_real_only_niter1000:ms_2_3 --b ts1_two_stage_s2:two_pass_3_6 --samples 1,2

Groups per GT cell at IoU 0.5 (same matching as ensemble_check.py): both / only_a / only_b / neither.
Per cell (native resolution, intensities scaled per sample to its 1st-99th percentile, from the f3 cache):
  area, equivalent diameter, eccentricity, solidity; mean DAPI / PolyT inside; wall contrast per stain =
  mean of a 3 px band straddling the cell border minus mean of the interior (> max(4, 0.25 r) px from
  the border); interior texture (std / mean); touching GT neighbours.
  Miss type per model (cells it misses): none (< 25% covered by its predictions), merged (best prediction
  covers >= 50% of the cell and is > 1.8x its area), split (>= 2 predictions each cover >= 20%), partial.
Writes <out>/features.csv, <out>/summary.md and contact sheets <figs>/<group>_<bin>_<k>.png (target cell
yellow, A's predictions cyan, B's red; image = DAPI magenta + PolyT green), plus 100 random
'both found' cells per bin as a reference.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi

import evalkit
from ensemble_check import bins_of, build, match

TILE, COLS, ROWS = 128, 10, 10


def norm_range(n, stain):
    x = evalkit.load_image(n, stain, 3)
    lo, hi = np.percentile(x[x > 0], [1, 99])
    return float(lo), float(hi)


def crop_pred(p, f, y0, y1, x0, x1):
    rows, cols = np.arange(y0, y1) // f, np.arange(x0, x1) // f
    return p[np.clip(rows, 0, p.shape[0] - 1)][:, np.clip(cols, 0, p.shape[1] - 1)]


def miss_type(cell, pcrop, area_p, lab_area):
    labs, cnt = np.unique(pcrop[cell], return_counts=True)
    keep = labs > 0
    labs, cnt = labs[keep], cnt[keep]
    cov = cnt.sum() / lab_area
    if cov < 0.25:
        return "none", cov
    if (cnt >= 0.2 * lab_area).sum() >= 2:
        return "split", cov
    b = labs[np.argmax(cnt)]
    if cnt.max() >= 0.5 * lab_area and area_p[b - 1] > 1.8 * lab_area:
        return "merged", cov
    return "partial", cov


def boundary(mask):
    return mask & ~ndi.binary_erosion(mask)


def render_tile(dapi, polyt, rng, cell, pa, pb):
    from skimage.transform import resize
    d = np.clip((dapi - rng[0][0]) / (rng[0][1] - rng[0][0]), 0, 1)
    p = np.clip((polyt - rng[1][0]) / (rng[1][1] - rng[1][0]), 0, 1)
    rgb = np.stack([d, p, d], -1)
    rgb = resize(rgb, (TILE, TILE), order=1, anti_aliasing=True)
    lab = lambda m: resize(m.astype(np.float32), (TILE, TILE), order=0) > 0.5
    for m, col in ((pb, (1, 0.2, 0.2)), (pa, (0, 1, 1))):
        r = resize(m.astype(np.float32), (TILE, TILE), order=0).astype(np.int64)
        e = (r != np.roll(r, 1, 0)) | (r != np.roll(r, 1, 1))
        rgb[e & (r > 0)] = col
    rgb[boundary(lab(cell))] = (1, 1, 0)
    return rgb


def sheets(tiles, labels, prefix, figdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = []
    per = COLS * ROWS
    for k in range(0, len(tiles), per):
        chunk, lab = tiles[k:k + per], labels[k:k + per]
        rows = -(-len(chunk) // COLS)
        mos = np.ones((rows * TILE, COLS * TILE, 3))
        for i, t in enumerate(chunk):
            r, c = divmod(i, COLS)
            mos[r * TILE:(r + 1) * TILE, c * TILE:(c + 1) * TILE] = t
        fig = plt.figure(figsize=(COLS * 1.6, rows * 1.6), dpi=100)
        ax = fig.add_axes([0, 0, 1, 1])
        ax.imshow(mos)
        ax.axis("off")
        for i, s in enumerate(lab):
            r, c = divmod(i, COLS)
            ax.text(c * TILE + 3, r * TILE + 11, s, color="white", fontsize=6,
                    bbox=dict(facecolor="black", alpha=0.5, pad=1, lw=0))
        path = Path(figdir) / f"{prefix}_{k // per + 1}.png"
        fig.savefig(path)
        plt.close(fig)
        out.append(str(path))
    return out


def md(df):
    try:
        return df.to_markdown()
    except ImportError:   # tabulate not installed
        return "```\n" + df.to_string() + "\n```"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="mesh_real_only_niter1000:ms_2_3")
    ap.add_argument("--b", default="ts1_two_stage_s2:two_pass_3_6")
    ap.add_argument("--samples", default="1,2")
    ap.add_argument("--root", default="runs_team")
    ap.add_argument("--out", default="runs_team/missed_cells")
    ap.add_argument("--figs", default="figs/missed_cells")
    ap.add_argument("--ref-per-bin", type=int, default=100)
    ap.add_argument("--split", default=None)
    a = ap.parse_args()
    from guard import LeakageError, Split, find_split
    from skimage.measure import regionprops
    sp = Split(a.split or find_split("."))
    samples = [int(s) for s in a.samples.split(",")]
    if any(sp.split_of(f"callus_{n}") != "val" for n in samples):
        raise LeakageError("missed_cells.py runs on VAL samples only")
    (ta, ma), (tb, mb) = a.a.split(":"), a.b.split(":")
    Path(a.out).mkdir(parents=True, exist_ok=True)
    Path(a.figs).mkdir(parents=True, exist_ok=True)
    rows, tiles = [], {}
    rng0 = np.random.default_rng(0)
    for n in samples:
        gt = evalkit.gt_native(n)
        pa, fa = build(a.root, ta, ma, n)
        pb, fb = build(a.root, tb, mb, n)
        ova, ovb = evalkit.overlap(gt, pa, fa), evalkit.overlap(gt, pb, fb)
        area_t, area_pa, mta, _ = match(ova, 0.5)
        _, area_pb, mtb, _ = match(ovb, 0.5)
        img = {s: tifffile.memmap(f"{evalkit.ROOT}/images/callus_{n}_{s}.tif", mode="r") for s in ("dapi", "polyt")}
        rng = [norm_range(n, "dapi"), norm_range(n, "polyt")]
        group = np.where(mta & mtb, "both", np.where(mta, "only_a", np.where(mtb, "only_b", "neither")))
        sizes = bins_of(area_t)
        props = {r.label: r for r in regionprops(gt)}
        H, W = gt.shape
        for lab, r in props.items():
            g = group[lab - 1]
            y0, x0, y1, x1 = r.bbox
            m = 8
            Y0, X0, Y1, X1 = max(0, y0 - m), max(0, x0 - m), min(H, y1 + m), min(W, x1 + m)
            gcrop = gt[Y0:Y1, X0:X1]
            cell = gcrop == lab
            din, dout = ndi.distance_transform_edt(cell), ndi.distance_transform_edt(~cell)
            req = np.sqrt(r.area / np.pi)
            interior = din > max(4.0, 0.25 * req)
            if interior.sum() < 10:
                interior = din > 1
            band = ((din > 0) & (din <= 3)) | ((dout > 0) & (dout <= 3))
            feat = {"sample": n, "label": lab, "group": g, "size": sizes[lab - 1], "area": int(r.area),
                    "eq_diam": round(2 * req, 1), "eccentricity": round(r.eccentricity, 3),
                    "solidity": round(r.solidity, 3),
                    "neighbours": int(len(np.setdiff1d(np.unique(gcrop[(dout > 0) & (dout <= 3)]), [0, lab])))}
            crops = {}
            for (s, (lo, hi)) in zip(("dapi", "polyt"), rng):
                c = np.asarray(img[s][Y0:Y1, X0:X1], dtype=np.float32)
                crops[s] = c
                z = (c - lo) / (hi - lo)
                feat[f"{s}_mean"] = round(float(z[cell].mean()), 3)
                feat[f"{s}_wall_contrast"] = round(float(z[band].mean() - z[interior].mean()), 3)
                feat[f"{s}_texture_cv"] = round(float(z[interior].std() / max(abs(z[interior].mean()), 1e-3)), 3)
            pca, pcb = crop_pred(pa, fa, Y0, Y1, X0, X1), crop_pred(pb, fb, Y0, Y1, X0, X1)
            if g in ("neither", "only_b"):
                feat["miss_a"], feat["cover_a"] = miss_type(cell, pca, area_pa, r.area)
            if g in ("neither", "only_a"):
                feat["miss_b"], feat["cover_b"] = miss_type(cell, pcb, area_pb, r.area)
            rows.append(feat)
            if g == "neither" or (g == "both" and rng0.random() < 0.35):
                # tile on a square crop around the cell (40% margin)
                cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
                h = int(max(y1 - y0, x1 - x0) * 0.7) + 10
                Ty0, Tx0, Ty1, Tx1 = max(0, cy - h), max(0, cx - h), min(H, cy + h), min(W, cx + h)
                t = render_tile(np.asarray(img["dapi"][Ty0:Ty1, Tx0:Tx1], np.float32),
                                np.asarray(img["polyt"][Ty0:Ty1, Tx0:Tx1], np.float32), rng,
                                gt[Ty0:Ty1, Tx0:Tx1] == lab, crop_pred(pa, fa, Ty0, Ty1, Tx0, Tx1),
                                crop_pred(pb, fb, Ty0, Ty1, Tx0, Tx1))
                tiles.setdefault((g, sizes[lab - 1]), []).append(
                    (r.area, t, f"c{n}#{lab} {feat.get('miss_a', '')}"))
        print(f"callus_{n}: {len(props)} cells, {int(((group == 'neither') & (area_t > 0)).sum())} missed by both", flush=True)

    df = pd.DataFrame(rows)
    df.to_csv(Path(a.out) / "features.csv", index=False)
    figs = []
    for (g, b), lst in sorted(tiles.items()):
        if g == "both":
            idx = np.random.default_rng(1).permutation(len(lst))[:a.ref_per_bin]
            lst = [lst[i] for i in idx]
        lst.sort(key=lambda x: x[0])
        figs += sheets([t for _, t, _ in lst], [s for _, _, s in lst], f"{'missed' if g == 'neither' else 'ref_found'}_{b}", a.figs)

    cols = ["area", "eq_diam", "eccentricity", "solidity", "neighbours", "dapi_mean", "polyt_mean",
            "dapi_wall_contrast", "polyt_wall_contrast", "dapi_texture_cv", "polyt_texture_cv"]
    with open(Path(a.out) / "summary.md", "w") as fh:
        fh.write(f"# Cells missed by both models (VAL {samples})\n\nA = {a.a}, B = {a.b}, IoU 0.5.\n\n")
        fh.write("## Counts\n\n" + md(pd.crosstab(df["size"], df["group"], margins=True)) + "\n\n")
        fh.write("## Medians by group and size\n\n")
        fh.write(md(df.groupby(["size", "group"])[cols].median().round(3)) + "\n\n")
        miss = df[df["group"] == "neither"]
        fh.write("## Miss type (model A's predictions) for cells both miss\n\n")
        fh.write(md(pd.crosstab(miss["size"], miss["miss_a"], margins=True)) + "\n\n")
        fh.write("## Miss type (model B's predictions) for cells both miss\n\n")
        fh.write(md(pd.crosstab(miss["size"], miss["miss_b"], margins=True)) + "\n\n")
        fh.write("## Contact sheets\n\n" + "\n".join(f"- `{f}`" for f in figs) + "\n")
    print(open(Path(a.out) / "summary.md").read())


if __name__ == "__main__":
    main()
