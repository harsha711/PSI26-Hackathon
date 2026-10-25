"""Audit a synthetic dataset against real tiles, measured the same way.

Run:  .venv/bin/python -m psi.analyze outputs/synth/v1
Prints sanity checks + a real-vs-synthetic statistics table, writes a contact sheet.
"""
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu

from . import io, measure, viz


def tile_stats(polyt, dapi, mask):
    """Per-tile statistics, all on percentile-normalized images (as Cellpose sees them)."""
    P, D = io.normalize(polyt), io.normalize(dapi)
    labels = np.unique(mask)
    labels = labels[labels > 0]
    if len(labels) < 2:
        return None
    area = np.bincount(mask.ravel())[labels]
    eqd = np.sqrt(4 * area / np.pi)
    d = measure.wall_distance(mask)
    inside = mask > 0
    mp = ndi.mean(P, mask, labels)
    # PolyT wall profile in larger cells: value at wall vs 10 px inside
    big = np.isin(mask, labels[eqd > 45])
    w0 = P[big & (d <= 1)].mean() if (big & (d <= 1)).any() else np.nan
    w10 = P[big & (d >= 9) & (d <= 11)].mean() if (big & (d >= 9) & (d <= 11)).any() else np.nan
    # DAPI nucleus blobs (same rule as measure.nuclei)
    t = threshold_otsu(D[inside]) if inside.sum() > 10 else 1
    lab, _ = ndi.label((D > t) & inside)
    sz = np.bincount(lab.ravel())[1:]
    keep = np.nonzero(sz >= measure.MIN_NUC_FULLRES / io.F ** 2)[0] + 1
    hosts = np.unique(mask[np.isin(lab, keep)]) if len(keep) else np.array([0])
    nuc_frac = (len(hosts[hosts > 0]) / len(labels))
    # edge contrast: how strongly are boundaries marked in PolyT? (wall ring / cell interior)
    edge_contrast = P[inside & (d <= 1)].mean() / max(P[inside & (d >= 3)].mean(), 1e-6) if (inside & (d >= 3)).any() else np.nan
    return dict(n_cells=len(labels), eqd_med=float(np.median(eqd)), fg=float(inside.mean()),
                cell_cv=float(mp.std() / (mp.mean() + 1e-9)), wall_over_in10=float(w0 / w10) if w10 else np.nan,
                nuc_frac=nuc_frac, edge_contrast=float(edge_contrast),
                dapi_polyt_corr=float(np.corrcoef(P[inside], D[inside])[0, 1]),
                bg_zero_frac=float((polyt <= 0).mean()), sat_frac=float((P >= 1).mean()))


def real_tiles(organ, n, k, rng, size=256):
    d, p, m = viz.load_real_working(organ, n)
    out = []
    H, W = m.shape
    while len(out) < k:
        y, x = rng.integers(0, H - size), rng.integers(0, W - size)
        mm = m[y:y + size, x:x + size]
        if (mm > 0).mean() < 0.5 or len(np.unique(mm)) - 1 < 5:
            continue
        out.append((p[y:y + size, x:x + size], d[y:y + size, x:x + size], mm))
    return out


def summarize(rows):
    keys = rows[0].keys()
    return {k: np.nanpercentile([r[k] for r in rows], [10, 50, 90]) for k in keys}


def contact_sheet(files, path, n=48, cols=8):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2.2, rows * 2.2))
    for ax, f in zip(axes.ravel(), files[:n]):
        im = tifffile.imread(f)
        P, D = viz.disp(im[..., 0]), viz.disp(im[..., 1])
        ax.imshow(np.dstack([D, P, D]))
        meta = json.loads(Path(f.replace("_img.tif", ".json")).read_text())
        p = meta.get("params")      # absent for tiles painted by the learned painter (D2)
        ax.set_title(f"{'W ' if p['wild'] else ''}{'raw' if p['raw_regime'] else 'bgsub'} t={p['rim_t']:.0f}" if p
                     else meta.get("painter", ""), fontsize=7)
    for ax in axes.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(path, dpi=70)
    plt.close(fig)


def main(ds):
    rng = np.random.default_rng(0)
    files = sorted(glob.glob(f"{ds}/*_img.tif"))
    # --- sanity ---
    bad, syn = [], []
    for f in files:
        im = tifffile.imread(f)
        m = tifffile.imread(f.replace("_img.tif", "_img_masks.tif"))
        if not np.isfinite(im).all() or im[..., 0].std() == 0 or im[..., 1].std() == 0:
            bad.append(f)
            continue
        s = tile_stats(im[..., 0], im[..., 1], m)
        if s:
            syn.append(s)
    params = [json.loads(Path(f.replace("_img.tif", ".json")).read_text()).get("params", {}) for f in files]
    print(f"tiles={len(files)} broken={len(bad)} wild={np.mean([p.get('wild', 0) for p in params]):.2f} "
          f"raw_regime={np.mean([p.get('raw_regime', 0) for p in params]):.2f} "
          f"unique_sections={len({json.loads(Path(f.replace('_img.tif', '.json')).read_text())['index'] for f in files})}")
    # --- real reference, measured identically ---
    real = {n: [s for s in (tile_stats(*t) for t in real_tiles("callus", n, 150, rng)) if s] for n in (9, 1)}
    S, R9, R1 = summarize(syn), summarize(real[9]), summarize(real[1])
    print(f"\n{'statistic (p10 / median / p90)':<22}{'SYNTH':>26}{'REAL callus_9':>26}{'REAL callus_1':>26}")
    fmt = lambda a: " / ".join(f"{x:6.2f}" for x in a)
    for k in S:
        print(f"{k:<22}{fmt(S[k]):>26}{fmt(R9[k]):>26}{fmt(R1[k]):>26}")
    sheet = Path(os.environ.get("PSI_OUT", "outputs")) / "samples" / f"{Path(ds).name}_contact_sheet.png"
    sheet.parent.mkdir(parents=True, exist_ok=True)
    contact_sheet(list(rng.permutation(files)), str(sheet))
    print(f"\ncontact sheet → {sheet}")


if __name__ == "__main__":
    main(sys.argv[1])
