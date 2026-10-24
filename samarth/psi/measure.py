"""Measure real images: the statistics the synthetic generator must match.

Run:  .venv/bin/python -m psi.measure callus 9 callus 1
Writes outputs/measure/<organ>_<n>.json and a summary PNG per sample.
Everything is measured at the working scale (io.F) unless noted.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_otsu
from skimage.measure import regionprops_table
from skimage.segmentation import find_boundaries

from . import io

OUT = Path(os.environ.get("PSI_OUT", Path(__file__).resolve().parent.parent / "outputs")) / "measure"
K = 25                      # wall-distance profile length (working px)
QS = list(range(1, 100))    # percentiles stored for distribution matching
MIN_NUC_FULLRES = 300       # px; DAPI blobs smaller than this are not nuclei


def qlist(a):
    return [round(float(x), 4) for x in np.percentile(a, QS)]


def wall_distance(mask):
    """Distance (px) from each cell pixel to its cell's boundary; -1 outside."""
    edge = find_boundaries(mask, mode="inner") | (mask == 0)
    d = ndi.distance_transform_edt(~edge).astype(np.float32)
    d[mask == 0] = -1
    return d


def shape_stats(mask):
    p = regionprops_table(mask, properties=("label", "area", "eccentricity",
                                            "major_axis_length", "minor_axis_length", "solidity"))
    p["eqd"] = np.sqrt(4 * p["area"] / np.pi)
    return p


def profiles(img, mask, d, cell_bin, nbins):
    """Mean intensity vs distance-from-wall, per size bin. Shape (nbins, K+1)."""
    inside = mask > 0
    k = np.minimum(np.rint(d[inside]).astype(np.int64), K)
    key = cell_bin[mask[inside]] * (K + 1) + k
    s = np.bincount(key, weights=img[inside], minlength=nbins * (K + 1))
    n = np.bincount(key, minlength=nbins * (K + 1))
    return (s / np.maximum(n, 1)).reshape(nbins, K + 1), n.reshape(nbins, K + 1)


def nuclei(dapi_n, mask, d, maxd, labels):
    """DAPI blobs inside cells → per-cell 'has nucleus', blob sizes and positions."""
    t = threshold_otsu(dapi_n[mask > 0])
    fg = (dapi_n > t) & (mask > 0)
    lab, nb = ndi.label(fg)
    area = np.bincount(lab.ravel())[1:]
    keep = np.nonzero(area >= MIN_NUC_FULLRES / io.F ** 2)[0] + 1
    if len(keep) == 0:
        return dict(threshold=float(t), n_blobs=0), np.zeros(0, bool), fg
    cy, cx = np.array(ndi.center_of_mass(fg, lab, keep)).T
    cy, cx = np.rint(cy).astype(int), np.rint(cx).astype(int)
    host = mask[cy, cx]
    ok = host > 0
    rel_pos = d[cy[ok], cx[ok]] / np.maximum(maxd[host[ok]], 1)   # 0 = at wall, 1 = cell centre
    has = np.isin(labels, host[ok])
    nuc_px = np.isin(lab, keep)
    return dict(threshold=float(t), n_blobs=int(len(keep)),
                blob_eqd_q=qlist(np.sqrt(4 * area[keep - 1] / np.pi)),
                rel_pos_from_wall_q=qlist(rel_pos) if ok.any() else None), has, nuc_px


def noise_fit(img, mask, rng, n=600, w=32):
    """Photon-transfer-style fit at FULL resolution: var ≈ gain·(mean − offset) + read².

    Uses half the variance of horizontal pixel differences inside one cell,
    which removes smooth signal and keeps pixel noise.
    """
    H, W = img.shape
    ms, vs = [], []
    for _ in range(n * 4):
        y, x = rng.integers(0, H - w), rng.integers(0, W - w)
        lab = mask[y + w // 2, x + w // 2]
        if lab == 0 or not (mask[y, x] == mask[y + w - 1, x + w - 1] == lab):
            continue
        p = img[y:y + w, x:x + w].astype(np.float64)
        ms.append(p.mean())
        vs.append(np.diff(p, axis=1).var() / 2)
        if len(ms) >= n:
            break
    ms, vs = np.array(ms), np.array(vs)
    offset = float(np.percentile(img[::16, ::16], 0.1))
    a, b = np.polyfit(ms - offset, vs, 1)
    return dict(offset=offset, gain=float(a), read_var=float(b), n_patches=int(len(ms)),
                mean_q=[round(float(x), 1) for x in np.percentile(ms, [5, 50, 95])])


def seam_period(img):
    """Strongest periodic component (working px) in row/column means, e.g. mosaic tiles."""
    out = {}
    for axis, name in ((0, "cols"), (1, "rows")):
        prof = img.mean(axis=axis)
        prof = prof - ndi.gaussian_filter1d(prof, 50)
        spec = np.abs(np.fft.rfft(prof - prof.mean()))
        freqs = np.fft.rfftfreq(len(prof))
        band = (freqs > 1 / 1500) & (freqs < 1 / 150)
        i = np.argmax(spec * band)
        out[name] = dict(period_px=round(1 / freqs[i], 1),
                         peak_to_median=round(float(spec[i] / np.median(spec[band])), 2))
    return out


def measure(organ, n, seed=0):
    rng = np.random.default_rng(seed)
    dapi, polyt, mask_full = io.load_sample(organ, n)
    noise = {"polyt": noise_fit(polyt, mask_full, rng), "dapi": noise_fit(dapi, mask_full, rng)}
    raw = {k: [round(float(x), 1) for x in np.percentile(v[::8, ::8], [0.1, 1, 50, 99, 99.9])]
           for k, v in (("dapi", dapi), ("polyt", polyt))}

    D, P, M = io.normalize(io.down_image(dapi)), io.normalize(io.down_image(polyt)), io.down_mask(mask_full)
    del dapi, polyt, mask_full
    sh = shape_stats(M)
    labels = sh["label"]
    edges = np.percentile(sh["eqd"], [100 / 3, 200 / 3])
    lut = np.zeros(M.max() + 1, np.int64)
    lut[labels] = np.digitize(sh["eqd"], edges)
    d = wall_distance(M)
    maxd = np.zeros(M.max() + 1, np.float32)
    maxd[labels] = ndi.maximum(d, M, labels)

    prof_p, counts = profiles(P, M, d, lut, 3)
    prof_d, _ = profiles(D, M, d, lut, 3)
    nuc, has_nuc, nuc_px = nuclei(D, M, d, maxd, labels)
    cell_bin = lut[labels]

    mean_p = ndi.mean(P, M, labels)
    mean_d = ndi.mean(D, M, labels)
    # neighbour correlation of per-cell PolyT brightness (do neighbours look alike?)
    a = np.concatenate([M[:, :-1].ravel(), M[:-1, :].ravel()])
    b = np.concatenate([M[:, 1:].ravel(), M[1:, :].ravel()])
    sel = (a > 0) & (b > 0) & (a != b)
    pairs = np.unique(np.stack([np.minimum(a[sel], b[sel]), np.maximum(a[sel], b[sel])], 1), axis=0)
    idx = np.zeros(M.max() + 1, np.int64)
    idx[labels] = np.arange(len(labels))
    lp = np.log(np.maximum(mean_p, 1e-4))
    nb_corr = float(np.corrcoef(lp[idx[pairs[:, 0]]], lp[idx[pairs[:, 1]]])[0, 1])

    ring = d == 0
    interior = (d >= 3) & (d <= 8)
    rim = (d >= 0) & (d <= 2)
    res = dict(
        sample=f"{organ}_{n}", F=io.F, shape_working=list(M.shape), n_cells=int(len(labels)),
        raw_percentiles_0p1_1_50_99_99p9=raw, noise_fullres=noise,
        eqd_q=qlist(sh["eqd"]), ecc_q=qlist(sh["eccentricity"]), solidity_q=qlist(sh["solidity"]),
        aspect_q=qlist(sh["major_axis_length"] / np.maximum(sh["minor_axis_length"], 1)),
        size_bin_edges_eqd=[round(float(e), 2) for e in edges],
        polyt_wall_profile=np.round(prof_p, 4).tolist(), dapi_wall_profile=np.round(prof_d, 4).tolist(),
        profile_pixel_counts=counts.tolist(),
        polyt_cell_mean_q=qlist(mean_p), dapi_cell_mean_q=qlist(mean_d),
        polyt_log_mean=float(lp.mean()), polyt_log_sd=float(lp.std()),
        polyt_neighbour_corr=round(nb_corr, 3),
        nuclei=nuc,
        nuc_frac=round(float(has_nuc.mean()), 4),
        nuc_frac_by_bin=[round(float(has_nuc[cell_bin == k].mean()), 4) for k in range(3)],
        dapi_ring_over_interior=round(float(D[ring].mean() / D[interior].mean()), 3),
        dapi_ring_over_nucleus=round(float(D[ring].mean() / D[nuc_px].mean()), 3) if nuc_px.any() else None,
        polyt_ring_over_interior=round(float(P[ring].mean() / P[interior].mean()), 3),
        polyt_nucleus_over_rim=round(float(P[nuc_px].mean() / P[rim].mean()), 3) if nuc_px.any() else None,
        background_norm={"dapi": round(float(np.median(D[M == 0])), 4), "polyt": round(float(np.median(P[M == 0])), 4)},
        seams={"polyt": seam_period(P), "dapi": seam_period(D)},
    )
    return res, (P, D, M, sh)


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(18, 4))
    ax[0].plot(res["eqd_q"], QS); ax[0].set(title="cell eq. diameter (working px)", ylabel="percentile")
    ax[1].plot(res["ecc_q"], QS); ax[1].set(title="eccentricity")
    for k, name in enumerate(("small", "medium", "large")):
        ax[2].plot(res["polyt_wall_profile"][k], label=name)
        ax[3].plot(res["dapi_wall_profile"][k], label=name)
    ax[2].set(title="PolyT vs distance from wall", xlabel="px"); ax[2].legend()
    ax[3].set(title="DAPI vs distance from wall", xlabel="px"); ax[3].legend()
    fig.suptitle(res["sample"]); fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(argv):
    OUT.mkdir(parents=True, exist_ok=True)
    for organ, n in zip(argv[::2], argv[1::2]):
        res, _ = measure(organ, int(n))
        (OUT / f"{organ}_{n}.json").write_text(json.dumps(res, indent=1))
        plot(res, OUT / f"{organ}_{n}.png")
        print(f"{organ}_{n}: cells={res['n_cells']} eqd_med={res['eqd_q'][49]:.1f} nuc_frac={res['nuc_frac']} "
              f"by_bin={res['nuc_frac_by_bin']} ring/int DAPI={res['dapi_ring_over_interior']} "
              f"PolyT={res['polyt_ring_over_interior']} nb_corr={res['polyt_neighbour_corr']}")


if __name__ == "__main__":
    main(sys.argv[1:])
