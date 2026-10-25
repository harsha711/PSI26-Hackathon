"""Procedural synthetic DAPI / PolyT fluorescence images from labelled cell masks.

The model is built in two stages:
  1. biology  - where fluorescent material is, given cell geometry
                (walls, cytoplasm, vacuoles, nuclei, debris)
  2. imaging  - how the microscope records it
                (out-of-focus haze, background glow, uneven illumination,
                 tile seams, optical blur, photon and read noise)

Every parameter is sampled from a range per image (domain randomization), so a
single preset produces many plausible appearances of the same tissue type.
Presets are expressed in pixels at evaluation scale (median cell ~25-45 px).
"""
import numpy as np
from scipy import ndimage as ndi
from scipy.special import ndtri
from skimage.segmentation import find_boundaries, relabel_sequential

PRESETS = {
    # Large vacuolated callus cells: signal mostly at the cell periphery, DAPI looks like PolyT.
    "callus": dict(
        lam_wall=(0.8, 4.0), wall_sigma=(0.3, 1.2), wall_corr=(8, 40), wall_drop=(0.0, 0.6),
        cell_sigma=(0.2, 0.9), r_vac=(4, 12), cyto_frac=(0.08, 0.4), vac_level=(0.05, 0.8),
        fill_level=(0.3, 1.0), tex_amp=(0.1, 0.6), p_gran=(0.0, 0.6), gran_level=(0.2, 1.5), gran_sigma=(0.7, 2.0),
        p_nuc=(0.1, 0.6), nuc_frac=(0.25, 0.5), nuc_max=(4, 10), chrom_amp=(0.2, 0.5),
        polyt=dict(wall=(0.3, 1.0), cyto=(0.3, 1.0), nuc=(0.0, 0.3)),
        dapi=dict(wall=(0.3, 1.0), cyto=(0.1, 0.8), nuc=(0.2, 1.0)),
        blob_rate=(0, 20), blob_int=(3, 20), blob_size=(2, 8),
        haze_amp=(0.3, 3.0), haze_sigma=(6, 30), bg_level=(0.05, 1.0), glow_sigma=(40, 150),
        illum_amp=(0.1, 0.6), seam_sigma=(0.0, 0.15), tile_px=(300, 800), p_gap=0.3,
        psf_sigma=(1.0, 3.5), photons=(20, 500), read_sigma=(0.002, 0.03),
        # Synthetic transcripts, matched to unfiltered MERSCOPE callus data at eval scale:
        # per-cell density lognormal (sample medians 0.06-0.43 /px), wall-enriched, ~0.0005 /px off-tissue.
        tx_scale=(0.06, 0.43), tx_cell_sigma=(1.0, 1.3), tx_rho=0.4, tx_lam=(1.5, 3.5),
        tx_wall=(0.05, 0.35), tx_bg=(0.0003, 0.0011),
    ),
    # Inflorescence meristem: small dense cells, one large bright nucleus each.
    "im": dict(
        lam_wall=(0.8, 1.5), wall_sigma=(0.3, 0.7), wall_corr=(8, 30), wall_drop=(0.0, 0.5),
        cell_sigma=(0.15, 0.4), r_vac=(20, 40), cyto_frac=(0.15, 0.3), vac_level=(0.05, 0.2),
        fill_level=(0.2, 0.5), tex_amp=(0.1, 0.3), p_gran=(0.0, 0.0), gran_level=(0.0, 0.0), gran_sigma=(1.0, 1.0),
        p_nuc=(0.7, 0.98), nuc_frac=(0.45, 0.9), nuc_max=(9, 22), chrom_amp=(0.1, 0.5),
        dapi=dict(wall=(0.0, 0.15), cyto=(0.05, 0.3), nuc=(1.0, 1.0)),
        blob_rate=(0, 2), blob_int=(2, 6), blob_size=(2, 5),
        haze_amp=(0.1, 2.5), haze_sigma=(4, 16), bg_level=(0.0, 0.3), glow_sigma=(30, 100),
        illum_amp=(0.1, 0.4), seam_sigma=(0.0, 0.1), tile_px=(400, 1000), p_gap=0.1,
        psf_sigma=(0.6, 3.0), photons=(30, 1000), read_sigma=(0.002, 0.02),
    ),
    # Nodule: crisp walls and nuclear dots in small cells; large infected cells packed with
    # DAPI-stained bacteroids (granular fill).
    "nodule": dict(
        lam_wall=(0.6, 1.2), wall_sigma=(0.2, 0.5), wall_corr=(6, 20), wall_drop=(0.0, 0.1),
        cell_sigma=(0.1, 0.4), r_vac=(5, 10), cyto_frac=(0.05, 0.15), vac_level=(0.02, 0.1),
        fill_level=(0.2, 0.6), tex_amp=(0.1, 0.4), p_gran=(0.1, 0.9), gran_level=(0.3, 2.0), gran_sigma=(0.6, 1.5),
        p_nuc=(0.2, 0.6), nuc_frac=(0.2, 0.4), nuc_max=(3, 6), chrom_amp=(0.1, 0.3),
        dapi_cellwall=dict(wall=(0.3, 1.0), cyto=(0.1, 0.5), nuc=(0.5, 1.5)),
        blob_rate=(0, 3), blob_int=(2, 5), blob_size=(1, 3),
        haze_amp=(0.1, 0.5), haze_sigma=(4, 10), bg_level=(0.02, 0.2), glow_sigma=(30, 100),
        illum_amp=(0.05, 0.3), seam_sigma=(0.0, 0.05), tile_px=(500, 1500), p_gap=0.0,
        psf_sigma=(0.5, 1.2), photons=(100, 2000), read_sigma=(0.001, 0.01),
    ),
}
# v2 callus: v1 renders were too speckled and small cells too dim (validation overlays, Pj's small-cell recall).
# Smoother, coarser granules; brighter cytoplasm-rich small cells. Fitted with the extra texture statistic.
PRESETS["callus2"] = {
    **PRESETS["callus"],
    "tex_amp": (0.05, 0.3), "p_gran": (0.0, 0.4), "gran_level": (0.1, 1.0), "gran_sigma": (1.0, 3.0),
    "fill_level": (0.5, 1.2),
    # real eval-scale images are 4x4 block means of native pixels, which cuts shot noise ~4x: v1's photon range
    # (20-500) left synthetic speckle 1.7x above real (scripts/compare_calib.py)
    "photons": (300, 8000), "read_sigma": (0.0005, 0.008),
}


def sample_params(preset, rng, overrides=None):
    """Draw one concrete parameter set from a preset's ranges."""
    def draw(v):
        if isinstance(v, tuple):
            lo, hi = v
            if lo > 0 and hi / lo > 5:  # wide positive ranges: sample log-uniformly
                return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
            return float(rng.uniform(lo, hi))
        if isinstance(v, dict):
            return {k: draw(x) for k, x in v.items()}
        return v
    p = {k: draw(v) for k, v in PRESETS[preset].items()}
    p.update(overrides or {})
    return p


def _smooth_noise(shape, sigma, rng):
    n = ndi.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma)
    return n / (n.std() + 1e-8)


def _geometry(mask):
    inside = mask > 0
    d = ndi.distance_transform_edt(inside & ~find_boundaries(mask, mode="inner")).astype(np.float32)
    ids = np.arange(mask.max() + 1)
    r = ndi.maximum(d, mask, ids).astype(np.float32)  # inradius of each cell
    r[0] = 1
    return d, r


def _nuclei(mask, d, r, vac, p, rng):
    """Soft-edged elliptical nuclei: central in cytoplasm-rich cells, against the wall in vacuolated ones."""
    nuc = np.zeros(mask.shape, np.float32)
    for lab, sl in enumerate(ndi.find_objects(mask), start=1):
        if sl is None or rng.random() > p["p_nuc"]:
            continue
        cell = mask[sl] == lab
        dc = d[sl] * cell
        rn = float(np.clip(p["nuc_frac"] * r[lab] * (0.5 if vac[lab] else 1.0), 1.5, p["nuc_max"]))
        if vac[lab]:
            cand = np.argwhere(cell & (np.abs(dc - (rn + 1)) < 1.0))
        else:
            cand = np.argwhere(dc >= 0.7 * dc.max())
        if len(cand) == 0:
            cand = np.argwhere(cell)
        cy, cx = cand[rng.integers(len(cand))]
        yy, xx = np.mgrid[: cell.shape[0], : cell.shape[1]]
        th = rng.uniform(0, np.pi)
        a, b = rn * rng.uniform(1.0, 1.4), rn * rng.uniform(0.7, 1.0)
        u = ((yy - cy) * np.cos(th) + (xx - cx) * np.sin(th)) / a
        v = (-(yy - cy) * np.sin(th) + (xx - cx) * np.cos(th)) / b
        rho = np.sqrt(u ** 2 + v ** 2)
        blob = 1 / (1 + np.exp((rho - 1) * rn / 0.7))
        nuc[sl] = np.maximum(nuc[sl], blob * cell * rng.lognormal(0, 0.3))
    return nuc


def biology(mask, p, rng):
    """Noise-free fluorescent-structure maps: wall, cytoplasm, nucleus, debris (all >= 0)."""
    d, r = _geometry(mask)
    inside = mask > 0
    n_lab = mask.max() + 1

    z_cell = rng.standard_normal(n_lab)
    per_cell = np.exp(p["cell_sigma"] * z_cell).astype(np.float32)
    per_cell[0] = 0
    vac = (r > p["r_vac"] * rng.uniform(0.7, 1.3, n_lab))

    wall_mod = np.exp(p["wall_sigma"] * _smooth_noise(mask.shape, p["wall_corr"], rng))
    wall_mod *= np.where(_smooth_noise(mask.shape, p["wall_corr"], rng) < ndtri(max(p["wall_drop"], 1e-6)), 0.1, 1.0)
    wall = np.exp(-d / p["lam_wall"]) * wall_mod * inside

    tex = 1 + p["tex_amp"] * _smooth_noise(mask.shape, 1.0, rng)
    band = np.exp(-d / np.maximum(p["cyto_frac"] * r[mask], 0.5))
    cyto = np.where(vac[mask], band + p["vac_level"], p["fill_level"]) * tex * inside

    big = r / max(np.median(r[1:]) if n_lab > 1 else 1, 1e-6)
    gran_cell = rng.random(n_lab) < np.clip(p["p_gran"] * big, 0, 1)
    gran_cell[0] = False
    speck = np.exp(0.8 * _smooth_noise(mask.shape, p["gran_sigma"], rng))
    cyto = cyto + gran_cell[mask] * p["gran_level"] * speck * (d > 1)

    nuc = _nuclei(mask, d, r, vac, p, rng)
    nuc *= 1 + p["chrom_amp"] * _smooth_noise(mask.shape, 0.8, rng)

    debris = np.zeros(mask.shape, np.float32)
    n_blob = rng.poisson(p["blob_rate"] * mask.size / 1e6)
    pts = np.argwhere(ndi.binary_dilation(inside, iterations=5))
    for _ in range(n_blob if len(pts) else 0):
        cy, cx = pts[rng.integers(len(pts))]
        s = p["blob_size"]
        h = int(3 * s) + 2
        sl = (slice(max(cy - h, 0), min(cy + h, mask.shape[0])), slice(max(cx - h, 0), min(cx + h, mask.shape[1])))
        yy, xx = np.mgrid[sl]
        shape = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s ** 2))
        shape *= (1 + 0.8 * rng.standard_normal(shape.shape)) > 0.6
        debris[sl] += p["blob_int"] * ndi.gaussian_filter(shape.astype(np.float32), 1)

    return dict(wall=wall, cyto=cyto, nuc=nuc, debris=debris, cell=per_cell[mask], inside=inside,
                d=d, z_cell=z_cell)


def transcripts(maps, mask, p, rng, sigma=1.5):
    """Transcript density image: Poisson points, wall-enriched within each cell, with per-cell
    rates partially correlated (tx_rho) with the cell's PolyT brightness; smoothed like real data."""
    n_lab = mask.max() + 1
    z = p["tx_rho"] * maps["z_cell"] + np.sqrt(1 - p["tx_rho"] ** 2) * rng.standard_normal(n_lab)
    rate = p["tx_scale"] * np.exp(p["tx_cell_sigma"] * z - p["tx_cell_sigma"] ** 2 / 2)
    shape = (1 - p["tx_wall"]) + p["tx_wall"] * 2.5 * np.exp(-maps["d"] / p["tx_lam"])
    lam = np.where(maps["inside"], rate[mask] * shape, p["tx_bg"])
    counts = rng.poisson(lam).astype(np.float32)
    return ndi.gaussian_filter(counts, sigma)


def image(maps, weights, p, rng):
    """Combine structure maps for one stain, then simulate acquisition."""
    x = maps["cell"] * (weights["wall"] * maps["wall"] + weights["cyto"] * maps["cyto"]
                        + weights["nuc"] * maps["nuc"])
    x = x + maps["debris"]
    x = x + p["haze_amp"] * ndi.gaussian_filter(x, p["haze_sigma"])
    glow = ndi.gaussian_filter(maps["inside"].astype(np.float32), p["glow_sigma"])
    x = x + p["bg_level"] * glow / max(glow.max(), 1e-6) + 0.02
    x = x * np.exp(p["illum_amp"] * _smooth_noise(x.shape, max(x.shape) / 4, rng))
    if p["seam_sigma"] > 0:
        t = int(p["tile_px"])
        gains = rng.lognormal(0, p["seam_sigma"], (x.shape[0] // t + 1, x.shape[1] // t + 1))
        x = x * np.kron(gains, np.ones((t, t)))[: x.shape[0], : x.shape[1]]
    x = ndi.gaussian_filter(x, p["psf_sigma"])
    x = rng.poisson(np.clip(x, 0, None) * p["photons"]) / p["photons"]
    x = x + rng.normal(0, p["read_sigma"], x.shape)
    return np.clip(x, 0, None).astype(np.float32)


def render(mask, preset, channels, rng, overrides=None, params=None):
    """Synthetic images for each requested stain of `preset`, sharing one biology draw.

    `params` (e.g. a calibrated draw) bypasses sampling from the preset.
    Returns ({channel: float32 image}, mask, params). Stitching gaps (black
    rectangles) are applied identically to every channel and to the mask.
    """
    p = params if params is not None else sample_params(preset, rng, overrides)
    maps = biology(mask, p, rng)
    out = {c: transcripts(maps, mask, p, rng) if c == "tx" else image(maps, p[c], p, rng) for c in channels}
    if rng.random() < p["p_gap"]:
        h, w = mask.shape
        gh, gw = int(h * rng.uniform(0.1, 0.35)), int(w * rng.uniform(0.1, 0.35))
        y0, x0 = rng.choice([0, h - gh]), rng.choice([0, w - gw])
        for c in out:
            out[c][y0:y0 + gh, x0:x0 + gw] = 0
        mask = mask.copy()
        mask[y0:y0 + gh, x0:x0 + gw] = 0
        mask = relabel_sequential(mask)[0]
    return out, mask, p
