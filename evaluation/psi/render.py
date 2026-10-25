"""Labelled cell mask → synthetic DAPI + PolyT images (layered procedural model).

Each layer is a switch in cfg["layers"] so it can be ablated. Default
parameter ranges come from our measurements on callus_9 / callus_1
(outputs/measure/*.json, working scale) and the research notes:

  PolyT    high at the wall, decays inward (large cells ~0.40 → 0.22 over
           25 px), roughly flat in small cells → floor + (1-floor)·exp(-d/t)
  nuclei   visible in only ~2-17 % of cells (more in large ones), eq. diam
           ~13-17 px, sit near the wall; DAPI nucleus ≈ 4-5× cytoplasm,
           PolyT nucleus ≈ 1.8-4× rim
  field    neighbouring cells correlate 0.7-0.9 → smooth tissue field
  wall_af  DAPI ring/interior ≈ 1.0 → weak at most
  regime   raw (camera offset) or background-subtracted & clipped at 0

`randomize` draws every parameter per image (SynthSeg-style); "wild" mode
widens the ranges for a fraction of images (SynthSeg mix_prior_and_random).
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import find_boundaries

LAYERS = ("tissue_field", "per_cell_var", "cytoplasm_rim", "texture", "inclusions", "nuclei",
          "wall_af", "gap_fill", "debris", "blur", "camera", "regime")


def default_cfg(**over):
    cfg = dict(layers={k: True for k in LAYERS}, randomize=True, p_wild=0.2)
    cfg.update(over)
    return cfg


def draw_params(rng, wild=False):
    """One random parameter set. Structured ranges bracket the measured values;
    wild ranges are ~2× wider on every axis."""
    w = 2.0 if wild else 1.0
    U = lambda a, b: float(rng.uniform(a, b))
    LU = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))
    return dict(
        field_sigma=LU(40, 160), field_sd=U(0.1, 0.35 * w),
        cell_sd=U(0.15, 0.35 * w),
        # rim: the v1 audit showed floor down to 0.02 gave a wall/interior PolyT contrast of 1.9
        # (p90 4.2) vs real 1.2-1.5 (p90 ~1.8), so soft rims only; wild allows somewhat harder ones
        rim_t=LU(3, 30), rim_floor=U(0.45, 0.9) if not wild else U(0.25, 0.95),
        # v1.1 side-by-side: σ 1.5-5 / sd ≤ 0.45 looked like salt-and-pepper; real blotches are larger and softer
        tex_sigma=LU(3.0, 10.0), tex_sd=U(0.05, 0.3 * w), incl_density=LU(1e-4, 1e-3 * w),
        gap_wall=U(0.85, 1.15),
        dapi_cyto=U(0.25 / w, 0.6), dapi_rim_coupling=U(0.3, 1.0),
        # nucleus rate measured 2-17 %; deliberately not widened in wild mode
        nuc_base=U(0.015, 0.05), nuc_slope=U(0.02, 0.10), nuc_diam=LU(11, 20), nuc_diam_sd=U(0.1, 0.3),
        nuc_dapi=LU(3.0 / w, 6.0 * w), nuc_polyt=LU(1.5 / w, 4.5 * w), chromatin=U(0.1, 0.4),
        # callus_9 DAPI shows thin bright wall lines; others barely any → often off, sometimes strong
        wall_af=U(0.1, 0.8 * w) if rng.random() < 0.5 else 0.0, wall_width=float(rng.integers(1, 3)),
        background=U(0.02, 0.15 * w), n_debris=int(rng.integers(0, int(6 * w))),
        blur_sigma=U(0.8, 2.5 * w), photons=LU(150 / w, 3000), read_sd=U(0.002, 0.02 * w),
        offset=U(1500, 3500), raw_regime=bool(rng.random() < 0.3), gamma=float(np.exp(rng.normal(0, 0.15 * w))),
        polyt_only_dark_nuclei=bool(rng.random() < 0.1 * w),
    )


def smooth_field(shape, sigma, sd, rng):
    f = ndi.gaussian_filter(rng.normal(size=shape), sigma, mode="reflect")
    return np.exp(sd * f / (f.std() + 1e-9))


def wall_distance(mask):
    edge = find_boundaries(mask, mode="inner") | (mask == 0)
    d = ndi.distance_transform_edt(~edge).astype(np.float32)
    d[mask == 0] = 0
    return d, find_boundaries(mask, mode="thick") & (mask > 0)


def place_nuclei(mask, d, labels, p, rng):
    """Return a float map: ellipse nuclei (with chromatin texture) in a random subset of cells.

    Visibility probability rises with cell size (larger cells are deeper, so a
    10 µm section is likelier to hit the nucleus; measured 2-4 % small → 5-17 % large).
    Position: near the wall in big vacuolated cells, centred in small ones.
    """
    nuc = np.zeros(mask.shape, np.float32)
    objs = ndi.find_objects(mask)
    area = np.bincount(mask.ravel())
    for lab in labels:
        sl = objs[lab - 1]
        if sl is None:
            continue
        eqd = np.sqrt(4 * area[lab] / np.pi)
        if rng.random() > min(0.25, p["nuc_base"] + p["nuc_slope"] * max(eqd / 45 - 0.5, 0)):
            continue
        r = 0.5 * p["nuc_diam"] * np.exp(rng.normal(0, p["nuc_diam_sd"]))
        cell = mask[sl] == lab
        dd = d[sl] * cell
        maxd = dd.max()
        if maxd < 2:
            continue
        r = min(r, maxd)
        # big cells: centre ~1-1.6 radii from the wall; small: near the deepest point
        target = (dd >= r * 0.9) & (dd <= r * 1.6) if maxd > 2.5 * r else (dd >= 0.7 * maxd)
        ys, xs = np.nonzero(target & cell)
        if len(ys) == 0:
            continue
        i = rng.integers(len(ys))
        cy, cx = ys[i], xs[i]
        ang, ecc = rng.uniform(0, np.pi), rng.uniform(1.0, 1.5)
        yy, xx = np.mgrid[sl[0], sl[1]]
        yy, xx = yy - (sl[0].start + cy), xx - (sl[1].start + cx)
        a = (xx * np.cos(ang) + yy * np.sin(ang)) / (r * ecc)
        b = (-xx * np.sin(ang) + yy * np.cos(ang)) / (r / ecc)
        inside = ((a * a + b * b) <= 1) & cell
        nuc[sl][inside] = 1.0
    return nuc


def render(mask, cfg, rng):
    """mask (H,W int) → dict(dapi, polyt float32 'counts', params)."""
    L = cfg["layers"]
    wild = cfg.get("randomize", True) and rng.random() < cfg.get("p_wild", 0.0)
    p = draw_params(rng, wild) if cfg.get("randomize", True) else draw_params(np.random.default_rng(0))
    p["wild"] = wild
    H, W = mask.shape
    labels = np.unique(mask)
    labels = labels[labels > 0]
    inside = mask > 0
    d, wall = wall_distance(mask)

    # --- biology: fluorophore density, ~[0, 1+] ---
    lut_p = np.ones(mask.max() + 1, np.float32)
    lut_d = np.ones(mask.max() + 1, np.float32)
    if L["per_cell_var"]:
        z = rng.normal(0, 1, (2, mask.max() + 1))
        lut_p = np.exp(p["cell_sd"] * z[0]).astype(np.float32)
        # DAPI cytoplasm brightness partly follows PolyT (shared cytoplasm), partly independent
        c = p["dapi_rim_coupling"]
        lut_d = np.exp(p["cell_sd"] * (c * z[0] + np.sqrt(1 - c * c) * z[1])).astype(np.float32)
    if L["cytoplasm_rim"]:
        prof = p["rim_floor"] + (1 - p["rim_floor"]) * np.exp(-d / p["rim_t"])
    else:
        prof = np.full(mask.shape, 0.6, np.float32)
    polyt = np.where(inside, prof * lut_p[mask], 0).astype(np.float32)
    dapi = np.where(inside, p["dapi_cyto"] * prof * lut_d[mask], 0).astype(np.float32)

    if L["texture"]:
        # blotchy cytoplasm / strands: mid-frequency multiplicative noise, partly shared by channels
        a, b = (ndi.gaussian_filter(rng.normal(size=mask.shape), p["tex_sigma"]) for _ in range(2))
        a, b = a / (a.std() + 1e-9), b / (b.std() + 1e-9)
        polyt *= np.exp(p["tex_sd"] * a)
        dapi *= np.exp(p["tex_sd"] * (0.6 * a + 0.8 * b))
    if L["inclusions"]:
        # dark round holes (starch grains, small vacuoles) seen inside real cells
        n = rng.poisson(p["incl_density"] * inside.sum())
        if n:
            holes = np.zeros(mask.shape, np.float32)
            ys, xs = np.nonzero(inside)
            idx = rng.integers(len(ys), size=n)
            holes[ys[idx], xs[idx]] = 1
            holes = ndi.gaussian_filter(holes, rng.uniform(1.5, 4)) > 0.02
            fac = rng.uniform(0.2, 0.6)
            polyt = np.where(holes, polyt * fac, polyt)
            dapi = np.where(holes, dapi * (0.5 + fac / 2), dapi)

    if L["nuclei"]:
        nuc = place_nuclei(mask, d, labels, p, rng)
        if nuc.any():
            tex = 1 + p["chromatin"] * ndi.gaussian_filter(rng.normal(size=mask.shape), 1.2) / 0.2
            nuc = ndi.gaussian_filter(nuc, rng.uniform(0.8, 2.0))  # soft edges, not crisp discs
            nuc_d = nuc * np.clip(tex, 0.3, None)
            base = ndi.maximum_filter(dapi, 5)  # nucleus brightness relative to local cytoplasm
            nd = p["nuc_dapi"] * np.maximum(base, 0.15) * nuc_d
            dapi = np.maximum(dapi * (1 - nuc) + nd, dapi)
            pol_fac = 0.4 if p["polyt_only_dark_nuclei"] else p["nuc_polyt"]
            npol = pol_fac * np.maximum(ndi.maximum_filter(polyt, 5), 0.15) * nuc
            polyt = polyt * (1 - nuc) + npol
    if L["wall_af"]:
        ring = wall if p["wall_width"] > 1 else find_boundaries(mask, mode="inner") & inside
        dapi = dapi + p["wall_af"] * ring * np.median(dapi[inside]) * 2
    if L["tissue_field"]:
        fld = smooth_field(mask.shape, p["field_sigma"], p["field_sd"], rng).astype(np.float32)
        polyt *= fld
        dapi *= fld ** p["dapi_rim_coupling"]
    bg = p["background"] if L["camera"] else 0.0
    if L["gap_fill"]:
        # Pixels between neighbouring cells are wall, not empty space: real tissue shows no
        # dark gaps there (cytoplasm hugs both sides). Fill gaps inside the tissue with the
        # nearest cell's edge value × a wall factor; only true outside stays background.
        tissue = ndi.binary_fill_holes(ndi.binary_closing(inside, iterations=4))
        gap = tissue & ~inside
        if gap.any():
            _, (iy, ix) = ndi.distance_transform_edt(~inside, return_indices=True)
            for img in (polyt, dapi):
                img[gap] = img[iy[gap], ix[gap]] * p["gap_wall"]
        inside_or_gap = tissue
    else:
        inside_or_gap = inside
    polyt = np.where(inside_or_gap, polyt, bg * np.median(polyt[inside]) if inside.any() else bg)
    dapi = np.where(inside_or_gap, dapi, bg * np.median(dapi[inside]) if inside.any() else bg)
    if L["debris"] and p["n_debris"]:
        for img in (dapi, polyt):  # unlabeled bright specks: models must learn they're not cells
            spk = np.zeros(mask.shape, np.float32)
            ys, xs = rng.integers(0, H, p["n_debris"]), rng.integers(0, W, p["n_debris"])
            spk[ys, xs] = rng.uniform(20, 80, p["n_debris"])
            img += ndi.gaussian_filter(spk, rng.uniform(1, 3)) * np.median(img)

    # --- optics ---
    if L["blur"]:
        dapi = ndi.gaussian_filter(dapi, p["blur_sigma"])
        polyt = ndi.gaussian_filter(polyt, p["blur_sigma"])

    # --- camera: shot noise + read noise, then the intensity regime ---
    out = {}
    for name, img in (("dapi", dapi), ("polyt", polyt)):
        img = np.clip(img, 0, None) ** p["gamma"]
        img = img / (np.percentile(img, 99.5) + 1e-9)
        if L["camera"]:
            img = rng.poisson(img * p["photons"]) / p["photons"] + rng.normal(0, p["read_sd"], img.shape)
        counts = img * 30000.0
        if L["regime"] and not p["raw_regime"]:
            # background-subtracted data (most callus samples): remove a smooth background, clip at 0
            bgest = ndi.gaussian_filter(ndi.minimum_filter(counts, 25), 25)
            counts = np.clip(counts - bgest, 0, None)
        else:
            counts = counts + p["offset"]
        out[name] = np.clip(counts, 0, 65535).astype(np.float32)
    out["params"] = p
    return out
