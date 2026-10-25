"""render_v3.py -- render_v2c.py with a restructured DAPI channel and softer PolyT walls (PSI hackathon 2026, team 4).

Why (Sat 2 am check of 26 image statistics against held-out real crops, see NOTES.md): no selection of v2b/v2c
renders gets five statistics near real, so they are renderer limits, not range limits. In real crops cell walls are
nearly invisible in both channels (wall-band contrast ~0.01-0.02 vs 0.03-0.07 synthetic), real DAPI mostly repeats the
PolyT cytoplasm (DAPI-PolyT correlation in cells 0.72 vs ~0.6), DAPI glows more near the tissue, and small cells
vary less in PolyT brightness. Changes (parameter ranges, a haze weight and a regional DAPI/PolyT ratio field):
  * DAPI = dhaze x flat haze (0.15-0.6) + faint walls + nuclei + dapi_cyto (0.15-0.6) x PolyT cytoplasm x a regional
    DAPI/PolyT ratio field (v2: haze + walls + 0-10% cytoplasm); brighter nuclei; more cells with dark centres
  * DAPI walls 3-5x fainter (dw_small, dw_large); stronger glow in both channels (glow_d, glow_p); brighter background
    in both channels (bg_d, bg_p)
  * PolyT rim thicker (rim_t) and a bit weaker (rim_amp); calmer cell-to-cell brightness (cell_sd, region_sd_p, fill_small,
    size_beta, core_amp)
Measured (800 candidates each, KS distance to held-out real crops of spares 6 and 10, median over 26 statistics):
v2 0.28, v2 range-calibrated 0.31, v3 0.27 (an earlier v3 round: 0.24; differences under ~0.15 are noise at this n);
walls and rims much closer (DAPI wall-inner KS 0.76 -> 0.49, PolyT wall band 0.54 -> 0.28).
render_full() returns the nucleus mask as in v2c. NOT bit-identical to v2b/v2c (different parameter draws).

v2c docstring: render_v2b.py plus a nucleus label mask. render_full() also returns the nucleus mask: pixels inside
each drawn nucleus ellipse, labelled with the id of the cell that contains it in the input mask (0 = no nucleus).
render() keeps v2b's 3-value interface.

Original v2 docstring:
render_v2.py -- plant-aware synthetic DAPI + PolyT renderer (PSI hackathon 2026, team 4), v2.

v2 = v1 with a reworked DAPI channel (PolyT unchanged except a weaker rim range):
  * flat tissue haze, dark vacuole centres in big cells, tiny per-cell variation
  * context-dependent THIN walls: near-invisible between small (dense-core) cells, moderate
    around large cells, brighter at the tissue edge; optionally drawn from a slightly displaced
    copy of the mask (+-0-1.5 px), like the offset between real walls and manual annotations
  * faint, small nucleus dots; bright beaded xylem (tracheary-element) strands as the upper tail;
    faint junction clumps

    mask (H, W) int labels, 0 = background, cells touch  ->  (dapi uint16, polyt uint16, params)

What is modelled (demo_render.py prints the real-vs-synthetic measurements behind the ranges):
  DAPI    tissue autofluorescence haze + soft cell walls (autofluorescence; from barely visible in
          the dense core to clearly dominant around giant cells) with per-cell/regional brightness
          and gaps; sparse dim nuclei (often missing; central in small cells, flattened against
          the wall in big vacuolated cells); some cytoplasmic (PolyT-like) signal.
  PolyT   small cells filled with granular cytoplasm, big cells = bright rim along the wall and a
          darker vacuole with faint strands/specks; gaps + clumps in the rim, bright clumps at
          3-way junctions; a thin dark wall line between filled neighbours; brighter dense core.
  Both    rare, very bright lignified (tracheary-element-like) cells with beaded rings.
  Tissue  strong low-frequency out-of-focus glow, mid-grey background, debris specks.
  Camera  per-tile vignetting/gain, stitching seams + dark marks at tile corners, vertical
          striping, Gaussian PSF, gamma, Poisson shot noise, Gaussian read noise, camera offset,
          occasional zero-filled mosaic padding.

All lengths are pixels at the WORKING SCALE (native 12k images downsampled 4x; median cell
~28-40 px, giant cells 150-400 px).  For masks at another zoom call sample_params(rng, px_scale=s)
with s = mask px per working px (4 = native resolution, 0.5 = 8x downsampled).
Every random draw comes from the supplied np.random.Generator -> deterministic given its state.
Pure NumPy/SciPy, float32 throughout; ~1 s per 1024^2 mask on one core.
"""
import numpy as np
from scipy import ndimage as ndi

__all__ = ['sample_params', 'render', 'render_full', 'render_naive', 'geometry', 'relabel']
F32 = np.float32


# --------------------------------------------------------------------------- parameters
def sample_params(rng, px_scale=1.0):
    """Domain randomisation: one draw of every renderer parameter (JSON-serialisable dict).

    Ranges are deliberately wider than what we measured on the DEV crops (callus 9/3/4 at 4x)
    so the model sees the real look somewhere inside the distribution; comments give the anchor.
    """
    s = float(px_scale)
    U = lambda a, b: float(rng.uniform(a, b))                             # noqa: E731
    LU = lambda a, b: float(np.exp(rng.uniform(np.log(a), np.log(b))))    # noqa: E731
    p = {'px_scale': s}
    # Anchors quoted below = callus 9 DEV crops at 4x (core / giant / stalk), intensities in units
    # of each image's own p1..p99 range, as printed by demo_render.py.
    # --- PolyT: filled (small, cytoplasm-rich) vs vacuolated (big, rim only) cells ---------
    p['rim_cut_diam'] = LU(25, 70) * s     # eq. diameter of the fill->rim switch (median cell 26-40 px)
    p['rim_cut_width'] = U(0.15, 0.45)     # softness of the switch, in log-diameter units
    p['rim_jitter'] = U(0.05, 0.25)        # per-cell randomness of 'vacuolation'
    p['p_flip'] = U(0.0, 0.08)             # occasional small vacuolated / big filled cell
    p['fill_small'] = U(0.5, 0.9)          # v3 (was 0.4-0.85); interior of filled cells ~ U(fill_small, 1): real small-cell
    p['fill_large'] = U(0.1, 0.6)          # vacuole ~ U(0, fill_large); real big cells: centre/rim ~0.6
    p['rim_amp'] = U(0.3, 1.2)             # rim brightness vs fill (v3: weaker; real wall band ~0.02 vs 0.065 in v2)
    p['rim_small'] = U(0.0, 0.5)           # rim of small cells vs big (real small profile ~flat)
    p['rim_t'] = LU(4.0, 18.0) * s         # rim decay length (v3: thicker); real big-cell profile decays over ~10 px
    p['rimgap_amp'] = U(0.1, 0.8)          # rim modulation (real rims mostly continuous)
    p['rimgap_sigma'] = LU(3.0, 12.0) * s
    p['cell_sd'] = U(0.05, 0.2)            # v3: calmer (small-cell IQR 0.18 real vs 0.29 v2); log-sd per-cell brightness (independent part; real IQR of
                                           # cell means 0.12-0.55 is mostly regional, see region_*)
    p['size_beta'] = U(0.0, 0.3)           # small cells brighter: brightness ~ diam^-beta
    p['p_dark'] = U(0.0, 0.1)              # fraction of nearly empty (dark) cells
    p['gran_amp'] = U(0.05, 0.35)          # granular cytoplasm texture (real core PolyT is smooth)
    p['gran_sigma'] = LU(0.6, 1.5) * s
    p['cloud_amp'] = U(0.05, 0.4)          # cloudy low-frequency cytoplasm texture
    p['cloud_sigma'] = LU(3.0, 12.0) * s
    p['strand_amp'] = U(0.0, 0.5)          # cytoplasmic strands crossing vacuoles
    p['strand_sigma'] = LU(3.0, 8.0) * s
    p['strand_eps'] = U(0.05, 0.15)
    p['speck_density'] = LU(1e-4, 1.5e-3) / s ** 2  # bright specks in vacuoles (per px)
    p['speck_amp'] = U(0.2, 1.0)
    p['speck_sigma'] = U(0.7, 1.3) * s
    p['junction_p'] = U(0.05, 0.5)         # fraction of 3-way junctions with a cytoplasm clump
    p['junction_amp'] = U(0.3, 1.5)
    p['clump_sigma'] = U(1.2, 3.0) * s
    p['rimclump_density'] = LU(1e-4, 3e-3) / s     # clumps along the rim (per rim px)
    p['rimclump_amp'] = U(0.3, 1.2)
    p['pwall_depth'] = U(0.0, 0.7)         # dark wall line between filled neighbours (real: weak)
    p['pwall_sigma'] = U(0.4, 1.0) * s
    p['core_amp'] = U(0.0, 0.3)            # brighter dense core (scales with local cell density)
    p['core_sigma'] = LU(25.0, 80.0) * s
    p['region_sigma'] = LU(30.0, 200.0) * s        # regional (per-area) brightness variation:
    p['region_sd_p'] = U(0.05, 0.3)        # neighbouring real cells have similar brightness (v3: was 0.1-0.5)
    p['region_sd_d'] = U(0.02, 0.12)       # DAPI haze is flat across tissue
    # rare, very bright lignified (tracheary-element-like) cells with beaded rings, in BOTH
    # channels, arranged in strands (files of cells); the real core crop has a few strands
    # covering ~1-2% of the area and they own the top percentiles
    p['te_rate'] = 0.0 if rng.random() < 0.2 else LU(1.0, 6.0)    # strands per 1024^2 working px
    p['te_len'] = LU(60.0, 400.0) * s      # strand half-length (v2: real strands cover ~1-3%)
    p['te_width'] = U(8.0, 25.0) * s       # strand half-width
    p['te_amp_p'] = LU(2.0, 8.0)           # x mean cell PolyT
    p['te_amp_d'] = LU(6.0, 25.0)          # x DAPI tissue haze (they set the real DAPI p99)
    p['te_sigma'] = U(0.7, 1.4) * s
    # --- DAPI (v2): flat haze + context-dependent thin walls + faint nuclei ----------------
    # anchors (DEV crops, p1..p99 units): cell mean 0.15-0.37, IQR of small-cell means 0.05-0.09,
    # wall band - interior -0.02..0.05, big cells 0.35 at wall -> 0.14 inside
    p['dcell_sd'] = U(0.01, 0.06)          # per-cell haze log-sd (real DAPI is flat cell to cell)
    p['dvac'] = U(0.3, 0.85)               # haze drop in vacuole centres -> dark giant-cell interiors
    p['dv_cut'] = LU(30.0, 100.0) * s      # v3: more cells get dark centres (was 50-150): cells above ~this eq. diameter
    p['dv_len'] = U(3.0, 10.0) * s         # bright zone along the wall before the dark vacuole
    p['dw_small'] = U(0.0, 0.02)           # wall gain (x haze) between small cells: invisible (v3: was 0-0.08)
    p['dw_large'] = LU(0.03, 0.15)         # wall gain around large cells: faint (v3: was 0.15-0.7)
    p['dw_cut'] = LU(30.0, 90.0) * s       # eq. diameter where walls switch from invisible to visible
    p['dw_width'] = U(0.2, 0.5)            # softness of that switch (log-diameter units)
    p['dwall_sigma'] = U(0.4, 0.9) * s     # thin walls (before PSF)
    p['wall_cell_sd'] = U(0.1, 0.4)        # per-cell wall brightness log-sd
    p['edge_gain'] = U(1.0, 4.0)           # tissue-edge walls (x dw_large); bright in real giant/stalk
    p['dwallgap_amp'] = U(0.1, 0.7)        # gaps / beads along the wall
    p['dwallgap_sigma'] = LU(2.0, 10.0) * s
    p['wall_jitter'] = U(0.3, 2.0) * s     # walls drawn from a displaced mask (annotation offset)
    p['jitter_sigma'] = LU(10.0, 40.0) * s
    p['dapi_cyto'] = U(0.15, 0.6)           # cytoplasm (PolyT-like) part; v3: dominant (was 0-0.1), real DAPI repeats PolyT
    p['dhaze'] = U(0.15, 0.6)              # v3: weight of the flat tissue haze (v2: fixed 1)
    p['dcyto_sd'] = U(0.2, 0.6)            # v3: regional DAPI/PolyT ratio (log-sd), so DAPI does not copy PolyT exactly
    p['dapi_clump'] = U(0.0, 0.5)          # junction / rim clumps (x PolyT clumps / mean cell PolyT)
    p['nuc_p_small'] = U(0.15, 0.7)        # faint dots in many small cells (real dense core)
    p['nuc_p_large'] = U(0.0, 0.2)         # ... rare in big cells
    p['nuc_r'] = LU(1.5, 3.0) * s          # small dots
    p['nuc_amp'] = LU(0.2, 1.0)            # v3: brighter (was 0.08-0.5); x haze
    p['nuc_tex'] = U(0.1, 0.5)             # chromatin texture
    p['nuc_polyt'] = U(0.6, 1.3)           # PolyT inside nucleus vs cytoplasm (hole or spot)
    # --- tissue / background (real background is mid-grey, never black) ---------------------
    p['bg_p'] = LU(0.25, 2.0)              # v3: brighter (real 0.145 vs 0.073); medium fluorescence outside tissue vs mean cell signal; real
                                           # PolyT bg 0.05-0.3 vs cells 0.22-0.37, brighter than vacuoles
    p['bg_d'] = U(0.2, 0.9)                # v3: brighter (real bg p50 0.119 vs v2 0.074); real DAPI bg 0.11-0.24 vs cells 0.15-0.37
    p['bg_inside'] = U(0.0, 0.6)           # fraction of that pedestal also under the tissue
    p['glow_p'] = U(1.0, 3.0)              # v3: stronger (real 0.119 vs 0.064); out-of-focus glow; real near-far bg step 0.07-0.08 (PolyT)
    p['glow_sigma_p'] = LU(15.0, 80.0) * s
    p['glow_d'] = U(1.5, 4.0)              # v3: stronger (real near-far p50 0.188 vs v2 0.106); was 0.3-1.5
    p['glow_sigma_d'] = LU(15.0, 80.0) * s
    p['debris_per_mpx'] = LU(1.0, 40.0) / s ** 2
    p['debris_amp'] = U(0.3, 2.0)
    p['debris_sigma'] = U(0.8, 3.0) * s
    # --- stitching / illumination (dark star marks ~700 px apart in callus 9 at 4x) ----------
    p['tile'] = LU(450.0, 900.0) * s       # mosaic tile pitch
    p['vignette'] = U(0.0, 0.12)
    p['tile_gain'] = U(0.0, 0.04)
    p['seam_depth'] = U(0.0, 0.06)
    p['seam_w'] = U(0.5, 2.0) * s
    p['mark_depth'] = U(0.0, 0.5)          # dark star marks at tile corners (real: diffuse, 30-50 px)
    p['mark_r'] = U(6.0, 20.0) * s
    p['stripe_amp'] = U(0.0, 0.02)         # vertical striping
    p['stripe_sigma'] = U(0.5, 3.0) * s
    p['pad'] = bool(rng.random() < 0.08)   # zero-filled mosaic padding strip (only over background)
    p['pad_side'] = int(rng.integers(4))
    p['pad_frac'] = U(0.05, 0.3)
    # --- optics / camera ---------------------------------------------------------------------
    p['psf_p'] = U(0.8, 2.2) * s           # real 4x images look soft; 4x block mean alone ~0.3 px
    p['psf_d'] = p['psf_p'] * U(0.8, 1.3)
    p['gamma_p'] = U(0.8, 1.25)
    p['gamma_d'] = U(0.8, 1.25)
    p['photons_p'] = LU(3000.0, 100000.0)  # photons at the p99.5 level; real PolyT noise 0.001-0.003
    p['photons_d'] = LU(800.0, 20000.0)    # real DAPI noise 0.009-0.024 (low contrast channel)
    p['range_p'] = LU(8000.0, 40000.0)     # counts above offset at that level (real p99 ~30-40k)
    p['range_d'] = LU(4000.0, 20000.0)     # real DAPI p99 ~9-15k
    p['offset_p'] = U(1700.0, 2300.0)      # camera offset (real background min 1.7-2.3k)
    p['offset_d'] = U(1700.0, 2300.0)
    p['read_p'] = U(1.0, 15.0)             # read noise (counts, after 4x block averaging)
    p['read_d'] = U(1.0, 15.0)
    return p


# --------------------------------------------------------------------------- geometry
def relabel(mask):
    """Consecutive labels 1..n (0 stays background). Returns (int32 label image, n)."""
    m = np.asarray(mask)
    if m.ndim != 2:
        raise ValueError('mask must be 2-D')
    if m.dtype.kind not in 'iu':
        m = m.astype(np.int64)
    if m.size == 0 or not m.any():
        return np.zeros(m.shape, np.int32), 0
    if m.dtype.kind == 'i' and int(m.min()) < 0:
        raise ValueError('negative labels')
    mx = int(m.max())
    if mx <= 8 * m.size:
        present = np.zeros(mx + 1, bool)
        present[m.ravel()] = True
        present[0] = False
        n = int(present.sum())
        lut = np.zeros(mx + 1, np.int32)
        lut[present] = np.arange(1, n + 1, dtype=np.int32)
        return lut[m], n
    u, inv = np.unique(m.ravel(), return_inverse=True)
    inv = inv.astype(np.int32).reshape(m.shape)
    if u[0] != 0:
        inv += 1
    return inv, int(len(u) - (u[0] == 0))


def geometry(mask, with_dout=True):
    """Label geometry shared by the renderer and the demo measurements.

    wall: cell pixels touching another label (both sides of a cell-cell interface + tissue edge)
    wcc / wbg: cell pixels touching another cell / the background
    d: distance (px) of every pixel to the nearest wall pixel (0 on the wall)
    dout: distance of background pixels to the tissue (0 inside cells)
    """
    lab, n = relabel(mask)
    H, W = lab.shape
    fg = lab > 0
    wall = np.zeros((H, W), bool)
    wcc = np.zeros((H, W), bool)
    wbg = np.zeros((H, W), bool)
    a0, a1, al = slice(1, None), slice(None, -1), slice(None)
    for sa, sb in (((a0, al), (a1, al)), ((a1, al), (a0, al)),
                   ((al, a0), (al, a1)), ((al, a1), (al, a0))):
        la, lb = lab[sa], lab[sb]
        diff = la != lb
        wall[sa] |= diff
        wcc[sa] |= diff & (lb > 0)
        wbg[sa] |= lb == 0
    wall &= fg
    wcc &= fg
    wbg &= fg
    big = F32(max(H, W))
    d = ndi.distance_transform_edt(~wall).astype(F32) if wall.any() else np.full((H, W), big, F32)
    if not with_dout:
        dout = None
    elif fg.all() or not fg.any():
        dout = np.zeros((H, W), F32) if fg.any() else np.full((H, W), big, F32)
    else:
        dout = ndi.distance_transform_edt(~fg).astype(F32)
    area = np.bincount(lab.ravel(), minlength=n + 1).astype(F32)
    diam = (2.0 * np.sqrt(area / np.pi)).astype(F32)
    dmax = np.zeros(n + 1, F32)
    if n:
        np.maximum.at(dmax, lab[fg], d[fg])
    return dict(lab=lab, n=n, fg=fg, wall=wall, wcc=wcc, wbg=wbg, d=d, dout=dout,
                area=area, diam=diam, dmax=dmax)


def _wall_distance(lab):
    """Distance to the nearest wall pixel + tissue-edge pixels for an int label image (no relabel)."""
    fg = lab > 0
    wall = np.zeros(lab.shape, bool)
    wbg = np.zeros(lab.shape, bool)
    a0, a1, al = slice(1, None), slice(None, -1), slice(None)
    for sa, sb in (((a0, al), (a1, al)), ((a1, al), (a0, al)),
                   ((al, a0), (al, a1)), ((al, a1), (al, a0))):
        la, lb = lab[sa], lab[sb]
        wall[sa] |= la != lb
        wbg[sa] |= lb == 0
    wall &= fg
    wbg &= fg
    if not wall.any():
        return np.full(lab.shape, F32(max(lab.shape)), F32), wbg
    return ndi.distance_transform_edt(~wall).astype(F32), wbg


# --------------------------------------------------------------------------- random fields
def _upsample(f, k, shape):
    """Bilinear upsampling of a coarse grid (cell i covers fine px [i*k, (i+1)*k))."""
    def axis(n_out, n_in):
        c = np.clip((np.arange(n_out, dtype=F32) + 0.5) / k - 0.5, 0, n_in - 1)
        i0 = np.floor(c).astype(np.intp)
        return i0, np.minimum(i0 + 1, n_in - 1), (c - i0).astype(F32)
    i0, i1, t = axis(shape[0], f.shape[0])
    g = f[i0] * (1 - t)[:, None] + f[i1] * t[:, None]
    j0, j1, u = axis(shape[1], f.shape[1])
    return g[:, j0] * (1 - u)[None, :] + g[:, j1] * u[None, :]


def _field(rng, shape, sigma):
    """Zero-mean unit-variance smooth Gaussian random field, correlation length ~sigma px."""
    k = int(max(1, sigma // 2))
    h, w = -(-shape[0] // k), -(-shape[1] // k)
    z = ndi.gaussian_filter(rng.standard_normal((h, w), dtype=F32), sigma / k, mode='wrap')
    z -= z.mean()
    z /= max(float(z.std()), 1e-6)
    return z if k == 1 else _upsample(z, k, shape)


def _lowpass(img, sigma):
    """Fast large-sigma Gaussian blur: block-mean, blur, bilinear upsample."""
    k = int(max(1, sigma // 3))
    if k == 1:
        return ndi.gaussian_filter(img, sigma, mode='reflect')
    H, W = img.shape
    h, w = -(-H // k), -(-W // k)
    pad = np.pad(img, ((0, h * k - H), (0, w * k - W)), mode='edge')
    small = pad.reshape(h, k, w, k).mean(axis=(1, 3), dtype=F32)
    return _upsample(ndi.gaussian_filter(small, sigma / k, mode='reflect'), k, (H, W))


def _blobs(shape, ys, xs, amps, sigma):
    """Sum of Gaussian blobs with given peak amplitudes."""
    img = np.zeros(shape, F32)
    if len(ys):
        np.add.at(img, (ys, xs), np.asarray(amps, F32))
    return ndi.gaussian_filter(img, sigma) * F32(2 * np.pi * sigma ** 2)


def _sprinkle(rng, cand, density, W):
    """Random subset of candidate pixels (bool image) with per-pixel probability `density`."""
    idx = np.flatnonzero(cand)
    idx = idx[rng.random(idx.size) < density]
    return idx // W, idx % W, idx


# --------------------------------------------------------------------------- nuclei
def _nuclei(rng, g, p, rim, tex):
    """Sparse nuclei: central in filled cells, pressed against the wall in vacuolated ones.
    Returns (DAPI nucleus image, multiplicative PolyT modulation, number of nuclei,
    nucleus label image in g['lab'] ids)."""
    lab, d, dmax, n = g['lab'], g['d'], g['dmax'], g['n']
    H, W = lab.shape
    nuc = np.zeros((H, W), F32)
    pmod = np.ones((H, W), F32)
    nlab = np.zeros((H, W), np.int32)
    if n == 0:
        return nuc, pmod, 0, nlab
    N1 = n + 1
    has = rng.random(N1) < (p['nuc_p_small'] * (1 - rim) + p['nuc_p_large'] * rim)
    rn = (p['nuc_r'] * np.exp(0.2 * rng.standard_normal(N1))).astype(F32)
    rn = np.minimum(rn, 0.75 * dmax)
    has &= rn >= 1.0
    has[0] = False
    walled = rim > 0.5
    amp = p['nuc_amp'] * np.exp(0.35 * rng.standard_normal(N1))
    pfac = p['nuc_polyt'] * np.exp(0.2 * rng.standard_normal(N1))
    cfrac = rng.uniform(0.4, 0.85, N1).astype(F32)
    key = rng.random(lab.size, dtype=F32)
    if not has.any():
        return nuc, pmod, 0, nlab
    lf, df = lab.ravel(), d.ravel()
    rnp = rn[lf]
    cand = has[lf] & np.where(walled[lf], (df >= rnp + 0.3) & (df <= rnp + 2.5),
                              df >= np.maximum(rnp + 0.5, cfrac[lf] * dmax[lf]))
    idx = np.flatnonzero(cand)
    if idx.size == 0:
        return nuc, pmod, 0, nlab
    cl, kk = lf[idx], key[idx]
    best = np.full(N1, -1.0, F32)
    np.maximum.at(best, cl, kk)
    win = idx[kk == best[cl]]
    cells = lf[win]
    order = np.argsort(cells, kind='stable')
    win, cells = win[order], cells[order]
    _, first = np.unique(cells, return_index=True)        # one centre per cell
    win, cells = win[first], cells[first]
    m = win.size
    asp = np.where(walled[cells], rng.uniform(1.3, 2.2, m), rng.uniform(1.0, 1.5, m))
    theta = rng.uniform(0, np.pi, m)
    for i in range(m):
        c = cells[i]
        cy, cx = divmod(int(win[i]), W)
        if walled[c]:   # long axis along the wall: perpendicular to grad(d)
            gy = d[min(cy + 1, H - 1), cx] - d[max(cy - 1, 0), cx]
            gx = d[cy, min(cx + 1, W - 1)] - d[cy, max(cx - 1, 0)]
            if gy != 0 or gx != 0:
                theta[i] = np.arctan2(gy, gx) + np.pi / 2
        a = rn[c] * np.sqrt(asp[i])
        b = rn[c] / np.sqrt(asp[i])
        R = int(np.ceil(a + 2))
        y0, y1, x0, x1 = max(cy - R, 0), min(cy + R + 1, H), max(cx - R, 0), min(cx + R + 1, W)
        yy, xx = np.ogrid[y0 - cy:y1 - cy, x0 - cx:x1 - cx]
        ct, st = np.cos(theta[i]), np.sin(theta[i])
        rho = np.sqrt(((xx * ct + yy * st) / a) ** 2 + ((-xx * st + yy * ct) / b) ** 2)
        prof = (1.0 / (1.0 + np.exp((rho - 1.0) / 0.15))).astype(F32)
        prof *= lab[y0:y1, x0:x1] == c
        nuc[y0:y1, x0:x1] += F32(amp[c]) * prof * (1 + p['nuc_tex'] * (tex[y0:y1, x0:x1] - 1))
        pmod[y0:y1, x0:x1] *= 1 + F32(pfac[c] - 1) * prof
        inside = prof > 0.5      # rho < 1: the ellipse itself, before the PSF blur
        nlab[y0:y1, x0:x1][inside] = c
    return nuc, pmod, m, nlab


# --------------------------------------------------------------------------- illumination + camera
def _illumination(rng, shape, p, grid, strength):
    """Per-tile vignetting/gain, stitching seams, dark marks at tile corners, vertical stripes."""
    H, W = shape
    T, oy, ox = grid
    y = np.arange(H, dtype=F32) + F32(oy)
    x = np.arange(W, dtype=F32) + F32(ox)
    v = p['vignette'] * strength
    uy, ux = (y % T) / T * 2 - 1, (x % T) / T * 2 - 1
    F = (1 - v * uy ** 2)[:, None] * (1 - v * ux ** 2)[None, :]
    ty, tx = (y // T).astype(np.intp), (x // T).astype(np.intp)
    gains = (1 + p['tile_gain'] * strength * rng.standard_normal((ty[-1] + 1, tx[-1] + 1))).astype(F32)
    F = F * gains[ty][:, tx]
    ey, ex = np.minimum(y % T, T - y % T), np.minimum(x % T, T - x % T)
    sw, mr = p['seam_w'], p['mark_r']
    gs = lambda e, r: np.exp(-e ** 2 / (2 * r ** 2))    # noqa: E731
    F *= 1 - p['seam_depth'] * strength * np.maximum(gs(ey, sw)[:, None], gs(ex, sw)[None, :])
    # star-shaped dark mark where four tiles meet: a plus of two elongated lobes + a central blob
    star = np.maximum(np.maximum(gs(ey, mr)[:, None] * gs(ex, mr / 3)[None, :],
                                 gs(ey, mr / 3)[:, None] * gs(ex, mr)[None, :]),
                      gs(ey, mr / 1.6)[:, None] * gs(ex, mr / 1.6)[None, :])
    F *= 1 - p['mark_depth'] * strength * star
    col = ndi.gaussian_filter1d(rng.standard_normal(W).astype(F32), p['stripe_sigma'])
    col /= max(float(col.std()), 1e-6)
    F *= (1 + p['stripe_amp'] * strength * col)[None, :]
    return F.astype(F32)


def _camera(rng, S, psf, gamma, photons, rng_counts, offset, read):
    """PSF blur -> gamma -> Poisson shot noise -> gain -> Gaussian read noise -> offset -> uint16."""
    S = np.maximum(S, 0)
    S = ndi.gaussian_filter(S, psf)
    S /= max(float(np.percentile(S[::3, ::3], 99.5)), 1e-6)
    S = np.power(np.maximum(S, 0), F32(gamma))
    lam = S * F32(photons)
    # Poisson shot noise; Gaussian approximation above 30 photons (indistinguishable, faster)
    N = lam + np.sqrt(lam) * rng.standard_normal(lam.shape, dtype=F32)
    low = lam < 30
    if low.any():
        N[low] = rng.poisson(lam[low])
    counts = offset + F32(rng_counts / photons) * N + read * rng.standard_normal(S.shape, dtype=F32)
    return np.clip(np.rint(counts), 0, 65535).astype(np.uint16)


# --------------------------------------------------------------------------- main renderer
def render(mask, rng, params=None):
    """Render (dapi_uint16, polyt_uint16, used_params) from a 2-D label mask (same as render_v2b)."""
    return render_full(mask, rng, params)[:3]


def render_full(mask, rng, params=None):
    """Render (dapi_uint16, polyt_uint16, used_params, nucleus_mask) from a 2-D label mask.
    nucleus_mask: int32, the id of the containing cell in `mask` inside each nucleus, else 0."""
    p = sample_params(rng) if params is None else dict(params)
    g = geometry(mask, with_dout=False)
    lab, n, fg, d = g['lab'], g['n'], g['fg'], g['d']
    H, W = lab.shape
    shape = (H, W)
    N1 = n + 1
    diam = np.maximum(g['diam'], 1.0)
    fgf = fg.astype(F32)

    # ---- per-cell attributes (index 0 = background) ----
    z = (np.log(diam) - np.log(p['rim_cut_diam'])) / p['rim_cut_width']
    rim = 1 / (1 + np.exp(-z)) + p['rim_jitter'] * rng.standard_normal(N1)
    rim = np.where(rng.random(N1) < p['p_flip'], 1 - rim, rim)
    rim = np.clip(rim, 0, 1).astype(F32)
    rim[0] = 0
    fill = ((1 - rim) * rng.uniform(p['fill_small'], 1.0, N1)
            + rim * rng.uniform(0, max(p['fill_large'], 1e-3), N1)).astype(F32)
    bright = np.exp(p['cell_sd'] * rng.standard_normal(N1))
    bright *= np.clip((diam / p['rim_cut_diam']) ** (-p['size_beta']), 0.3, 3.0)
    bright = np.where(rng.random(N1) < p['p_dark'], bright * rng.uniform(0.1, 0.45, N1), bright)
    bright = bright.astype(F32)
    rimamp = (p['rim_amp'] * (p['rim_small'] + (1 - p['rim_small']) * rim)
              * np.exp(0.3 * rng.standard_normal(N1))).astype(F32)
    rimt = (p['rim_t'] * np.exp(0.3 * rng.standard_normal(N1))).astype(F32)
    wallc = np.exp(p['wall_cell_sd'] * rng.standard_normal(N1)).astype(F32)
    rimp = rim[lab]
    bp = bright[lab]

    # ---- PolyT cytoplasm: granular fill + rim with gaps ----
    tex = np.clip(1 + p['gran_amp'] * _field(rng, shape, p['gran_sigma'])
                  + p['cloud_amp'] * _field(rng, shape, p['cloud_sigma']), 0.05, None)
    rmod = np.clip(1 + p['rimgap_amp'] * _field(rng, shape, p['rimgap_sigma']), 0, None)
    Rp = np.exp(-np.maximum(d - 1, 0) / rimt[lab])
    cyto = fill[lab] * tex + rimamp[lab] * Rp * rmod * (0.6 + 0.4 * tex)
    # strands + specks inside vacuoles
    ns = _field(rng, shape, p['strand_sigma'])
    patch = np.clip(_field(rng, shape, 3 * p['strand_sigma']) + 0.3, 0, 1)
    cyto += p['strand_amp'] * rimp * np.exp(-(ns / p['strand_eps']) ** 2) * patch * (d > 1.5)
    sy, sx, sidx = _sprinkle(rng, fg & (d > 3) & (rimp > 0.5), p['speck_density'], W)
    cyto += _blobs(shape, sy, sx, p['speck_amp'] * np.exp(0.5 * rng.standard_normal(sy.size)),
                   p['speck_sigma'])
    cyto *= bp
    # clumps at 3-way junctions and along the rim (scaled by the local cell brightness)
    a, b, c, e = lab[:-1, :-1], lab[1:, :-1], lab[:-1, 1:], lab[1:, 1:]
    J = (((b != a).astype(np.int8) + ((c != a) & (c != b)) + ((e != a) & (e != b) & (e != c))) >= 2)
    J &= (a > 0) & (b > 0) & (c > 0) & (e > 0)
    jy, jx = np.nonzero(J)
    keep = rng.random(jy.size) < p['junction_p']
    jy, jx = jy[keep], jx[keep]
    jamp = p['junction_amp'] * np.exp(0.5 * rng.standard_normal(jy.size)) * bright[lab[jy, jx]]
    ry, rx, ridx = _sprinkle(rng, fg & (d <= 3) & (rimp > 0.3), p['rimclump_density'], W)
    ramp = p['rimclump_amp'] * np.exp(0.5 * rng.standard_normal(ry.size)) * bright[lab.ravel()[ridx]]
    clump_img = _blobs(shape, np.concatenate([jy, ry]), np.concatenate([jx, rx]),
                       np.concatenate([jamp, ramp]), p['clump_sigma']) * fgf
    cyto += clump_img

    # ---- nuclei (DAPI blobs; PolyT holes/spots) ----
    nuc, pmod, n_nuc, nlab = _nuclei(rng, g, p, rim, tex)
    cyto *= pmod
    # thin dark wall line between neighbours, nothing outside the tissue
    cyto *= 1 - p['pwall_depth'] * np.exp(-((d + 0.5) ** 2) / (2 * p['pwall_sigma'] ** 2))
    cyto *= fgf
    # dense-core boost + regional variation
    dens = _lowpass(g['wall'].astype(F32), p['core_sigma'])
    q = float(np.percentile(dens[fg][::7], 99)) if n else 1.0
    cyto *= 1 + p['core_amp'] * np.clip(dens / max(q, 1e-6), 0, 1.5)
    cyto *= np.exp(p['region_sd_p'] * _field(rng, shape, p['region_sigma']))
    mP = float(cyto[fg].mean()) if n else 1.0

    # ---- DAPI (v2): flat haze, context-dependent thin walls, faint nuclei, clumps ----
    hz = np.exp(p['dcell_sd'] * rng.standard_normal(N1)).astype(F32)
    vac = (1 / (1 + np.exp(-(np.log(diam) - np.log(p['dv_cut'])) / 0.3))).astype(F32)
    vac[0] = 0
    haze = hz[lab] * fgf * (1 - p['dvac'] * vac[lab] * (1 - np.exp(-d / p['dv_len'])))  # dark centres
    zw = (np.log(diam) - np.log(p['dw_cut'])) / p['dw_width']
    wg = (p['dw_small'] + (p['dw_large'] - p['dw_small']) / (1 + np.exp(-zw))) \
        * np.exp(p['wall_cell_sd'] * rng.standard_normal(N1))
    wg = wg.astype(F32)
    wg[0] = 0
    labw, dw, wbgw = lab, d, g['wbg']
    if p['wall_jitter'] > 0:   # walls from a slightly displaced copy of the mask (annotation offset)
        oy = p['wall_jitter'] * _field(rng, shape, p['jitter_sigma'])
        ox = p['wall_jitter'] * _field(rng, shape, p['jitter_sigma'])
        yy, xx = np.meshgrid(np.arange(H, dtype=F32), np.arange(W, dtype=F32), indexing='ij')
        labw = ndi.map_coordinates(lab, [yy + oy, xx + ox], order=0, mode='nearest')
        del yy, xx, oy, ox
        dw, wbgw = _wall_distance(labw)
    wd = np.exp(-((dw + 0.5) ** 2) / (2 * p['dwall_sigma'] ** 2)) * (labw > 0)
    wd *= np.where(wbgw, F32(p['edge_gain'] * p['dw_large']), wg[labw])
    wd *= np.clip(1 + p['dwallgap_amp'] * _field(rng, shape, p['dwallgap_sigma']), 0, None)
    dcy = p['dapi_cyto'] * np.exp(p['dcyto_sd'] * _field(rng, shape, p['region_sigma']))   # v3: regional DAPI/PolyT ratio
    dapi = p['dhaze'] * haze + wd + nuc + (dcy * cyto + p['dapi_clump'] * clump_img) / max(mP, 1e-6)

    # ---- rare very bright lignified (tracheary-element-like) cells: beaded rings, both channels ----
    te = np.zeros(N1, bool)
    k = int(rng.poisson(p['te_rate'] * H * W / 1024 ** 2)) if n else 0
    if k:   # strands: cells whose centroid lies near a random segment
        area = np.maximum(g['area'], 1)
        cy = np.bincount(lab.ravel(), np.repeat(np.arange(H, dtype=F32), W), minlength=N1) / area
        cx = np.bincount(lab.ravel(), np.tile(np.arange(W, dtype=F32), H), minlength=N1) / area
        ok = (g['diam'] <= 90 * p['px_scale']) & (np.arange(N1) > 0)
        for _ in range(k):
            c0 = int(rng.integers(1, N1))
            th = rng.uniform(0, np.pi)
            hl = p['te_len'] * rng.uniform(0.3, 1.0)
            along = (cy - cy[c0]) * np.sin(th) + (cx - cx[c0]) * np.cos(th)
            perp = (cy - cy[c0]) * np.cos(th) - (cx - cx[c0]) * np.sin(th)
            te |= ok & (np.abs(along) <= hl) & (np.abs(perp) <= p['te_width']) \
                & (rng.random(N1) < rng.uniform(0.5, 1.0))
    if te.any():
        tf = _field(rng, shape, p['te_sigma'])
        tw = (0.25 + 0.75 * np.exp(-d / (2.5 * p['px_scale']))) * te[lab]
        cyto += p['te_amp_p'] * mP * np.clip(tf + 0.3, 0, None) ** 2 * tw
        dapi += p['te_amp_d'] * np.clip(tf + 0.6, 0, None) ** 2 * tw     # denser beads in DAPI
    dapi *= np.exp(p['region_sd_d'] * _field(rng, shape, p['region_sigma']))
    mD = float(dapi[fg].mean()) if n else 1.0

    # ---- background (not black), debris, out-of-focus glow ----
    fgs = _lowpass(fgf, 2.0 * p['px_scale'])   # soft tissue mask: medium is displaced by the tissue
    bgf = np.clip(1 + 0.25 * _field(rng, shape, p['region_sigma']), 0.3, None)
    bgf *= (1 - fgs) + p['bg_inside'] * fgs
    polyt = cyto + p['bg_p'] * mP * bgf
    dapi = dapi + p['bg_d'] * mD * bgf
    nde = int(rng.poisson(p['debris_per_mpx'] * H * W / 1e6))
    dy, dx = rng.integers(0, H, nde), rng.integers(0, W, nde)
    out = ~fg[dy, dx]
    dy, dx = dy[out], dx[out]
    damp = p['debris_amp'] * np.exp(0.6 * rng.standard_normal(dy.size))
    deb = _blobs(shape, dy, dx, damp, p['debris_sigma'])
    polyt += deb * mP
    dapi += deb * mD * F32(rng.uniform(0.2, 1.5))
    polyt += p['glow_p'] * _lowpass(polyt, p['glow_sigma_p'])
    dapi += p['glow_d'] * _lowpass(dapi, p['glow_sigma_d'])

    # ---- mosaic illumination (same tile grid for both channels) + camera ----
    grid = (p['tile'], rng.uniform(0, p['tile']), rng.uniform(0, p['tile']))
    polyt *= _illumination(rng, shape, p, grid, 1.0)
    dapi *= _illumination(rng, shape, p, grid, float(rng.uniform(0.6, 1.4)))
    dapi_u16 = _camera(rng, dapi, p['psf_d'], p['gamma_d'], p['photons_d'], p['range_d'],
                       p['offset_d'], p['read_d'])
    polyt_u16 = _camera(rng, polyt, p['psf_p'], p['gamma_p'], p['photons_p'], p['range_p'],
                        p['offset_p'], p['read_p'])
    if p['pad']:   # zero-filled stitching padding, only where it does not hide any cell
        k = max(1, int(p['pad_frac'] * (H if p['pad_side'] < 2 else W)))
        sl = [(slice(0, k), slice(None)), (slice(H - k, H), slice(None)),
              (slice(None), slice(0, k)), (slice(None), slice(W - k, W))][p['pad_side']]
        if not fg[sl].any():
            dapi_u16[sl] = 0
            polyt_u16[sl] = 0
    used = dict(p)
    used.update(n_cells=int(n), n_nuclei=int(n_nuc), n_te=int(te.sum()))
    nuc_mask = np.where(nlab > 0, np.asarray(mask), 0).astype(np.int32)
    return dapi_u16, polyt_u16, used, nuc_mask


# --------------------------------------------------------------------------- ablation baseline
def render_naive(mask, rng):
    """Ablation: flat random intensity per cell + Gaussian blur + Poisson/read noise + offset.
    No walls, rims, nuclei, texture, glow or artifacts."""
    lab, n = relabel(mask)
    out = []
    for _ in range(2):
        val = rng.uniform(0.25, 1.0, n + 1).astype(F32)
        val[0] = rng.uniform(0.0, 0.2)
        S = ndi.gaussian_filter(val[lab], rng.uniform(0.7, 1.5))
        photons = float(np.exp(rng.uniform(np.log(150), np.log(3000))))
        span = float(np.exp(rng.uniform(np.log(4000), np.log(30000))))
        N = rng.poisson(S * F32(photons)).astype(F32)
        counts = (rng.uniform(1700, 2300) + F32(span / photons) * N
                  + rng.uniform(1, 15) * rng.standard_normal(lab.shape, dtype=F32))
        out.append(np.clip(np.rint(counts), 0, 65535).astype(np.uint16))
    return out[0], out[1]
