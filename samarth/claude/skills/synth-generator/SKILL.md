---
name: synth-generator
description: Playbook for building the PSI26 synthetic image generator, which turns plant-cell masks (sliced from 3D MorphoGraphX meshes) into realistic DAPI/PolyT images. Covers slicing at a matched scale, 3D nucleus placement, the layered biology → optics → camera model, fitting parameters to real-image statistics, SynthSeg-style randomization ranges and ablation switches. Load when writing or changing generator code, slicing meshes, or deciding what the fake images should contain.
---

# Synthetic generator playbook

**Read AGENTS.md §4–6 first** for the data facts, traps and default plan. This file is the how-to.

The core idea, in plain words: an image is a stack of causes. There's the shape of the cells; then where the stained stuff sits inside them (nucleus, a thin rim of cytoplasm, the dark water-filled vacuole); then how the microscope smears it (blur); then how the camera records it (offset and grainy noise). We build each cause as its own layer with an on/off switch. That way we can (a) fit each layer to the real image and (b) measure which layers actually matter, which is the **ablation**.

## 1. Geometry: getting masks that look like the real masks

**Match scale first, before anything else.**
- Real cells: median equivalent diameter about 114 px at full resolution. Cellpose-SAM is most comfortable around 30 px (trained on 7.5–120).
- Pick a **working scale** factor `f` so the real median becomes about 35 px: `f ≈ 114/35 ≈ 3.3`. Downsample the real images and masks by `f` (masks with nearest-neighbour). Record `f` in every config.
- For synthetic masks, choose `pixel_size` in `section_mesh` (µm/px) so the **median synthetic equivalent diameter ≈ 35 px** too. If the real µm/px is known (AGENTS §8 Q2), use `real_um_per_px × f`. If not, match in pixel space directly.
- Then **check the histograms**: synthetic vs. real-at-working-scale for equivalent diameter, eccentricity and area. If the synthetic cells are too small or too round, rescale (random factor ~0.6–1.8) and **stretch anisotropically** (random 1–3× along a random axis) before rendering. The shape gap (Trap 2) can sink everything, so look at this plot early.

**Sampling sections** (using `starter/sectioning.py::section_mesh`):
- Origin: uniform inside the mesh bounding box, shrunk 10% from the edges. Normal: uniform random on the sphere, plus some axis-aligned cuts (real sections are often roughly longitudinal or transverse).
- Reject sections with fewer than ~30 closed cells. Crop into tiles (256–512 px at working scale); keep tiles with ≥ 5 cells (Cellpose skips training images with fewer than `min_train_masks=5` masks).
- **Walls and gaps:** neighbouring polygons share edges, so the mask has no wall pixels. Erode each label by 1 px to make a thin wall band; that's where wall autofluorescence goes.
- Slicing is slow in pure Python (a loop over triangles). Pre-filter triangles with vectorized NumPy, cache sections to disk and parallelize with `multiprocessing`. Build the dataset once, then render many times.
- More tissues means less shape bias: use every mesh the organizers provide.

**Nuclei (biology meets geometry):**
- *v1 (2D, fast):* per cell, a nucleus is visible with probability `p ≈ min(1, 2·r_n / cell_depth)`, using the minor axis as a stand-in for depth. Its radius `r_n` grows slowly with cell size (nuclei don't scale like cells). Position: near the centroid for small cells; for large/elongated cells, against the wall at a random point along the boundary.
- *v2 (3D, physically right):* per 3D cell (trimesh submesh per label), place a sphere/ellipsoid nucleus inside it (centred if small, pressed against the wall if large). Slice the cells and nuclei with the same plane. The visible disc radius is `sqrt(r_n² − d²)`, where `d` is the distance from the nucleus centre to the plane. "Cells with no nucleus visible" then appear at the true geometric rate automatically, and a judge can see we thought in 3D.

## 2. Biology layers (each one a switch)
Work in "true fluorophore density" units (0–1-ish floats) at the working scale.

| Layer | DAPI | PolyT | How |
|---|---|---|---|
| `nuclei` | bright, with blotchy chromatin texture | faint (some nuclear RNA); bright perinuclear halo | disc/ellipse × (1 + low-amplitude blob noise) |
| `cytoplasm_rim` | weak | **main signal**: a band hugging the wall | `exp(-d_wall / t)`, where `d_wall` = distance-to-wall (`scipy.ndimage.distance_transform_edt` per label) and `t` = rim thickness; small cells → large `t` (filled), large cells → thin rim |
| `vacuole` | dark | dark | whatever the rim doesn't cover; a tiny floor value |
| `per_cell_var` | per-cell brightness × lognormal | same, separate draw | fit μ, σ to the real per-cell mean intensities |
| `wall_af` | **faint wall line** (autofluorescence) | very faint | the eroded wall band × a small constant |
| `tissue_field` | slow brightness drift across the tissue | same | multiply by a smooth random field (Gaussian-filtered noise, large σ) |
| `puncta` | none | grainy RNA speckle | sparse Poisson points, blurred (optionally from transcript density; see the scout card) |

## 3. Optics and camera
| Layer | How | Fit from real image |
|---|---|---|
| `blur` | Gaussian PSF, σ_psf px (or `microsim` for a real PSF) | edge sharpness / power spectrum falloff |
| `out_of_focus` | add `w × gaussian(img, 3–5·σ_psf)`, which is the light from the thick section above and below | halo around bright nuclei |
| `flatfield` | multiply by a per-tile vignetting pattern on a grid (mosaic FOVs), with faint seams | the grid pattern in a heavily smoothed real image |
| `camera` | `counts = offset + Poisson(gain_e · img) / gain + N(0, read²)`, clipped to uint16 | **photon transfer curve:** in flat patches, variance ≈ gain·(mean − offset) + read². A straight-line fit gives gain and read noise. Offset ≈ the minimum ≈ 2,000 |

Then apply **exactly the same preprocessing** as the real images (`starter/cellpose_baseline.py::preprocess_image`) and the same downsampling. Fake and real must enter the model the same way.

## 4. Fitting parameters to the real image (the math approach)
Measure these summary statistics on the **real-train region only**, never the test region:
1. background percentiles outside the tissue
2. distribution of per-cell mean intensity (fit a lognormal)
3. **the wall-distance profile:** mean intensity vs. distance from the wall inward, binned by cell size. This one curve shows rim thickness, vacuole darkness and nucleus brightness. It's the single most useful fitting target.
4. fraction of cells with a visible DAPI nucleus, and nucleus size vs. cell size
5. the photon transfer curve (gain, read noise)
6. radially averaged power spectrum (blur, texture)

Fit by hand first (minutes). If there's time, run an automated loop: random or Bayesian search over the parameters, minimizing the distance between the synthetic and real statistics. That's *simulation-based inference* / approximate Bayesian computation, and it's a strong "rigor" story.

## 5. Randomization (SynthSeg-style)
After fitting, **widen** every parameter to a range around the fitted value (roughly ×0.5–×2 for intensities, ±50% for σ and thickness), plus a random gamma of 0.7–1.4, random flips and 90° rotations, and a random channel mode (DAPI only / PolyT only / both). Per-sample draws come from a seeded RNG. The bet is that a model trained on wide variation treats the real image as just one more variation. Compare *fitted-only* vs *fitted+randomized* as an ablation row.

## 6. Code contract
- `render(mask, cfg, rng) -> {"dapi": float32 HxW, "polyt": float32 HxW}`. `cfg` is a dict with one boolean per layer (Sections 2–3), a `randomize` flag and the parameter values.
- Save as `<id>_img.tif` (channels last when both channels are present) and `<id>_img_masks.tif`, plus `<id>.json` holding `cfg`, `seed`, mesh, plane origin/normal and `f`. Every sample must be reproducible from its JSON.
- Always save **PNG side-by-sides** (real tile | synthetic tile, same display scaling) to `outputs/samples/`. The `realism-expert` agent critiques these, and they become presentation slides.

## Learned
<!-- /research appends verified, build-changing facts here, each with a source. -->
- **Section thickness ≈ 10 µm** for plant MERSCOPE (an Arabidopsis MERFISH atlas used 10 µm; Vizgen gives 3–12 µm for frozen tissue). **Nucleus visibility:** P(visible) ≈ min(1, (T + D)/H), where T = effective in-focus thickness, D = nucleus diameter and H = cell depth. Fit T to the real "no DAPI blob" fraction by size bin. → [note](../../../research/notes/2026-10-23-2230-realism-layer-spec.md)
- **Optics blur is tiny:** at ~0.108 µm/px, a 60×/1.4 NA PSF is σ ≈ 0.7 px full-res / 0.5 px at working scale. The visible blur is mostly *defocus within the thick section*, so fit it from nucleus edge width, not a theoretical PSF. **Biology layers matter more than optics layers.** (Same note; 0.108 µm/px is unconfirmed.)
- **Rim thickness is ~constant in µm, not proportional to cell size**, so the dark vacuole fraction grows with cell size on its own. Don't paint a sharp wall line in PolyT; it only *looks* like an outline because the cytoplasm hugs the wall. (Same note.)
- **PolyT in nuclei is uncertain:** oligo-dT signal fills the nucleoplasm in Arabidopsis mesophyll (contradicting "PolyT nuclei faint" in §2). **Measure PolyT inside nucleus / PolyT in rim on our data** before choosing.
- **DAPI wall glow = UV-excited phenolics** (ferulic acid, lignin) emitting in the DAPI band (PMC5874599). Measure the ring-to-nucleus ratio; check whether PolyT shows the same ring (broadband autofluorescence).
- **Measured on our data (2026-10-24, read-only VM stats):** only **7–15% of callus cells show a DAPI nucleus blob** (≥ 300 px; group B: ~3–6% of small cells, 9–16% of large cells); the blob median diameter is 30–40 px. So the `nuclei` layer should make visible nuclei the *exception*, not the rule.
- **Two intensity regimes in the real data:** callus_9/10 are raw (camera offset ~2,000), and the other 9 samples are background-subtracted (min 0). The `camera` layer must randomize between both (or normalize per image identically for real and synthetic). Don't fit offsets to callus_9 alone. (AGENTS.md §4)
- **Measured profiles (`psi/measure.py`, outputs/measure/*.json):**
  - PolyT is highest at the wall and decays inward in large cells (callus_9: 0.40 → 0.22 over 25 working px); small cells are flat.
  - PolyT in nuclei is **1.8–4.3× the rim** (nuclei glow in PolyT too).
  - DAPI wall ring/interior ≈ 1.0 on average, but callus_9 shows thin bright wall lines in places.
  - Neighbouring cells correlate in brightness at 0.70–0.90, so the tissue field dominates.
  - Size and aspect quantiles for calibration are stored in the JSON.
- **v1 side-by-side lessons (outputs/samples/):**
  - **Never leave dark gaps between cells.** Real walls are bright or invisible; fill gaps with the neighbouring edge value (`gap_fill`).
  - The rim must span thin-and-dark (callus_1: t ~2–6 px, floor ~0.05) to soft-and-filled (callus_9).
  - Texture must be soft (σ 3–10 px), not salt-and-pepper.
- **Sim-to-real research ([note](../../../research/notes/2026-10-23-2330-scout-synthseg-dr-simgan.md)):**
  - SynthSeg's biggest losses came from removing shape deformation (−4.3 Dice) and the bias field (−3.7), so geometry randomization and `tissue_field` matter before texture or noise.
  - Use the mixed narrow/wild sampling it borrows from SynthSeg (`p_wild`).
  - Unlabeled distractors were the strongest domain-randomization ingredient (Tobin: 1.8 → 7.2 cm error without them; hence `debris`).
  - Structured beats uniform randomization.
  - Cellpose normalizes each crop, so the *ratios* between layers and the *form* of the intensity regime matter, not the absolute levels.
  - Pre-generate ~2–3k unique tiles; don't recycle a few hundred.
- **Callus has zones:** compact (small cells, central large nuclei, filled cytoplasm, starch near the nucleus) vs friable (large vacuolated cells, wall-pressed nuclei, intercellular gaps). Nucleus size varies widely (endoreduplication), so draw it from a fitted distribution.
