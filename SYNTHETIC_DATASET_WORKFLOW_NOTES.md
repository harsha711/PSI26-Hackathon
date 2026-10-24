# Building the Synthetic DAPI/PolyT Dataset: Notes from the Basics

## 1. Start with one physical tissue section

Imagine taking a thin, flat slice through plant tissue and viewing it with a microscope. The section contains many cells next to one another.

We represent that same section with three aligned images:

```text
DAPI image       PolyT image       Cell mask
```

All three images must have the same height and width. Pixel `(x, y)` must refer to the same physical location in each image. Matching dimensions alone do not prove this: check for shifts, flips, rotations, and differences in pixel size by overlaying the channels and mask on recognizable structures.

## 2. What is a pixel?

A digital image is a rectangular grid of pixels. Each pixel stores a number.

For example, an image that is 12,000 pixels high and 12,000 pixels wide has the shape `(12000, 12000)`.

The meaning of a pixel's number depends on which image it comes from:

```text
DAPI[y, x]  = amount of DAPI fluorescence at that location
PolyT[y, x] = amount of PolyT fluorescence at that location
mask[y, x]  = identity of the cell at that location
```

At one location, the values might be:

```text
mask[y, x]  = 37       → the pixel belongs to cell 37
DAPI[y, x]  = 12,500   → strong DNA-associated fluorescence
PolyT[y, x] = 4,300    → moderate RNA-associated fluorescence
```

## 3. What is a TIFF file?

`.tif` and `.tiff` are extensions for the TIFF image format. TIFF is common in microscopy because it can preserve the original numerical pixel values.

```text
DAPI.tif   → DAPI intensity at every pixel
PolyT.tif  → PolyT intensity at every pixel
mask.tif   → cell ID at every pixel
```

Python can load them as NumPy arrays:

```python
import tifffile

dapi = tifffile.imread("DAPI.tif")
polyt = tifffile.imread("PolyT.tif")
mask = tifffile.imread("mask.tif")
```

## 4. What is the cell mask?

The mask is one 2D image containing all annotated cells in the tissue section. Each pixel stores an integer:

```text
0 → no annotated cell at this pixel; the dataset must establish whether this means background or unannotated tissue
1 → cell 1
2 → cell 2
3 → cell 3
...
```

A very small mask might look like this:

```text
0  0  0  0  0  0
0  1  1  2  2  0
0  1  1  2  2  0
0  1  1  2  2  0
0  0  0  0  0  0
```

This mask contains two cells. All pixels valued `1` form cell 1, and all pixels valued `2` form cell 2.

The mask values are identifiers. They do not represent brightness, cell type, DAPI, or PolyT. Cell 2 is simply a different object from cell 1. Do not treat `0` as a verified negative cell label until annotation coverage is known.

## 5. What is one cell?

One cell is the complete group of pixels with the same positive mask value.

```python
cell_37 = mask == 37
```

This creates a binary selection:

```text
True  → this pixel is inside cell 37
False → this pixel is outside cell 37
```

We can use that selection to obtain the fluorescence within the cell:

```python
cell_37_dapi = dapi[mask == 37]
cell_37_polyt = polyt[mask == 37]
```

We can also calculate the cell's area, boundary, centroid, shape, orientation, neighbors, and mean fluorescence.

The mask gives the cell's 2D geometry. It does not by itself specify a nucleus, vacuole, or fluorescence pattern.

## 6. What are DAPI and PolyT?

DAPI and PolyT are imaging channels. They are not categories assigned to cell polygons.

### DAPI

DAPI primarily marks DNA, so its strongest signal is usually associated with a nucleus. A section through a cell does not always pass through its nucleus, especially in large plant cells where a vacuole can move the nucleus toward the edge.

### PolyT

PolyT detects polyadenylated RNA. Its signal occurs in RNA-containing regions such as the cytoplasm. In a strongly vacuolated plant cell, cytoplasm may be concentrated near the cell edge, so PolyT can sometimes look boundary-like.

A single cell can contain both DAPI and PolyT signal. We do not label a cell as "DAPI" or "PolyT."

## 7. What is one dataset sample?

One sample is one complete 2D tissue section containing many cells.

```text
sample_001/
├── mask.tif
├── DAPI.tif
└── PolyT.tif
```

The mask may contain hundreds or thousands of cells. In the real example used by notebooks `02` and `03`, the mask contains 1,885 annotated cells.

A sample is not one pixel and not one cell. It is the full aligned set of images for one field of view.

## 8. What is the main dataset table?

The main table, or manifest, has one row per tissue section. Its job is to point to the files that belong together. This is an internal record; the model will need a separate export in its expected file format.

| `sample_id` | `mask_path` | `dapi_path` | `polyt_path` | `split` |
|---|---|---|---|---|
| `sample_001` | `sample_001/mask.tif` | `sample_001/DAPI.tif` | `sample_001/PolyT.tif` | `train` |
| `sample_002` | `sample_002/mask.tif` | `sample_002/DAPI.tif` | `sample_002/PolyT.tif` | `train` |
| `sample_003` | `sample_003/mask.tif` | `sample_003/DAPI.tif` | `sample_003/PolyT.tif` | `validation` |

If only one channel is generated, the other path can be empty. The hackathon objective permits DAPI and/or PolyT.

## 9. Where does the mask come from?

Notebook `01` begins with a 3D MorphoGraphX tissue mesh. The mesh represents the surfaces of many plant cells using small triangles. Each triangle carries the identity of its cell.

```text
labelled 3D tissue mesh
          ↓ virtual cut
2D cell outlines
          ↓ fill the outlines
2D labelled cell mask
```

Notebook `01` produces the mask geometry. It does not generate DAPI or PolyT fluorescence.

## 10. What must the synthetic generator do?

The generator starts with the known cell mask and produces matching fluorescence images:

```text
                         ┌── synthetic DAPI.tif
known cell mask ─────────┤
                         └── synthetic PolyT.tif
```

For DAPI, the generator could:

1. Choose which cells have a nucleus visible in the section.
2. Place each visible nucleus inside its cell.
3. Create strong DAPI signal around the nucleus.
4. Add other weak tissue signal, background, blur, and noise.

For PolyT, the generator could:

1. Create RNA-associated signal within cells.
2. Create low-signal vacuole-like regions.
3. Concentrate cytoplasmic signal near the edge of vacuolated cells.
4. Vary the signal among cells and across the tissue.
5. Add background, blur, and noise.

The generated channels must remain aligned with the original mask.

## 11. Why create image–mask pairs?

The DAPI and/or PolyT images are inputs to a segmentation model. The mask is the correct output that we want the model to learn.

```text
Model input:     DAPI and/or PolyT image
Training target: corresponding cell mask
```

The model tries to learn:

```text
fluorescence appearance → cell boundaries and cell instances
```

The final scientific question is whether training with synthetic image–mask pairs improves segmentation of real plant microscopy images.

## 12. The complete workflow

```text
Now:       inspect an accessible labelled mesh
                         ↓
           cut sections and create 2D masks
                         ↓
           prototype a simple fluorescence generator

On release: inventory the organizers' files and annotation coverage
                         ↓
           reserve real evaluation specimens and freeze the metric
                         ↓
           calibrate synthetic DAPI and/or PolyT on development images
                         ↓
           export image–mask pairs and fine-tune Cellpose
                         ↓
           compare unchanged and fine-tuned Cellpose on reserved real images
```

## 13. Minimum data structure to implement first

```text
synthetic_dataset/
├── manifest.csv
├── train/
│   ├── sample_000001/
│   │   ├── mask.tif
│   │   ├── DAPI.tif
│   │   └── PolyT.tif
│   └── sample_000002/
└── validation/

real_evaluation/
└── reserved annotated specimens used only for the final comparison
```

Each manifest row should initially contain:

| Column | Meaning |
|---|---|
| `sample_id` | Unique name for the 2D section |
| `split` | Synthetic development split: `train` or `validation` |
| `source_mesh_id` | 3D tissue used to create the section |
| `source_dataset` | External MorphoGraphX archive or organizers' release |
| `specimen_id` | Biological specimen, if known |
| `section_family_id` | Group of nearby or related cuts from one mesh |
| `section_origin` and `section_normal` | Position and orientation of the virtual cut |
| `mask_path` | Location of the mask TIFF |
| `dapi_path` | Location of the DAPI TIFF, if present |
| `polyt_path` | Location of the PolyT TIFF, if present |
| `height_px` | Image height |
| `width_px` | Image width |
| `pixel_size` | Physical size represented by one pixel |
| `pixel_size_unit` | Unit of physical size, after confirming mesh metadata |
| `cell_count` | Number of unique positive mask labels |

Later, add the random seed, generator version, and simulation settings. Count independent specimens and meshes alongside crop counts: 200 neighboring crops from one mesh are not 200 independent tissues.

## 14. Optional cell-level table

We may create a second table with one row per cell for analysis and quality control:

| `sample_id` | `cell_label` | `area_px` | `mean_DAPI` | `mean_PolyT` | `nucleus_present` |
|---|---:|---:|---:|---:|---|
| `sample_001` | 1 | 1,240 | 4,820 | 6,130 | `true` |
| `sample_001` | 2 | 2,105 | 1,120 | 8,450 | `false` |

This table summarizes cells, but it is not a replacement for the images. A mean intensity does not preserve where fluorescence occurs inside a cell.

## 15. Basic checks for every sample

Before using a sample, verify:

1. The mask, DAPI, and PolyT images have identical dimensions.
2. The mask contains integers.
3. The meaning of mask value `0` and the annotation coverage are documented. Do not score uncertain regions as background.
4. Each positive mask value represents one cell.
5. DAPI and PolyT contain nonnegative fluorescence intensities.
6. Registration is confirmed with overlays, not only matching array dimensions; pixel size and orientation agree.
7. Channel order is recorded when DAPI and PolyT are stacked together.
8. Image resizing does not change mask labels; masks require nearest-neighbor resizing.
9. Synthetic and real cell-size distributions are checked at the pixel scale used by the model.

## 16. Information we still need from the organizers

The current hackathon materials describe the objective but do not define a final submission schema. When the files arrive, we need to determine:

- Which samples contain DAPI, PolyT, or both.
- Whether both channels are registered pixel-for-pixel.
- The physical units and pixel sizes.
- Whether mask value `0` means true background, unannotated tissue, or both.
- How samples relate to plants, specimens, and source meshes.
- Whether spatial transcript coordinates are included.
- The official training, evaluation, and submission formats.
- The segmentation metric used for judging.
- Whether external MorphoGraphX meshes may be used for training or only for prototyping.

Sections created from the same 3D mesh may be very similar. Keep related sections together when splitting synthetic data. Reserve independent annotated real specimens for the final performance comparison whenever they exist.

## 17. Where does the reference for synthetic generation come from?

The 3D mesh and the real microscopy images provide two different kinds of reference:

```text
3D MorphoGraphX meshes → reference for cell geometry
Real DAPI/PolyT images → reference for fluorescence appearance
```

The mesh tells us where cells are and what shapes they have. It does not tell us where the nucleus or vacuole is, how much RNA a cell contains, how bright the fluorescence should be, or what microscope noise looks like.

The [MorphoGraphX data page](https://morphographx.org/data/) lists plant confocal datasets and several archives with meshes. Its Arabidopsis root archive is a candidate for testing the virtual-section code before the hackathon files arrive. Check the archive contents after gaining access: the web page does not establish that it contains the face-labelled `.ply` file expected by notebook `01`. Some listed datasets are 2.5D surfaces rather than complete 3D cell meshes. The archive link redirected to Microsoft sign-in when checked here, so access is not yet confirmed.

The external page describes stains such as propidium iodide (PI). PI is a different imaging channel from DAPI and PolyT. Use external data to test mesh loading, sectioning, labels, and rasterization; do not treat PI intensity as a DAPI or PolyT reference.

The notebooks expect a real example with:

```text
data/real/sample_01/
├── DAPI.tif
├── PolyT.tif
└── mask.tiff
```

These three images represent the same tissue section. Verify their registration before measuring signal relative to cell boundaries. This real example can teach us:

- Typical DAPI and PolyT intensity ranges.
- Where DAPI appears relative to cell geometry.
- Where PolyT appears within cells.
- How much signal varies among cells.
- Typical nucleus sizes and positions.
- How often a cell lacks a visible nucleus.
- Background intensity, optical blur, and image noise.
- How fluorescence changes with cell size and shape.

The planning material also mentions optional spatial transcript coordinates. These could help model RNA localization for PolyT, but they are not required for the first generator.

The TIFF and PLY files referenced by the starter notebooks are not currently in this workspace. The external archive links also need to be opened and their contents verified before relying on them.

## 18. What does the synthetic generator receive and produce?

For each sample, the generator receives a mask created by notebook `01`:

```text
0 → no cell label in the synthetic section; inspect whether empty areas are true background or skipped cells
1 → cell 1
2 → cell 2
3 → cell 3
...
```

It then creates one or two new arrays with exactly the same dimensions:

```python
dapi.shape == mask.shape
polyt.shape == mask.shape
```

The output is an aligned sample:

```text
mask.tif   +   DAPI.tif   +   PolyT.tif
```

## 19. A practical first generator

The first version can use biological rules and random variation. We then estimate the rule parameters from real microscopy images.

### Step 1: Analyze each cell

For every positive label in the mask, calculate:

- Cell area.
- Boundary.
- Centroid.
- Width, elongation, and orientation.
- Distance from each interior pixel to the boundary.
- Neighboring cells.

These measurements provide the geometry needed to create internal structures.

### Step 2: Generate DAPI

For each cell:

1. Decide whether a nucleus is visible in this 2D section.
2. Choose a valid nuclear position inside the cell.
3. Create a round or elliptical nuclear region.
4. Give the nucleus a strong DAPI intensity.
5. Optionally add weaker wall-associated or tissue signal.

Conceptually:

```python
for cell in cells:
    if nucleus_is_visible(cell):
        nucleus = place_nucleus_inside(cell)
        dapi[nucleus] += nuclear_intensity
```

Large vacuolated cells may have nuclei near their boundaries. Some cells should have no visible nucleus because the virtual section may not intersect it.

### Step 3: Generate PolyT

For each cell:

1. Choose a cell-level RNA intensity.
2. Create spatial variation within the cell.
3. Create a low-signal vacuole-like region.
4. Concentrate PolyT signal in the remaining cytoplasm.
5. Vary the pattern among cells and across the tissue.

Conceptually:

```python
for cell in cells:
    vacuole = generate_vacuole(cell)
    cytoplasm = cell & ~vacuole
    polyt[cytoplasm] += cell_rna_intensity
```

For strongly vacuolated cells, the remaining cytoplasm may form a thin band near the cell boundary. Do not add a bright, continuous band around every cell. Real PolyT boundaries can be weak or absent; vary vacuoles, peripheral signal, and cell-to-cell intensity accordingly.

### Step 4: Simulate microscope acquisition

The initial biological signals will look too clean. We then simulate imaging effects:

- Optical blur.
- Uneven background.
- Shot noise.
- Camera or read noise.
- Intensity gradients across the tissue.
- Clipping or saturated pixels.

```text
ideal biological signal
          ↓ optical blur
blurred fluorescence
          ↓ background and noise
synthetic microscopy image
```

## 20. How real images determine generator parameters

With aligned real DAPI, PolyT, and masks, we can measure distributions instead of selecting every value by hand.

| Generator parameter | Possible measurement from real data |
|---|---|
| Background intensity | Pixels confirmed as background; `mask == 0` is insufficient if annotation is incomplete |
| Cell-level PolyT intensity | PolyT values grouped by positive mask label |
| DAPI nucleus intensity | Bright DAPI regions inside annotated cells |
| Nucleus size | Area of bright nuclear regions |
| Nucleus visibility rate | Fraction of cells containing a likely DAPI nucleus |
| PolyT spatial profile | Intensity as a function of distance from the cell boundary |
| Cell-to-cell variation | Distribution of mean intensities across cells |
| Optical blur | Width of intensity transitions around bright structures |
| Image noise | Local variation in relatively uniform regions |

For example, instead of assigning every cell the same PolyT intensity, the generator can sample from the distribution measured in real cells:

```python
cell_intensity = sample_from_real_polyt_distribution()
```

The generator should reproduce both the average appearance and the variation found in the real data.

## 21. Procedural generation and generative models

A conditional generative model would attempt to learn:

```text
cell mask → realistic DAPI/PolyT image
```

Training such a model ideally requires many aligned examples containing:

```text
real mask + real DAPI + real PolyT
```

The hackathon brief says that manual masks are scarce. There may therefore be too few paired examples to train a reliable image-generation model from scratch.

A practical first approach is a hybrid pipeline:

```text
mask
  ↓ biologically motivated procedural generator
ideal DAPI/PolyT
  ↓ parameters fitted from real images
realistic intensity, texture, blur, and noise
```

A learned model could be added later to improve image appearance while preserving the known cell geometry.

## 22. Inputs needed to implement the generator

An aligned real example is useful for calibrating the generator and assessing realism:

```text
DAPI.tif
PolyT.tif
mask.tiff
```

To create the intended geometry-derived masks, we need at least one compatible labelled MorphoGraphX mesh:

```text
example_root.ply
```

We need to confirm:

- Pixel size of the real images.
- Physical units used by the mesh.
- Whether real DAPI and PolyT images are registered.
- Whether mask value `0` means background, unannotated tissue, or both.
- Which channels are available for each sample.

A procedural generator can be written from biological assumptions and any available cell masks before a paired real example arrives. Without real images, its settings and realism remain uncalibrated. One aligned sample can support a prototype, but it cannot show generalization across tissues, specimens, microscopes, and imaging conditions.

Optional useful inputs include:

- Spatial transcript coordinates.
- Microscope metadata.
- Point-spread function or numerical aperture.
- Exposure and bit-depth information.
- Plant species, organ, tissue, and developmental-stage labels.
- Nuclear or vacuole annotations.

## 23. Recommended first implementation

The first complete version should be:

```text
2D labelled mask
  ├── procedural nucleus placement → ideal DAPI
  ├── procedural cytoplasm/vacuole model → ideal PolyT
  └── shared microscope simulation → final synthetic TIFFs
```

Compare the synthetic and real images using:

- Intensity histograms.
- Per-cell mean and variance.
- Signal versus distance from cell boundaries.
- Nucleus sizes and counts.
- Texture and noise statistics.
- Segmentation performance on the reserved real evaluation set.

An external compatible mesh can let us develop the mask pipeline now. The organizers' real TIFFs and annotation information are still needed to calibrate fluorescence and make a credible segmentation comparison.

If the external archive cannot be accessed quickly or its labels are incompatible with notebook `01`, use a small labelled toy mask to test the generator and Cellpose export while waiting. Record that this is a software test, not a biological or model-performance result. Confirm the organizers' rules before including external meshes in the final training set.

## 24. Generating images and training a segmentation model during the hackathon

There are two separate jobs in this experiment:

```text
Image generation:      cell mask → synthetic DAPI and/or PolyT image
Segmentation training: synthetic image → predicted cell mask
```

The first job produces training examples. The second job tests whether those examples help a model identify cells in real images.

### Decide what can be evaluated before training

First inventory the actual PLY and TIFF files. Count **independent annotated real specimens**, not just images or crops. Inspect whether each manual mask is exhaustive and what its `0` pixels mean. Verify DAPI, PolyT, and masks with overlays and pixel-size metadata.

If at least two independent annotated specimens exist, reserve entire specimens for real evaluation before measuring generator parameters or adjusting the model. Do not use the reserved images or masks to set generator intensities, select checkpoints, tune preprocessing, choose inference settings, or decide which channel looks best. If more annotated specimens exist, keep a separate development set for those choices.

If there is only one annotated specimen, spatially separate development and evaluation regions before the first experiment and disclose that both regions come from one specimen. This is a proof of concept, not evidence of generalization to unseen tissue. If the annotation is partial, score only confirmed, fully annotated regions. Excluding uncertain pixels from an instance metric needs an explicit scoring rule; ordinary mask value `0` does not make them ignored automatically.

Freeze the real evaluation region, the metric, and the preprocessing before viewing fine-tuning results. A suitable primary metric is Cellpose's instance-mask average precision at a specified intersection-over-union threshold, such as `0.5`, with the threshold reported. Its API also provides boundary scores and aggregated Jaccard index. Use exactly the same real inputs and inference settings for the unchanged and fine-tuned model. See the [Cellpose metrics API](https://cellpose.readthedocs.io/en/latest/api.html).

### A small first experiment

For a first complete run, use one channel and a small number of varied mask and image crops. PolyT is a reasonable first channel because the starter Cellpose notebook shows a useful PolyT baseline on its example. A crop count such as 100–200 is a workload target, not a count of independent tissues. Record how many specimens, meshes, and section families those crops represent. Choose crops that contain several cells and preserve enough context for larger cells.

1. Prototype mesh loading, mask generation, and the basic fluorescence code with a compatible external MorphoGraphX dataset if one is accessible.
2. When the organizers' files arrive, inventory them, verify registration and annotation coverage, and freeze the real evaluation set and metric.
3. Run the installed, unchanged Cellpose model on the reserved real images and save its predictions. Keep the evaluation scores unseen while building the generator.
4. Generate or select labelled 2D masks. Record `source_dataset`, `source_mesh_id`, specimen or tissue ID if known, and section position and orientation.
5. Create synthetic PolyT images with varied signal, including weak or missing peripheral signal, low-signal vacuoles, blur, background, and noise. Calibrate appearance only with the organizers' development images.
6. Save each image with its unchanged, aligned mask. Inspect real and synthetic development crops side by side, especially large, low-contrast, and partly visible cells.
7. Export image and mask pairs in the format expected by the installed Cellpose version; verify that Cellpose reads a few pairs.
8. Fine-tune from the same built-in starting model used for the unchanged baseline.
9. Run the fine-tuned model on the same reserved real images with identical preprocessing and inference settings.
10. After both models and their settings are fixed, score the saved baseline and fine-tuned predictions on the reserved real images. Inspect where predictions improved or worsened.

Use development images and real-versus-synthetic diagnostics to inspect artificial peripheral bands, unrealistic cell sizes, or normalization differences while improving the generator. Change one major choice at a time. Run the reserved real evaluation only after those choices are fixed. If its result motivates another revision, report that subsequent comparison as exploratory rather than an untouched final test. Add DAPI only if time permits after the single-channel pipeline runs end to end.

### Exporting the manifest to Cellpose

`manifest.csv` records which files belong to each section. Cellpose's file loader expects paired files in a training directory, for example:

```text
sample_000001_img.tif
sample_000001_img_masks.tif
```

The mask file must contain integer instance labels. The current Cellpose training documentation uses this naming pattern and notes that train and test images should have similar cell-diameter distributions. Check the version installed on the VM before exporting, then record the version and channel order. Keep `real_evaluation/` outside the fine-tuning directories; a tool's `test_dir` argument should not be assumed to protect a final untouched evaluation set. See the [Cellpose training guide](https://cellpose.readthedocs.io/en/latest/train.html).

### Time for one run

The VM's GPU, memory, Cellpose version, and actual dataset are not yet known, so the earlier 3–8 hour figure cannot serve as a reliable runtime estimate. Benchmark one representative crop through image generation and inference, then run a short fine-tuning job on a few crops. Record wall time, peak GPU memory, peak system memory, and any startup or mask-processing overhead.

Estimate the planned run from these measurements, including the intended number of crops and epochs. Leave time for data access, implementation, evaluation, and presentation. If the first short run is slower than expected, reduce the crop count or training duration while preserving a complete baseline-versus-fine-tuned comparison.

### How much data to start with

The 100–200 crops above are an initial workload, not a minimum required by Cellpose. Expand only if the pipeline works on development data and time remains. Do not use the reserved real evaluation score to choose the dataset size. Variety across cell sizes, tissue regions, and source meshes matters more than making many nearly identical neighboring slices. Record the number of independent sources alongside the number of crops.

Keep real annotated evaluation specimens separate from generator calibration, synthetic training, and model selection. One annotated specimen can demonstrate the workflow, but cannot establish performance across different specimens. Match the synthetic and real cell-diameter distributions at the resolution used for training; Cellpose does not automatically remove this scale mismatch.

The example real image in notebooks `02` and `03` is 12,000 × 12,000 pixels. Its two `uint16` channels and one `int32` mask occupy about 1.15 GB before model inputs and temporary arrays. Work on crops for training; run full-section inference only after checking memory and runtime.

### Which model is trained?

Cellpose is the segmentation model in this first experiment. The procedural image generator follows rules and sampled parameters; it does not require neural-network training. A separate learned generator, such as pix2pix, SPADE, or a mask-conditioned diffusion model, would require its own training stage and enough aligned real image–mask examples. Add that only if the available data and remaining hackathon time support it.

Report the score difference between unchanged and fine-tuned Cellpose on the reserved real data, including decreases. Record the number of independent real specimens and source meshes, annotation coverage, crop count, cell-size distributions, channel, model version, training settings, runtime, preprocessing, and metric. If evaluation uses regions from one specimen, label it a within-specimen proof of concept.
