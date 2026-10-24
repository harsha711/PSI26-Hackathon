# Scout: what SynthSeg, domain randomization and SimGAN actually randomized, and the recipe for our generator

Phase P1-generator. Desk research only. Tags: [P] = read in the paper/code this session; [C] = read in the SynthSeg GitHub code; [S] = secondary summary of a paper (numbers not double-checked in the PDF); [G] = my own inference or general knowledge, treat as a prior.

## Plain-language summary

1. **SynthSeg's trick is "make the training images weirder than any real scan."** It takes a label map, paints every label with its own random brightness and its own random grain, bends the shapes, adds a smooth uneven-lighting field, blurs and downsamples as if it were a cheap low-resolution scan, and bends the brightness curve (gamma). Every ingredient is redrawn per training sample from a wide range, so a real scan ends up looking like one more sample. In its ablations, the most expensive things to remove were the **shape deformation (-4.3 Dice points)** and the **uneven-lighting field (-3.7)**. Making the brightness ranges much narrower cost -2.1. Brightness grain itself was not ablated separately [P arXiv v4].
2. **Their ranges are mostly about "any MRI contrast." Ours is one microscope.** SynthSeg needed fully random contrast because test scans included CT and FLAIR. We have one modality with a known polarity (bright rim, dark vacuole). So we should randomize the *strength* of each layer, keep the *ordering* mostly fixed, and add a minority of fully random-contrast tiles as insurance, which is SynthSeg's own `mix_prior_and_random` option (half the samples use narrow priors, half use fully random ones) [C].
3. **Domain randomization (Tobin, Tremblay, Prakash) says: variety of the *nuisance* things matters, and structure beats pure randomness.** Distractors (clutter that is not the target) were the most important ingredient in Tobin (error 1.8 cm with them vs 7.2 cm without). Noise barely mattered. In Prakash's structured version, placing things according to the scene's structure beat uniform random placement by more than 2x on hard cases, and it saturated at about 10k images instead of 50k+. Our mesh sections are already "structured" masks; the lesson is to keep the *biology layers coupled to the geometry* (rim hugs the wall, nucleus inside the cell) and randomize only the parameters of that coupling.
4. **SimGAN is a no for this weekend.** It needs unlabeled real images, a GAN that is touchy to train (they used a low learning rate and hundreds of thousands of steps), and it only showed gains of 11.2 -> 7.8 deg error when the simulator was already decent. A cheap stand-in (spectrum/histogram matching) is listed as a low-priority card.
5. **Synthetic pretrain then fine-tune on real tends to beat dumping everything in one pot, and the benefit is biggest when real labels are few.** But the evidence is mixed and confounded, and our real labels are plentiful in pixels but noisy (Cellpose-origin, incomplete). We should run both arms.
6. **Budget warning:** SynthSeg trained 300,000 steps for about 7 days. We have about 6,000 steps. Very wide randomization needs long training, so under our budget keep ranges moderate (about 80% structured, 20% wide) and pre-generate a few thousand unique tiles instead of reusing a few hundred.

## 1. SynthSeg generative model (Billot et al., Medical Image Analysis 2023; arXiv 2107.09559v4; code github.com/BBillot/SynthSeg)

### Pipeline order (conceptual)
Label map -> random affine + elastic deformation (of the labels) -> per-label Gaussian mixture sample (intensity) -> bias field (multiplicative) -> intensity augmentation (min-max normalize, gamma) -> blur + low-resolution simulation (downsample then resample) -> network. I could not confirm the exact order of gamma vs blur from the code; check `labels_to_image_model.py` if the order matters to you.

### Ranges: paper (Table S1 / Sec. 3.1) vs released code defaults
| Component | Paper [P] | Code [C] |
|---|---|---|
| Label intensity mean mu | U(0, 255) per label, independent across labels | `prior_means` default U(25, 225) |
| Label intensity std sigma | U(0, 35) per label (this is the only "noise": thermal noise is modelled by the GMM std) | `prior_stds` default U(5, 25) |
| Bias field | sigma_B ~ U(0, 0.6); a 4x4x4 Gaussian grid, upsampled, exponentiated (so multiplicative, always positive) | `bias_field_std` 0.5 to 0.7; grid = 0.025 x image size; std drawn U(0, bias_field_std) per sample; applied with prob 0.95 |
| Gamma | exp(g), g ~ N(0, 0.4) (text calls it a std, table says variance; ambiguous) | `gamma_std=0.5` in the main model; sampled in the log domain, prob 1 |
| Resolution | slice spacing U(1, 9) mm, thickness U(1, spacing) mm, HR = 1 mm; blur width multiplier U(0.95, 1.05) | `max_res_iso=4`, `max_res_aniso=8`; blur uses `0.75 * max_res` kernel size and 1.03 coefficient |
| Rotation | U(-20, 20) deg per axis | 15 (docstring), 10 in one layer |
| Scaling | U(0.8, 1.2) | 0.2 |
| Shear | U(-0.015, 0.015) | 0.012 |
| Translation | U(-30, 30) mm | off by default |
| Elastic | stationary velocity field, 10^3 grid, sigma_SVF ~ U(0, 4) | `nonlin_std` 3 to 4, `nonlin_scale` 0.04 to 0.0625 |
| Extra noise | none separate | `noise_std` default 0 (optional, drawn U(0, noise_std), prob 0.95) |
| Training | 300k Adam steps, lr 1e-4, batch 1, ~7 days on one GPU | `steps_per_epoch=10000`, `dice_epochs=50` |

Note the paper and code disagree in places, and the code default GMM priors (25-225, 5-25) are narrower than the paper's (0-255, 0-35). Don't cite one as the other.

### Ablations that matter (Sec. 5.2, Fig. 9-10) [P]
- No spatial/non-linear deformation: **-4.3 Dice points** (biggest).
- No bias field: **-3.7**.
- No lesion simulation: -3.9 on ADNI and FLAIR (pathology-specific).
- Tightest GMM priors (mu in [50,200], sigma in [1,15]): **-2.1**. Slightly tighter (mu in [10,240], sigma in [1,25]): about the same as full. So the wide range is mostly insurance; the first 10% off each end is free.
- Contrast- and resolution-specific training (SynthSeg-RC, i.e. matched to the test contrast): **-2.6 on average vs full random**. Being specific was worse than being random across datasets.
- Number of label maps: 1 map gave Dice 0.68 to 0.80; plateau at 5 (10 for one dataset). Adding automatic maps from more subjects gave +1.9 to +2.0 and +4.7 on the 30 scans with the largest ventricles, so rare large shapes needed coverage.
- Limits: slightly below supervised in-domain (T1: 0.88 vs 0.91); thin structures lose accuracy at low resolution (-3.8 Dice from 1 to 7 mm).

### What it means for us
- The **label map = our mask**; the **GMM label classes = our layer classes** (nucleus, rim, vacuole, wall, gap/background). Draw their relative levels from wide distributions per tile.
- The **deformation ablation being the largest** matches our Trap 2 (shape gap). Do not skip geometry randomization to spend time on texture.
- **Bias field -> our tissue_field + flat-field.** It was the second most valuable item.
- **Resolution randomization -> blur plus a downsample/upsample round trip,** with optional anisotropy.
- **Gamma** is cheap and in both code and paper.

## 2. Domain randomization lessons

### Tobin et al. 2017 (arXiv 1703.06907) [P via ar5iv]
Randomized per sample: number (0-10) and shape of distractors, object positions and textures, table/floor/skybox/robot textures (random RGB, gradients, checkers), camera position (+-5 cm box), angle (+-0.1 rad), field of view (+-5%), 1+ lights with random position and specularity, random noise. Real test error 1.3-2.4 cm; sim-train error 0.3-0.5 cm (it overfits sim, so the sim-to-real gap exists anyway).
- Fewer than ~1,000 unique textures degraded the result significantly (variety count matters, not just range width).
- **Removing distractors: error rose to 7.2 cm** (from 1.8). Removing camera randomization: small loss. Removing noise: negligible effect on accuracy (small noise helped convergence).
- ImageNet pretraining was not essential with enough data.

### Tremblay et al. 2018 (arXiv 1804.06516) [P via ar5iv]
100k images: random car models, textures from 8K Flickr images, **flying distractors**, 1-12 lights, camera angle, background photos. Ablation (50k images, full 73.7 AP): fixed light 67.6, no textures 69.0, 4K textures 71.5, no data augmentation 72.0, no flying distractors -1.1, no light augmentation 73.6 (negligible). Saturates near 10K images with a pretrained network (50K without). Freezing pretrained layers hurt (66.4 vs 78.1). Fine-tuning on all real data: 98.5 AP vs 96.4 real-only (+2.1). Precision at high recall was worse than the realistic VKITTI baseline: mismatch from ignoring scene context.

### Prakash et al. 2019, Structured Domain Randomization (arXiv 1810.10093) [S via ar5iv]
Randomizes within a scene template (about 20 road scenarios, splines, context objects placed by structure, textures, lighting, camera). KITTI AP@0.7 (Easy/Moderate/Hard): uniform DR 25k = 56.7/38.8/24.0; **SDR 25k = 77.3/65.6/52.2.** SDR reaches 43.7 on Hard with 1k images and saturates around 10k; DR still improves until 50k+. Ablations: no context hurt; fixed scenario type 46-52 AP (variety of scenario matters); removing random saturation had the largest effect (the texture gap); lighting mattered most for DR but not for SDR. SDR pretraining then real fine-tuning beat real-only, most when real labels were few.

### Translation to our pipeline
- **"Structured" = coupled to geometry.** Keep nucleus-in-cell, rim-hugging-wall, vacuole-fills-the-rest. Randomize the parameters, not the topology. Our mesh slices are already the SDR-like structure; the cheap alternative (random Voronoi, uniform gray fills) is the DR baseline and is a good ablation row.
- **Distractors:** Tobin's strongest ingredient. For us: unlabeled debris and bright specks, PolyT speckle clusters outside cells, out-of-focus "ghost" cells from the slab above/below (a blurred second rendering of another mask, shifted, at weight 0.1-0.4), tissue edge and empty gaps. Do NOT paint unlabeled cell-like objects, since real masks already contain unannotated cells (Trap 3).
- **Too-wide ranges:** none of the three papers shows a clean "too wide hurts" curve. The evidence for caution is indirect: Tremblay's lower precision at high recall (distribution mismatch), SynthSeg slightly below supervised in-domain, AnyStar failing when contrast polarity is narrowed wrongly (see Section 5). The risk for us is the **6k-step budget**, not the range per se [G].
- **Noise barely mattered** in Tobin. Don't spend the weekend perfecting the noise model; the photon-transfer fit is still worth 30 minutes because Cellpose normalizes per crop and noise relative to the rim signal is what survives normalization [G].

## 3. SimGAN (Shrivastava et al., CVPR 2017, arXiv 1612.07828) [S via ar5iv]
- A fully convolutional ResNet "refiner" edits synthetic pixels (no striding), trained against a patch-wise discriminator on **unlabeled real images**. Three tricks: L1 self-regularization to keep annotations valid, local (patch) adversarial loss, and a history buffer of past refined outputs.
- Results: MPIIGaze gaze error 11.2 deg (raw synthetic) -> **7.8 deg** (refined); NYU hand pose within 5 px: 69.7% -> 72.4% (1x data), 83.3% (refined, 3x data) vs real 74.5%. Human raters could not tell refined images from real (51.7%). No real labels used.
- What it changed: skin texture, sensor-like noise, iris appearance (i.e. sensor/texture realism, not geometry).
- Failure modes: artifacts without the history buffer (gaze error 12.2 deg), whole-image discriminators produced boundary artifacts, early adversarial noise, low lr (2e-4 -> 5e-5 after 600k steps) and long training. L1 may be too restrictive for large domain gaps. Mixing refined + real labeled data was not tested.
- **Verdict:** Kill for the weekend. It needs a GAN training loop plus a separate verification that masks stay valid, on a shared T4, before a 6k-step Cellpose run even starts. If texture realism turns out to be the bottleneck, use the cheap stand-in (card 5).

## 4. Mixing synthetic and real
| Source | Finding |
|---|---|
| Tremblay 2018 [P] | Synthetic pretrain + all real fine-tune: 98.5 vs real-only 96.4 AP (+2.1). |
| Prakash 2019 [S] | SDR pretrain + real fine-tune beat real-only; largest gain with the fewest real labels. |
| arXiv 2202.00632 (2022) [S abstract] | Mixed datasets with 5-20% real gave the largest cut in real data needed (up to 70% less) for detection. |
| arXiv 2603.18427 (2026) [S search summary] | Merging synthetic with real degraded segmentation as synthetic volume grew; real fine-tuning after synthetic pretraining helped. |
| arXiv 2508.16783 (2025) [S search summary] | Chest X-ray classification: pretrain + fine-tune beat mixed when 30k+ real samples. |
| arXiv 2506.24093 (2025) [S search summary] | Warns that these comparisons are confounded by dataset size, imbalance and large-scale pretraining. |
| arXiv 1907.07061 (2019) [S search summary] | Fine-tuning with 2.5-10% of the real set after synthetic training: performance rises steadily with the real fraction. |

**Reading for us:** no typical ratio exists; the one hard number is "5-20% real" for a mixed set in detection. For segmentation the weight of evidence leans to pretrain-then-fine-tune, but it is weak and mostly not from microscopy. Because Cellpose-SAM is already pretrained, our "synthetic" stage is itself a fine-tune; the 6k step budget makes sequential (e.g. 4k synthetic then 2k real+synthetic) equal in cost to one mixed run. Run both and report honestly. Note: the cellpose-finetune playbook says always start from fresh `cpsam_v2`; the two-stage arm is one deliberate exception, started from the arm's own stage-1 checkpoint (document it).

## 5. Microscopy precedent worth knowing: AnyStar (Dey et al., WACV 2024, arXiv 2307.07044) [S via ar5iv]
Domain-randomized 3D blob (nucleus) generator: spheres on a jittered grid, distance corrupted with Perlin noise (oblong irregular shapes), GMM foreground intensities with multiplicative Perlin texture, **three background models chosen at random** (bright foreground on plain background; random contrast; textured random-shape background), then bias field, Gibbs ringing, sharpening, gamma, cutout, per-axis anisotropic blur, elastic, flips/90 deg rotations, and Gaussian/Poisson/speckle noise. One network segmented fluorescence nuclei, micro-CT and EM nuclei without retraining. The "bright foreground, plain background" variant **fails on dark-foreground data** (NucMM-M), so randomizing contrast polarity mattered. Pretrained Cellpose matched it on well-represented fluorescence sets and lost on unseen modalities. Limit: sliding-window inference works best if patch object sizes match simulated sizes (same as our scale trap). Parameter ranges are in the supplement/code (github.com/neel-dey/AnyStar), which I did not read.

## 6. Concrete randomization table for OUR generator
All values at the **working scale** (median cell about 35 px; 1 working px ~ 0.36 um if 0.108 um/px holds, unverified). Draw once per tile ("T") or once per cell ("C"). "Fitted" values are to be overwritten by the read-only stats (wall-distance profile, per-cell lognormal, PTC). Sources in the last column; [G] means prior, not evidence.

| Layer | Parameter | Distribution | Range | Why |
|---|---|---|---|---|
| Geometry T | size scale | log-uniform | 0.6-1.8 x (target median 35 px) | real median diameter varies 111-173 px between samples (AGENTS 4); SynthSeg scale +-0.2 is too narrow for us; deformation was its #1 ablation |
| Geometry T | anisotropic stretch | log-uniform ratio, random axis | 1-3 | real median eccentricity 0.87 (axis ratio about 2) |
| Geometry T | rotation / flips | uniform 0-360 deg / 50% | full | SynthSeg +-20 deg because brains are aligned; sections are not |
| Geometry T | shear | uniform | +-0.1 | SynthSeg +-0.015; ours larger to cover oblique cuts [G] |
| Geometry T | elastic warp | smooth field, amplitude ~ U(0, 0.15 x median cell diameter), grid about tile/8 | | SynthSeg sigma_SVF U(0,4) on 10^3 grid; removing it cost -4.3 Dice |
| Geometry | meshes, sections | all organizer meshes, random planes | | 1 map 0.68-0.80, plateau at 5-10 maps; rare large cells needed coverage |
| Regime T | which intensity regime | Bernoulli | 50% raw (offset), 50% background-subtracted clip at 0 | AGENTS 4 groups A vs B/C; randomize the *form*, not just values |
| Regime T (raw) | offset (counts) | uniform | 1,500-2,600 | callus_9: min about 2,000-2,300 (AGENTS 4) |
| Regime T (bg-sub) | background removal | subtract smooth bg estimate (sigma 20-60 px), clip below 0 | | Group B min 0 => rectified background noise, a different noise texture [G] |
| Contrast T | level structure | 80% structured, 20% "wild" | | SynthSeg `mix_prior_and_random` is 50/50; we use less because of 6k steps [G] |
| Contrast T (structured) | rim level R | reference = 1 (images renormalized anyway) | | Cellpose normalizes every crop at the 1st-99th percentile, so absolute levels vanish and only the ratios below survive |
| Contrast T (structured) | vacuole / rim ratio v | uniform | 0.05-0.6 | vacuole darkness is the main boundary cue; up to 0.6 covers "filled" cells |
| Contrast T (structured) | gap or background / rim | uniform | 0.02-0.4 | |
| Contrast T (structured) | DAPI nucleus / rim | log-uniform | 1.5-8 | nucleus bright when present; fit on blob data |
| Contrast T (structured) | PolyT nucleus / rim | uniform | 0.3-1.3 | oligo-dT can fill the nucleoplasm (realism note, PMC4335095); the realism-expert's measurement decides |
| Contrast T ("wild" 20%) | each class level | independent uniform | 0.02-1.0 | SynthSeg fully random mu; AnyStar polarity lesson |
| Per-cell brightness C | lognormal sigma_log | uniform per tile | 0.10-0.45 (fit: about 0.2 from 6.9k-15k = 2.2x) | our data; SynthSeg per-label sigma U(0,35) |
| Per-cell brightness C | spatial correlation | mix of iid and smooth field | 50/50 | zones in callus (compact vs friable) [G] |
| Within-cell texture C | grain sigma / level | uniform | 0-0.15 | SynthSeg per-label sigma up to 35/255 = 0.14 |
| Rim T | thickness (working px) | log-uniform base, per-cell x logN(0, 0.25) | 0.8-4 px (about constant in um) | realism note: rim ~constant in um, vacuole fraction emerges |
| Nuclei T | target visible fraction | uniform | 4%-25% | real 7-15% (our data); widened for robustness |
| Nuclei T | diameter (working px) | log-uniform | 6-16 px | real blob 30-40 px full-res / 3.3 = 9-12 px |
| Nuclei | chromatin blotch amplitude | uniform | 0-0.4 | |
| Wall AF T | DAPI wall ring / rim | uniform | 0-0.5, width 1-2 px | PMC5874599 phenolic autofluorescence; measure ring/nucleus ratio |
| Wall AF T | PolyT wall ring | uniform | 0-0.15 | |
| PolyT puncta T | density | log-uniform, 0 in 20% of tiles | | |
| tissue_field T | log-field std sigma_B | uniform | 0-0.5 | SynthSeg bias U(0,0.6) on a 4^3 grid; its removal cost -3.7 |
| tissue_field T | grid size | integer | 3-8 per tile side | |
| flat-field / seams T | vignette amplitude | uniform | 0-0.3 | mosaic FOVs |
| Blur T | sigma (working px) | log-uniform | 0.4-2.2, anisotropy ratio 1-1.5 in 30% | optics about 0.5 px (realism note) + defocus; SynthSeg anisotropic resolution, blur coefficient U(0.95,1.05) around its own sigma |
| Resolution T | down/up round trip | factor uniform 1-2 with p = 0.5, bilinear back | | SynthSeg MimicAcquisition |
| Out-of-focus T | halo weight, sigma | uniform 0-0.4, 3-6 x blur | | playbook sec. 3 |
| Ghost layer T | second blurred mask rendering, weight | uniform 0-0.3 | p = 0.5 | thick section; plays the Tobin "distractor" role |
| Distractors T | unlabeled bright specks / debris | 0-5 per tile, 3-10 px | | Tobin: removing distractors 1.8 -> 7.2 cm |
| Camera T | peak photons | log-uniform | 30-1,000 | with read noise 1-6 counts; refit from PTC |
| Camera T | noise multiplier | log-uniform | 0.5-2 x fitted | SynthSeg noise via sigma; Tobin: noise negligible |
| Gamma T | exponent | exp(N(0, 0.3)), clipped to 0.6-1.6 | | SynthSeg exp(N(0,0.4-0.5)); playbook 0.7-1.4 |
| Quantization T | 8-bit-like levels | Bernoulli | 10% | MERSCOPE counts may be rescaled [G] |
| Channels T | mode | categorical | 40% both, 30% DAPI only, 30% PolyT only | "some datasets have one channel" (AGENTS 4) |

Training-budget implication [G]: pre-generate about 2,000-3,000 unique tiles (single channel uint16 is ~0.65 GB per 1,000 tiles at 256^2, two channels is ~1.3 GB per 1,000 per the cellpose playbook; use `load_files=False` if RAM is short) so the 6,000 steps do not recycle 200 images. Tremblay: with pretrained weights AP saturates around 10K images; we cannot reach that, so rank diversity per tile over tile count.

## 7. Ablation rows worth running (each = one 6,000-step run, or a cyto3 proxy)
| # | Row | What changes | Expected |
|---|---|---|---|
| A1 | Width: fitted-only vs 80/20 mix vs 50/50 mix vs 100% wild | the structured/wild contrast split and range multiplier (x1 vs x2 spread) | 80/20 >= fitted-only on held-out samples of the *other* regime; 100% wild worst under 6k steps. Report by regime (A raw vs B bg-subtracted) |
| A2 | Leave-one-randomizer-out | deformation/size, regime switch, tissue_field, blur+round-trip, gamma, ghost+distractors | SynthSeg order suggests geometry > tissue_field > the rest; I expect regime switch to matter a lot on group B (my inference) |
| A3 | Structured vs unstructured | biology layers coupled to the wall distance map vs independent flat fills per region (DR vs SDR) | structured better; saturates with fewer tiles |
| A4 | Mix strategy | real-only vs synth-only vs mixed 1:1 vs synth(4k) -> synth+real(2k) | pretrain/fine-tune >= mixed, small margin; evidence is weak |

## 8. Killed or parked
- SimGAN / refiner GAN: too heavy, see Sec. 3.
- Full SynthSeg-scale training (300k steps): impossible on a shared T4.
- Contrast inversion of the whole tile: real polarity is fixed; only the 20% wild tiles cover it.

## Sources
- SynthSeg: https://arxiv.org/abs/2107.09559 (HTML https://arxiv.org/html/2107.09559v4), published as Medical Image Analysis 83 (2023). Code: https://github.com/BBillot/SynthSeg (files `SynthSeg/brain_generator.py`, `training.py`, `labels_to_image_model.py`, `ext/lab2im/layers.py`).
- Tobin et al. 2017: https://arxiv.org/abs/1703.06907
- Tremblay et al. 2018: https://arxiv.org/abs/1804.06516
- Prakash et al. 2019 (SDR): https://arxiv.org/abs/1810.10093
- Shrivastava et al. 2017 (SimGAN): https://arxiv.org/abs/1612.07828
- AnyStar: https://arxiv.org/abs/2307.07044 ; code https://github.com/neel-dey/AnyStar
- Mixing: https://arxiv.org/abs/2202.00632 , https://arxiv.org/abs/2603.18427 , https://arxiv.org/abs/2508.16783 , https://arxiv.org/abs/2506.24093 , https://arxiv.org/abs/1907.07061 (last four from search snippets only)
- Local: realism note `research/notes/2026-10-23-2230-realism-layer-spec.md` for rim, nucleus and PolyT priors.

Caveats: the Tobin/Tremblay/Prakash/SimGAN/AnyStar numbers come from fetched summaries of the ar5iv text, not from me reading the PDFs; the Prakash AP threshold (0.7) and SimGAN numbers should be re-checked before they go on a slide. SynthSeg numbers come from the arXiv v4 HTML; the last ~10k characters of that page were not read.
