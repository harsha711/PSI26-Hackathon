# Experiment backlog

Ranked by **(expected score gain) × (chance it works before Sun 1 pm) ÷ (hours)**. `/research` re-ranks this after every cycle. Card format: see `.claude/skills/research/SKILL.md`.
Seeded 2026-10-23; last merged 2026-10-23 late (realism layer spec + scout T4 fine-tune). Hours are estimates until measured on the VM.

## Active

### 1. Evaluation harness + sample-level split  [status: ready; full spec in the skeptic note §6]
- **What:** a scorer that counts how many real cells the model outlines correctly, only on held-out callus samples with hand-drawn masks (*instance matching at IoU, AP/F1*).
- **Knob:** `eval.py` + `splits/callus.json` per `eval-protocol` v1.0:
  - pixel ignore rule
  - block bootstrap with paired comparison
  - per-bin recall
  - merge/split counts
  - secondary metrics (count error, window RMSE, Dice)
- **Why it should help:** every later comparison depends on it.
- **Predicted effect:** none directly; it makes all the other results trustworthy.
- **Cost:** ~2 h (+45 min for secondary metrics) · CPU · needs a venv with scikit-image
- **Confidence:** high
- **Rubric:** Rigor: quantitative evaluation, honest reporting

### 1b. Mask provenance triage: which masks are hand-drawn?  [status: ready; skip if the organizers answer]
- **What:** check each of the 11 callus masks for fingerprints of being drawn by Cellpose vs by hand (smooth vs polygon edges, label numbering, tile seams, how well stock Cellpose agrees with it) (*provenance triage*).
- **Knob:** a `manual_score` script; checks 1–5 use the mask only; check 6 runs stock cpsam (~10 min T4 per sample). Calibrate on the tutorial mask (manual) and stock Cellpose on a crop of it.
- **Why it should help:** it decides which samples can fairly be val/test. A circular test set is a likely first judge question.
- **Predicted effect:** none on a metric; it protects the whole results table.
- **Cost:** 1–1.5 h · CPU + some GPU
- **Confidence:** med (clear at the extremes; weak for hand-corrected Cellpose masks)
- **Rubric:** Rigor: honest baseline, no leakage

### 2. T4 smoke test + speed benchmark  [status: ready; needs a free GPU and the user's OK]
- **What:** train for 20 steps a few different ways and time it, so we know how many experiments we can afford (*throughput benchmark*).
- **Knob:** `use_bfloat16=True` vs `False` vs the fp16 hack; record s/step, `torch.cuda.max_memory_allocated()` and free RAM, on 20 real tiles with `nimg_per_epoch=20`, 3 epochs.
- **Why it should help:** every time estimate (and so the number of ablation rows) is a guess until this runs. A T4 has no native bf16, yet bf16 is the default.
- **Predicted effect:** fp32 ≈ 0.4–0.5 s/step, 6–9 GB; fp16 ≥ 2× faster if the loss stays finite.
- **Cost:** 20 min · GPU
- **Confidence:** high (that it's informative)
- **Rubric:** Engineering: effective use of AWS resources
- **Decision rule:** use the fastest setting without NaNs. If it's over 0.6 s/step, cap runs at 3,000 steps or switch the ablations to `cyto3`.

### 3. Tuned-scale and multi-scale baselines  [status: ready; hacker_03 may already be running it, so check first]
- **What:** shrink the real image so the cells are the size Cellpose was trained on (~30 px), and try 2–3 sizes merged together (*working-scale / multi-scale inference*).
- **Knob:** `f ∈ {2, 3.3, 5, 8}` and a 2–3 scale merge, chosen on val (`cellpose-finetune` §2).
- **Why it should help:** real median cell ≈ 114 px vs Cellpose's 7.5–120 px training range.
- **Predicted effect:** a large recall gain on medium/large cells vs stock. Sets the honest bar.
- **Cost:** 1–2 h · GPU inference (~1–2 min per image at working scale)
- **Confidence:** high
- **Rubric:** Rigor: tuned and justified parameters; baseline comparison

### 4. Measure the real callus images (fitting targets)  [status: done for callus_9 + callus_1 (psi/measure.py); run on the rest when compute frees]
- **What:** measure the things the fake images must copy: how bright it gets moving inward from the wall, how often a nucleus is visible, how strong the wall glow is, how grainy flat areas are, whether tile seams exist (*summary statistics for simulator fitting*).
- **Knob:** on train samples only:
  - PolyT wall-distance profile by size bin
  - fraction of cells with no DAPI blob, by size bin
  - nucleus diameter vs cell diameter
  - DAPI ring/nucleus ratio (and whether PolyT shows the same ring)
  - PolyT inside nucleus / rim
  - lognormal fit of per-cell means + neighbour clustering (Moran's I)
  - photon transfer curve
  - FFT seam peaks at ~1900–2048 px
  - nucleus edge width (blur)
  - size/eccentricity histograms
- **Why it should help:** it replaces guessed parameters with justified ones. Several literature values (nucleus size, rim thickness, PSF) were not found and *must* come from our data (realism note).
- **Predicted effect:** a modest metric gain; a big rigor/story gain ("every parameter is measured").
- **Cost:** 2–3 h · CPU (one sample at a time; ~3 GB RAM free on the shared VM). The first probe script is already written.
- **Confidence:** high
- **Rubric:** Rigor: tuned and justified parameters; biological realism

### 5. Generator v1 geometry: callus mesh sections at the matched scale + shape check  [status: done on the ROOT mesh (calibrated, see RESULTS G01); callus mesh pending (needs .npz/HPC)]
- **What:** slice the *callus* 3D mesh many ways, at a size where fake cells match real ones, and compare shape histograms (*virtual sectioning, distribution matching*).
- **Knob:** `pixel_size`, random origins/normals, rescale + anisotropic stretch, 256 px training tiles with ≥ 5 cells. Use hacker_03's `callus_mesh.npz` if shared (`callus.ply` is a 1.7 GB ASCII file with 18M vertices).
- **Why it should help:** the training shapes must look like the real shapes (Trap 2). Callus mesh + callus images is the best-matched pair we have.
- **Predicted effect:** a precondition for any synthetic gain.
- **Cost:** 2–3 h · CPU
- **Confidence:** high
- **Rubric:** Engineering: data handling (3D→2D, many slices/orientations)

### 6. Generator v1 appearance: core layers  [status: done v1 (psi/render.py, 12 layers); 500 tiles in outputs/synth/v1]
- **What:** paint each fake cell: a nucleus sometimes visible and pushed to the wall in big cells; RNA in a thin skin of cytoplasm around a dark vacuole; per-cell brightness differences; faint wall glow in DAPI; camera grain (*layered procedural rendering*).
- **Knob:** layers `nuclei`, `cytoplasm_rim` (**thickness ~constant in µm**, no sharp wall line in PolyT), `per_cell_var`, `wall_af`, `camera`. Blur is tiny at full resolution, so keep it simple.
- **Why it should help:** these are the visible features of real callus (realism note; notebook 02).
- **Predicted effect:** a synthetic-only fine-tune ≥ the stock baseline; a usable synthetic + real mix.
- **Cost:** 3–4 h · CPU
- **Confidence:** med
- **Rubric:** Engineering: working pipeline; Rigor: biological realism

### 7. Fine-tune runs: real-only vs synthetic-only vs mix  [status: idea; depends on #1, #2, #6]
- **What:** train three versions of Cellpose and score them all on the same held-out samples (*fine-tuning experiment matrix*).
- **Knob:** fresh `cpsam_v2`, batch 1, lr 1e-5, wd 0.1, `n_epochs=30 × nimg_per_epoch=200` (~6,000 steps), `save_every=5`, pick the checkpoint by val AP. 500–1,000 tiles of 256 px.
- **Why it should help:** this is the headline result the judges asked for.
- **Predicted effect:** mix > real-only > stock is the likely ordering.
- **Cost:** ~15–50 min per run (per #2) · GPU
- **Confidence:** med
- **Rubric:** Rigor: measures whether synthetic data helps

### 8. Nucleus visibility from the thick-slice model  [status: ready after #4]
- **What:** a nucleus shows up only if the 10 µm slice actually passes through it, so big cells often look empty in DAPI. Fit the slice thickness so the fake "no nucleus" rate matches the real one (*slab visibility, 3D nucleus placement*).
- **Knob:** `nuclei`: P(visible) = min(1, (T+D)/H), fitted T_eff; D drawn from a fitted distribution; centred in small cells, wall-pressed in large ones.
- **Why it should help:** without it the model learns "cell = bright blob" and fails on big DAPI cells (Trap 5; plant MERSCOPE uses ~10 µm sections).
- **Predicted effect:** DAPI-only AP on large cells, +0.05–0.2 (a guess).
- **Cost:** 1 h (2D formula) / 3 h (true 3D per-cell placement)
- **Confidence:** med
- **Rubric:** Rigor: biological realism; Engineering: 3D→2D

### 9. DAPI wall-glow ring, measured and ablated  [status: ready after #4]
- **What:** plant walls glow faintly blue under the DAPI light (phenolics). Measure how strong the glow is, render it, and test with and without it (*autofluorescence layer ablation*).
- **Knob:** `wall_af` amplitude 0 / fitted / 2× fitted, width 1–3 px, junction boost.
- **Why it should help:** it's a genuine boundary cue in large cells (PMC5874599; the organizers' note on DAPI wall signal).
- **Predicted effect:** DAPI-channel AP on large cells, small to medium gain.
- **Cost:** 1 h
- **Confidence:** med
- **Rubric:** Rigor: ablation, biological realism

### 10. SynthSeg-style randomization  [status: idea]
- **What:** deliberately vary everything widely, so the real image is just one more variation (*domain randomization*).
- **Knob:** `randomize` flag, ranges per `synth-generator` §5.
- **Why it should help:** SynthSeg (MRI) and robotics (Tobin 2017) transferred this way.
- **Predicted effect:** better transfer than fitted-only, across samples and channels.
- **Cost:** 1 h on top of #6
- **Confidence:** med
- **Rubric:** Engineering: scale & robustness; Rigor: scientific thinking

### 11. Ablation: which layers matter  [status: idea]
- **What:** retrain with one layer switched off at a time and see how much the score drops (*ablation study*).
- **Knob:** results-table row 6. To make many rows affordable: freeze encoder blocks 0–11 (~25–35% faster, less forgetting) or use `cyto3` for the ablation series only.
- **Why it should help:** it directly answers "how much complexity needs to be modelled?" (notebook 02).
- **Predicted effect:** a story more than a metric gain.
- **Cost:** N × one run · GPU
- **Confidence:** high (that it's informative)
- **Rubric:** Rigor: scientific thinking; Presentation: evidence

### 12. Callus zone mixture: compact vs loose regions  [status: idea]
- **What:** callus has dense patches (small cells, big central nuclei) and loose patches (huge watery cells, nuclei at the wall, gaps between cells). Give each fake tile one zone type instead of one global look (*mixture-of-appearance rendering*).
- **Knob:** a per-tile `state` that switches layer parameters by size bin.
- **Why it should help:** real cell area spans 594 → 2,062,749 px; one parameter set can't cover both ends.
- **Predicted effect:** better coverage across all size bins.
- **Cost:** 2 h
- **Confidence:** low–med (zones are documented in other species, not ours)
- **Rubric:** Rigor: why plant segmentation is hard; Engineering: varied pairs

### 13. Neighbour-correlated cell brightness  [status: idea; check Moran's I in #4 first]
- **What:** neighbouring cells tend to be similarly bright, so draw brightness from a smooth field instead of independently per cell (*spatially correlated random field*).
- **Knob:** `per_cell_var` + `tissue_field` correlation length.
- **Why it should help:** independent draws look like salt-and-pepper.
- **Predicted effect:** small; mainly small-cell recall.
- **Cost:** 1 h
- **Confidence:** low
- **Rubric:** Rigor: tuned parameters

### 14. Ignore-rule sensitivity check  [status: idea; after baselines exist]
- **What:** re-score the baselines with stricter and looser rules for "unlabeled area", to show the conclusions don't depend on that choice (*metric robustness*).
- **Knob:** `eval.py sensitivity` at 25% / 75% thresholds, the hull rule, and complete-windows only.
- **Cost:** 20 min · CPU
- **Confidence:** med
- **Rubric:** Rigor: honest reporting, annotation limits

### 15. Intensity-regime switch  [status: done in v1 (`regime` layer); evaluate per group]
- **What:** each fake image is randomly either raw (with an offset) or background-subtracted and clipped at 0, like the two kinds of real callus samples.
- **Knob:** `regime` layer, `raw_regime` probability 0.3. Score group A vs groups B/C separately.
- **Why:** 9 of 11 callus samples are background-subtracted (AGENTS.md §4). Scout: Cellpose normalizes each crop, so the *form* of the regime matters, not the level.
- **Cost:** done · **Confidence:** med-low · **Rubric:** Rigor ("understands why")

### 16. Structured vs wild randomization mix  [status: ready; GPU]
- **What:** compare fitted-only, 80/20 (current default `p_wild=0.2`), 50/50 and 100% wild (*SynthSeg mix_prior_and_random*).
- **Knob:** `--p_wild` in `psi.make_dataset`.
- **Why:** SynthSeg: matched-contrast training was 2.6 Dice worse than random, and the tightest priors cost 2.1.
- **Cost:** 4 runs · GPU · **Confidence:** med · **Rubric:** Rigor (ablation)

### 17. Two-stage vs mixed-batch training  [status: idea; GPU]
- **What:** synthetic only → then synthetic + real, vs one mixed run, within the same step budget.
- **Why:** pretrain-then-fine-tune leans better when real labels are few (Tremblay +2.1 AP), but the evidence is confounded, so run both arms.
- **Cost:** 2 runs · **Confidence:** low · **Rubric:** honest reporting

## Parked (revisit in P2 if time)
- **SimGAN refiner**: killed for the weekend; unstable, long GAN training (scout). Cheap alternative: Fourier/histogram matching to real tiles, only if texture turns out to be the gap.
- **Unpaired style refinement** (CycleGAN/CUT, procedural → real look): needs GPU time we may not have; risk of changing geometry.
- **pix2pix on real-train tiles**: learns appearance from the paired callus samples; overfitting risk.
- **Transcript density → PolyT**: data exists (MERSCOPE `gene, transcript_score, x, y`); queued for realism-expert.
- **"Learning to simulate"**: tune generator parameters directly on val AP; only if everything else works.
- **LoRA / QLoRA fine-tuning**: killed for the weekend. No built-in support; too risky to implement (scout note).
