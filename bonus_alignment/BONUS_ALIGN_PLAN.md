# Bonus track plan: serial-section alignment (v3 FINAL PROPOSAL, Sat Oct 24 10:06 pm)

v1 9:50 pm -> review 1 (agent) -> v2 -> review 2 (fresh agent) + review 3 (Codex) -> v3 below. Sections "Approach (v2)" and
"Evaluation" further down are kept for the record; **v3 supersedes them where they differ.**

## v3: what both later reviews agreed on (adopted)
- **Scope cut:** no B-spline, no pretrained judges, no frontend overnight. Affine only if rigid results show a clear,
  repeated problem, and only if it lowers landmark error and passes the physical checks below.
- **Simpler stack:** numpy / scipy / scikit-image / OpenCV. Brute-force rotation (2 degree steps) on ~7 um/px fields
  -> FFT phase correlation for shift -> `cv2.findTransformECC` (Euclidean, with input mask) refinement at ~1.7 um/px
  (ECC needs a close start; the brute-force search provides it) -> pose graph over k+1, k+2 with
  `scipy.optimize.least_squares`. SimpleITK only if ECC fails.
- **Resolution:** 7 um/px is for finding the pose only (a cell is ~1 px there); fields are computed at fine resolution and
  downsampled with smoothing; refinement at ~1.7 um/px.
- **Mirror is a separate, discrete decision made before the continuous solve** (a flip cannot be an angle). Default: no
  mirror. Allowed only with an overwhelming score margin, ideally at a slide-ribbon boundary; every flip shown.
- **Fake-stack test first (~20 min):** 5-10 real sections with known rotations/shifts/mirrors, run through the whole
  pipeline including the pose graph; must recover them. Catches transform-convention bugs (SimpleITK fixed->moving,
  cv2.warpAffine dst->src, x/y vs row/col, angle sign), the most likely silent failure.
- **Per-pair diagnostics:** score margin best vs second-best pose; valid tissue overlap (minimum required, reported next to
  every score); angle-vs-section plot (jumps flagged and inspected in the flip-through GIF).
- **align-2:** canvas edge masked out of distance transforms and scores; first check (5 min) whether the shared canvas means
  the 16 sections are already roughly pre-aligned.
- **Physical checks the registration never optimizes:** median cell area (um^2) per section unchanged by any transform;
  cell-shape tensor (compression direction) should become more isotropic, not less, after affine; affine scale bounded
  (~+-10%) with Jacobian reported. Guards against over-alignment ("banana"/straightening).
- **Evidence, labelled honestly:**
  - Landmarks = **main accuracy evidence**. Clicked first, on unaligned display images, while the cache builds; "no
    correspondence" allowed; baseline none/centring included; click-noise floor (re-click 2 pairs later); errors in um and
    cell diameters. Partial blinding stated if the clicker has seen the data.
  - Perturbation recovery = robustness / capture range only, not accuracy.
  - Cell-wall NCC = supporting only (masks came from the same wall images); computed inside eroded tissue at 2-4 cell scale.
  - Cycle consistency on raw pair estimates before the graph = precision; leave-one-out never used alone to accept a
    deformation.
  - Biologist-facing visuals: orthogonal side views (vascular strands continuous through z), magenta/green neighbour
    overlays, flip-through GIF.
- **Stated limitations:** no external reference, so true organ bending cannot be told from drift; no ground truth.

## v3 order and cut line (estimates; start ~10:15 pm)
1. Env + cache (fields, ~1.7 um/px display images, per-section stats incl. shape tensor and edge-touch flag), both samples
   (30-40 min). In parallel: landmark-clicking tool ready for Harsha (clicks on hack09; data stays there).
2. Fake-stack harness (20 min).
3. align-2 end to end first (16 sections, fast iteration; pre-alignment check first), then align-1 (86): pairwise search
   + refinement for k+1, k+2 with margins (1.5 h).
4. Pose graph + stacked outputs (45 min).
5. Figures: side views, GIF, angle-vs-index, overlays (45 min).
6. Evaluation: landmark error per stage, perturbation recovery, cycle check, physical checks (45 min).
   **CUT LINE ~3:30-4 am: complete, honest deliverable for both samples.**
7. Bounded affine, kept only if landmark error drops and physical checks pass (1 h).
8. Anything else (B-spline, judges, frontend) only if all done by ~9 am; otherwise listed as not done.

## The task (organizers' README, `/srv/hackathon-data/_bonus/` on hack09)
"Cellwall stains of consecutive sections in different angles of two samples (align-1 and align-2). Not only are they at
different angles, they tend to be somewhat deformed by the sectioning process and are usually a few cells apart from each
other. We would like ... to have them neatly aligned from 1 -> 88 (or 1 -> 16) without spending hours manually aligning
them." Tools such as spateo are mentioned as inspiration. Bonus points; the judging criteria are not stated.

## Data facts (measured 9:55 pm on hack09, not assumed)
- **align-1:** 86 sections (31 and 33 missing), each its own canvas of a different size: 1536x9579 (section 1) up to ~10000x12000
  (sections 30-40), then ~7000x2900 (88). uint16, uncompressed, 0.2125 um/px. Each has a full mask: 1,100 (section 1) to
  10,600 cells; median cell area 1,200-1,900 px, so cells are ~40 px (~8.5 um) across. Tissue covers 11-36% of the canvas.
  The overall long axis turns from horizontal (1-30) to vertical (38-62) and back, so rotations are large.
- **align-2:** 16 sections, all on the same 7834x4917 canvas, uint8 and very dim (99th percentile 3-17; tissue mean ~8 vs
  background 0.07), 0.346 um/px. Masks: 1,400 (section 1) to 11,200 cells, median cell ~600 px (~25 px, ~9 um). Tissue
  touches the canvas edge in some sections, so part of the tissue is cut off.
- Sections 12/13 and 15/16 of align-1 share canvas sizes but are different files (md5 checked).
- Overview figure: the sections sit as ribbons on slides, so neighbours are rotated by up to 180 degrees.
- No ground-truth alignment is provided.

## Approach (v2, revised after independent review at 9:50 pm)
Work on **mask-derived fields first, images second**: the masks are clean (organizer segmentation); align-2 images are
nearly dark; and because sections are "a few cells apart", individual cell walls do not correspond between neighbours.
1. **Cache (CPU, one section at a time, nice 19), on one common padded canvas per sample:**
   - Registration fields at ~7 um/px, Gaussian-smoothed by about one cell diameter: tissue signed distance transform,
     smoothed cell-size field (mean cell area around each point), and cell density. These persist across a few cells.
   - Display and evaluation layers at ~1.7 um/px: stretched cell-wall image, cell-boundary map, centroids and areas.
2. **Pose search, each section against k-1 and k-2:** principal-axis start, then rotation search (2 degree steps, or
   FFT/log-polar), both mirror states. Keep the **top-K candidates**, score them on the cell-size field as well as the outline,
   and keep the candidate consistent with both neighbours. Handles near-symmetric outlines where 180 degrees and mirror
   are ambiguous.
3. **Mirror:** decided per section by majority over k+-1, k+-2, accepted only with a clear margin. Flips should be rare
   (a section placed upside-down); every flipped section shown in a figure; a high count is treated as a bug signal.
4. **Pose graph instead of chaining:** register pairs k->k+1, k+2, k+3 (rigid refinement in SimpleITK), then solve one
   weighted least-squares problem over all rigid poses (angles unwrapped), down-weighting low-score pairs. Bounds drift,
   bridges the 31/33 gaps and bad sections automatically (the "align layers with least squares" idea from TrakEM2).
   Limitation stated up front: without an external reference, true bending of the organ cannot be told from drift.
5. **Deformation, in two guarded steps:** (a) regularized affine (similarity plus mild shear), since sectioning mostly
   compresses along the cutting direction; (b) optional outline-driven B-spline with a heavy bending penalty. Each is
   kept only if the leave-one-out check (C) improves.
6. **align-2 truncation:** fixed and moving masks in SimpleITK, scores only on the overlapping field of view, and
   truncated sections initialized from their neighbours, not their own shape.

7. **OpenCV as tools, not as the main signal:** `cv2.phaseCorrelate` / `cv2.warpPolar` (log-polar) as a fast rotation
   estimate; `cv2.findTransformECC` for final rigid/affine refinement; SIFT on smoothed fields as a **second opinion** on
   each pair's rotation (disagreement with the outline-based pose flags the pair). SIFT/ORB on raw cell-wall texture is
   expected to fail (look-alike cells, no shared cells between sections; inference, untested).

## Evaluation (no ground truth; avoid scoring on what was optimized)
- **A. Perturbation recovery on real pairs:** take an aligned real neighbour pair, perturb k+1 by a known random rotation
  (0-360), translation, optional mirror and elastic warp, re-register, and measure the distance from the pre-perturbation
  solution (um and cell diameters) and the capture rate (share recovered within 1 cell). Real, non-identical content.
- **B. Held-out signal:** registration uses mask-derived fields only, so the **cell-wall image NCC** between neighbours
  is an independent score. Tissue Dice is also reported but marked as optimized.
- **C. Leave-one-out:** register k-1 to k+1 without k; how well the midpoint pose predicts k. Plus cycle consistency
  (k->k+1->k+2 vs k->k+2), labelled as precision, not accuracy.
- **D. Blinded landmarks (the most convincing to a biologist; human task, ~45 min):** on ~10 random neighbour pairs, a
  person clicks 5-10 corresponding structures (vascular strands, notches, distinctive large cells) **before** seeing any
  result; report the distance between them after each stage (target registration error).
- **E. Optional pretrained "judges", gated (after the cut line):** DINOv2 patch features (tissue-scale structure; nearest-
  neighbour patch displacement between aligned neighbours) first, LightGlue/LoFTR (kornia) second. They only judge, never
  drive the alignment. **Gate (~30 min):** on aligned pairs perturbed by known amounts (0 to several cells), the judge's
  error estimate must track the true error (e.g. detect a 2-cell shift). If it also agrees with the human landmarks (D) on
  ~10 pairs, use it to score all ~100 pairs. If it fails the gate, report it as tried and dropped. Not trained on plant
  sections, so supporting evidence only. Medical registration models (uniGradICON, VoxelMorph) skipped: wrong domain.
- Every metric for every stage: none / centring / rigid pose graph / + affine / + B-spline. Failures reported.

## Deliverables
- `pipeline/align_sections.py` (cache, pose search, pose graph, affine, optional B-spline; one command per sample) and
  `pipeline/align_eval.py` (A-D). Transforms as JSON (per section: angle, mirror, translation, affine, B-spline file);
  aligned downsampled stacks (tif) on hack09.
- Figures (real data, so `LOCALONLY*`, never committed): orthogonal side views before/after (the key figure);
  magenta/green neighbour overlays; flip-through GIF; 3D cell-centroid cloud coloured by cell size; metrics per stage.
- Optional, last: the aligned stack in the frontend.

## Priority and cut line
1. Cache fields. 2. Top-K pose + mirror search. 3. Pose graph, then side view + GIF.
4. Evaluation A, B and landmarks D. **Cut line: stop here if late; this is a complete, honest deliverable.**
5. Affine + leave-one-out. 6. B-spline only if leave-one-out improves. 7. Frontend.

## Cost and constraints
- hack09 (same RAM/tmux rules as hack04 in AGENTS.md; shared with teammates; 13 GB free RAM at 9:50 pm). CPU only; the T4 is not needed. Largest single image ~290 MB
  as uint16 (~600 MB with mask); process one section at a time; check `free -m` first, stop if < 2 GB.
- Disk: cache ~1-2 GB. Reading all 9.4 GB of TIFFs once: a few minutes (estimate).
- Time estimate (until judging Sunday 11:30 am): env 10 min; cache 20 min; rigid + bad-pair 1.5 h; evaluation A/B 1 h;
  smoothing + non-rigid 1.5 h; figures 1 h. Stop after rigid + evaluation if time runs short; that is already a full
  deliverable.
- Raw data stays on hack09; only figures come to the laptop (LOCALONLY, not in git).

## Alternatives considered (reviewed)
- **spateo / PASTE:** their matching cost is mainly gene expression; there are no transcripts here, and spateo's
  dependencies are heavy. Not realistic tonight; cited as inspiration.
- **STalign (LDDMM):** installs from git, not PyPI; could work on cell-density images but still needs a good start for
  180 degree turns. Not worth the risk tonight.
- **elastix (itk-elastix), groupwise mode:** aligns a whole stack at once; a possible later comparison.
- **pycpd (coherent point drift on cell centroids):** light; an independent check if time allows.
- **TrakEM2 / Fiji, feature matching (ORB/SIFT):** cells look alike and large rotations; skipped.
## Open questions for review
- Is 1.7 um/px enough resolution, given sections are "a few cells apart" (cell-level correspondence may not exist)?
- Is the mirror search needed, or does it add risk of false flips?
- Reference choice (middle section) and drift control: is the neighbour-average pass enough?
- Is evaluation A (synthetic warps) convincing to a biologist judge, or do they want something else?
