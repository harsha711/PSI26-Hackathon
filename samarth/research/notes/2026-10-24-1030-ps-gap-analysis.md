# Problem-statement gap analysis (neutral review, Sat Oct 24 ~10:30)

Reviewer: independent agent, read-only. Sources read: `Hackathon ADVANCED Track - Know before you go.pdf` (KBYG), `PLANNING_ Advanced Track PSI HACKATHON 2026.docx` (PLAN), `01/02/03_*.html` notebooks (NB1–3), `starter/` (3 .py files), `README.md` (empty: just "# PSI26-Hackathon"), `AGENTS.md`, `research/FINDINGS.md`, `RESULTS.md`, `DIRECTIONS.md`, `QUEUE.md`, `BACKLOG.md` (top). Data-folder README (bonus rules) lives on the VM, so it's cited through AGENTS.md §4/§8.

---

## 1. What the organizers actually ask for

### Task
- KBYG p.2: *"Your objective is to generate realistic synthetic DAPI and/or PolyT microscopy images from known plant-cell segmentation masks."*
- KBYG p.2: *"The ultimate objective is **not simply visual realism**, but whether synthetic image/mask pairs can improve segmentation of real plant spatial-transcriptomics images."*
- KBYG p.3, workflow (Fig. 3): *"3D labelled tissue → 2D cell mask → synthetic fluorescence image → segmentation-model training → evaluation on real images."*
- NB2 closing: the challenge is *"to determine how much of this complexity needs to be modelled — and how best to model it."* So an ablation is the expected answer.
- NB3: *"A useful segmentation approach should therefore ideally remain applicable to single-channel data."* Also: *"multi-scale segmentation, combining predictions obtained at different scales, or training models specifically for this imaging domain"* are named as possible approaches.

### Deliverable / what "success" means
- KBYG p.3 (bold): *"A successful outcome would be a working synthetic-image-generation prototype and preliminary evidence that its outputs can help train segmentation models for real plant microscopy data."*
- There's no written submission format. The deliverable is the **Sunday presentation** (PLAN agenda: *"1:00 - 2:00pm Computer Vision Targets in Cellular Biology Presentations, Seminar AB"*). The per-team time slot isn't stated anywhere. With 1 hour across all teams, expect **~8–12 min including questions**. Ask the organizers today.
- PLAN, evaluation notes (an early draft, not the rubric): *"lowest RMSE (or other metric) on a trained Cellpose"*, *"Difference between stock and trained RMSE improvement"*, *"Visual vibes"*.

### Data-use rules
- KBYG and the notebooks give no restrictions. The notebooks are *"preparation and examples, not as a prescribed solution"* (KBYG p.3). NB3: *"The hackathon does not require participants to use Cellpose."* *"The exact evaluation datasets and metrics will be defined for the hackathon"* (NB3); per AGENTS §8 the team defines them itself.
- NB1: *"The supplied real images and segmentation masks can be used as examples and training/reference data."* So training on real masks is allowed, but the headline has to be about the *synthetic* contribution.
- PLAN: *"Can use AI"*, *"Gen AI: use personal accounts (NCSU Gemini)"*, *"Demonstrate their methods."*
- Caveat from KBYG p.3: transcripts *"represent only a subset of the RNA population and do not directly define cell boundaries."*

### Judging rubric (PLAN table; 50 pts total)
| Category | Pts | Criteria (3 per category; no sub-weights given, so assume an even split: ~6.7 / ~6.7 / ~3.3 each) |
|---|---|---|
| Engineering & Implementation | **20** | **Working pipeline:** *"Runs end to end (masks → synthetic images → segmentation model → evaluation)"*, *"code is organized, documented, and reproducible"*, *"Sensible use of existing tools (Cellpose, microsim, PanSeg, CytoPacq, Blender, MorphoGraphX)"*. **Technical approach:** *"3D to 2D sectioning, multiple slices/orientations, file conversions"*, *"creativity or novelty (hybrid approaches, use of transcript coordinates)"*. **Scale & robustness:** *"Generates many varied image/mask pairs, not one example"*, *"evidence of testing and iteration"*, *"Effective use of AWS resources"*. |
| Scientific & Quantitative Rigor | **20** | **Biological realism:** *"distortions, background noise"*, *"Would a biologist believe it?"*. **Quantitative evaluation:** *"stock vs. fine-tuned Cellpose or other metric"*, *"Compares against a baseline w/ honest reporting of results"*, *"Tuned and justified parameters"*. **Scientific thinking:** *"Understands why plant segmentation is hard; acknowledges limitations and failure cases"*, *"Makes good use of available information (transcript data, multiple channels)"*. |
| Presentation | **10** | **Clarity:** *"mixed audience"*, *"Logical story from problem to method to results to takeaways"*. **Evidence & visuals:** *"Real vs. synthetic side-by-sides, segmentation overlays, metric comparisons, plots"*. **Delivery & teamwork:** *"Good pacing and time management"*, *"Handles questions well, each member's contribution is clear"*. |

- Judges (PLAN): Cranos Williams (engineering/systems biology), Terri Long (plant biologist), Mike Kudenov (optics/imaging), Jose Alonso (plant geneticist). That's **two biologists and one optics person**, so realism and optics claims will be questioned.
- Rubric walkthrough to the judges at 11:30 Sunday; scores due 2:30 pm.
- Bonus: AGENTS §8 #8 records the data README as saying the `_bonus` alignment task (align 88 + 16 consecutive cell-wall sections) earns **bonus points on top of the rubric**. How many isn't stated.

---

## 2. Gap table (blunt)

Point estimates assume the even split above. "Now" is our `samarth` branch plus what we can fairly present as team results.

| Requirement / rubric item | What we have now | What's missing | Effort (h) | Pts at stake |
|---|---|---|---|---|
| **E2E pipeline runs** (masks → synth → model → eval) | Yes, but spread over five Hazel jobs (job1→2→3→4→5) that pass results between each other through folder state. It works. | There's no single "how to reproduce" page. **README.md is empty.** A judge can't tell what to run. | 1.0 (README + run-order diagram + seeds + where outputs land) | ~2 |
| **Organized / documented / reproducible code** | `psi/` is modular; datasets are bit-exact from (seed, index); every tile has a JSON of its parameters; rehearse→package flow. | Repo-level README; pinned env (cellpose 4.2.1.1, torch); a "segment my image" entry point. Four teammate branches are still unmerged. | 1.5 | ~2 |
| **Sensible use of existing tools** | Cellpose-SAM, MorphoGraphX meshes, pix2pix. | **microsim, PanSeg, CytoPacq, Blender all unused.** You don't need to adopt them, but you must *justify* not using them ("optics blur ≈ 1 px at 0.108 µm/px, so a physics optics simulator buys little; the biology layers dominate"). The realism note already supports this. | 0.25 (one slide line). A real microsim swap is 2–3 h and isn't worth it. | ~1 |
| **3D→2D, many slices/orientations, conversions** | Strong: 5 mesh sources (callus/leaf/im/sam/root), random planes, auto-calibrated units, envelope-label fix, PLY→npz. | Only a figure showing it (mesh → plane → mask, a few orientations). | 0.5 | ~1 (risk if not shown) |
| **Creativity: hybrid, transcript coordinates** | Hybrid: procedural D1 + learned D2 painter + size-based model fusion + multi-scale merge. **Transcripts: unused** (D4 is still an idea). | Any use of transcripts. Two rubric bullets name them explicitly. | 1.5–2 (cheapest version: see §3a) | ~2–3 |
| **Many varied pairs** | 3,103 tiles (v3), D2-painted set, size-matched v4 set. | Nothing; just show a contact sheet with the count. | 0.25 | 0 (have it) |
| **Testing & iteration** | Excellent: v1→v1.3 audit, bug post-mortems, pre-registered reading rules, scorer cross-checked against Harsha's. | Compress it into one "how we iterated" slide (timeline of versions with the metric that moved). | 0.5 | ~1 |
| **Effective use of AWS** | Uses **Hazel**, not the AWS VM. The VM is shared with the team. | Explain it in one line ("AWS T4 shared by 4; we bundled GPU runs on NCSU Hazel L40S"). Judges may read "AWS" literally. | 0.1 | ~0.5 |
| **Biological realism ("would a biologist believe it?")** | Quantitative audit table (rim contrast, size, CV, DAPI–PolyT correlation) in range; D2 held-out statistics; local side-by-sides only up to v1.3. | **No curated real vs D1 vs D2 side-by-side at the same scale with both channels.** No "spot the fake" panel. D2's walls are too soft (edge contrast 1.17 vs 1.55). D1 inclusions look like dots, and ~5 % of tiles are blotchy. Two biologist judges will look at the pictures, not the table. | 1.0 (figure from existing tiles + download D2 contact sheet from Hazel) | ~2–3 |
| **Stock vs fine-tuned, honest baseline** | VAL table: stock 0.150 → ft_synth 0.168, ft_d2 0.277, ft_real 0.341, mixes 0.302/0.321, with CIs and size bins. Strong. | **(1) No TEST number yet**: TEST 5,7,8,11 is sealed and the final pick hasn't been named. **(2) The headline is awkward:** synthetic beats stock, but **nothing synthetic beats real-only** (ours or the team's; Adit's pretrain +0.009 is n.s.). **(3) ft_d2 is not synthetic-only** (its painter learned from real DEV image/mask pairs). **(4) Our ft_real is 0.04 below the team's because of the recipe**, so "synthetic ≈ 80 % of real" depends on the recipe. **(5) The low-data result (job4_lowdata) is pending**, and it's the one experiment that answers "useful *without* much annotation". | 1.5 h of your time + ~1 h Hazel for one bundled TEST job; 0.5 h to write the lowdata result up | **~4–5** (the biggest single block) |
| **Tuned & justified parameters** | Working scale 3× justified (decided before results); multi-scale; size factor fitted on DEV; ABC fitting on Adit's branch. | One "why these numbers" slide: scale choice from the cell-size histogram vs Cellpose's 7.5–120 px range; noise fit (D10, 30 min, `measure.noise_fit` already exists). PLAN mentions **RMSE**: report a cell-count error / RMSE row once so the "lowest RMSE" note in the planning doc is answered. | 0.75 | ~1–1.5 |
| **Why plant segmentation is hard; limitations; failures** | Very good written understanding (traps list, partial annotation, Cellpose-made masks, nuclei seen in only 4–7 % of cells). | **No failure-case gallery** (overlays where each model misses small cells or merges large ones). A written limitations list on a slide (VAL all group B, TEST has no group A, mask provenance, recipe gap, D2 caveat). | 1.0 | ~2 |
| **Uses available info (transcripts, multiple channels)** | Multiple channels: stock PolyT+DAPI tested (0.160 vs 0.150); synthetic has 2 channels. **All fine-tunes are PolyT-only.** Transcripts unused. | A transcript use (§3a). One line on why PolyT-only ("single-channel applicability", NB3 asks for it). | see §3a | ~1–2 |
| **Clarity / story** | **No slides exist.** FINDINGS.md is dense and jargon-heavy. | A 6–8 slide deck: problem → why hard → pipeline → realism → results → what synthetic data is good for → limits → contributions. | 3 | ~3 |
| **Evidence & visuals** | Some PNGs (v1.x side-by-sides, measure plots); Hazel figs not on the Mac. | Results bar chart with CIs + size-bin recall; segmentation overlays (stock vs ft_real vs ft_d2 on the same VAL/TEST crop); real vs synthetic panel. | 2 (overlaps with the rows above) | ~3 |
| **Delivery & teamwork** | Four teammates on four branches with different splits and recipes (now converged on Harsha's split). | **One team story and one results table.** If teammates present their branches separately with numbers that don't match, it reads as uncoordinated. Name each person's piece on one slide. A rehearsal with a timer. | 1.5 (sync meeting + rehearsal) | ~2–3 |
| **Bonus: section alignment** | Not attempted (D7). | Any working registration of the `_bonus` consecutive sections. | 2–3 (rigid registration + label IoU between neighbours) | bonus (unknown size) |

**Rough current score if presented today as-is:** Eng ~13/20, Rigor ~12/20, Presentation ~2/10 (nothing to show) → **~27/50**. **Realistic ceiling by Sunday:** ~38–42/50. Nearly all of the gain comes from the presentation, a TEST number, figures and the one-line justifications, not from new generator work.

---

## 3. Unused material that could earn points or help biologists

The organizers' "make researchers' lives easier without manual annotation" framing (KBYG p.2: *"Manual segmentation is extremely labor-intensive"*) rewards anything that shows the *downstream* use: assigning transcripts to cells.

a. **Transcripts as a downstream metric (best value).** Biologists segment cells so they can count genes per cell. Take the MERSCOPE transcripts for VAL/TEST samples (same pixel grid, verified). Assign each transcript to a cell using (i) the manual mask, (ii) stock, (iii) ft_real, (iv) the best synthetic arm. Report: % of transcripts assigned to the *same* cell as under the manual mask, and the per-cell count correlation with manual. CPU-only, ~1.5–2 h, needs saved predicted label maps (make the TEST job save them). This hits *"use of transcript coordinates"*, *"transcript data"* and the biologists' real goal in one figure. It's much cheaper than building a transcript→PolyT painter layer (D4, 3 h+, uncertain payoff).
   - The cheap version of D4, one correlation number (transcript density vs PolyT intensity per cell on DEV, ~30 min), is enough to say "we checked; density explains X % of PolyT variance, so we did/didn't use it as a layer". That's good scientific-thinking evidence even if the answer is "weak".

b. **Low-annotation regime (already running: job4_lowdata).** 10 % / 25 % of real strips, with and without synthetic. This is the experiment that matches the problem statement's motivation. If synthetic helps at 10 % real but not at 100 %, **that is the headline**: "synthetic data substitutes for annotation when annotation is scarce." Make sure it's read and plotted (AP vs % real annotation, two lines). It's labelled "old recipe", so state that.

c. **Other organs as a generalization test.** Leaf has the same channels (DAPI + PolyT) and 2 masks. Images are 44k×94k, so crop a few 4k windows inside the annotated region. Run stock vs ft_real vs ft_d2/best zero-shot. ~1.5–2 h (most of it image I/O). It shows whether "trained on callus + mesh shapes from 5 organs" transfers, which matters to biologists who have other tissues. Adit already has leaf/im/nodule splits, so reuse them. **im / nodule / sam are DAPI + cell-wall**, a different channel, so leave them out except as a "future work: cell-wall channel" line.

d. **Single-channel claim.** NB3 explicitly values single-channel applicability. All our fine-tunes are PolyT-only, so state it as a feature on the slide (zero cost).

e. **3D-consistent cell IDs across sections** (NB1: *"the same 3D cell can retain the same identity across multiple virtual sections"*). We could, but don't, show a stack of synthetic sections through one mesh, which is a nice visual and links to the planning doc's *"From the image stack, can you create a 3D object?"*. A figure only, ~0.5 h. Visual credit only.

f. **Bonus alignment (`_bonus`, 88 + 16 sections).** Separate bonus points. A teammate who is free could do rigid/affine registration (e.g. `skimage.registration.phase_cross_correlation` + an ECC/affine refine) and report label-overlap IoU between consecutive aligned sections. 2–3 h, independent of everything else. Only worth it if a person is otherwise idle; it shouldn't take time from slides.

g. **microsim / CytoPacq / PanSeg.** Named in the rubric's "sensible use of tools". Not worth adopting now, but a one-line justification on a slide is required. Optional: PanSeg is built for cell-wall images, so it would be the natural baseline for im/nodule. Out of scope; say so.

h. **A "segment my image" tool.** One script: `segment.py image.tif --channel polyt` → label map at the working scale with multi-scale merge, plus an optional transcripts→cell table. It turns "we trained a model" into "a biologist can use this Monday". ~1 h on top of existing `cp.py`. Show it as the last demo slide (or live, if a local run takes under 30 s on a crop).

---

## 4. Top 5 points-per-hour actions for the remaining ~24 h

Experiments freeze Sun ~11 am; presentations at 1 pm. That's ~10 working hours today plus ~2.5 h Sunday morning, so assume ~12 productive hours.

1. **Pre-register the final pick now, then run ONE sealed TEST job (~2 h of your time + ~1 h Hazel), points ≈ 4–5.**
   Write down *before* seeing job4_fair/job5 which arms go to TEST: stock 3×, stock multi-scale (honest baseline), ft_real, the best synthetic-only arm, and the best synthetic+real arm (or fusion, if it passed its pre-registered rule). Bundle them into one sbatch that **also saves predicted label maps** (needed for action 4). Run it once. Read job4_lowdata the same way and make the "AP vs % real annotation" plot. Hold off on recipe-v2: it's a confound fix, not a headline, and it costs a full round.

2. **Build the deck and core figures (~4 h, points ≈ 6–8; presentation + realism + failure cases).**
   Seven slides max for ~10 min: (1) problem in one picture (KBYG Fig. 2 style); (2) why plant cells are hard (size range, missing nuclei, PolyT ≠ wall); (3) pipeline: mesh → section → mask → painter D1/D2 → Cellpose; (4) **real vs D1 vs D2 side-by-side, same scale, both channels**, plus the audit table in plain words; (5) **results: bar chart with CIs + small/medium/large recall**, stock → synthetic → real → mix, TEST numbers; (6) **segmentation overlays + failure gallery** and the honest limits (D2 saw real images, mixing hurt under partial annotation, our recipe gap, VAL all group B); (7) takeaways + who did what. Put a "why not microsim/PanSeg" line and the AWS→Hazel line in speaker notes or a backup slide.

3. **Team sync on one story and one table (~1–1.5 h incl. rehearsal, points ≈ 2–3).**
   Merge with Harsha (team baseline/recipe) and Adit (calibrated renderer 0.216, pretrain→real 0.389). Proposed team headline (honest): *"Realistic synthetic data alone takes Cellpose from 0.15 to ~0.22–0.28 AP with no hand-drawn masks for those shapes, and it's the best model for small cells. It doesn't yet beat using the real annotations directly; when annotation is scarce, it [lowdata result]."* One person per slide. Rehearse with a timer once tonight and once Sunday 11:30.

4. **Transcript-assignment downstream metric (~2 h CPU, points ≈ 2–3, the only cheap way to hit the two transcript bullets).**
   Using action 1's saved label maps: fraction of transcripts landing in the same cell as under the manual mask, plus per-cell count correlation, for stock / ft_real / best synthetic. Add the ~30-min "transcript density vs PolyT" correlation as a one-line scientific-thinking point. One slide; this is the slide the biologist judges will remember.

5. **Reproducibility README + `segment.py` entry point (~1.5 h, points ≈ 2–3).**
   Fill the empty `README.md`: what each `psi/` module does, the job1→5 order with inputs and outputs, seeds, env versions, how to regenerate every figure, and where the results table comes from. Add the small `segment.py` (§3h). Push the `samarth` branch and link it on the last slide.

**Not recommended for the remaining time (low points per hour):** new generator layers (3D slab D9, microsim swap, CycleGAN/CUT), recipe-v2 reruns, more ablation rounds beyond what's already queued, other-organ cell-wall rendering. **Optional, if someone is idle:** leaf zero-shot generalization (§3c, ~2 h, ~1–2 pts) or the bonus alignment (§3f, bonus pts).

### Honesty checklist for the slides (judges will ask)
- ft_d2's painter learned from real DEV image/mask pairs, so call it "real style, new geometry", not "zero-annotation".
- No synthetic arm beats real-only on VAL. Say so plainly, then show where synthetic *does* help (small cells, low-data if confirmed).
- "Mixing hurts" is confounded with partial annotation in real masks (E08), so word it that way.
- Our ft_real trails the team's by ~0.04 because of the recipe; compare within one recipe only.
- VAL is all group B and TEST has no group A; some masks are hand-edited Cellpose output (circularity risk).
- The µm/px (0.108) and section thickness (10 µm) are assumptions, not measurements.
