# Handoff: Team 4, PSI Hackathon 2026 (Advanced Track)

Snapshot: Sat Oct 24, 12:45 pm EDT. The VM and Brev clocks are UTC (EDT = UTC − 4).
For: Harsha, teammates, and any AI agent picking this up. **Standing rules for agents are in `AGENTS.md`; read them first.**
Running log of events, decisions and results: `NOTES.md` ("Right now", the results table, the Timeline newest first, then
Decisions). Keep it updated as you work; this file is the slower-changing summary.

## 0. Where we stand (12:45 pm Sat)
- Fine-tuning Cellpose-SAM on 87 real crops (DEV samples 9, 3, 4) lifts validation AP@0.5 from 0.158 (stock, two channels) to
  ~0.40.
- **Mixing synthetic crops into that real training has never beaten real-only:** 8 runs, 0.335–0.380.
- **Two-stage training beats it on the one seed scored so far.** Train on synthetic data only, then fine-tune on the same 87
  real crops:
  - cal_then_real_both scores 0.438 at 3x and 0.450 two-pass, vs real_only_both_brev 0.402 / 0.412 (same seed, same draws).
  - real_only trained twice as long scores 0.400, so extra updates do not explain the gain.
- **Seeds 1 and 2 decide (~1:45 pm).** Then the model is frozen by the pre-registered rule (NOTES Decisions, 11:31 am) and
  scored once on test.
- Adit's branch already scored the test set with his own models. **Keep his test numbers closed until our frozen choice is
  written in NOTES.**

## 1. Goal and how we are judged
- **Goal:** generate synthetic DAPI + PolyT images (plus the cell mask) from plant-cell masks, fine-tune Cellpose-SAM on them, and show that it segments real callus images better than stock Cellpose.
- **Judging:** a 50-point rubric reviewed **Sunday 11:30 am**, then the presentation (**Sunday 1–2 pm**, Seminar AB).
  - Engineering 20: end-to-end pipeline, smart 3D→2D sectioning, many varied pairs, reproducibility.
  - Science 20: biological realism, honest stock-vs-fine-tuned comparison, limitations, **multiple channels and transcripts**.
  - Presentation 10: real-vs-synthetic side-by-sides, overlays, metric plots.
- **Plan freeze:** about 11 am Sunday. Saturday hacking runs 10:30 am–5 pm.

## 2. Where everything is
| What | Where |
|---|---|
| Code (source of truth) | laptop `/home/harsha/Documents/psi/2026/pipeline/`; deployed to the VM and Brev with `scp` into `~/psi_work/scripts/` (temp name, then `mv`; see AGENTS.md) |
| GitHub | public repo `samarthdshah/PSI26-Hackathon`, branch **`harsha`** (code + docs only; `.gitignore` keeps out the VM guide, organizer materials and every figure showing real data). `main` belongs to the team; don't push to it. Push only when Harsha asks |
| VM | `ssh hack04` (user `hacker_03`; 4 vCPU, **15 GB RAM, no swap**, Tesla T4 15 GB). Teammates use `hacker_01/02/04` (~5 GB RAM between them) and **cannot read** hacker_03's home. **The only machine allowed to read test data** |
| Brev A100 | `ssh rolling-emerald-constrictor` (user `shadeform`; A100 40 GB, 112 GB RAM, 10 CPUs). Same layout as the VM (`~/psi_work`, `~/venvs/psi`). Real 3x caches of 9, 3, 4, 6, 10, 1, 2 only, **never test**. Generator work in `~/localwork/` (`real_dev/`, `gen_runs/`). `~/psi_work/runs_vm/` holds VM-trained synthetic-only models used as starting points. **Harsha: never let it go idle** (37 usage hours left at 10:50 am Sat, so until about Sunday 11:50 pm; don't stop or delete it). Rules: AGENTS.md "Brev A100" |
| Python | `~/venvs/psi/bin/python -I` on both machines (Cellpose 4.2.1.1, torch; Brev: torch 2.11 cu128, set up by `pipeline/brev_setup.sh`) |
| Raw data (read-only, VM) | `/srv/hackathon-data/callus/{images,masks,3d,data}`: 11 samples, 12000² DAPI + PolyT + masks; callus_9 = the organizers' tutorial sample |
| Transcripts | `/srv/hackathon-data/callus/data/callus_{n}_transcripts_merscope[_filtered].txt`: tab-separated `gene, transcript_score, x, y`, ~160k–690k rows, ~550 genes. **x = column, y = row, native pixels (verified).** `_filtered` = only transcripts under the masks |
| Split (fixed, never change) | `pipeline/splits.json`: **dev** 9,3,4 (tuning, real training crops) · **val** 1,2 (choose settings) · **test** 5,7,8,11 (scored ONCE at the end, on the VM) · **train_extra** 6,10 (spare real data; also used for calibration statistics; looked at while tuning geometry and v3, so "previously inspected") |
| Work dir (VM and Brev) | `~/psi_work/`: `logs/`, `baseline/`, `runs/<experiment>/` (`summary.json`, `merge_val.json`, `results.jsonl`, `preds/`, `models/<name>`), `data/<synthetic set>/`, `cache/`, `scripts/`; VM only: `tissue/`, `sections/`, `mesh/`, `render*/`, `mask_qc/`, `figs/`, later `runs_test/` (final test only) |
| Laptop work dir | `~/Documents/psi/localwork/`: `data/` (synthetic sets built on the laptop), `geo2/` (geometry v2 masks and logs), `gen_runs/` (generator checkpoints and checks), `real_dev/` (**real** 3x caches of 9, 3, 4, 6, 10 for generator and geometry work), `vm_copy/` (tissue/section masks from the VM; delete when done). **Files with real images (`real_dev/`, any `LOCALONLY*` figure) never go to git** |
| Long jobs | tmux session **`psi`** on each machine: `ssh hack04` or `ssh rolling-emerald-constrictor`, then `tmux attach -t psi`; detach with Ctrl-b then d |
| One-screen status (VM) | `ssh hack04 '~/venvs/psi/bin/python -I ~/psi_work/scripts/status.py'` (**not while free RAM < 2 GB**; use `free -m` and `grep` instead) |
| Auto-updated report | `~/psi_work/STATUS.md` + `~/psi_work/figs/results_val.png` on the VM, rewritten every 10 min by the autopilot (tmux window `auto`); Brev has its own `auto` window and `STATUS.md` |
| Figures | `pipeline/figs/` (laptop) and `~/psi_work/figs/` (VM): renderer side-by-sides `render_*.png`, `render_v2_*.png`, tissue `tissue_*.png`, sections `sections_*.png`, stock-failure overlays `overlay_callus9_*.png`, transcript overlays `tx_align_{9,3,4}.png`. New: `localwork/gen_runs/geometry_v2_examples.png` (old vs new geometry, **synthetic only, OK for slides**) |
| Team plan | `pipeline/PLAYBOOK.txt` (text of the team playbook) |

## 3. What is running right now (12:45 pm Sat)
### VM (tmux `psi` on hack04: `train`, `auto`, `ramguard`, `baseline`)
- **`train`** runs `scripts/run_chain.sh scripts/arms_v3.txt` (log `logs/q_train.log`): **cal_then_real_both_s1** (started
  12:12, done ~12:56 pm) → **cal_then_real_both_s2** (~1:45 pm). Moved here from Brev because the VM GPU was idle, and so
  these models already sit where the final test runs. After that the VM GPU stays free for the final test.
- **`auto`** runs `scripts/autopilot.sh` every 10 min: two-pass merge on validation for each finished run
  (`runs/<name>/merge_val.json`), then `STATUS.md` and `figs/results_val.png`. Never touches test.
- **`ramguard`** runs `scripts/ram_guard.sh 500`: if available RAM is under 500 MB on two checks 10 s apart, it kills **our**
  `train_arms.py` only, so the VM cannot freeze. Log: `logs/ram_guard.log`.
- **`baseline`** only shows the finished baseline log; it can be closed.
- **The chain prints `END exit=0` even for killed runs.** Check `grep -a -c Killed logs/q_train.log` (4 so far, none since
  11:18 am) and that `runs/<name>/summary.json` exists.

### Brev A100 (tmux `psi`; four training slots of ~8.8 GB GPU each)
| Window | Queue file (log `logs/q_lane?.log`) | Running now | Queued after it |
|---|---|---|---|
| `laneA` | `scripts/arms_brev_a.txt` | real_only_both_s1b (since 12:40) | synth_v3_plus_real_both_s2; runs dry ~2:10 pm |
| `laneB` | `scripts/arms_brev_b.txt` | v2b_then_real_both (since 12:18) | synth_v2b_plus_real_both_s1 → synth_v3_only_both; dry ~2:15 pm |
| `laneC` | `scripts/arms_brev_c.txt` | synth_v3g2_plus_real_both, seed 0 (since 12:20) | seeds 1, 2 → synth_v3g2_only_both → synth_v3ra_plus_real_both; dry ~3:40 pm |
| `genD` | generator full check, then lane D (`scripts/arms_brev_d.txt`) in the same shell | `gen_ddpm_eval.py --check` on the 10,000-step diffusion model (log `logs/gencheck_final.log`, output `~/localwork/gen_runs/ddpm_a100/check_final.json`; done ~1 pm, estimate) | lane D: synth_v3_plus_real_both_s1 → synth_cal_plus_real_both_e60; dry ~2:40 pm |
| `auto` | autopilot (two-pass merge + `STATUS.md`) | | |
| `ddpm`, `gencheck` | finished: diffusion training (`~/localwork/gen_runs/ddpm_a100/ddpm.pt`, 10,000 steps) and its 5,000-step check | | |

- Lanes whose chain is running are **append only**. A queue file whose chain has not opened it yet may be rewritten.
- **Before ~2:10 pm the queues need more runs** (Harsha: never idle). Proposed at 12:25 pm, waiting for Harsha's OK, to
  append ~1:30 pm:
  - pretraining ablation on identical masks: naive_only_both → naive_then_real_both, and p2p_only_both →
    p2p_then_real_both, against v3_then_real_both (after synth_v3_only_both). The naive, v3 and pix2pix sets have
    pixel-identical masks (verified), so only appearance differs. Data already staged on Brev.
  - v3g2_then_real_both (new geometry as pretraining, after synth_v3g2_only_both).
  - seeds 3 and 4 of cal_then_real_both and real_only_both (more paired seeds for the slides; the decision still uses seeds
    0–2).
  - Overnight: label efficiency (fine-tune on one real sample vs three, with and without pretraining); seeds 1–2 of the
    ablations that matter.

## 4. Results so far: validation callus 1+2 pooled
AP = TP / (TP + FP + FN) at IoU 0.5 (the Cellpose definition, not COCO mAP), scored at native resolution. Size bins: small
< 5k px², medium 5k–100k, large > 100k. Two-pass = 3x pass plus large cells (above the area threshold that was best on
validation) from a 6x pass. Full table: NOTES.md.

| Model | AP@0.5 3x | Two-pass | AP@0.75 3x | Recall S / M / L (3x) | Note |
|---|---|---|---|---|---|
| Stock, PolyT | 0.150 | — | 0.070 | 0.02 / 0.18 / 0.45 | Adit already scored it on test; we reuse that |
| Stock, PolyT+DAPI | 0.158 | 0.179 (≥ 30k) | 0.073 | 0.04 / 0.20 / 0.22 | the stock row we score on test |
| real_only_polyt | 0.385 | 0.399 | 0.194 | 0.12 / 0.45 / 0.73 | |
| real_only_both (VM, seed 0) | 0.403 | 0.415 (≥ 50k) | 0.193 | 0.11 / 0.47 / 0.76 | |
| real_only_both_brev (A100, seed 0) | 0.402 | 0.412 (≥ 100k) | 0.191 | 0.11 / 0.47 / 0.77 | platform check passed |
| real_only_both_s2 (A100, seed 2) | 0.406 | pending | 0.198 | 0.13 / 0.48 / 0.81 | |
| real_only_both_e60 (60 epochs) | 0.400 | pending | 0.205 | 0.12 / 0.45 / 0.78 | same updates as two-stage |
| real_only_polyt_5smp / real_only_both_5smp (+ spares 6, 10) | 0.401 / 0.394 | 0.419 / 0.408 | 0.186 / 0.190 | 0.16 / 0.49 / 0.70 · 0.13 / 0.47 / 0.73 | |
| synth_only_polyt (v1 renderer, no real crops) | 0.236 | 0.246 | 0.082 | 0.15 / 0.35 / 0.72 | |
| synth_cal_only_both / synth_v2b_only_both | 0.275 / 0.280 | 0.287 / 0.290 | 0.097 / 0.098 | 0.15 / 0.42 / 0.73 · 0.09 / 0.39 / 0.77 | calibration made no difference |
| Mixed synthetic + real, 8 runs | 0.335–0.380 | 0.346–0.384 | | | best: cal_plus_real_both_rf80m 0.380 (80% real); v3 old geometry 0.363 / 0.372 |
| **cal_then_real_both (two-stage, seed 0)** | **0.438** | **0.450 (≥ 50k)** | 0.206 | 0.13 / 0.53 / 0.78 | **+0.038 two-pass vs its seed-0 partner** |

- **Run-to-run noise is large.** Adit's properly seeded replicates vary by 0.017 (real_only_polyt) and 0.035 (PolyT
  pretrain → real). His PolyT two-stage averaged +0.009 over real-only, not significant. Our decisions use paired seeds.
- **Seeding bug (fixed 11:25 am):** Cellpose reseeds NumPy every epoch with the epoch number, so before the fix a nonzero
  `--seed` replayed seed 0. Valid extra seeds are real_only_both_s1b, real_only_both_s2 and everything started after
  11:25 am.
- **Calibration** toward the real statistics did not change synthetic-only training (0.275 vs 0.280), nor mixing (0.370 vs
  0.376). The published SynthSeg result points the same way: realism ≠ usefulness.
- **Geometry v2** (`geom_v2.py`, tuned on DEV; mean KS over 8 geometry statistics, real-vs-real floor 0.075):
  - procedural tissue 0.117 → 0.084 (DEV), 0.163 → 0.126 (6, 10);
  - mesh sections 0.269 → 0.254, 0.242 → 0.226. Sections stay least realistic: thin strips, so most crops sit at an edge.
  - Sets: `synth_v3g2_tissue`, `synth_v3g2_sections` (new geometry, renderer v3), `synth_v3ra` (warped DEV masks, ablation).
  - Every label is one connected piece (asserted).
- **Diffusion generator (5,000-step check, 24 tiles of 6, 10):** the statistics input steers the output (requested vs
  achieved r 0.51). It is not yet more realistic than renderer v3: median KS 0.46 vs 0.37, PolyT noise 3–4× real. The
  10,000-step check with the mask-fidelity judge is running.
- **pix2pix generator:** blurry, with a checkerboard artifact. Its held-out correlation is no better than a trivial map of
  distance to the nearest wall. Never trained on yet.
- **Pretrained generators:** no public weights for mask-to-fluorescence (research agent, key claims spot-checked).
- **Difficulty probe** (stock AP@0.5 on 512² crops): real DEV 0.155; v1 synthetic 0.34–0.35; naive 0.53–0.71. Renderer v3,
  two channels: 0.19 / 0.12 vs real 0.164.
- **Widening check:** ranges from 4 samples cover the 5th (3–9% of crops outside). No blanket widening.
- **Transcripts:**
  - Step 0 (DEV): filtered transcripts land on cells 0.995–0.999 with x = column, y = row.
  - Step 1 (validation): share of in-cell transcripts assigned to the right cell / lost to background: stock PolyT 3x
    0.162 / 0.769, stock PolyT+DAPI 0.191 / 0.718, **real_only_polyt 0.448 / 0.367**.
- **Correction:** 10 of the 50 tissue masks use DEV-mask outlines and size fields (`outline: "real"`). So "synthetic only,
  no real labels" needs that footnote (DEV only; validation and test clean).
- **Other facts:** all 11 masks look complete; T4 inference ~6.5 s per megapixel; training takes ~39 min on the T4 (~50 min
  per run with loading and scoring) and 22–29 min on the shared A100.

## 5. What was built (all in `pipeline/`)
- **Evaluation:** `evalkit.py` (cached loading, native-resolution scoring, size bins), `baseline_eval.py`,
  `baseline_summary.py`, `merge_passes.py` (two-pass merge), `overlay_preds.py`, `eval_test.py`, `final_test.sh`, and
  **`final_test_v2.sh`** (the one to use; section 6).
- **Geometry (stage 1):**
  - `tissue_gen.py` + `tissue_qc.py`: Harsha's recursive-division idea (Errera / Besson–Dumais division, vertex-model
    relaxation). 50 masks of 2048² at 4× in `~/psi_work/tissue/masks/`.
  - `mesh_slice.py` + `mesh_slice_qc.py`: virtual sections of `callus.ply`. 50 sections in `~/psi_work/sections/masks/`.
  - **`geom_stats.py`** (label geometry vs real at 3x: size, solidity, circularity, eccentricity, neighbours, contact; KS vs
    held-out). **`geom_v2.py`** (wavy-wall warp, merge small cells, close gaps, interior section crops, warped DEV masks; every
    label kept in one piece). Masks in laptop `localwork/geo2/`.
- **Crops (stage 2):** `build_synth_dataset.py`: 512² crops zoomed 4/3 to the 3× training scale; writes `{id}_img.tif`
  (2, H, W) [PolyT, DAPI] uint16, `{id}_masks.tif`, and a manifest line with seed and every parameter. The same seeds give
  the same crops: v2b, v3, naive and pix2pix sets share their masks pixel for pixel.
- **Appearance (stage 3):**
  - Renderers, all frozen (datasets record which built them; make a new file to change one): `render_v1.py`,
    `render_v2b.py`, `render_v2c.py` (v2b + nucleus masks), **`render_v3.py`** (DAPI built mostly from the PolyT cytoplasm,
    fainter walls, softer rims), `render_naive` (flat-shading ablation).
  - `calibrate_synth.py`: keeps only candidates whose statistics fall in the real ranges (sets `synth_cal_*`).
  - **Generators:** `gen_pix2pix.py` + `gen_apply.py` (sets `synth_gen_*` on the v3 masks); **`gen_ddpm.py`** (diffusion,
    conditioned on the mask and 23 real image statistics) + **`gen_ddpm_eval.py`** (check against held-out real tiles of
    6, 10: KS, noise, real-vs-generated classifier, controllability, and a mask-fidelity judge = a real-trained Cellpose
    scoring generated vs real tiles with the same masks).
- **Synthetic sets** (300 pairs each unless noted):
  - VM: `synth_tissue`, `synth_sections`, `synth_realgeom` (200), naive versions of all three, `synth_v2b_*`, `synth_cal_*`,
    `synth_v3_*`, `synth_gen_*`.
  - Brev: `synth_cal_*`, `synth_v2b_*`, `synth_v3_*`, `synth_v3g2_*`, `synth_v3ra`, `naive_tissue`, `naive_sections`,
    `synth_gen_*`.
- **Training:**
  - `train_arms.py` (deployed md5 48b5cc23…):
    - `--init-model PATH` starts from a fine-tuned model (two-stage).
    - `--seed N` offsets Cellpose's per-epoch reseed by 1000 × N, as in Adit's `train_arms_v2.py`; seed 0 is unchanged.
    - RAM fixes from Friday night.
  - `run_chain.sh` runs queue files: VM `arms_v2.txt` (finished), `arms_v3.txt`; Brev `arms_brev_{a,b,c,d}.txt`.
  - Also `warm_cache.py`, `status.py`, `autopilot.sh`, `report.py`, `difficulty_probe.py`, `difficulty_probe2.py`
    (`--channels`), `probe_gate.sh`, `brev_setup.sh`.
- **Analysis:** `stat_range_check.py`, `tx_check.py`, `tx_assign.py` (transcript assignment per segmentation; refuses test
  samples without `--final-test`).
- **Safety:** `ram_guard.sh`.
- **Scale conventions:** training and evaluation at **3× downsampling**; tissue and section masks are made at 4× (zoom 4/3,
  renderer `--px-scale 1.3333`); real crops are 512² tiles of the dev samples at 3×.

## 6. Next steps (in order)
1. **Log every result in NOTES.md as it lands.** Expected:
   - generator check ~1 pm;
   - VM cal_then_real_both_s1 ~12:56 pm;
   - lane B v2b_then_real_both ~12:50 pm;
   - lane C new-geometry seed 0 ~1:05 pm;
   - lane A real_only_both_s1b ~1:05 pm.
2. **Generator decision** (from `check_final.json`): use diffusion images only if they are at least as close to real as v3
   (KS, noise, classifier AUC) and the judge shows that cell borders follow the masks. If so, render the geometry v2 masks
   with it and queue two-stage runs.
3. **Two-stage decision, ~1:45 pm.** Compare paired two-pass differences, cal_then_real_both minus real_only_both, for seeds
   0, 1, 2:
   - s0: Brev vs Brev;
   - s1: VM cal_then_real_both_s1 vs Brev real_only_both_s1b;
   - s2: VM cal_then_real_both_s2 vs Brev real_only_both_s2.
   The seed-1 and seed-2 pairs cross platforms; the seed-0 platform check gave 0.403 vs 0.402.
4. **Geometry decision, ~2:20–2:40 pm.** Compare paired differences, synth_v3g2_plus_real_both minus
   synth_v3_plus_real_both, for seeds 0, 1, 2. Both use 687 training images, so the same seed gives the same draws.
5. **Freeze, then the final test** (plan and selection rule: NOTES Decisions, 11:31 am):
   1. Pick by the rule; write the choice, the area threshold and the scoring-code md5s in NOTES.
   2. Only then open Adit's test numbers.
   3. Copy any Brev-trained model the test needs into the VM's `runs/<name>/` (`models/<name>`, `summary.json`,
      `merge_val.json`): tar through the laptop, check the md5, then `mv`. About 2 min per model. Already there:
      cal_then_real_both, real_only_both_brev.
   4. Dry run: `CHECK_ONLY=1 bash scripts/final_test_v2.sh <exps>`. It reads no test data.
   5. Run once in tmux:
      `tmux new-window -t psi -n test "cd ~/psi_work && bash scripts/final_test_v2.sh <exps> 2>&1 | tee -a logs/final_test.log"`.
      - Test list: stock two-channel (built in), the chosen recipe (all seeds), real_only_both, and the best synthetic
        recipe.
      - About 10 min per model; the first model also reads the full test TIFFs.
   6. Add transcript step 1 on test inside the same final-test session. Report decreases too.
6. **Keep Brev busy** (section 3): append before ~2:10 pm and plan the overnight queue.
7. **Transcript step 1** for the new models on validation (`tx_assign.py`, reuses `preds/`; CPU only).
8. **Sunday morning: figures and slides.**
   - Real vs synthetic side-by-sides for both channels.
   - Old vs new geometry (`geometry_v2_examples.png`).
   - Before/after overlays on test.
   - AP by experiment and size bin, with seed spreads.
   - Transcript assignment results.
   - Story: `PLAYBOOK.txt` section 14.
   - Limitations: one lab and microscope; small validation and test sets (2 and 4 samples); synthetic appearance still
     measurably unlike real; 10 tissue masks borrow DEV outlines; Adit's test was scored before our freeze.
9. **Housekeeping:** push to GitHub only when Harsha asks; delete `localwork/vm_copy` when no longer needed.

## 7. Gotchas learned
- **Never tune on the test samples.** Validation numbers drive every choice; test data stays on the VM.
- **RAM is the binding limit on the VM (15 GB, no swap).** At ~250 MB free the VM froze for ~45 min (Fri 11:30 pm). Check
  `free -m` before starting anything; **start nothing while available RAM is under ~2 GB**. A 600-pair run holds ~7 GB, a
  real-only run ~3 GB.
  - Other users' jobs can spike too: at 11:18 am Sat available RAM fell to 0.2 GB and two of our runs died. Rerun lost
    runs on Brev (112 GB RAM).
- **Cellpose memory traps:** `train_seg` keeps raw, padded and normalised copies of the images, and its "flows precomputed" branch copies every flow array. Both are handled in `train_arms.py`.
- **`train_seg(normalize=False)` overwrites `models.normalize_default` globally.** Pass a dict (`{'normalize': False}`).
- **Cellpose reseeds NumPy every epoch** (`np.random.seed(iepoch)` in `train.py`). Without the offset in `train_arms.py`,
  every seed trains on the same draws.
- **Paired seeds share draws only when the training sets have the same size.** For example, old vs new geometry (687 each)
  pair, and so do two-stage vs real-only (87 each). Real-only vs synthetic + real do not.
- **Killed runs look successful in the chain** (`exit=0`). Grep for `Killed` and check for `summary.json`.
- **Deploy by replacing files** (`scp` to a temp name, then `mv`). Python reads its file at start, so the next run picks up the new version.
- **The chain reads the queue file line by line.** Only append once its chain is running.
- **Don't edit frozen renderers.** Make a new file instead.
- **GPU budget:** one training run (8.5 GB) at a time on the T4; evaluation (~3 GB) can run beside it. The A100 holds four
  runs.
- **Mixed label formats crash silently.** `train_seg` checks only the first label; `train_arms.py` converts every label to flows first.
- **The VM disk is shared and can be slow.** Use `evalkit`'s cache rather than full-TIFF reads.
- **Use tmux for anything over a minute.** SSH-held jobs die when the laptop suspends.
- **`pgrep -f` waits can match the wrong process:**
  - Use `pgrep -f "[p]attern"` so the pattern does not match itself.
  - The tmux server keeps the command line of its first `new-session`. A wait on a string from that command never ends,
    and neither does a wait on a `bash -c` wrapper that contains the string.
  - Chain commands in one shell, or wait on a PID. This stalled three Brev windows at 12:17 pm Sat.
- **Output piped through `grep` is buffered,** so a tmux log can look empty until the job ends.
- **Public GitHub repo:** never commit `Smart Hackathon VM Guide.md` (it contains the default VM password), organizer
  notebooks/docs, or figures or files with real callus images or masks (`LOCALONLY*`, `localwork/real_dev/`).
