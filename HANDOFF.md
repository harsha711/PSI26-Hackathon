# Handoff: Team 4, PSI Hackathon 2026 (Advanced Track)

Snapshot written Fri Oct 23, about 10:15 pm EDT (VM clock: Sat 02:15 UTC; EDT = UTC − 4).
For: Harsha, teammates, and any AI agent picking this up. Standing rules for agents are in `AGENTS.md`.
Live notes from the scribe agent are in `NOTES.md`. That agent stops when the Claude session that started it ends.

## 1. Goal and how we are judged
- **Goal:** generate synthetic DAPI/PolyT images from plant-cell masks, fine-tune Cellpose-SAM on them, and show that it segments real callus images better than stock Cellpose.
- **Judging:** a 50-point rubric reviewed **Sunday 11:30 am**, then the presentation (**Sunday 1–2 pm**, Seminar AB).
  - Engineering 20: end-to-end pipeline, smart 3D→2D sectioning, many varied pairs, reproducibility.
  - Science 20: biological realism, honest stock-vs-fine-tuned comparison, limitations, multiple channels and transcripts.
  - Presentation 10: real-vs-synthetic side-by-sides, overlays, metric plots.
- **Plan freeze:** about 11 am Sunday. Saturday hacking runs 10:30 am–5 pm.

## 2. Where everything is
| What | Where |
|---|---|
| Code (source of truth) | laptop `/home/harsha/Documents/psi/2026/pipeline/`; copies deployed to the VM with `scp` into `~/psi_work/scripts/` |
| VM | `ssh hack04` (user `hacker_03`; 4 vCPU, 15 GB RAM, Tesla T4). Teammates use `hacker_01/02/04` and **cannot read** hacker_03's home |
| Python | `~/venvs/psi/bin/python -I` (Cellpose 4.2.1.1, torch, scikit-image, shapely, trimesh, pandas) |
| Raw data (read-only) | `/srv/hackathon-data/callus/{images,masks,3d,data}`: 11 samples, 12000² DAPI + PolyT + masks; callus_9 = the organizers' tutorial sample |
| Split (fixed, never change) | `pipeline/splits.json`: **dev** 9,3,4 (tuning, real training crops) · **val** 1,2 (choose settings) · **test** 5,7,8,11 (scored ONCE at the end) · spare 6,10 |
| Work dir on VM | `~/psi_work/`: `logs/`, `baseline/`, `runs/<experiment>/`, `data/<synthetic set>/`, `cache/`, `tissue/`, `sections/`, `mesh/`, `render*/`, `mask_qc/`, `figs/` |
| Long jobs | tmux session **`psi`** on the VM: `ssh hack04`, then `tmux attach -t psi`; detach with Ctrl-b then d |
| One-screen status | `ssh hack04 '~/venvs/psi/bin/python -I ~/psi_work/scripts/status.py'` |
| Auto-updated report | `~/psi_work/STATUS.md` + `~/psi_work/figs/results_val.png`, rewritten every 10 min by the autopilot (tmux window `auto`). Copy to the laptop: `scp hack04:psi_work/STATUS.md /home/harsha/Documents/psi/2026/STATUS_VM.md` |
| Figures | `pipeline/figs/`: renderer side-by-sides `render_*.png` and `render_v2_*.png`, tissue `tissue_*.png`, sections `sections_*.png`, stock-failure overlays `overlay_callus9_*.png` |
| Team plan | `pipeline/PLAYBOOK.txt` (text of the team playbook) |

## 3. What is running right now (tmux `psi` windows)
- **`train`** runs `scripts/q_train2.sh`: a smoke test on 8 synthetic pairs, then `scripts/run_chain.sh scripts/arms_v2.txt`, one experiment after another, each ~1 h on a free disk and slower now. Log: `logs/q_train.log`.
  1. `synth_only_polyt`: synthetic only (recursive tissues + mesh sections; **no real labels used**).
  2. `real_only_polyt`: real dev crops only (87 crops at 3×).
  3. `synth_plus_real_polyt`: synthetic + real, sampled 50/50. **Headline comparison: 3 vs 2.**
  4. `naive_plus_real_polyt`: the same mask crops with the naive renderer. **Ablation: does realism matter? Compare 3 vs 4.**
  5. `synthrg_plus_real_polyt`: adds renders of real dev masks. It waits up to 3 h for those sets.
  6. `real_only_dapi`, then 7. `real_only_both`: the other channels.
  8. `synth_plus_real_polyt_rf25`: 25% real.
  9. `real_only_polyt_5smp`: real with 5 samples.
  10. `synth_v2b_plus_real_both`: two-channel with renderer v2b. Compare with 7.
  - Each experiment writes `runs/<name>/summary.json` (validation results at 3× and 6×), `results.jsonl`, `preds/` and `models/<name>`.
  - If one crashes, the chain moves on. Search the log for `Traceback`.
- **`synth`** runs `q_synth.sh`. The four sets `synth_tissue`, `synth_sections`, `naive_tissue` and `naive_sections` are done (300 pairs each). `synth_realgeom` and `naive_realgeom` start once the dev-mask cache exists.
- **`synth_v2b`** builds `data/synth_v2b_tissue` and `data/synth_v2b_sections` with frozen renderer `render_v2b.py`.
- **`cache`** runs `warm_cache.py`: reads each big TIFF once into `~/psi_work/cache/` (validation ground truth and images, dev masks and images).
- **`probe`** runs `difficulty_probe.py` after the caches exist. Output: `runs/difficulty_probe.json`. If stock Cellpose scores much higher on synthetic crops than on real ones, the synthetic data is too easy.
- **`baseline`** only shows the finished baseline log. It can be closed.
- **`auto`** runs `scripts/autopilot.sh` in an endless loop. Every 10 minutes it does two things:
  - Runs the two-pass merge on validation for each newly finished experiment, writing `runs/<name>/merge_val.json`.
  - Rewrites `STATUS.md` (results table vs stock, headline comparisons, machine/queue status) and `figs/results_val.png`.
  - It never touches test. Log: `logs/autopilot.log`.
- **Update 10:15 pm:** all synthetic sets and caches are done. hacker_04's rsync stopped, the disk is idle again, and the GPU is at 100% on `synth_only_polyt`.

**Biggest problem: the disk.** Teammate `hacker_04` is running 8 `rsync` streams copying data off the VM, and the disk is about 99% busy. Everything is several times slower; even saving a 1.2 GB model crawls at about 4 MB/s. Ask them to stop or add `--bwlimit=5000`. Also confirm with the organizers whether data may leave the VM. hacker_02 already stopped their job.

## 4. Results so far: stock Cellpose, validation callus 1+2 pooled
| Input | AP@0.5 | AP@0.75 | Recall small / medium / large |
|---|---|---|---|
| PolyT 2× / 3× / 4× / 6× | 0.149 / 0.150 / 0.146 / 0.135 | 0.061 / 0.070 / 0.088 / 0.089 | 3×: 0.02 / 0.18 / 0.45 · 6×: 0.01 / 0.11 / 0.64 |
| DAPI 4× (best DAPI) | 0.137 | 0.091 | 0.00 / 0.12 / 0.63 |
| PolyT+DAPI 3× (best single pass) | 0.158 | 0.073 | 0.04 / 0.20 / 0.22 |
| Two-pass PolyT 2× + 6× (cells ≥ 30k px²) | 0.178 | 0.087 | 0.06 / 0.21 / 0.66 |
| Two-pass PolyT+DAPI 3× + 6× (≥ 30k px²) | **0.179** | 0.093 | 0.04 / 0.21 / 0.45 |

- **Numbers to beat:** 0.150 (PolyT 3×, the training scale) and 0.178–0.179 (best two-pass).
- **Main failure:** small cells are almost never found. Stock Cellpose outlines bright cytoplasm blobs instead of whole cells (see `figs/overlay_callus9_core.png`), and giant cells are found only at coarse scales.
- **Scoring:** at native resolution; AP = TP / (TP + FP + FN), the Cellpose definition, not COCO mAP. Size bins: small < 5k px², medium 5k–100k, large > 100k.
- **Other facts:**
  - All 11 masks look complete and careful; none look like raw Cellpose output (`~/psi_work/mask_qc/`).
  - T4 inference costs about 6.5 s per megapixel, and fp32 is faster than bf16 on this GPU.
  - Training fits only batch size 1 (batch 4 runs out of memory), at about 0.9 s per image.

## 5. What was built (all in `pipeline/`)
- **Evaluation and baseline:**
  - `evalkit.py`: cached loading, native-resolution scoring, size bins.
  - `baseline_eval.py`, `baseline_summary.py`.
  - `merge_passes.py`: two-pass merge.
  - `overlay_preds.py`: outline figures.
  - `eval_test.py`: final test evaluation.
- **Geometry:**
  - `tissue_gen.py` + `tissue_qc.py`: Harsha's recursive-division idea, using Errera / Besson–Dumais division and vertex-model relaxation. 50 masks are in `~/psi_work/tissue/masks/`. Sizes and neighbour counts match real tissue; core cells are rounder than the real jigsaw-like ones.
  - `mesh_slice.py` + `mesh_slice_qc.py`: virtual sections of `callus.ply`, which was converted to `~/psi_work/mesh/callus_mesh.npz` by `ply2npz.py`. 50 sections are in `~/psi_work/sections/masks/`. Label 525 is the envelope and is excluded; mesh units are voxels.
- **Appearance:**
  - `render_v1.py`: frozen; tonight's PolyT sets use it. Its DAPI is unrealistic.
  - `render_v2b.py`: frozen; DAPI background fixed. Its walls and rims are still a bit strong on about half the crops.
  - `render_naive`: crude ablation renderer.
  - `build_synth_dataset.py` writes the pairs: `{id}_img.tif` (2, H, W) [PolyT, DAPI] uint16, plus `{id}_masks.tif`.
- **Training:** `train_arms.py`, `run_chain.sh`, `arms_v2.txt`, `q_train2.sh`, `q_synth.sh`, `warm_cache.py`, `difficulty_probe.py`, `status.py`.
- **Scale conventions:**
  - Training and evaluation run at **3× downsampling**.
  - Tissue and section masks are made at 4×, so they are zoomed by 4/3, with renderer `--px-scale 1.3333`.
  - Real crops are 512² tiles of the dev samples at 3×.

## 6. Next steps (in order)
1. **Saturday morning: read the results.** Run `status.py` and look at `runs/*/summary.json`.
   - Compare 3 vs 2 (does synthetic help?), 3 vs 4 (does realism matter?), and 1 vs stock.
   - Look at the size bins: is small-cell recall up? Are giant cells up?
2. **Two-pass for each fine-tuned model,** on validation only:
   `merge_passes.py --preds runs/<name>/preds --tag <name> --samples 1,2 --channels polyt --fine 3 --coarse 6 --area-thr 30000,50000,100000 --out runs/<name>/merge_val.json`
3. **Choose and freeze the final setup ON VALIDATION ONLY:** the experiment, single pass vs two-pass, and the area threshold. Write it down here and in NOTES.md.
4. **Calibrated synthetic set, two-channel (decided 11:27 pm Fri).** Render many candidate parameter sets with the frozen renderer, measure the same statistics as `stat_range_check.py`, and keep only candidates whose DAPI **and** PolyT statistics fall in the real range (pooled DEV + spares 6, 10; small harder-side extension on six statistics, see `runs/stat_range_check.json`). Write to `data/synth_cal_*`, run the difficulty probe, then train a two-channel arm. Choose the headline channel by data: if `real_only_both` beats `real_only_polyt`, switch the headline to two channels. Details in NOTES.md, Decisions.
5. **Improve if time allows** (each experiment is ~1 h on the T4; append lines to `arms_v2.txt`, which is safe while the chain runs, or start a new chain file in a new tmux window):
   - Make tissue_gen cells more irregular (T1 swaps, tension noise).
   - Add more giant cells.
   - Try mixing ratios.
   - Train longer, e.g. `--epochs 60`.
   - Use render_v2b for two-channel runs.
   - Run the probe on new sets.
6. **Saturday evening: test ONCE, in tmux:** `tmux new-window -t psi -n test "cd ~/psi_work && bash scripts/final_test.sh <chosen_experiment> [<another>] 2>&1 | tee -a logs/final_test.log"`.
   - It scores stock Cellpose and each chosen experiment on test 5, 7, 8, 11, at 3×, 6× and two-pass.
   - Two-pass uses the area threshold that was best on validation.
   - Results: `runs_test/*_summary.json` and `runs_test/merge_*.json`. Report decreases too.
7. **Sunday morning: figures and slides.**
   - Real vs synthetic side-by-sides: already in `figs/`.
   - Before/after overlays on test: `overlay_preds.py`.
   - A metric plot of AP by experiment and size bin. matplotlib is not installed; `~/venvs/psi/bin/pip install matplotlib` is fine.
   - Story: see `PLAYBOOK.txt` section 14.
   - Limitations to name:
     - The README says some masks may be Cellpose outputs.
     - All samples are callus from one lab and microscope.
     - Synthetic DAPI is only partly realistic.
     - Validation and test are small (2 and 4 samples).
     - Transcripts are not used.
8. **Optional:** the Brev credits (~$63) could run extra experiments in parallel if the VM stays slow. Copy only `scripts/`, `data/` (synthetic) and `cache/` (~3 GB). Check the organizers' data rules first.

## 7. Gotchas learned tonight
- **Never tune on the test samples.** Validation numbers drive every choice.
- **The disk is slow.** Use `evalkit`'s cache rather than full-TIFF reads, and avoid big writes: models save once at the end, and flows are recomputed on the GPU rather than saved.
- **Use tmux for anything over a minute.** SSH-held jobs die when the laptop suspends.
- **Self-matching `pgrep`.** `pgrep -f pattern` matches your own shell command; use `pgrep -f "[p]attern"`.
- **The chain reads the experiment file line by line.** Only append, or keep earlier lines byte-identical.
- **Don't edit frozen renderers.** Datasets record which renderer built them; make a new file instead.
- **GPU budget.** One training run (8.5 GB) at a time on the T4. Evaluation (~3 GB) can run beside it.
- **Mixed label formats crash silently.** `train_seg` checks only the first label to decide whether flows are precomputed; `train_arms.py` converts every label to flows first.
