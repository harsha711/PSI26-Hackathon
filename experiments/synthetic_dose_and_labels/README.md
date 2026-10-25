# NCPSI hackathon: evaluation + baseline kit

Everything needed to answer **"did this change actually improve segmentation?"**
Only `run_cellpose.py` and `train.py` need Cellpose/GPU; the rest is numpy/scipy/tifffile/pandas.

| Script | What it does |
|---|---|
| `inventory.py` | Per-sample table: stains, #cells, mask coverage, cell-diameter percentiles, share of cells > 120 px; `--skip-organs leaf` |
| `make_crops.py` | Fixed, grid-aligned crops per split (`train/val/test`) in Cellpose format; `--downsample` for giant-cell organs; `--organs` to crop one organ group (use one `--out` per group) |
| `data_io.py` | Sample finder + region reader; strip-compressed TIFFs too big to load (leaf masks: 30 MB on disk, 16-19 GB decoded) are read one row band at a time |
| `run_cellpose.py` | Predictions for any model/setting (diameter, channels, extra coarse passes, tile-norm, max-size-fraction); `config.json` records model file, Cellpose/torch versions, GPU |
| `multiscale.py` | Merge a finer-scale prediction (ds2: small cells) onto a coarser one (ds3) of the same crops |
| `team_eval.py` | **Headline scoring.** Any model on whole val samples with the team evalkit (strict, native resolution); 3x, team two-pass (3x + 6x) and ds2 + ds3 in one run; `--bsize`, `--niter`; refuses TEST without `--final` |
| `evalkit.py` | The team's evalkit, copied unchanged from the `harsha` branch (paths via `PSI_CALLUS_ROOT`, `PSI_EVAL_CACHE`) |
| `evaluate.py` | Crop-level diagnostics: AP/F1 @0.5/0.75/0.9, size-binned AP + recall, split/merge counts; appends to `results.csv`. Lenient: ignores predictions outside the annotation |
| `compare.py` | Paired A vs B by sample, bootstrap 95% CI, wins/losses, per size bin |
| `train.py` | Fine-tune cpsam on real and/or synthetic folders; `train_probs` = equal weight per real sample, `--synth-share` for the synthetic part; fixed step budget (`--nimg-per-epoch`, default 100); `min_train_masks=1` |
| `merge.py` | Our two-pass merge rule (native pass + downscaled pass); tune `k`/`cover` on VAL |
| `render.py` | Synthetic DAPI + PolyT from label masks (plant-aware, or `--naive` for the ablation); calibrated on TRAIN crops only; writes `synth_manifest.json` |
| `mesh_slice.py` | Virtual sections of MorphoGraphX meshes → masks, sized to real TRAIN cells at the training scale |
| `plot_synth.py` | Preview grid of a synthetic folder |
| `mask_provenance.py` | Hint whether masks are raw Cellpose output (label order), without running any model |
| `guard.py` | **Leakage guardrails** used by every script (see below) |
| `hazel_job.sh` | Generic Slurm wrapper: `sbatch --gres=gpu:<type>:1 hazel_job.sh python <script> ...` (packed env, ~3 s imports) |
| `smoke.sh` | 2-epoch `train.py` + `run_cellpose.py` check on 3 VAL crops |
| `ensemble_check.py` | Two models on saved `team_eval.py` predictions: which GT cells each uniquely finds, shared vs unique false positives (per sample, size bin, IoU 0.5/0.75), oracle bound, then fixed union / consensus voting if the bound clears +0.02 on VAL 1 + 2. `--select` picks best real-only vs best two-stage on VAL 1 + 2 |

Pipelines (run in tmux on Hazel): `pipeline_v2.sh`, `pilot.sh`, `multiscale.sh`, `mesh.sh`, `ms_mesh.sh`,
`best.sh` (team recipe + team evalkit, two-stage vs real-only), `dino.sh` (cpdino, cpsam v1, niter),
`best2.sh` (took over from `best.sh` after its step 2a: scores each model as its job ends, adds 30/100-epoch
seeds), `ts_hold.sh` (two-stage seeds inside a held GPU), `realism.sh` (stock Cellpose on real vs synthetic).
`train.py --save-every N` keeps a checkpoint every N epochs.
Final round: `final.sh` (5 arms × 3 seeds on the 18-crop recipe), `final_h100.sh` (500 ep in the H100 hold),
`rank_val.py` (seed-averaged ranking on VAL), `sweep_masks.py` (cellprob × native min_size from saved flows),
`missed_cells.py` (features + contact sheets of GT cells two models both miss; VAL only).
Results and the reasoning behind every run: `EXPERIMENT_LOG.md`. Live state: `HANDOFF.md`.

### Team scoring
```bash
export PSI_CALLUS_ROOT=<data>/callus PSI_EVAL_CACHE=<kit>/cache_evalkit
python team_eval.py --model models/models/<name> --channels dapi+polyt --samples 1,2,6,10 --factors 2,3,6 --tag <name>
python team_eval.py --model cpsam_v2 --channels polyt --samples 1,2 --factors 3 --tag stock_polyt   # team stock: 0.150
```
`--channels` is the stain order the model was trained on (our crops: `dapi+polyt`; team models: `polyt+dapi`).

## Order of operations
```bash
python inventory.py --root ~/hackathon-data --out inventory.csv --skip-organs leaf   # 1. know the data
# 2. write split.json by SAMPLE (see below), freeze it, commit it
python make_crops.py --split split.json --organs callus --stains dapi,polyt --size 3072 --downsample 3 --out crops
python run_cellpose.py --crops crops/val --model cpsam_v2 --channels 0   --diameter 0   # 3. baseline sweep on VAL
python run_cellpose.py --crops crops/val --model cpsam_v2 --channels 1   --diameter 0
python run_cellpose.py --crops crops/val --model cpsam_v2 --channels 0,1 --diameter 0
python run_cellpose.py --crops crops/val --model cpsam_v2 --channels 0,1 --diameter 0 --two-pass 60 --max-size-fraction 0.9
for d in preds/*/; do python evaluate.py --gt crops/val --pred $d; done
python train.py --train crops/train --val crops/val --channels 0,1 --name real_only   # 4. real-only reference
python run_cellpose.py --crops crops/val --model models/models/real_only --channels 0,1 --name real_only
python evaluate.py --gt crops/val --pred preds/real_only
python compare.py preds/<best_baseline> preds/real_only                   # 5. is it better?
```
(Check the exact checkpoint path `train.py` prints; Cellpose saves under `<save_dir>/models/`.)
On Hazel, wrap GPU steps: `sbatch --gres=gpu:l40s:1 -p gpu_partners --qos=short_gpu --time=01:55:00 hazel_job.sh python ...`
(starts in about a minute), or run inside a held GPU job with `srun --overlap` (EXPERIMENT_LOG.md, section 11).
Both `cpsam` and `cpsam_v2` weights are cached in `cache/cellpose`; compute nodes have no internet.

## Multi-scale inference (small cells)
Cut the same crops at two scales, run one model on both, merge the finer prediction onto the coarser:
```bash
python make_crops.py --split split.json --organs callus --stains dapi,polyt --size 3072 --downsample 2 --out crops_ds2
python run_cellpose.py --crops crops_ds2/val --out preds_ds2 --model <model> --channels 0,1 --name m
python multiscale.py --fine preds_ds2/m --coarse preds/m --out preds/ms_m --k 2 --cover 0.8
python evaluate.py --gt crops/val --pred preds/ms_m
```
ds2 + ds3 raised small-cell recall from 0.29 to 0.36 on VAL. A third, coarser pass (`--two-pass 60 130`)
did not help.

## Synthetic data
```bash
# masks from 3D meshes, sized to real TRAIN cells at the training scale (never leaf meshes)
python mesh_slice.py --meshes <im/3d/im_tip_*.ply> <sam/3d/sam_*.ply> --scale-from crops/train --out slices/mesh
# paint them: plant-aware, and naive for the ablation (same seed = same masks)
python render.py --masks slices/mesh --calibrate crops/train --mesh-sources <mesh names> --n 300 --workers 8 --seed 11 --out synth/plant
python render.py --masks slices/mesh --calibrate crops/train --mesh-sources <mesh names> --n 300 --workers 8 --seed 11 --naive --out synth/naive
python plot_synth.py synth/plant figs/plant.png --n 6                      # look before training
python train.py --train crops/train synth/plant --synth-share 0.5 --val crops/val --channels 0,1 --name plant50
```
- Preview realism on TRAIN masks first: `render.py --masks crops/train --calibrate crops/train --preview figs/p.png --n 4`
  shows real and fake side by side on the same masks, plus appearance stats.
- `render.py` reads only TRAIN crops (refuses others) and lists every real sample it read in `synth_manifest.json`.
- Compare runs only at the same step budget (`--epochs`, `--nimg-per-epoch`, `--batch-size`).

## Rules that keep the numbers honest
- **Split by sample, never by tile.** Crops from one sample are correlated.
- **Exclude `_tutorial`** (duplicate of `callus_9`); the loader already skips it.
- **Evaluate only on hand-drawn masks.** Some masks are Cellpose outputs; scoring against them rewards copying Cellpose.
  `mask_provenance.py` found all callus masks numbered in drawing order (hand-drawn-like); im and nodule look automatic.
- **Tune everything on VAL** (diameter, thresholds, merge rule, mixing ratio). Run TEST once at the end.
- **Read the size bins, not just overall AP.** Many small cells can hide a large gain (or loss) on giant cells.
- **Two Cellpose defaults hurt giant cells:** `min_train_masks=5` (training skips crops with < 5 cells) and
  `max_size_fraction=0.4` (inference deletes masks > 40% of the image). Both are exposed here.

## Guardrails: test data can't leak by accident
`guard.py` enforces these in code. Every script stops with a `LeakageError` instead of running quietly.

| Leak | What stops it |
|---|---|
| Re-splitting after seeing results | `split.json` is hashed into `split.lock` on first use; any later edit blocks every script |
| A sample listed in two splits, or a test-organ sample in train | Rejected when the split loads |
| Same file under two names (`_tutorial` = `callus_9`) | Source-file fingerprints; identical files in two splits are rejected |
| Training on val/test crops | `train.py` rejects val/test folders, any crop whose sample is held out, and any sample not in the split |
| A held-out crop copied and renamed into training | Thumbnail near-duplicate check against all val and test crops |
| Monitoring training loss on test | `--val` must be the VAL folder |
| Synthetic data tuned on held-out images | Synthetic folders need `synth_manifest.json` listing `calibration_samples`; held-out ones are rejected |
| Renderer or slicer reading held-out images | `render.py` (calibration, source masks) and `mesh_slice.py` (cell-size targets) refuse any crop that is not TRAIN |
| Synthetic masks sliced from a test organ's mesh | Rejected unless `--allow-heldout-organ-meshes` (confirm with the organizers that the mesh is a different specimen, then report it) |
| Peeking at test during development | `run_cellpose.py`, `evaluate.py`, and `compare.py` refuse test without `--final`; every access goes to `logs/test_access.log` |

`split.json` can declare `"test_organs": ["leaf"]`: every sample of that organ becomes test automatically, even ones nobody listed.

Synthetic manifest example (`synth/train/synth_manifest.json`):
```json
{"calibration_samples": ["callus_1", "callus_4"], "mesh_sources": ["callus.ply", "root.ply"]}
```

**What code can't catch, so it's on us:**
- Looking at **test** images or overlays while tuning the generator. Look only at train and val.
- Using test samples' **transcripts** for PolyT realism. List every real sample you read in `calibration_samples`.
- Choosing which masks are "hand-drawn" *after* seeing scores. Decide before the baseline runs.
- If the organizers' **official evaluation set** overlaps the released samples, those samples must go in `test`. Ask them.
