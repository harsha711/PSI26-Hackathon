# H100 runs on the team pipeline

Written Sat Oct 24, ~2 am EDT (06:05 UTC). For Harsha and the team.

## What runs where
- **Machine:** Brev instance `plant-h100` (1x H100 80 GB, 28 vCPU, 177 GB RAM), reached from the team VM as `ssh plant-h100`.
- **Team pipeline copy:** `~/psi_work/scripts/` holds the `harsha` branch `pipeline/` folder. `evalkit.py`, `train_arms.py`,
  `eval_test.py` and `merge_passes.py` are byte-identical (sha256 checked). Nothing was edited; paths match through
  links: `/srv/hackathon-data` -> `/ephemeral/hackathon-data`, `~/psi_work` -> `/ephemeral/psi_work`,
  `~/venvs/psi/bin/python` -> the conda env (Cellpose 4.2.1.1, as on hack04).
- **Chain:** `tmux` session `psi`, file `~/psi_work/scripts/arms_h100.txt`, log `~/psi_work/logs/q_h100.log`.
  Same split (`splits.json` from the harsha branch), schedule (30 epochs x 100 images, 3x) and validation (1, 2 at 3x and 6x).

## Arms
1. `real_only_polyt`: **sanity check**, a rerun of the hack04 arm. Expect val AP@0.5 about 0.385 at 3x.
2. `h100_ours_synth_only_polyt`: 600 pairs from `data/ours_cal_sections` (3D sections only, no real labels).
3. `h100_ours_synth_plus_real_polyt`: 600 pairs from `data/ours_cal_v1` + real dev 9, 3, 4 crops, 50/50.
4. `h100_ours_synth_plus_real_both`: as 3, PolyT + DAPI.

Our synthetic sets come from `synthetic-pipeline/src/synth.py` (procedural biology + microscope model). Parameters
were fitted by rejection ABC on **dev 9, 3, 4 only** (`results/calibrated_callus.json`, 2000 draws, best 10% kept;
distance 0.77 -> 0.43). Mask sources: virtual sections of the callus, leaf and root meshes, and for
`ours_cal_v1` 40% dev 9, 3, 4 masks. Rendered at 4x scale, zoomed 4/3 to 3x by `train_arms.py --synth-zoom`.

## Disclosure: earlier exposure to validation and test samples
Before we adopted the team split, our H100 pipeline used its own callus split (train 1,2,5,6,7,9,10 / test 3,4,8,11).
Under the team split this means:
- **val 1, 2 and test 5, 7** were used for an earlier generator calibration and as real training crops (old models B, C, D);
- **test 8, 11** were scored with stock Cellpose and those old models at 4x (our own scoring, not evalkit);
- generator design choices (granular fill, wall contrast) were informed by looking at crops of callus 1 and 6.

None of these models, calibrations or numbers are used for callus in the team results. The calibration and synthetic
sets above were rebuilt from dev only, and test 5, 7, 8, 11 will be scored once at the end with settings frozen on val.
The old-split models are used only for the other organs (im, nodule, leaf), whose splits the team pipeline does not cover.

## Improvement round (Sat Oct 24, ~11 am - 2 pm EDT)
All numbers: VALIDATION callus 1+2 pooled, team `evalkit` (native-resolution AP = TP/(TP+FP+FN)), PolyT, 3x unless noted.
Training real data = dev 9,3,4 (+ train_extra 6,10 where marked "real5"). Test 5,7,8,11 untouched by this round.

| change | result | verdict |
|---|---|---|
| real5 (add spares 6,10), 30 epochs | 0.400 (real 3 samples, 3-seed mean 0.380) | +0.020, mostly small cells |
| real5, 100 epochs | 0.409, AP75 0.206 | +0.009 |
| 3-scale merge: 3x + 6x giants (>= 50k px^2) + 2x cells on >= 80% background (`merge_23.py`) | 0.409 -> **0.442** | +0.033, all size bins; robust for cover 0.5-0.8 |
| Cellpose-DINO base (`cpdino`, Python 3.11 env) instead of cpsam_v2 | 0.431; merged **0.453** (AP75 0.225) | +0.022; stock cpdino 0.165 vs cpsam_v2 0.150 |
| generator v2 (texture-calibrated, realistic photon noise, many meristem 3D shapes) | synthetic-only 0.170 vs v1 0.216 | more realistic by statistics (distance 0.91 -> 0.86, speckle 1.75x -> 1.23x real) but worse training data |
| v2 look + v1 shapes (callus/leaf/root sections only) | 0.192 | geometry explains part of the v2 drop |
| GAN refiner (pix2pix, trained on dev 9,3,4 pairs) | v2 0.170 -> 0.201; v1 0.216 -> **0.235** | helps both generators; best synthetic-only |
| transcript-density channel (PolyT + tx, unfiltered transcripts) | 0.383 vs 0.409 | hurts; transcript pretraining lane cancelled |

Runs not pursued / lost, with reasons:
- `i_pre_synth_v2_e50` (cpsam) and `i_dino_pre_synth_v2_e50`: killed by system out-of-memory (5000 pairs ~ >100 GB RAM while
  other lanes trained). The cpsam follow-up fine-tune silently fell back to stock weights; it was killed and deleted, and
  `train_arms_v3.py` now refuses a missing `--init-model`. Not rerun: v2 was the weakest synthetic set.
- big GAN-refined-v2 pretraining: replaced by DINO + GAN-refined v1 (better set, better base).

Implementation notes: TF32 matmuls for arms started after ~12:15 pm EDT (1.5x faster, recorded in config.json);
parallel lanes on one H100 give ~serial throughput (GPU saturated), so pruning was the effective speed-up.
