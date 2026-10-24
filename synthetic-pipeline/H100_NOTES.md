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
