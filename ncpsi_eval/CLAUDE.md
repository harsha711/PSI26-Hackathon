# NCPSI hackathon: plant-cell segmentation kit

Goal: show that synthetic DAPI/PolyT training images (rendered from 3D-mesh slices) improve
Cellpose-SAM segmentation of REAL plant images. Judged on real-data segmentation metrics.
Read `HANDOFF.md` first (live state, running jobs, open requests, how to operate), then
`EXPERIMENT_LOG.md` (what was tried, why, and every number so far).

## Environment
- Runs on NC State Hazel (Slurm), project folder `/gpfs_common/share01/nwiai/psi_hackathon`; work in
  `code/ncpsi_v2` (split v2). Data: `data/hackathon-data` (read-only, MD5-verified copy from hack04).
- GPU: `sbatch --gres=gpu:<type>:1 hazel_job.sh python <script> ...` (account `nwiai_gpu`, packed env).
  L40S / RTX 6000 Pro only in `gpu_partners`, capped at 2 h (`--qos=short_gpu`); longer jobs use the
  `gpu` partition (A30, H100, A100). A held GPU job's id is in `runs/hold/CURRENT`; run inside it with
  `srun --jobid=<id> --overlap bash ../../jobs/in_hold.sh python ...`.
- Interactive `srun` from a login node needs `--qos=short`; CPU batch jobs: `--account=nwiai_cpu -p compute --qos=normal`.
- Cellpose 4.2.1.1; `cpsam` and `cpsam_v2` both cached (`cache/cellpose`; compute nodes have no internet).
  Verified args: `train_seg(..., min_train_masks, channel_axis, save_path, model_name, train_probs,
  nimg_per_epoch)`, `eval(..., diameter, max_size_fraction, normalize, channel_axis)`.
  Cellpose ignores `train_probs` when `nimg_per_epoch` equals the number of training images.
- `train.py` / `run_cellpose.py` were smoke-tested against real Cellpose on 2026-10-24.
- Set `TMPDIR` to the project's `tmp/` in scripts (the user's `~/.bashrc` points it elsewhere).

## Hard rules (do not work around these)
- NEVER train, calibrate, tune thresholds, or choose models on val/test data except as designed:
  tune on VAL; touch TEST only with `--final`, and only when the user asks for the final run.
- NEVER edit `split.json` or delete `split.lock`, and never bypass `guard.py` / catch `LeakageError`.
  If a guard blocks something, stop and explain to the user. Don't make the error go away.
- Never pass `--allow-heldout-organ-meshes` unless the user explicitly says the organizers confirmed it.
- Don't slice `callus.ply` until the organizers confirm which specimen it is (it may be a val/test sample).
- Every synthetic dataset folder needs `synth_manifest.json` listing ALL real samples read
  (`calibration_samples`) and meshes used (`mesh_sources`). `render.py` writes it.
- Evaluate only against hand-drawn masks. All callus masks look hand-drawn (`mask_provenance.py`).
- Never write into the data folder. Never load whole leaf/root files (9 GB+); read crops via `data_io.read_region`.
- Compare training runs only at the same step budget (epochs × nimg_per_epoch / batch size).

## Workflow
**Headline metric = the team evalkit** (`team_eval.py`, strict: whole samples, native resolution,
every prediction counts). Report team val (callus 1 + 2) and our val (1, 2, 6, 10), at 3x, the team
two-pass (3x + 6x) and ds2 + ds3.
**Final model choice: rank on all 4 VAL samples (1, 2, 6, 10), seed-averaged; never from 1 + 2 alone**
(user, 2026-10-24 15:40; replaces the 15:20 "1 + 2 only" rule). Always report 1 + 2 and 6 + 10 too.
`evaluate.py` is lenient (ignores predictions outside the annotation); use it only for crop-level diagnostics.
Team recipe for new training: `make_crops.py --size 1536 --downsample 3 --min-coverage 0.2` (512 px
crops), `train.py --init cpsam_v2 --nimg-per-epoch 100 --seed N`, 30 epochs per stage; compare runs
at equal steps over ≥ 3 seeds.
inventory.py -> split.json (by SAMPLE) -> make_crops.py -> run_cellpose.py (baseline sweep on val)
-> evaluate.py -> train.py -> run_cellpose.py -> evaluate.py -> compare.py
- Synthetic: mesh_slice.py (sized to real TRAIN cells) -> render.py (+ `--naive` ablation) ->
  plot_synth.py (look first) -> train.py `--synth-share`.
- Small cells: run the model on ds2 and ds3 crops and merge with multiscale.py.
- Always report size-binned results (small/medium/large), not just overall AP@0.5.
- Log every run via evaluate.py (`results.csv`). Treat `compare.py` as the judge of "better";
  run-to-run noise between identical trainings is about ±0.01 AP@0.5.
- Watch the Cellpose defaults that hurt giant cells: `min_train_masks` (train) and `max_size_fraction` (eval).
- Record each experiment in `EXPERIMENT_LOG.md` (why, what, result) and copy it to Hazel.

- cpdino needs the `dinov3` package, which is not installed (`cellpose/vit.py` hides the import
  error); ask before installing it (HANDOFF.md section 3). bsize can only change for cpdino.

## Next things to try
See `HANDOFF.md` section 4 and `EXPERIMENT_LOG.md` section 10. Done 2026-10-24: two-stage vs real-only
(no gain), 30/60/100 epochs, niter, realism check, ensemble check (keep one model). Open: cpdino (needs
the user's go-ahead), renderer realism beyond stock-Cellpose AP, a 1-sample scaling curve, a model
trained at ds2, larger crops for the seeded recipe.
