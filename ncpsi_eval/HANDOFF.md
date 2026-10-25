# Handoff: PSI Hackathon work on Hazel (state at 2026-10-24 18:30 EDT, sprint note 19:40)

**03:20 STATE:** the "QUEUED FOR LATER" inference plan is DONE (`infer_new.py`, `infer_f1.py`; tables in
`review/tables/sprint_new_report.md`, summary in `review/RESULTS_ALL.md`): nothing beats Adit's multiscale + TTA beyond
noise (best N3 cross-scale split +0.001 mean); flow fusion -0.05; small cells are a model limit. Stop inference work.
**05:40 PRESENTATION PREP (user, 05:00):** `review/PRESENTATION_BRIEF.md` = everything for the slides (the user gives
it to Claude chat). Figures by `showcase_figs.py {models,leaf,synth}` -> Hazel `code/ncpsi_v2/figs/showcase/`, copied
to `review/figs/showcase/`. Adit's final model (`final_candidates/adit_v3`, Samarth's folder) + `_deps/dinov3` copied
to the hack04 VM `~/PSI_Hackathon/final_candidates/`; Samarth's PNG/PDF figures (runs/psi_samarth, ~110 MB) copied to
local `PSI_Hackathon/samarth/` and VM `~/PSI_Hackathon/samarth/` (his synthetic TIFF sets, ~6,000 files each, not copied).

**LEAF EXPERIMENT (user APPROVED 03:30: "go ahead with all the combos"; design in EXPERIMENT_LOG "LEAF EXPERIMENT"):**
the user explicitly approved reading leaf (the frozen split's test organ) and training on it in a 2-fold design. The
callus split, split.json and split.lock are unchanged; leaf training uses per-fold split files `splits_leaf/fold_<k>/
split.json` (own lock, passed with --split, guard still enforced). Every leaf scoring is logged in logs/test_access.log.
Leaf numbers are a separate experiment: they never feed the callus final-model rule. Callus TEST still untouched.
**04:40 LEAF RESULT** (`review/tables/leaf_report.md`, RESULTS_ALL "LEAF EXPERIMENT"): held-out leaf AP@0.5 stock 0.063,
callus only 0.210, + IM + SAM 0.215, callus + one leaf 0.444 ± 0.003, everything in one 0.432; callus cost of callus +
leaf -0.006 (VAL 1 + 2). Only lf_imsam_eq_s1's leaf score was still running (driver `leaf_arms.sh`, log
runs/ncpsi_v2/leaf_arms.log); rerun `python leaf_report.py` when it lands.

**02:40 STATE:** every job finished. Adit's inference on our checkpoints: VAL 1 + 2 0.441 -> 0.469 (e100_s2) and
0.458 -> 0.483 (e200_s1, +TTA); IM + SAM not replicated; final slides 1-12 in `review/figs/presentation/`, comparison
images in `.../comparisons/`, `review/RESULTS_ALL.md` has the team table (VAL 1 + 2 only), conclusions and
contributions. Final-model rule unchanged (user decides whether to switch to e200 + Adit inference). Holds: L40S
1542863 / 1542864 (2 h, started ~01:46), A30 1542865 / 1542866 and H100 1539999 still queued. TEST untouched.

**QUEUED FOR LATER (user, 2026-10-25 01:55): new inference techniques on the existing cpsam model, NO retraining.
Start only after the Adit-inference test (`infer_ms.py`, `runs_team/sprint_ms_report.md`) is reported and shows a good
improvement.** Plan, one experiment at a time, untouched baseline kept, every setting recorded:
1. Overlapping / shifted-grid inference: average aligned flows + cell probability before mask building.
2. Confidence-aware fusion of masks across resolutions (cell probability, flow consistency, cross-scale agreement).
3. Boundary-guided splitting of merged cells (DAPI/PolyT boundary evidence + Cellpose outputs).
4. Flow-field fusion across scales before dynamics, only if coordinate AND vector rescaling are implemented correctly.
5. PolyT-only model vs two-channel model: merge complementary detections (`real_only_polyt_ds3` exists).
Rules: inspect `team_eval.py` / `infer_ms.py` first and do not duplicate Adit's multiscale/TTA/CLAHE; reuse saved
outputs (runs_team/<tag>/preds, runs_ms) to save GPU; compare against the same checkpoint with unchanged inference;
report strict AP@0.5, AP@0.75, precision, recall by size, FP count, runtime; VAL 1+2 and VAL 1,2,6,10 separately; no
held-out training, no TEST; no endless tuning on VAL, no significance claims from single runs; priority = recover
small cells without hurting large-cell recall; deliver a ranked table + overlays (cells recovered, wrong splits, new
errors); stop low-value branches early and leave time to finalise the submission.

**22:40 SPRINT RESULT** (EXPERIMENT_LOG section 7 "SPRINT RESULT"; `review/RESULTS_ALL.md`): the 10% arm's
+0.010 did not replicate (mean -0.002 ± 0.010 over 3 seeds); 25% -0.004; synthetic does not replace a labelled
specimen (1 specimen + synthetic 0.439 vs 2 real 0.466); only callus 3 alone gains (+0.016 ± 0.007, 3/3 seeds).
Final model stays real-only 0.475 ± 0.003. Only the 2 failure-targeted seeds (H100 hold) are still running;
then rerun `sprint_report.py` and update RESULTS_ALL.md. H100 hold ends 00:20; second hold 1539999 queued.

**21:15 update:** the H100 hold has only 8 CPUs; `srun --overlap` steps got 1 CPU each, so 7 sprint arms in
the hold ran at ~15% of a core each with the GPU at 0% for 75 min. Those 7 were cancelled and resubmitted to
L40S/RTX/H200 (hold_slots/ filled with `sp-block-*` files so older drivers stay off the hold). `sprint_lib.sh`
now gives hold steps `--cpus-per-task=4`, max 2 at a time, slots in `hold_slots2/` (GPU at 93% with one arm).
Second H100 hold 1539999 queued (6 h, no start estimate). 10% seeds 1-2 relaunched by `sprint_prio.sh`.

**19:55 update:** user (19:45) approved cancelling the 500-epoch runs: `final_h100.sh` stopped and hold steps
1536616.0/.1 cancelled (hold kept, runs until ~00:20). The sprint now runs from ONE priority driver
`sprint_w3.sh` (tmux `psi-sp3`: one-specimen c3/c9/c4 x real/+25% v5 x 3 seeds first, then phase 3 C/B/H/D,
then two-specimen), plus `psi-sp-tgt2` (phase 5), `psi-sp-synth2` (realism/sheets), `psi-sp-len` (lenient
scores of old candidates), `psi-sp-fix` (3 relaunched arms). w1/w2 drivers are stopped. **Do not kill any
driver's processes**: killing a driver subshell killed its `srun` hold steps even under nohup (lost 3 arms at
19:50). Let drivers finish; to stop one, leave it and cancel queued jobs instead.

**19:40: SPRINT running ("make synthetic data useful", user brief at ~18:40).** Design, audit and renderer v5
in EXPERIMENT_LOG.md section 7 "Sprint". Drivers (tmux on login01; logs in `runs/ncpsi_v2/`):
| tmux | Script | What |
|---|---|---|
| `psi-sp1b` | `sprint_w1.sh` | phase 4 real-only, 6 subsets x 3 seeds; D (old v4 25%) s0; lenient eval of fr_real_e100 |
| `psi-sp-synth2` | `sprint_synth.sh` | per-subset mesh slices + 1,000 v5 images each (`synth/cal_<subset>`), hard set, stats, sheets, stock-Cellpose realism |
| `psi-sp2c` | `sprint_w2.sh` | phase 3 B/C/H + phase 4 +synthetic arms as sets appear; seeds 1-2 for the best mixture |
| `psi-sp-tgt` | `sprint_tgt.sh` | phase 5 LOSO failures -> `synth/tgt_c934` -> 3 seeds |
Each arm = one GPU job (`arm_job.sh`: train + team_eval 3x/two-pass + lenient eval), dispatched by
`sprint_lib.sh` over L40S / RTX 6000 Pro / H200 / A10 and up to 3 slots inside the H100 hold. Results:
`python sprint_report.py` -> `runs_team/sprint_report.md`, `figs/sprint/annotation_efficiency.png`. Local
`review/` is refreshed every 10 min by a WSL loop (`scratchpad/pull_loop.sh`). The 500-epoch runs were
cancelled at 19:50 on the user's instruction (see the 19:55 update above).
**Lessons today:** `pkill -f '<pattern>'` inside `ssh login01 "..."` matches (and kills) its own shell; kill
a driver's main bash by PID from a script file instead. `tmux kill-session` hangs up `srun` / `sbatch --wait`
children (steps and jobs die): never kill a driver's session; `sprint_lib.sh` now uses `nohup`. `touch` is
blocked on the login nodes (`: > file` works). short_gpu caps (L40S 8, H200 4, RTX 12) are shared by all partner
groups: expect QOSGrpGRES pending; A30 is ~1/9 of an L40S for fp32 training.

**18:30: `final.sh` is DONE** (all 16 models scored; tables in EXPERIMENT_LOG.md section 7, "FINAL RESULT").
Final model: real-only 100 ep on the 18-crop recipe, team two-pass, 0.475 ± 0.003 on VAL 1,2,6,10; the
two-stage (synthetic 100 → real 100) ties at 0.475 ± 0.002; at matched 200 ep, synthetic +0.004 to +0.006
over real-only (≈ 1 sd); longer real-only training overfits. Only `final_h100.sh` is still waiting (H100).
Sections 1-2 below describe the 17:50 state; where they differ, this note and the log win.

Read this first, then `EXPERIMENT_LOG.md` (every run, why, and its numbers; section 1 = status, section 7 =
results, newest subsections at the end of section 7), `CLAUDE.md` (rules) and `README.md` (scripts).
Local copy: `C:\Users\prath\Desktop\Programs\PSI_Hackathon\ncpsi_eval (1)\ncpsi_eval\`. Hazel copy (where
everything runs): `/gpfs_common/share01/nwiai/psi_hackathon/code/ncpsi_v2/`. In sync at 17:50.

## 1. Where things stand
- Goal: show that synthetic DAPI/PolyT images improve Cellpose-SAM on real callus. Judging Sunday
  2026-10-25 (rubric 11:30 am, presentation 1 pm).
- **Metric:** team evalkit via `team_eval.py` (unchanged `evalkit.py` from the `harsha` branch: strict,
  whole samples, native resolution, every prediction counts; reproduces the team's stock 0.150).
- **Final-model rule (user, 15:40):** rank on all 4 VAL samples (1, 2, 6, 10), seed-averaged; never decide
  from 1 + 2 alone; always also report 1 + 2 (the team's val, comparable to their numbers) and 6 + 10.
  TEST (callus 5, 7, 8, 11 + leaf) is sealed; Adit scored it once on the team side.
- **Best so far:** 18 × 1024 px crops at 3x (callus 9/3/4), init cpsam, DAPI + PolyT, real-only 100 epochs,
  team two-pass (3x + 6x), default cellprob/min_size: **0.475 ± 0.003 on VAL 1,2,6,10** (3 seeds,
  `fr_real_e100_s0-2`); on VAL 1 + 2: 0.440 two-pass / 0.446 ds2 + ds3. (Team's own best: two-stage 0.438
  seed 0, 0.450 two-pass, on 1 + 2.)
- **Headline findings (strict metric):**
  1. Real fine-tuning: stock 0.15-0.19 → ~0.44-0.48.
  2. Synthetic pretraining → real (two-stage): 0.01-0.02 below real-only at equal steps (3 seeds, cpsam_v2
     and cpsam, team crops). Synthetic mixed into real: within noise at 100 ep; at 200 ep +0.007 over
     real-only 200 ep (maybe regularisation) but not above real-only 100 ep. The 200-epoch two-stage on the
     18-crop recipe is still training.
  3. Synthetic alone beats stock (0.25 vs 0.17). Stock Cellpose finds our plant-aware fakes 3-4x easier
     than real images: the fakes are too clean (user: matching that AP alone is not enough).
  4. Longer real-only training overfits the 18 crops: 100 → 200 → 300 ep = 0.475 → 0.466 → 0.464.
  5. Ensemble of best real-only + best two-stage: mostly the same errors; union voting +0.002 → no ensemble.
  6. cellprob (-1..2) × native min_size (0-300 px) sweep: flat (±0.002); keep defaults. niter 1000: +0.007
     via the ds2 pass only, noise.
  7. Cells both models miss (919 of 2,321 on VAL 1 + 2): faint walls, brighter and flatter interiors,
     elongated, under haze/blur; 40% get no prediction, 27% are merged into a neighbour (small ones mostly
     merged). Contact sheets `figs/missed_cells/`. Use only qualitatively for the renderer (VAL data);
     measure numeric targets on TRAIN crops.
- Organizer representative (via the user): callus masks are hand-drawn (with tool support), the trusted GT;
  Cellpose-made masks are baseline material. Leaf mask provenance unknown.

## 2. What is running (tmux on **login01**; check with `ssh -n login01 tmux ls`)
| tmux | Script | State at 17:50 | Log |
|---|---|---|---|
| `psi-final` | `final.sh` | two-stage s0-s2 training on L40S (started 17:29, ~25 min each), then scoring; scoring of `fr_real_e200_s1` (L40S) and `fr_mix_e200_s0` (moved to A30) queued on GPU limits. Ends with `rank_val.py` tables and `final done` | `runs/ncpsi_v2/final.log` |
| `psi-final-h100` | `final_h100.sh` | waiting for H100 hold 1536616 (up to 8 h from 15:44), then real-only 500 ep seeds 0-1 inside it + scoring. User wants to keep the H100 even though longer training has hurt so far | `runs/ncpsi_v2/final_h100.log` |
| `psi-hold` | `jobs/pick_holds.sh` | waiting on H100 1536616 / A100 1536617 (`gpu` partition, 6 h); the first to start is kept, the other cancelled, id in `runs/hold/CURRENT` | `runs/hold/pick2.log` |

Older finished tmux sessions (`psi-best*`, `psi-dino`, `psi-ts`, `psi-real`, `psi-sweep-*`) can be ignored.
H100: no start estimate (Slurm shows N/A); ours is the only H100 job pending in `gpu`, all 4 H100 on gpu17
are busy (gpu16 is down; gpu_partners H100s are capped at 2 h).

**When `final.log` says `final done`:** read `runs_team/final_rank_val_1_2_6_10.md` and
`final_rank_val_1_2.md`; replace the partial tables in EXPERIMENT_LOG.md section 7 ("Final runs"); compare
at matched steps: real-only 200 ep vs synthetic 200 ep vs two-stage (100 + 100); confirm the final model
(rule above); update this file; copy both to Hazel. Same later for `final_h100.log` (`final_h100 done`).

Check state:
```bash
ssh hazel   # in WSL; the user approves Duo if the 8 h link expired (also needs the NCSU VPN)
grep -E 'scored|FAIL|done' /gpfs_common/share01/nwiai/psi_hackathon/runs/ncpsi_v2/final.log
squeue -u pjpate22 -o "%.9i %.22j %.9T %.8M %.9l %.18b %R"
cd /gpfs_common/share01/nwiai/psi_hackathon/code/ncpsi_v2 && ../../envs/psi/bin/python rank_val.py --group val_1_2_6_10
```

## 3. cpdino: still blocked (needs the user)
Cellpose 4.2.1.1 is the newest release and contains cpdino; the `dinov3` package (GitHub only) is missing,
and `cellpose/vit.py` hides the import error (`NameError: dinov3_vitl16`). Weights are cached
(`cache/cellpose/cpdino`, `cpdino-vitb`). Plan for a SEPARATE env (user's request): on the login node,
`$P/envs/psi/bin/python -m pip install --no-deps --target $P/envs/psi_dino git+https://github.com/facebookresearch/dinov3`
(TMPDIR/PIP_CACHE_DIR under `$P`), check its imports for missing deps, then the stock sweep (`dino.sh`
section A) with `PYTHONPATH=$P/envs/psi_dino` only for those jobs; `envs/psi` untouched. **The install was
blocked by Claude Code's permission check (14:25); get the user's explicit go-ahead first.**

## 4. Open items / next steps
1. Finish the final runs (section 2) and write them up.
2. Renderer realism, if another synthetic round is wanted: harder fakes in the ways the missed cells are
   hard (faint walls, bright filled elongated packed cells, haze/blur), numeric targets from TRAIN crops,
   realism judged by more than stock-Cellpose AP (intensity/texture/wall-contrast distributions vs TRAIN).
3. cpdino (section 3), waiting for the user.
4. ds2 + ds3 on the team's own two-stage checkpoint (on hack04/Brev, not Hazel): once copied,
   `team_eval.py --model <path> --channels polyt+dapi --samples 1,2,6,10 --tag <name>`.
5. Push docs to GitHub branch `pratham` (section 6): not done; the local folder is not a git checkout.
6. Not started: 1-2-sample scaling curve ± synthetic, a model trained at ds2 for small cells.
7. Final TEST run only when the user asks: once, `--final`, settings frozen on VAL.

## 5. How to operate (lessons)
- Run Hazel commands from Windows as script files: write `scratchpad/x.sh`, then
  `wsl -d Ubuntu -- bash /mnt/c/.../x.sh` (PowerShell mangles quotes; Git Bash can't reach the WSL ssh
  master). Inside, `ssh hazel bash -l -s <<'R' ... R` (`-l` puts Slurm on PATH); wrap in `timeout`.
- **Nested `ssh` inside such a heredoc must be `ssh -n`**, or it swallows the rest of the script.
- Background watchers: `grep -c` exits 1 on zero matches; append `|| true` or it looks like an ssh failure.
- The link (8 h ControlMaster) also drops when the VPN drops ("No route to host"): ask the user to
  reconnect the VPN and run `ssh hazel`. Jobs on Hazel are unaffected.
- GPU limits (`short_gpu`, gpu_partners, 2 h): L40S 8 for the whole QOS group (`QOSGrpGRES`), A10 4/user,
  H200 2/user, RTX 6000 Pro 8/user; A30 group 4 in `gpu`. The gpu_partners A100 node refuses our account.
  Pending jobs can be moved in place: `scontrol update JobId=<id> TresPerNode=gres/gpu:a10:1` (add
  `Partition=gpu QOS=gpu` for A30); the `sbatch --wait` drivers keep tracking them.
- Stopping a driver script: kill only its bash (exact cmdline), never the `sbatch --wait` waiters.
- Work inside a hold: `srun --jobid=<hold> --overlap bash $P/jobs/in_hold.sh python ...`.
- `train.py --save-every N` keeps `<name>_epoch_XXXX` checkpoints (1.2 GB each); requeued jobs restart
  from scratch. Set `TMPDIR=$P/tmp`; work only in `psi_hackathon`; never write into `data/`.
- Don't keep piles of idle holds (user cancelled 10 of 12 extra holds at 14:34).

## 6. User preferences
- Documents as Markdown files in the repo, not Claude artifacts/docs.
- Git: `https://github.com/samarthdshah/PSI26-Hackathon.git`, branch `pratham`, author
  `Pratham <pratham2879@gmail.com>` per commit (`git -c user.name=...`), **no Claude co-author line**.
  Public repo: never push NWI material (`hazel.md`, `HAZEL_ASCEND_SETUP.md`, `HAZEL_HANDOFF.md`, `psi_relay.py`).
- Build our own synthetic data; don't train on Harsha's synthetic sets.
- Never touch TEST. Matched compute (equal steps), ≥ 3 seeds, size bins, AP@0.5 and AP@0.75; say when
  something is within noise; fix decision rules before looking at results.
- Reserve GPUs when asked (prefers H100 / L40S / RTX 6000 Pro / A100); keep the H100 hold. Billing doesn't matter.
- Keep answers short and plain; update `EXPERIMENT_LOG.md` (local + Hazel) after every result.
