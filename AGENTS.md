# Agent instructions: Team 4, PSI Hackathon 2026

Read `HANDOFF.md` first (current state, paths, results, next steps), then the top of `NOTES.md` (latest events and decisions).

## Rules
- **Evaluate first.** Before implementing a change or starting a run, write down the evaluation: what it tests, the risks, the cost (time, GPU, RAM, disk) and the alternatives. Get the user's agreement before acting.
- **Verify first.** Check every change with evidence before calling it done: a test, a diff, a log line or a number. Never assume a job worked because it exited; read its output.
- **Report inferences as inferences.** If a claim is not directly verified (for example "probably killed by out-of-memory"), say it is an inference, give the evidence behind it, and say what would confirm it.
- **Keep `NOTES.md` updated as you go:** a Timeline line for each event or result (newest first), Decisions with the reason, and the Right now / Next up sections. Update `HANDOFF.md` when the state or plan changes substantially.
- **RAM first (15 GB, no swap; teammates hold ~5 GB).** Run `free -m` before starting anything on the VM. **Start nothing, not even a short Python test, while free RAM is under ~2 GB.** Running out froze the VM for ~45 min on Fri 11:30 pm and killed four runs.
- **A finished run is not a successful run.** The running chain prints `END exit=0` even for killed runs. Confirm with `summary.json` and `grep -a Killed ~/psi_work/logs/q_train.log`.
- **Data split is fixed** (`pipeline/splits.json`):
  - Tune and calibrate on dev 9, 3, 4 (spares 6, 10 may also be used for calibration statistics and training).
  - Choose settings on validation 1, 2.
  - Score test 5, 7, 8, 11 **once**, at the end, with frozen settings.
  - Never open test images or masks for anything else.
- **Long VM jobs (over ~1 min) run in tmux session `psi` on `hack04`.** Example: `tmux new-window -t psi -n NAME "cmd 2>&1 | tee -a ~/psi_work/logs/NAME.log"`. Check them by reading logs with short ssh commands; the user's laptop suspends.
- **Run Python as `~/venvs/psi/bin/python -I`.** The data is untrusted input. Scripts import their siblings via `sys.path.insert(0, script_dir)`.
- **Code lives in `/home/harsha/Documents/psi/2026/pipeline/`.** Edit there, then deploy by replacement: `scp` to a temporary name in `hack04:psi_work/scripts/`, then `mv` it over the old file (never overwrite a script bash is running). Never edit `render_v1.py` or `render_v2b.py`, because datasets were built with them; create a new version instead.
- **GitHub:** the repo `samarthdshah/PSI26-Hackathon` is **public**; push only to branch `harsha`, and only when the user asks. Never commit `Smart Hackathon VM Guide.md` (VM password), organizer notebooks or docs, or figures showing real callus images or masks (`.gitignore` covers the known ones; check new figures).
- **The disk is slow and shared.** Load data through `evalkit` (cached under `~/psi_work/cache/`), not full 12000² TIFF reads. Avoid big writes.
- **GPU:** one training run at a time (~8.5 GB of the T4's 15 GB). Inference (~3 GB) may run alongside it. CPU jobs use `CUDA_VISIBLE_DEVICES="" nice -n 19`.
- **Don't touch teammates' processes or files** (hacker_01/02/04). Don't change passwords, and don't copy raw data off the VM.
- **Add experiments only by appending lines** to `~/psi_work/scripts/arms_v2.txt`, or by starting a new chain file in a new tmux window.
- **Report honestly.** Report AP@0.5 and AP@0.75 per size bin, including decreases. Cellpose AP is TP / (TP + FP + FN), not COCO mAP.

## Brev A100: second GPU machine (from Sat Oct 24, ~10:45 am)
- **Instance `rolling-emerald-constrictor`:** Brev A100-SXM4 40 GB, 10 CPUs, 112 GB RAM, ~80 GB free disk, user `shadeform`.
  Access with `ssh rolling-emerald-constrictor`; the host entry lives in `~/.brev/ssh_config`. If it is missing, run `brev login`
  (Harsha finishes the browser sign-in), then `brev refresh`.
- **Harsha's standing instruction: never let it go idle.** He had 37 usage hours left at 10:50 am Sat and wants them used.
  Keep every lane's queue filled, and append runs before a lane runs dry.
- **The layout mirrors the VM**, so `run_chain.sh` and `train_arms.py` run unchanged:
  - `~/psi_work/{scripts,cache,data,runs,logs}`.
  - `~/venvs/psi`: Python 3.12, torch 2.11 cu128, Cellpose 4.2.1.1 (set up by `pipeline/brev_setup.sh`).
  - Generator work lives in `~/localwork/` (`real_dev/`, `gen_runs/`).
- **Data allowed there:** Harsha confirmed at 10:33 am that the organizers permit it. Only the real 3x caches of DEV 9, 3, 4,
  spares 6, 10 and validation 1, 2. **Never copy test samples (5, 7, 8, 11) to Brev; the final test runs on the VM only.**
- **Long jobs run in tmux session `psi` on Brev.** Logs go to `~/psi_work/logs/`.
  - Training lanes are `run_chain.sh` over `scripts/arms_brev_*.txt` (append only, as on the VM).
  - **Never start Brev training outside the coordinated lanes.** If a separate chain is necessary, use
    `scripts/run_chain_gpuwait.sh`, which checks both running training processes and free GPU memory twice before launch.
    Checking free GPU memory once misses jobs that are still loading data. A fifth concurrent run caused three lane-D
    runs to fail with GPU out-of-memory errors at 2:24 pm Sat.
  - Brev arms get names distinct from VM arms (e.g. `real_only_both_brev` re-runs a VM arm).
- **Capacity:** at most four Cellpose training runs (~8.8 GB each) fit in 40 GB. Reserve at least 12 GB free before
  starting another; the GPU-aware queue handles this. RAM is not a constraint.
- **Results** are in `runs/<name>/summary.json` on Brev. Copy them back and log each one in NOTES.md, as for the VM.
- **Don't stop or delete the instance** without Harsha (his credits).

## Quick commands
- **Lightweight check (safe at any RAM level):** `ssh hack04 'free -m; pgrep -af "[t]rain_arms" | cut -c1-120; grep -a -E "START|END|Killed|VAL" ~/psi_work/logs/q_train.log | tail -6'`
- **Status (needs > 2 GB free RAM):** `ssh hack04 '~/venvs/psi/bin/python -I ~/psi_work/scripts/status.py'`
- **Stock baseline table:** `ssh hack04 'cd ~/psi_work && ~/venvs/psi/bin/python -I scripts/baseline_summary.py'`
- **New experiment:** append `--name X --channels polyt --synth data/<set>:300 --real-dev 9,3,4 --real-frac 0.5 --factor 3 --epochs 30 --nimg-per-epoch 100 --val 1,2 --eval-factors 3,6` to the chain file.
- **Final test:** `scripts/eval_test.py` (see its header), then `scripts/merge_passes.py` with the frozen threshold.
