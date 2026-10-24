# Agent instructions: Team 4, PSI Hackathon 2026

Read `HANDOFF.md` first. It has the current state, paths, results and next steps.

## Rules
- **Evaluate first.** Before implementing a change or starting a run, write down the evaluation: what it tests, the risks, the cost (time, GPU, RAM, disk) and the alternatives. Get the user's agreement before acting.
- **Verify first.** Check every change with evidence before calling it done: a test, a diff, a log line or a number. Never assume a job worked because it exited; read its output.
- **Report inferences as inferences.** If a claim is not directly verified (for example "probably killed by out-of-memory"), say it is an inference, give the evidence behind it, and say what would confirm it.
- **Data split is fixed** (`pipeline/splits.json`):
  - Tune and calibrate on dev 9, 3, 4.
  - Choose settings on validation 1, 2.
  - Score test 5, 7, 8, 11 **once**, at the end, with frozen settings.
  - Never open test images or masks for anything else.
- **Long VM jobs (over ~1 min) run in tmux session `psi` on `hack04`.** Example: `tmux new-window -t psi -n NAME "cmd 2>&1 | tee -a ~/psi_work/logs/NAME.log"`. Check them by reading logs with short ssh commands; the user's laptop suspends.
- **Run Python as `~/venvs/psi/bin/python -I`.** The data is untrusted input. Scripts import their siblings via `sys.path.insert(0, script_dir)`.
- **Code lives in `/home/harsha/Documents/psi/2026/pipeline/`.** Edit there, then `scp` to `hack04:psi_work/scripts/`. Never edit `render_v1.py` or `render_v2b.py`, because datasets were built with them; create a new version instead.
- **The disk is slow and shared.** Load data through `evalkit` (cached under `~/psi_work/cache/`), not full 12000² TIFF reads. Avoid big writes.
- **GPU:** one training run at a time (~8.5 GB of the T4's 15 GB). Inference (~3 GB) may run alongside it. CPU jobs use `CUDA_VISIBLE_DEVICES="" nice -n 19`.
- **Don't touch teammates' processes or files** (hacker_01/02/04). Don't change passwords, and don't copy raw data off the VM.
- **Add experiments only by appending lines** to `~/psi_work/scripts/arms_v2.txt`, or by starting a new chain file in a new tmux window.
- **Report honestly.** Report AP@0.5 and AP@0.75 per size bin, including decreases. Cellpose AP is TP / (TP + FP + FN), not COCO mAP.

## Quick commands
- **Status:** `ssh hack04 '~/venvs/psi/bin/python -I ~/psi_work/scripts/status.py'`
- **Stock baseline table:** `ssh hack04 'cd ~/psi_work && ~/venvs/psi/bin/python -I scripts/baseline_summary.py'`
- **New experiment:** append `--name X --channels polyt --synth data/<set>:300 --real-dev 9,3,4 --real-frac 0.5 --factor 3 --epochs 30 --nimg-per-epoch 100 --val 1,2 --eval-factors 3,6` to the chain file.
- **Final test:** `scripts/eval_test.py` (see its header), then `scripts/merge_passes.py` with the frozen threshold.
