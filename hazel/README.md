# Hazel job scripts

Deployed on Hazel to `/gpfs_common/share01/nwiai/psi_hackathon/jobs/`. Usage: `docs/TEAM_SETUP_GUIDE.md`, section 2.

| Script | What it does |
|---|---|
| `pack_env.sh` | Packs the conda env into `envs/psi.tar` |
| `job_env.sh` | Sourced by jobs: unpacks the env to node-local disk (imports in ~3 s instead of ~70 s) |
| `gpu_smoke.sbatch` | GPU check: imports, a 12k image load, Cellpose on a 2048² crop |
| `gpu_hold.sbatch` | Holds a GPU for hours; work runs inside it via `in_hold.sh` |
| `in_hold.sh` | Runs one command inside a held job, reusing its unpacked env |
| `pick_hold.sh` | Waits for the first of two hold jobs to start and cancels the other |
| `notebook.sbatch`, `notebook.sh` | JupyterLab on a chosen GPU, reached from a laptop |
| `md5_hazel.sbatch`, `compare_md5.sh` | Checksum the data mirror against hack04 |

`notebook.sh` also needs a small port relay script (`psi_relay.py`) that is not in this repository;
ask Pratham for it.
