# PSI Hackathon: team setup guide (hack04 VM + Hazel)

How to get onto our two machines and use the shared setup. Written for team members who have
(or are getting) Hazel access. Last updated 2026-10-24.

| | **hack04 VM** | **Hazel (NC State HPC)** |
|---|---|---|
| What | Organizer-provided AWS VM, shared by the team | NC State cluster, our project folder in the `nwiai` allocation |
| Hardware | 1× NVIDIA T4 (16 GB), 4 vCPUs, 15 GB RAM, no swap | Pick per job: L40S, A100, H100, H200, RTX PRO 6000, A30, A10…; nodes have 64 cores / ~500 GB RAM |
| Good for | Quick interactive work, team-wide access | Heavy runs: training, large-scale synthetic data, full-size images |
| Login | `hacker_0N` + password or SSH key | NCSU Unity ID + password + **Duo** (and NCSU VPN off campus) |
| Data | `~/hackathon-data` (organizer copy, 113 GB) | `/gpfs_common/share01/nwiai/psi_hackathon/data/hackathon-data` (full mirror) |

---

## 1. hack04 VM

### 1.1 Connect

```bash
ssh hacker_0N@hack04.cals.ncsu.edu        # your own number: hacker_01 … hacker_04
```

> ⚠️ The host is **`hack04.cals.ncsu.edu`**. `cals.ncsu.edu` is a different college server and
> your hackathon password will not work there.

**Stop typing the password: install your SSH key once.** Easiest is from a shell *on the VM*
(e.g. a VS Code Remote-SSH terminal; the prompt reads `hacker_0N@ip-172-31-94-244`):

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo '<paste the contents of your laptop's ~/.ssh/id_ed25519.pub>' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys && chmod go-w ~
```

Or from your laptop. Use the line for **your** shell; each one only works in that shell:

```powershell
# PowerShell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh hacker_0N@hack04.cals.ncsu.edu "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```
```bat
:: Command Prompt (prompt looks like C:\...>)
type %USERPROFILE%\.ssh\id_ed25519.pub | ssh hacker_0N@hack04.cals.ncsu.edu "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```
```bash
# WSL / macOS / Linux
ssh-copy-id hacker_0N@hack04.cals.ncsu.edu
```

No key yet? `ssh-keygen -t ed25519` creates one.

Optional `~/.ssh/config` entry, so `ssh hack04` is enough:

```
Host hack04
    HostName hack04.cals.ncsu.edu
    User hacker_0N
    ServerAliveInterval 60
```

> ⚠️ If your config has a broad wildcard such as `Host c*` (common for NCSU ARC nodes), it also
> matches `cals.ncsu.edu` hosts and silently reroutes them. Narrow it, e.g. `Host c? c??`.

### 1.2 VS Code on the VM

1. Install the **Remote - SSH** extension.
2. `Ctrl+Shift+P` → **Remote-SSH: Connect Current Window to Host…** → `hack04.cals.ncsu.edu`
   ("Connect to Host…" opens a *new* window instead).
3. **File → Open Folder** → `/home/hacker_0N`.
4. Accept VS Code's offer to install the Python and Jupyter extensions **on the remote**.
5. To leave: bottom-left `><` button → **Close Remote Connection**.

### 1.3 Python environment on the VM

- `/opt/cellpose` (shared, read-only) has **Cellpose 4.2.1.1, torch 2.11 + CUDA 12.8**, numpy,
  scipy, tifffile. It is missing scikit-image, trimesh, shapely, matplotlib, pandas and Jupyter.
- Make your own env that **reuses** `/opt/cellpose` (no 3 GB torch download), about 450 MB:

```bash
/usr/bin/python3 -m venv ~/venv
echo /opt/cellpose/lib/python3.12/site-packages > ~/venv/lib/python3.12/site-packages/opt_cellpose.pth
~/venv/bin/pip install --upgrade pip
~/venv/bin/pip install scikit-image trimesh shapely matplotlib pandas ipykernel jupyter
~/venv/bin/python -m ipykernel install --user --name plantseg --display-name "Python (plantseg)"
```

In a notebook pick the **Python (plantseg)** kernel. (`--system-site-packages` does *not* work
here: it would link to the system Python, not to `/opt/cellpose`.)

If VS Code created a `.venv` in your folder and you're on that kernel instead, add the same `.pth`
line to it and pip-install the same list into it, then **restart the kernel**.

### 1.4 Data on the VM

`~/hackathon-data` → `/srv/hackathon-data` (read-only). The README there describes the 6 organs
(callus, im, leaf, nodule, root, sam), the `3d/ data/ images/ masks/` layout and the naming
convention. Masks are a mix of manual and Cellpose output; check before using one as ground truth.

> **First read of any file is slow** (~4 MB/s; the AWS disk fetches blocks on first touch). The
> whole dataset has since been read once, so it should now be fast for everyone.

### 1.5 Sharing the VM politely

One T4 and 15 GB RAM (no swap) for four people:

- **One GPU job at a time.** Check `nvidia-smi` first; say so in the team chat.
- **Don't load several full 12k×12k images at once.** Float copies multiply memory, and when it
  runs out processes get killed. Leaf images are 8–9 GB each; read them in tiles (`tifffile.memmap`).
- Check load with `free -h` and `nvidia-smi`. Run long jobs in `tmux` so they survive disconnects.

---

## 2. Hazel

### 2.1 Before you start (one-time)

| Need | How |
|---|---|
| NCSU Unity ID with **Duo** | NCSU account |
| **NCSU VPN** when off campus | Cisco Secure Client |
| Membership of the **`nwiai`** Unix group | Ask Pratham (project admin) to add your Unity ID. Then check with `id` on Hazel; the groups list must include `nwiai`. Without it you cannot even read our folder. |
| (Windows) **WSL Ubuntu** | `wsl --install -d Ubuntu`. Needed for the notebook launcher and for one-Duo-per-8-hours SSH. |

> **SSH keys do not skip Duo on Hazel.** It only offers password + Duo (`keyboard-interactive`).
> The way to avoid repeated prompts is one multiplexed connection (2.2).

### 2.2 Connect (and only Duo once every 8 hours)

Plain:

```bash
ssh <unityID>@login.hpc.ncsu.edu         # password, then approve the Duo push
```

**Recommended (WSL / macOS / Linux): a multiplexed `hazel` alias.** Log in once and every
`ssh`/`scp`/`rsync` for the next 8 hours reuses that connection with no prompt. Add this to
`~/.ssh/config` **inside WSL** (Windows' own OpenSSH can't multiplex):

```
Host hazel
  HostName login.hpc.ncsu.edu
  User <unityID>
  ControlMaster auto
  ControlPath ~/.ssh/cm-%r@%h-%p
  ControlPersist 8h
  ServerAliveInterval 30
  ServerAliveCountMax 4
```

```bash
ssh hazel            # once: password + Duo; then `exit`, the link stays up 8 h
ssh -O check hazel   # "Master running" = warm; otherwise run `ssh hazel` again
```

If WSL can't reach Hazel over the VPN (ssh hangs with no output), set
`networkingMode=mirrored` under `[wsl2]` in `C:\Users\<you>\.wslconfig`, then run `wsl --shutdown`.

### 2.3 Our folder

Everything for the hackathon lives in **one place**. Don't create files elsewhere in the `nwiai`
share, and don't touch other folders there (`pjpate22/` is the NWI project).

```
/gpfs_common/share01/nwiai/psi_hackathon/
├── README.md, TEAM_SETUP_GUIDE.md, HACKATHON_SERVER_FINDINGS.md, NCPSI_Hackathon_Team_Playbook.pdf
├── data/hackathon-data/     full mirror of the organizer data (121 GB, 451 files). READ-ONLY by convention
├── data/sync_*.sh, psync.sh how the mirror was made; data/.sync/ has file lists + MD5s
├── envs/psi/                Python env (same package versions as hack04), envs/psi.tar = packed copy for jobs
├── jobs/                    Slurm scripts (job_env.sh, gpu_smoke.sbatch, notebook.sbatch, md5…)
├── notebooks/               PSI_Hackathon_Combined.ipynb (starter notebooks 01–03 in one)
├── code/                    our code
├── runs/                    outputs, checkpoints (runs/notebook/ = notebook job logs)
├── logs/                    job logs
├── cache/                   pip / conda / Cellpose-model caches (cpsam weights already downloaded)
└── tmp/                     temp files for login-node work
```

**Who can write where** (per-user ACLs; check with `getfacl <dir>`):

| | `pjpate22` (owner) | `sdshah5` | other `nwiai` members |
|---|---|---|---|
| top level, `code/ runs/ logs/ notebooks/ jobs/ tmp/ cache/` | read/write | **read/write** (new files inherit this both ways) | read-only |
| `data/` (verified mirror), `envs/` (shared env) | read/write | read-only | read-only |

Notebook token files in `runs/notebook/` are stripped of ACLs and kept owner-only on purpose.
To give another `nwiai` member the same access, the admin runs:

```bash
P=/gpfs_common/share01/nwiai/psi_hackathon; U=<unityID>
setfacl -m u:$U:rwx $P
for d in code runs logs notebooks jobs tmp cache; do
  setfacl -R -m u:$U:rwX $P/$d
  find $P/$d -type d -exec setfacl -m d:u:$U:rwX {} +
done
```

Always use the full `/gpfs_common/share01/nwiai/...` path. The short `/share/nwiai` link works
on login nodes but **not** on compute nodes, so jobs die minutes after starting.

### 2.4 House rules (these bite quietly)

1. **Login nodes are for editing, file management and submitting jobs only.** Don't run Python
   analysis or notebooks there. Your session there is limited to 1 CPU core anyway.
2. **Never `ssh` to a compute node**, not even your own job's. Use `srun --jobid=<id> --overlap --pty bash`.
3. **Every GPU job states** `--account=nwiai_gpu`, a matching partition/QOS pair, `--time`, and a
   typed GPU (`--gres=gpu:<type>:1`). Without `--time` you get 1 hour.
4. **GPU jobs can be preempted** (requeued); make long jobs resumable (save checkpoints).
5. **`TMPDIR` trap:** the account's `~/.bashrc` may point `TMPDIR` into another project's folder.
   Our scripts override it (`jobs/job_env.sh` uses the node's local disk; login-node scripts use
   `psi_hackathon/tmp`). Do the same in your own scripts: `export TMPDIR=/gpfs_common/share01/nwiai/psi_hackathon/tmp`.
6. **The share is purged after 30 days without access.** Keep code in git, not only here.
7. **The folder is readable by every `nwiai` member.** Never put passwords, tokens or private keys in it.

### 2.5 Picking a GPU

| Partition | QOS | Max time | GPUs there |
|---|---|---|---|
| `gpu_partners` | `short_gpu` | **2 h** | l40s (48 GB), a100 (80 GB), h100 (80 GB), h200 (141 GB), rtx_6000_pro (96 GB), a10 (24 GB) |
| `gpu` | `gpu` | **3 days** | a100, h100, l40 (48 GB), a30 (24 GB), rtx_2080 (8 GB) |

What's free right now:

```bash
sinfo -p gpu,gpu_partners -N -O "Partition:14,NodeList:8,Gres:32,GresUsed:40,StateLong:10"
```

Rules of thumb for our workloads: Cellpose inference and fine-tuning fit in 24 GB, so **a30/a10**
are fine for most things; **l40s/a100** for faster training or big batches; h100/h200 only if you
really need them. P100 and GTX 1080 are too old for our torch build.

### 2.6 Running a batch job

Minimal GPU job (save in `jobs/`, submit from the project folder):

```bash
#!/bin/bash
#SBATCH --job-name=psi_myrun
#SBATCH --account=nwiai_gpu
#SBATCH --partition=gpu_partners      # or: gpu
#SBATCH --qos=short_gpu               # or: gpu   (must match the partition)
#SBATCH --gres=gpu:a100:1             # pick the type
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/logs/%x_%j.out
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
source $P/jobs/job_env.sh             # unpacks the env to local disk, sets $PY, TMPDIR, Cellpose model path
$PY $P/code/my_script.py
```

```bash
cd /gpfs_common/share01/nwiai/psi_hackathon
sbatch jobs/my_job.sbatch                       # submit; prints the job ID
squeue -u $USER                                 # your queued/running jobs
squeue -u $USER --start                         # estimated start time
sacct -j <jobid> -X -o JobID,State,Elapsed,NodeList
tail -f logs/psi_myrun_<jobid>.out              # follow the log
scancel <jobid>                                 # stop it
```

GPU type can also be chosen at submit time, overriding the script:

```bash
sbatch --partition=gpu --qos=gpu --gres=gpu:l40:1 --time=12:00:00 jobs/my_job.sbatch
```

**Sanity check of the whole stack** (about 2 min; prints import time, image load time and a
Cellpose run on a 2048² crop):

```bash
sbatch --partition=gpu_partners --qos=short_gpu --gres=gpu:a10:1 jobs/gpu_smoke.sbatch
```

Why `job_env.sh`: importing torch/Cellpose straight from the shared filesystem took **69 s**
(thousands of small files). The job unpacks `envs/psi.tar` to the node's local NVMe instead.

### 2.7 Notebooks on a Hazel GPU (VS Code or browser)

Jupyter runs **inside a GPU job**; a relay carries it to `localhost` on your laptop through
`srun --overlap`, which needs no ssh to compute nodes and has nothing listening on the login node.
Jupyter itself listens only on the node's loopback and needs a per-job token.

One-time: copy the two launcher files to your laptop (WSL):

```bash
mkdir -p ~/psi && scp hazel:/gpfs_common/share01/nwiai/psi_hackathon/jobs/{notebook.sh,psi_relay.py} ~/psi/
```

Every time:

```bash
ssh -O check hazel || ssh hazel           # warm link (password + Duo if cold)
bash ~/psi/notebook.sh                    # shows free GPUs and asks which one, hours, CPUs, RAM
```

It prints something like:

```
GPUs on Hazel right now (account nwiai_gpu):
  #   GPU           mem    partition      max time  free/total
  1   a100          80GB   gpu            72h       3/4
  ...
  10  l40s          48GB   gpu_partners   2h        18/52
Pick a GPU [1-11]:
```

then submits the job, waits, and prints:

```
  Browser:  http://localhost:8890/lab?token=…
  VS Code:  open a .ipynb -> Select Kernel -> Existing Jupyter Server -> paste
            http://localhost:8890/?token=…
            then pick "Python 3 (ipykernel)"
```

- In VS Code use the **Python 3 (ipykernel)** kernel. That's the job's env on fast local disk.
- **Keep the launcher window open** while you work. **Ctrl+C** closes the relay and asks whether
  to cancel the job. Say yes when you're done so the GPU is freed.
- Lost the window? `bash ~/psi/notebook.sh attach` reconnects to your running notebook job.
- Non-interactive: `bash ~/psi/notebook.sh a100 gpu 4` (GPU type, partition, hours).
- Port 8890 busy? `LOCAL_PORT=8891 bash ~/psi/notebook.sh`.
- The job ends at its time limit (2 h max on `gpu_partners`). Save your work.

### 2.8 VS Code on Hazel (editing, terminal, job submission)

`Ctrl+Shift+P` → **Remote-SSH: Connect Current Window to Host…** → `login.hpc.ncsu.edu`
(user = your Unity ID). VS Code asks for your password and the Duo push; keep
`"remote.SSH.showLoginTerminal": true` in your VS Code settings so the Duo prompt is visible.
Then **File → Open Folder** → `/gpfs_common/share01/nwiai/psi_hackathon`.

- This runs VS Code's server on the **login node**: fine for editing, browsing, the terminal,
  `sbatch` and reading logs. **Not** for running notebooks (use 2.7).
- Each VS Code connection needs its own Duo approval (Windows OpenSSH can't reuse the WSL link).
- Home is limited to 15 GB / 10,000 files and VS Code's server installs there; that's fine, but
  don't put data or envs in home.
- If it feels slow, disable heavy extensions remotely (e.g. set `"python.languageServer": "None"`).

### 2.9 The data mirror

- `data/hackathon-data/` is a full copy of hack04's `/srv/hackathon-data` (451 files, 120.9 GB),
  copied with resumable parallel `rsync` and **checked file-by-file with MD5** against hack04
  (lists in `data/.sync/md5_hack04.txt` and `md5_hazel.txt`; `jobs/compare_md5.sh` re-runs the check).
- Treat it as **read-only**. Write outputs to `runs/` or `code/`.
- Same layout and README as on the VM, so code written on one machine runs on the other: the
  combined notebook's first cell finds the data on either.

### 2.10 The experiment kit, results and GPU holds

- **Kit + results:** `code/ncpsi_v2/` (split v2, crops, predictions, models, `results.csv`).
  Read `EXPERIMENT_LOG.md` (also linked from the project root) for every run, why it was done and
  its numbers; `README.md` and `CLAUDE.md` in the same folder explain the scripts and the rules.
- **Split v1** (`code/ncpsi_eval/`) is frozen and kept as a record. Don't edit any `split.json` or
  delete a `split.lock`.
- **Quick GPU job (≤ 2 h, starts in about a minute):**
  ```bash
  cd /gpfs_common/share01/nwiai/psi_hackathon/code/ncpsi_v2
  sbatch -p gpu_partners --qos=short_gpu --gres=gpu:l40s:1 --time=01:55:00 hazel_job.sh python <script> ...
  ```
- **Holding a GPU for hours** (the `gpu` partition; A30, H100 or A100):
  ```bash
  sbatch --gres=gpu:h100:1 --time=06:00:00 --cpus-per-task=8 --mem=64G jobs/gpu_hold.sbatch
  srun --jobid=<JOBID> --overlap bash jobs/in_hold.sh python <script> ...   # run work inside it
  scancel <JOBID>                                                            # release it when done
  ```
  The hold unpacks the env once; `in_hold.sh` reuses it, so each step starts in seconds. Several steps
  can share the GPU, but each gets slower (three trainings together took ~60 min vs ~18 min alone).
- **Long runs in tmux** on the login node, so a dropped connection loses nothing. tmux sessions live
  on one login node: note `hostname` and `ssh login0N` back to it before `tmux attach`.
- **CPU work** (crops, rendering, slicing): `sbatch --account=nwiai_cpu -p compute --qos=normal -c 8 ...`.

---

## 3. Which machine for what

| Task | Where |
|---|---|
| Quick look at data, small experiments, team pairing | hack04 |
| Debugging a script before a long run | hack04 (or a 30-min `gpu_partners` job) |
| Generating thousands of synthetic image/mask pairs | Hazel batch job (64-core nodes) |
| Cellpose fine-tuning, multi-hour training | Hazel, `gpu` partition (up to 3 days) |
| Evaluation on full 12k×12k images | Hazel (plenty of RAM) |
| Interactive notebook on a big GPU | Hazel via `notebook.sh` (2.7) |

## 4. Troubleshooting

| Symptom | Fix |
|---|---|
| `Permission denied (publickey,password)` on hack04 | Key not installed yet: log in with the password and add it (1.1) |
| `Too many authentication failures` on hack04 | Wrong host (`cals.ncsu.edu` vs `hack04.cals.ncsu.edu`) or wrong password; don't retry in a loop |
| `import numpy` fails in a VM notebook | Wrong kernel: pick **Python (plantseg)**, or fix the `.venv` (1.3), then restart the kernel |
| `ssh hazel` hangs silently (WSL) | VPN off, or WSL networking: `.wslconfig` mirrored + `wsl --shutdown` |
| Every `ssh hazel` asks for Duo | Link expired (8 h) or you're in PowerShell, not WSL: `ssh hazel` once in WSL |
| `Permission denied` on `psi_hackathon` | You're not in the `nwiai` group yet (`id`), or the folder isn't group-writable; ask Pratham |
| Job dies with `No such file or directory` under `/share/...` | Use `/gpfs_common/share01/nwiai/...` paths in jobs |
| `Invalid account or account/partition combination` / `Invalid qos` | Use `--account=nwiai_gpu` for GPU jobs; QOS must match partition (`gpu_partners`↔`short_gpu`, `gpu`↔`gpu`, `compute`↔`normal`) |
| `torchvision::nms does not exist` | Mismatched torchvision; the env pins `torchvision==0.26.0+cu128`. Don't `pip install` into `envs/psi` without telling the team |
| Notebook launcher: `The hazel link is cold` | `ssh hazel` (password + Duo) in WSL, then rerun |
| Email "Unauthorized direct SSH to compute node" | Something ran `ssh <node>`. Stop it; use `srun --jobid=<id> --overlap` |
| `srun: interactive jobs must request QOS 'short'` | New allocations from a login node need `--qos=short`; use `sbatch` for anything longer (`srun --jobid --overlap` into an existing job is fine) |
| GPU job pending with `QOSGrpGRES` | That GPU type's shared limit is used up across the cluster; pick another type or wait |
| `tmux: no server running` / session missing | You're on a different login node: `ssh login01` (or `login02`) and attach there |
| Cellpose tries to download weights and fails | Compute nodes have no internet; `cpsam` and `cpsam_v2` are in `cache/cellpose` (`CELLPOSE_LOCAL_MODELS_PATH`, set by the job scripts) |

## 5. Contacts

- **Hazel access / `nwiai` group / this folder:** Pratham (project admin)
- **Hazel itself:** NC State HPC, <https://hpc.ncsu.edu>
- **hack04 VM and data questions:** hackathon organizers
