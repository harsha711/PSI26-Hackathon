# Hackathon server & data — findings

*Surveyed Oct 23, 2026 from the `hacker_04` account. Server details may change; recheck with the commands at the bottom.*

## TL;DR

- We get **one AWS `g4dn.xlarge`**: a single **NVIDIA T4 (16 GB)**, 4 vCPUs, 15 GB RAM, no swap. It is **shared by `hacker_01`–`hacker_04`**. The playbook budgeted for an H100; plan for something ~10–20× slower.
- A ready-made env at **`/opt/cellpose`** has **Cellpose 4.2.1.1 + torch 2.11 (CUDA 12.8)** and sees the GPU. It lacks scikit-image, trimesh, shapely, matplotlib, pandas and Jupyter, so the starter notebooks won't run in it as-is.
- The real dataset (`~/hackathon-data`, **113 GB**) is far bigger than the starter notebooks suggested: **6 organs, ~40 labelled samples, 3 stains (DAPI, PolyT, cellwall), many 3D meshes, transcript tables**, plus a bonus section-alignment task.
- `train_seg` in this Cellpose version **supports `min_train_masks`**, so the playbook's fix (`min_train_masks=1` for giant-cell crops) works.

## 1. Access

| | |
|---|---|
| Host | `hack04.cals.ncsu.edu` (resolves to AWS instance `ip-172-31-94-244`) |
| User | `hacker_0N` (one account per team member) |
| Auth | Password, or SSH key once added to `~/.ssh/authorized_keys` |

> ⚠️ `cals.ncsu.edu` (without `hack04.`) is a **different** college-wide server. The hackathon password does not work there, and repeated failures disconnect you.

**Set up key login (once, so tools and VS Code don't keep asking for a password).** From a shell *on the server* (e.g. a VS Code Remote-SSH terminal whose prompt reads `hacker_0N@ip-172-31-94-244`):

```bash
mkdir -p ~/.ssh && chmod 700 ~/.ssh
echo '<contents of your local ~/.ssh/id_ed25519.pub>' >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys && chmod go-w ~
```

Or from your laptop in **PowerShell** (not cmd — `$env:` only works in PowerShell):

```powershell
type $env:USERPROFILE\.ssh\id_ed25519.pub | ssh hacker_0N@hack04.cals.ncsu.edu "mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys"
```

Suggested `~/.ssh/config` entry:

```
Host hack04.cals.ncsu.edu
    HostName hack04.cals.ncsu.edu
    User hacker_0N
    ServerAliveInterval 60
    ServerAliveCountMax 3
```

> ⚠️ Watch out for broad wildcards like `Host c*` in your SSH config (common for NCSU ARC nodes). They also match `cals.ncsu.edu` and silently reroute the connection. Narrow them to e.g. `Host c? c??`.

**VS Code tip:** use *Remote-SSH: Connect **Current** Window to Host…* (or the → icon in Remote Explorer) to avoid opening a new window.

## 2. Compute

| Resource | Value | Implication |
|---|---|---|
| Instance | AWS `g4dn.xlarge`, Ubuntu 24.04.5, kernel 7.0 (aws) | Entry-level GPU box |
| GPU | 1× **Tesla T4, 15,360 MiB** · driver 580.178 · CUDA 13.0 driver · ~0.4 GB used by the remote desktop (DCV/Xorg) | Short fine-tunes on small crops; no big batch sizes. Mixed precision helps on a T4. |
| CPU | 4 vCPUs (Xeon Platinum 8259CL, 2 cores × 2 threads) | Synthetic image rendering is CPU-bound, so keep the renderer vectorised and lean |
| RAM | **15 GB, no swap** (~10 GB available at survey time) | A 12k×12k uint16 image is 275 MB, but float32 copies and intermediates multiply that. **Two people loading full images at once can OOM-kill the box.** |
| Disk | `/` 387 GB (236 GB free) | Plenty for synthetic datasets and checkpoints |
| CUDA toolkit | `/usr/local/cuda-12.8` (no `nvcc` on PATH) | Fine for PyTorch wheels; only matters if compiling CUDA code |
| Scheduler | **None** (no Slurm, no Docker) | Coordinate GPU use manually (`nvidia-smi`, run long jobs in `tmux`) |
| sudo | Accounts are in the `sudo` group; password required | `apt install` is possible with your account password |
| Sharing | `hacker_01`–`hacker_04` all have active processes | Agree on who trains when |

## 3. Software

**`/opt/cellpose`** is a Python 3.12 venv (system Python 3.12.3 underneath):

| Package | Version |
|---|---|
| cellpose | **4.2.1.1** (cpsam default model) |
| torch | 2.11.0+cu128 — `torch.cuda.is_available() == True` (Tesla T4) |
| numpy | 2.5.2 |
| scipy | 1.18.1 |
| tifffile | 2026.9.20 |
| fastremap | 1.20.0 |
| **missing** | scikit-image, trimesh, shapely, matplotlib, pandas, ipykernel/jupyter, napari |

- System `python3` has none of the scientific packages; there is **no conda**.
- Organizer-supplied `environment.yml` (conda, Python 3.10) lists: numpy, pandas, tifffile, scikit-image, scipy, matplotlib, shapely, trimesh, jupyterlab, ipykernel, napari, pyqt, magicgui, qtpy, pytorch, torchvision, torchaudio, cellpose.
- `train.train_seg` accepts `min_train_masks` ✅
- No Cellpose model weights are cached in `~/.cellpose/models` yet; the first `CellposeModel()` call downloads cpsam.
- Importing torch is slow the first time (~1 min).

**Personal env `~/venv`** (already set up for `hacker_04`; 446 MB). It reuses the existing torch and Cellpose from `/opt/cellpose` via a `.pth` link instead of downloading ~3 GB again. Note that `--system-site-packages` would **not** work for this: a venv made from inside another venv links to the *system* Python, not `/opt/cellpose`.

```bash
/usr/bin/python3 -m venv ~/venv
echo /opt/cellpose/lib/python3.12/site-packages > ~/venv/lib/python3.12/site-packages/opt_cellpose.pth
~/venv/bin/pip install --upgrade pip
~/venv/bin/pip install scikit-image trimesh shapely matplotlib pandas ipykernel jupyter
~/venv/bin/python -m ipykernel install --user --name plantseg --display-name "Python (plantseg)"
```

Result: numpy 2.5.2, scipy 1.18.1, tifffile, torch 2.11.0+cu128 and cellpose 4.2.1.1 come from `/opt/cellpose`; scikit-image 0.26.0, trimesh 5.1.1, shapely 2.2.0, matplotlib 3.11.2, pandas 3.1.0 and ipykernel 7.4.0 are installed in `~/venv`. `torch.cuda.is_available()` → True (Tesla T4). Teammates can run the same five lines in their own accounts. In VS Code, pick the **Python (plantseg)** kernel.

## 4. Data — `~/hackathon-data` → `/srv/hackathon-data` (113 GB, read-only)

### Layout

Each organ folder has some of: `3d/` (z-stacks + `.ply` meshes), `data/` (transcripts), `images/`, `masks/`.
Naming: `organ_#_suffix.tif`. Suffixes are `dapi`, `polyt`, `cellwall` (stains); `masks`; `stack` (3D z-stack); `merscope` / `resolve` / `xenium` (transcript platform); `filtered` (only transcripts that fall inside masks).

For Cellpose training, the image and mask must share a name, with the mask adding `_masks`.

### Inventory

| Organ | Images | Masks | 3D | Transcripts | Notes |
|---|---|---|---|---|---|
| `_tutorial` | `tutorial_dapi.tif`, `tutorial_polyt.tif` (275 MB each) | `tutorial_masks.tif` | `tutorial.ply` (60 MB) | – | The 3 starter notebooks as `.ipynb`. Data is from **callus**. |
| **callus** | 11 samples × DAPI + PolyT (275 MB each) | 11 | `callus.ply` (1.6 GB) + 2.1 GB stack | MERSCOPE (11) | Closest match to the starter notebooks |
| **im** (inflorescence meristem) | 15 samples × cellwall + DAPI (8–205 MB) | 14 | ~18 `im_tip_*.ply` + cellwall **and mask** z-stacks | Resolve (8), Xenium (3) | Many meshes, so lots of mask diversity |
| **leaf** | 2 samples × DAPI + PolyT (**7.8–9.2 GB each**) | 2 | 4 `.ply` + stacks (up to 2.5 GB) | MERSCOPE (2) | Too big to load whole in 15 GB RAM; use tiles or `tifffile.memmap` |
| **nodule** | 3 × `dapi_cellwall` (88–315 MB) | 3 | – | – | |
| **root** | 5 × cellwall **z-stacks** (2.3–3.7 GB) | 5 | `root.ply` (64 MB) + stack | – | Note: no `root_2` |
| **sam** (shoot apical meristem) | 7 × cellwall (210–316 MB) | **only 2** (`sam_1`, `sam_2`) | `sam_1/2.ply` + `.mgxs` | – | 5 images without masks (inference only) |
| **_bonus** | `align-1` (88 sections) and `align-2` (16 sections), cellwall | yes | – | – | Separate **section-alignment** challenge (see §5) |

Also present: `README.rtf`, `environment.yml`, `napari_sample_browser.py` (napari browser for images, masks and filtered transcripts across samples), `walkthrough.mov` (557 MB).

### Caveats from the organizers' README

- **Masks are of mixed provenance:** "Sometimes they are cellpose outputs, sometimes painstaking manual segmentations." They **mostly but not always** cover the whole sample. **Before using any mask as ground truth for evaluation, find out which ones are manual.** Scoring against Cellpose-generated masks would reward copying Cellpose.
- **Stains are imperfect:** DAPI sometimes stains more than nuclei; PolyT sometimes looks like an outline.
- **3D meshes vary in quality** and don't always represent the whole organ shown in the images.

## 5. What this changes vs. the team playbook

| Playbook assumption | Reality | Adjustment |
|---|---|---|
| H100 via Brev, ~20–25 GPU-hours | One shared T4 | Fewer, shorter training runs: smaller crops, fewer epochs, mixed precision. Drop low-priority arms (4–7) unless time allows. Debug on CPU or with tiny data first. |
| One labelled real image (`sample_01`, 12k×12k) | ~40 labelled samples across 6 organs and 3 stains | Split **by sample/organ** rather than carving one image into spatial blocks. Cross-organ generalisation becomes a possible headline result. |
| Two channels (DAPI, PolyT) | Also **cellwall** (im, nodule, root, sam) | The renderer should also produce a cellwall channel (a wall-line image, which is close to the "DAPI walls" layer already planned) |
| One mesh (`example_root.ply`) | ~27 `.ply` meshes across callus, im, leaf, root, sam (+ `tutorial.ply`) | Much more shape diversity for the mask factory; less need for elastic warping to fake variety |
| Plenty of RAM | 15 GB shared, no swap | Tile-based loading everywhere; never `astype(float64)` a full image; watch out when teammates run jobs |
| `min_train_masks` needs checking | Supported in 4.2.1.1 | Use `min_train_masks=1` for giant-cell crops |
| – | Bonus: align consecutive sections (`align-1` 1→88, `align-2` 1→16) | Optional side quest for bonus points; the organizers suggest tools like **spateo** |

**Starter notebook paths → server paths.** The tutorial data is the same material as the starter notebooks: `tutorial.ply` has the identical mesh (734,168 vertices, 1,460,984 faces, 1,847 cells), and the images and mask are 12000×12000. The combined notebook `~/PSI_Hackathon/PSI_Hackathon_Combined.ipynb` now reads all of these from a single paths cell at the top. Part 1 was smoke-tested on the server and reproduces the organizers' outputs exactly (345 cells intersected, 343 closed, 547×1177 mask). Parts 2–3 were not run during the survey to avoid loading 12k images and the GPU while teammates were active.

| Notebook path | Server equivalent |
|---|---|
| `data/3d/example_root.ply` | `~/hackathon-data/_tutorial/3d/tutorial.ply` (or `root/3d/root.ply`) |
| `data/real/sample_01/DAPI.tif` | `~/hackathon-data/_tutorial/images/tutorial_dapi.tif` |
| `data/real/sample_01/PolyT.tif` | `~/hackathon-data/_tutorial/images/tutorial_polyt.tif` |
| `data/real/sample_01/mask.tiff` | `~/hackathon-data/_tutorial/masks/tutorial_masks.tif` |

## 6. Team conventions (proposed)

1. **One GPU job at a time.** Check `nvidia-smi` before starting; announce runs in the team chat.
2. **Run long jobs in `tmux`** so they survive SSH or VS Code disconnects.
3. **Don't load full leaf or root stacks** into memory; read tiles.
4. **Write outputs to `~/` or a shared scratch dir**, never into `/srv/hackathon-data` (it's root-owned and read-only anyway).
5. **Keep one shared env recipe** (section 3) so everyone's results are reproducible.

## 7. Open questions for the organizers

- Which masks are **manual** vs. **Cellpose-generated**? We need this to choose a fair evaluation set.
- What are the **final evaluation dataset and metric**? The starter notebook says they "will be defined for the hackathon".
- Is the T4 the only compute, or will larger GPUs (e.g. Brev credits) be offered?
- Is `hack04` shared only within our team, or across teams?

## Appendix — re-check commands

```bash
nvidia-smi                                   # GPU usage / who is on it
free -h; uptime                              # RAM and load
df -h ~                                      # disk
/opt/cellpose/bin/pip list | grep -iE "cellpose|torch"
ls ~/hackathon-data; du -sh ~/hackathon-data
```
