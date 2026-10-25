"""Bank of 2D instance masks from virtual sections of every 3D source.

Each section is cut at a random position and orientation, scaled to a jittered
target cell diameter for the preset it will feed, and saved as one .npz.

  python scripts/make_mask_bank.py --out /ephemeral/work/maskbank
"""
import argparse, json, sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from slicing import LabelMesh, LabelVolume

D = Path("/ephemeral/hackathon-data")
# (source path, preset it feeds, base target diameter in px, number of sections)
SOURCES = (
    [(p, "im", 30, 25) for p in sorted((D / "im/3d").glob("im_tip_*_masks_stack.tif"))]
    + [(p, "im", 30, 15) for p in sorted((D / "im/3d").glob("im_tip_*.ply"))]
    + [(D / "sam/3d/sam_1.ply", "im", 30, 60), (D / "sam/3d/sam_2.ply", "im", 30, 60)]
    + [(D / "root/3d/root.ply", "im", 30, 60), (D / "root/3d/root.ply", "nodule", 22, 40),
       (D / "sam/3d/sam_1.ply", "nodule", 22, 30)]
    + [(D / "root/3d/root.ply", "callus", 35, 40)]
    + [(p, "callus", 35, 40) for p in sorted((D / "leaf/3d").glob("leaf_*.ply"))]
    + [(D / "callus/3d/callus.ply", "callus", 35, 40)]
)
# v2 (callus2 preset): many more shapes, weighted towards small cells. Meristem tissues (SAM, IM) are packed with
# small cytoplasm-rich cells, the shapes v1 lacked; they are cut at a small target diameter.
SOURCES_V2 = (
    [(p, "callus2", 22, 20) for p in sorted((D / "im/3d").glob("im_tip_*_masks_stack.tif"))]
    + [(p, "callus2", 22, 15) for p in sorted((D / "im/3d").glob("im_tip_*.ply"))]
    + [(D / "sam/3d/sam_1.ply", "callus2", 22, 120), (D / "sam/3d/sam_2.ply", "callus2", 22, 120)]
    + [(D / "root/3d/root.ply", "callus2", 28, 150)]
    + [(p, "callus2", 35, 100) for p in sorted((D / "leaf/3d").glob("leaf_*.ply"))]
    + [(D / "callus/3d/callus.ply", "callus2", 35, 80)]
)


def run(job):
    k, (path, preset, diam, n) = job
    out = Path(ARGS.out)
    rng = np.random.default_rng(k)
    src = LabelVolume(path) if path.suffix == ".tif" else LabelMesh(path)
    made, tries = 0, 0
    while made < n and tries < 4 * n:
        tries += 1
        m, meta = src.section(rng, target_diam=diam * rng.uniform(0.7, 1.4))  # v2 targets already skew small
        if m is None or m.max() < 30 or min(m.shape) < 128:
            continue
        name = f"{preset}__{path.stem}__{k}_{made:03d}"
        np.savez_compressed(out / f"{name}.npz", mask=m.astype(np.int32), meta=json.dumps(meta))
        made += 1
    return f"{path.name} -> {preset}: {made} sections ({tries} tries)"


ap = argparse.ArgumentParser()
ap.add_argument("--out", default="/ephemeral/work/maskbank")
ap.add_argument("--set", choices=["v1", "v2"], default="v1")
ARGS = ap.parse_args()
if ARGS.set == "v2":
    SOURCES = SOURCES_V2
Path(ARGS.out).mkdir(parents=True, exist_ok=True)
jobs = sorted(enumerate(SOURCES), key=lambda j: -j[1][0].stat().st_size)  # biggest meshes first
with Pool(20) as pool:
    for msg in pool.imap_unordered(run, jobs):
        print(msg, flush=True)
