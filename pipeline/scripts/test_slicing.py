"""Visual check of virtual sections from label volumes and meshes."""
import sys, time
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from slicing import LabelMesh, LabelVolume, median_diameter

D = Path("/ephemeral/hackathon-data")
rng = np.random.default_rng(0)
srcs = [("vol", D / "im/3d/im_tip_8_masks_stack.tif"), ("mesh", D / "sam/3d/sam_1.ply"),
        ("mesh", D / "root/3d/root.ply"), ("mesh", D / "leaf/3d/leaf_3.ply"), ("mesh", D / "callus/3d/callus.ply")]
fig, axes = plt.subplots(len(srcs), 3, figsize=(15, 5 * len(srcs)))
for row, (kind, path) in zip(axes, srcs):
    t0 = time.time()
    src = LabelVolume(path) if kind == "vol" else LabelMesh(path)
    print(f"{path.name}: loaded in {time.time() - t0:.1f}s", flush=True)
    for ax in row:
        t0 = time.time()
        for _ in range(5):
            m, meta = src.section(rng, target_diam=32)
            if m is not None and m.max() > 20:
                break
        ax.imshow(m % 20 + (m > 0), cmap="tab20", interpolation="nearest")
        ax.set_title(f"{path.name} cells={m.max()} diam={median_diameter(m):.0f}px {m.shape}")
        ax.axis("off")
        print(f"  section {m.shape} cells={m.max()} in {time.time() - t0:.1f}s", flush=True)
plt.tight_layout(); plt.savefig("results/sections.png", dpi=50)
