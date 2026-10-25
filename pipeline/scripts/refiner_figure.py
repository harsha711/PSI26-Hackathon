"""Held-out dev crops: procedural input -> GAN-refined output vs the real image of the same mask."""
import sys
from pathlib import Path
import matplotlib
import numpy as np
import torch
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from refiner_net import UNet  # noqa: E402

W = Path("/ephemeral/work/refiner")
d = np.load(W / "pairs.npz")
G = UNet().cuda(); G.load_state_dict(torch.load(W / "G.pt")); G.eval()
idx = [0, 9, 23, 41]  # held-out pairs (the first 64 are never trained on)
fig, axes = plt.subplots(len(idx), 4, figsize=(16, 4 * len(idx)))
with torch.no_grad():
    for row, i in zip(axes, idx):
        inp = d["inp"][i].astype(np.float32); real = d["out"][i].astype(np.float32)
        out = G(torch.from_numpy(inp)[None].cuda())[0].cpu().numpy()
        edge = inp[2] > 0
        for ax, im, t in zip(row, [inp[0], out[0], real[0]], ["procedural (v2) PolyT", "GAN-refined PolyT", "REAL PolyT (same mask)"]):
            ax.imshow(im, cmap="gray", vmin=0, vmax=1); ax.set_title(t); ax.axis("off")
        ov = np.dstack([out[0]] * 3); ov[edge] = (1, 0, 1)
        row[3].imshow(ov); row[3].set_title("refined + mask outline"); row[3].axis("off")
plt.tight_layout(); plt.savefig(W / "refiner_heldout.png", dpi=55)
print(open(W / "train.log").read().strip().splitlines()[-1])
