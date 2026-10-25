"""'Ordinary augmentation' control: photometrically augmented copies of REAL training crops (dev 9,3,4 + spare 6,10).

Same masks, new appearance (gamma, blur, uneven illumination, background offset, Poisson + Gaussian noise), written in
the team layout so train_arms reads it exactly like a synthetic set. Answers: is our synthetic data better than simply
augmenting the real images we already have?

  python scripts/build_realaug.py --n 2000 --out /ephemeral/psi_work/data/realaug_dev5
"""
import argparse, json, sys
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi
from skimage.segmentation import relabel_sequential

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import load_image, load_mask  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--samples", default="callus_9,callus_3,callus_4,callus_6,callus_10")
ap.add_argument("--factor", type=int, default=3)
ap.add_argument("--out", required=True)
args = ap.parse_args()
T, f = 512, args.factor
out = Path(args.out)
out.mkdir(parents=True, exist_ok=True)

crops = []  # same tiling rule as train_arms.real_crops: 512 grid, >= 20% labelled, >= 3 cells
for s in args.samples.split(","):
    m = load_mask("callus", s, f)
    imgs = [load_image("callus", s, c, f) for c in ["polyt", "dapi"]]
    for y in range(0, m.shape[0] - T + 1, T):
        for x in range(0, m.shape[1] - T + 1, T):
            mc = m[y:y + T, x:x + T]
            if (mc > 0).mean() >= 0.2 and len(np.unique(mc)) > 3:
                crops.append((s, relabel_sequential(mc)[0], np.stack([im[y:y + T, x:x + T] for im in imgs])))
print(f"{len(crops)} real crops from {args.samples}", flush=True)


def augment(img, rng):
    lo, hi = np.percentile(img, 1), np.percentile(img, 99.5)
    x = np.clip((img - lo) / (hi - lo + 1e-8), 0, 1.5)
    x = x ** rng.uniform(0.6, 1.6)                                           # gamma
    x = ndi.gaussian_filter(x, rng.uniform(0, 2.0))                          # blur
    field = ndi.gaussian_filter(rng.standard_normal((T // 32, T // 32)), 1)
    field = ndi.zoom(field / (field.std() + 1e-8), 32, order=1)[:T, :T]
    x = x * np.exp(rng.uniform(0, 0.5) * field) + rng.uniform(0, 0.3)       # uneven illumination + background
    ph = rng.uniform(30, 2000)
    x = rng.poisson(np.clip(x, 0, None) * ph) / ph + rng.normal(0, rng.uniform(0, 0.03), x.shape)  # noise
    return np.clip(x, 0, None)


rows, rng = [], np.random.default_rng(0)
for i in range(args.n):
    s, mc, img = crops[rng.integers(len(crops))]
    k = rng.integers(4)
    mc, img = np.rot90(mc, k), np.rot90(img, k, axes=(1, 2))
    aug = np.stack([augment(ch, rng) for ch in img])
    aug = (aug / max(np.percentile(aug, 99.99), 1e-8) * 50000).clip(0, 65535).astype(np.uint16)
    tifffile.imwrite(out / f"{i:05d}_img.tif", aug)
    tifffile.imwrite(out / f"{i:05d}_masks.tif", np.ascontiguousarray(mc).astype(np.uint16))
    rows.append({"id": f"{i:05d}", "mask_source": f"real:{s}", "augmented": True})
(out / "manifest.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
print(f"wrote {len(rows)} augmented real pairs to {out}", flush=True)
