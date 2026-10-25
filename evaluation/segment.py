"""Segment plant cells in a PolyT (+ DAPI) image with a frozen PSI26 setup ("card").

    python segment.py --card final_candidates/samarth_v2/card.json \\
        --polyt callus_polyt.tif [--dapi callus_dapi.tif] --out callus_mask.tif [--png preview.png]

  --card   a card.json (see final_candidates/README.md): model, channels, scale(s), merge rule, clean-up
  --polyt  PolyT image (2D TIFF, any size; the card's scales assume callus-like pixels, ~0.108 µm/px)
  --dapi   DAPI image, same size; required when the card uses channels "both"
  --out    output label TIFF (uint32): 0 = background, 1..N = one id per cell, same size as the input
  --png    optional preview: PolyT in grey with cell outlines, shrunk to at most 2,000 px wide
  --cpu    force CPU (default: GPU if available, else Apple MPS, else CPU)

Needs cellpose 4.x, tifffile, scikit-image (plus matplotlib for --png). Run from the repo root so `psi` imports.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def preview(polyt, mask, path, max_side=2000):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.segmentation import find_boundaries
    from psi import io
    f = max(1, int(np.ceil(max(polyt.shape) / max_side)))
    P = io.down_image(polyt, f) if f > 1 else polyt.astype(np.float32)
    M = io.down_mask(mask, f) if f > 1 else mask
    a, b = np.percentile(P, [1, 99.5])
    g = np.clip((P - a) / (b - a + 1e-9), 0, 1)
    rgb = np.dstack([g] * 3)
    rgb[find_boundaries(M, mode="inner")] = [1, 0, 1]
    plt.imsave(path, rgb)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--card", required=True)
    ap.add_argument("--polyt", required=True)
    ap.add_argument("--dapi")
    ap.add_argument("--out", required=True)
    ap.add_argument("--png")
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args(argv)

    import tifffile
    from psi import card as cards

    card, model = cards.load(a.card)                 # validates strictly; fails loudly
    if card["channels"] == "both" and not a.dapi:
        ap.error(f"card {card['name']} uses channels 'both': pass --dapi")
    polyt = tifffile.imread(a.polyt)
    dapi = tifffile.imread(a.dapi) if a.dapi else None
    if polyt.ndim != 2 or (dapi is not None and dapi.shape != polyt.shape):
        ap.error(f"need 2D images of equal size; got PolyT {polyt.shape}, DAPI {None if dapi is None else dapi.shape}")
    print(f"card {card['name']} ({card['owner']}): {cards.describe(card)}")
    print(f"image {polyt.shape[1]}×{polyt.shape[0]} px; running...", flush=True)
    t = time.time()
    if card["inference"] == "script":       # the owner's own predictor writes the mask itself
        mask, secs = cards.run_script(card, a.polyt, a.dapi, a.out)
    else:
        mask, secs = cards.Runner(card, model, gpu=not a.cpu).run(polyt, dapi)
    n = len(np.unique(mask)) - 1
    tifffile.imwrite(a.out, mask.astype(np.uint32), compression="zlib")
    print(f"{n} cells → {a.out} (uint32 labels; Cellpose {secs:.0f}s, total {time.time() - t:.0f}s)")
    if a.png:
        preview(polyt, mask, a.png)
        print(f"preview → {a.png}")


if __name__ == "__main__":
    main()
