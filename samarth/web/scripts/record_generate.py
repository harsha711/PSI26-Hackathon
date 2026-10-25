"""Record Generate's built-in examples (the site replays them when the server is off).

    PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_generate.py

Writes web/public/data/generate/:
  real_polyt.png, fake_polyt_<seed>.png, fake_dapi_<seed>.png (seeds 0-3), mask.png, compare.json
      the real callus 1 window (the one Segment shows) next to our generator painting the expert's outlines of the
      same cells, at the working scale, with both intensity histograms
  sample_pairs.zip   4 random cuts through the callus mesh → training tiles, as POST /api/generate makes them
"""
import json
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from psi import io as pio  # noqa: E402
from server import generate as gen, imaging as im  # noqa: E402

OUT = ROOT / "web" / "public" / "data" / "generate"
Y0, X0, N = 3000, 4200, 2400                      # = the Segment window (export_assets.py, server SAMPLE)

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    base = ROOT / "data" / "callus"
    cut = lambda p: np.asarray(tifffile.memmap(p, mode="r")[Y0:Y0 + N, X0:X0 + N])
    real = pio.down_image(cut(base / "images/callus_1_polyt.tif").astype(np.float32), pio.F)
    mask = gen.to_work(cut(base / "masks/callus_1_masks.tif"))
    real = real[:mask.shape[0], :mask.shape[1]]
    t = time.time()
    draws = []
    for seed in range(4):                          # the first four random draws, not hand-picked
        p = gen.paint(mask, None, seed, real)
        iio.imwrite(OUT / f"fake_polyt_{seed}.png", im.gray(p["polyt"]))
        iio.imwrite(OUT / f"fake_dapi_{seed}.png", im.gray(p["dapi"]))
        draws.append(dict(seed=seed, hist=p["hist"]))
    iio.imwrite(OUT / "real_polyt.png", im.gray(real))
    iio.imwrite(OUT / "mask.png", im.outline_rgba(mask, im.EXPERT))
    (OUT / "compare.json").write_text(json.dumps(dict(
        title="Callus 1 · 259 µm window", cells=int(len(np.unique(mask)) - 1), w=int(mask.shape[1]),
        um_per_px=im.UM_PER_PX_NATIVE * pio.F, render_ms=round((time.time() - t) * 1000 / 4), draws=draws,
        note="Real image vs our generator painting the expert's outlines of the same cells: the first four random draws"), indent=1))
    print(f"compare: {len(np.unique(mask)) - 1} cells, real median {draws[0]['hist']['real_median']:.0f}, "
          f"fake medians {[round(d['hist']['fake_median']) for d in draws]}")
    data, k = gen.generate_zip(4, mesh_path=ROOT / "data/3d/callus.npz", seed=0)
    (OUT / "sample_pairs.zip").write_bytes(data)
    print(f"sample_pairs.zip: {k} tiles, {len(data) / 1e6:.1f} MB")
