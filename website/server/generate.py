"""Generate: labelled tissue in, realistic PolyT/DAPI image + mask pairs out (the training data our models used).

Shared by the live server (POST /api/paint, /api/generate, /api/mesh) and the recorder (web/scripts/record_generate.py).

  paint()           one label mask → painted PolyT + DAPI (psi/render.py), optionally next to the real image of the
                    same cells, with intensity histograms of both
  pairs_from_mesh() N random sections of a 3D mesh → image/mask tiles, exactly as psi/make_dataset.py builds training sets
  pairs_from_mask() one 2D mask painted N times with different random draws → image/mask pairs
  zip_dir()         the files as one download
"""
import io as _io
import json
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import tifffile

from psi import io as pio, make_dataset as md, render as R

HIST_BINS = 40


def cfg_with(layers=None, seed_wild=False):
    cfg = R.default_cfg()
    cfg["layers"].update(layers or {})
    if not seed_wild:
        cfg["p_wild"] = 0.0                  # the "wild" draws are deliberately off-real; the comparison uses typical ones
    return cfg


def intensity_hist(a, edges):
    h, _ = np.histogram(np.clip(a.ravel(), edges[0], edges[-1]), edges)
    return (h / max(1, h.sum())).round(5).tolist()


def paint(mask_w, layers=None, seed=7, real_w=None):
    """mask_w: label mask at the working scale (≈ 0.324 µm/px). real_w: the real PolyT of the same cells, same scale.
    → dict(polyt, dapi float32 counts, hist (if real))"""
    r = R.render(mask_w.astype(np.int32), cfg_with(layers), np.random.default_rng(seed))
    out = dict(polyt=r["polyt"], dapi=r["dapi"])
    if real_w is not None:
        # log-spaced bins over both images' bulk (5th-99.5th percentile; a few empty-slide pixels sit far below)
        lo = max(1.0, min(np.percentile(real_w, 5), np.percentile(r["polyt"], 5)))
        hi = max(np.percentile(real_w, 99.5), np.percentile(r["polyt"], 99.5))
        edges = np.geomspace(lo, hi, HIST_BINS + 1)
        out["hist"] = dict(real=intensity_hist(real_w, edges), fake=intensity_hist(r["polyt"], edges),
                           edges=edges.round(1).tolist(), log=True,
                           real_median=float(np.median(real_w)), fake_median=float(np.median(r["polyt"])))
    return out


def to_work(mask_native):
    """Native-resolution label mask (0.108 µm/px) → working scale (3×), as training and the painter use."""
    return pio.down_mask(mask_native.astype(np.int32), pio.F)


def pairs_from_mesh(mesh_path, n, out, layers=None, seed=0, size=256):
    """n sections of the mesh → tiles written to `out` (Cellpose format: <name>_img.tif 2-channel, <name>_img_masks.tif).
    Uses make_dataset's own per-section code, in this process. → tile names"""
    md._MESHES = md.load_meshes([(str(mesh_path), 1.0)], log=lambda *a: None)
    cfg = R.default_cfg(p_wild=0.2)
    cfg["layers"].update(layers or {})
    names = [Path(mesh_path).stem]
    made = []
    for i in range(n):
        made += md._one((i, seed, Path(out), cfg, size, 2, names, np.array([1.0]), 1.0, (0.8, 5, 0.0)))
    return made


def pairs_from_mask(mask_w, n, out, layers=None, seed=0):
    """One mask painted n times (different cell brightness, texture, noise draws) → pairs in `out`."""
    out = Path(out)
    cfg = R.default_cfg(p_wild=0.2)
    cfg["layers"].update(layers or {})
    _, relab = np.unique(mask_w, return_inverse=True)
    relab = relab.reshape(mask_w.shape).astype(np.uint16)
    for i in range(n):
        r = R.render(mask_w.astype(np.int32), cfg, np.random.default_rng([seed, i]))
        name = f"paint_{i:03d}"
        tifffile.imwrite(out / f"{name}_img.tif", np.stack([r["polyt"], r["dapi"]], -1).astype(np.float32))
        tifffile.imwrite(out / f"{name}_img_masks.tif", relab)
    return [f"paint_{i:03d}" for i in range(n)]


README = """Wallflower synthetic training pairs
====================================
Each pair: <name>_img.tif (2 channels: PolyT, DAPI; float32 photon-like counts) and <name>_img_masks.tif
(one integer per cell, 0 = background). This is Cellpose's training layout: point `cellpose --train --dir` here with
--img_filter _img --mask_filter _masks. Scale: about 0.32 µm per pixel (one third of MERSCOPE's 0.108).
{extra}"""


def zip_dir(d, extra=""):
    buf = _io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(Path(d).iterdir()):
            z.write(p, p.name)
        z.writestr("README.txt", README.format(extra=extra))
    return buf.getvalue()


def generate_zip(n, mesh_path=None, mask_w=None, layers=None, seed=0):
    with tempfile.TemporaryDirectory(prefix="wallflower-gen-") as tmp:
        if mesh_path is not None:
            made = pairs_from_mesh(mesh_path, n, tmp, layers, seed)
            extra = f"Source: {n} random cuts through {Path(mesh_path).name}, {len(made)} tiles of 256 px."
        else:
            made = pairs_from_mask(mask_w, n, tmp, layers, seed)
            extra = f"Source: your mask, painted {n} times with different random draws."
        (Path(tmp) / "layers.json").write_text(json.dumps(cfg_with(layers)["layers"], indent=1))
        return zip_dir(tmp, extra), len(made)
