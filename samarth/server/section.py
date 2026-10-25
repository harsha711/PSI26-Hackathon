"""One section, every view: an image + its cell labels → what the Section view shows in 2D and 3D.

Shared by the live server (POST /api/section) and the recorder (web/scripts/record_section.py), so a live run and a
recorded file of the same input are identical. Everything is at the working scale (≈ 0.32 µm/px for callus), where
Cellpose runs and where psi/render.py paints.

  read_image()  any upload → (PolyT, DAPI or None, default working-scale factor)
  run_model()   any card (stock, single / merge / twopass / ds2ds3, or the owner's own script) → working-scale labels
  build()       PolyT, DAPI, labels → images (stains, labels, outlines, generated stains) + per-cell contours
"""
import io as _io
import tempfile
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import tifffile
from skimage.measure import approximate_polygon, find_contours, regionprops

from psi import card as cards, io as pio, render as R
from server import imaging as im

MAX_WORK_SIDE = 1024            # working-scale px per side (a 2,048 px native crop at 3× is 683)
MAX_CELLS = 2500                # contours sent for the 3D view


class InputError(ValueError):
    """A problem with the user's file, phrased as one sentence saying what to do."""


def read_image(data: bytes, name: str, what="Image"):
    """→ (polyt float32, dapi float32 or None, default scale). TIFF stacks give PolyT = channel 1, DAPI = channel 2;
    PNG / JPEG / WebP are read as one stain (their brightest channel). Native TIFFs default to the 3× working scale;
    PNG / JPEG are assumed to be at working scale already."""
    low = name.lower()
    if low.endswith((".tif", ".tiff")):
        try:
            a = np.squeeze(tifffile.imread(_io.BytesIO(data)))
        except Exception:
            raise InputError(f"{what}: that file isn't a readable TIFF. Export it again as .tif and retry.")
        if a.ndim == 2:
            return a.astype(np.float32), None, pio.F
        if a.ndim == 3:
            ax = 0 if a.shape[0] <= 4 else -1 if a.shape[-1] <= 4 else None
            if ax is None:
                raise InputError(f"{what}: got a stack of shape {a.shape}. Export one z-plane (PolyT, or PolyT + DAPI).")
            ch = np.moveaxis(a, ax, 0).astype(np.float32)
            return ch[0], (ch[1] if len(ch) > 1 else None), pio.F
        raise InputError(f"{what}: expected a 2D image, got shape {a.shape}. Export a single z-plane.")
    try:
        a = iio.imread(data)
    except Exception:
        raise InputError(f"{what}: couldn't read '{name}'. Use .tif, .png, .jpg or .webp.")
    a = np.squeeze(a)
    if a.ndim == 3:
        a = a[..., :3].max(-1)                         # a tinted single stain: its brightest channel is the signal
    if a.ndim != 2:
        raise InputError(f"{what}: expected a 2D image, got shape {a.shape}.")
    return a.astype(np.float32), None, 1


def to_work(img, f):
    return pio.down_image(img, f) if f > 1 else img.astype(np.float32)


def check_size(P, f):
    h, w = P.shape[0] // f, P.shape[1] // f
    if max(h, w) > MAX_WORK_SIDE:
        raise InputError(f"At {f}× that image is {w}×{h} px, larger than {MAX_WORK_SIDE} px on a side. Crop a region "
                         f"first, or pick a larger downscale.")
    if min(h, w) < 64:
        raise InputError(f"At {f}× that image is only {w}×{h} px. Pick a smaller downscale or a larger crop.")


def to_native(img, f):
    """Cards are written for full-resolution MERSCOPE images: a 1× (already reduced) upload is enlarged 3× first."""
    if img is None or f == pio.F:
        return img
    return np.repeat(np.repeat(img, pio.F, 0), pio.F, 1)


def run_model(card, runner, P, D, f):
    """Working-scale labels from any card, run with its full recipe on the native-resolution image. `runner` is None
    for a script card: its own predictor runs on temporary TIFFs, exactly as on the cluster. → (labels, seconds)"""
    Pn, Dn = to_native(P, f), to_native(D, f)
    if runner is not None:
        L, secs = runner.run(Pn, Dn)
    else:
        with tempfile.TemporaryDirectory(prefix="cellstudio-") as tmp:
            tmp = Path(tmp)
            tifffile.imwrite(tmp / "polyt.tif", Pn.astype(np.float32))
            if Dn is not None:
                tifffile.imwrite(tmp / "dapi.tif", Dn.astype(np.float32))
            try:
                L, secs = cards.run_script(card, tmp / "polyt.tif", tmp / "dapi.tif" if Dn is not None else None,
                                           tmp / "pred.tif", log=lambda *a: None)
            except cards.CardError as e:
                raise InputError(str(e).splitlines()[0] + " See the server log for the script's output.") from e
            if L.shape != Pn.shape:
                raise InputError(f"{card['name']}: its script wrote a {L.shape[1]}×{L.shape[0]} mask for a "
                                 f"{Pn.shape[1]}×{Pn.shape[0]} image. It must write full resolution.")
    return pio.down_mask(L.astype(np.int32), pio.F), secs


def contours(L, lut):
    """Per cell: id, area (px), centroid and a simplified outline polygon [[x, y], …] in working px."""
    cells = []
    for r in sorted(regionprops(L), key=lambda r: -r.area)[:MAX_CELLS]:
        y0, x0 = r.bbox[:2]
        cs = find_contours(np.pad(r.image, 1).astype(np.float32), 0.5)
        if not cs:
            continue
        c = approximate_polygon(max(cs, key=len), tolerance=0.7)
        if len(c) < 4:
            continue
        cy, cx = r.centroid
        col = (lut[r.label] * 255).astype(int)
        cells.append(dict(id=int(r.label), area=int(r.area), c=[round(cx, 1), round(cy, 1)],
                          col="#%02x%02x%02x" % tuple(col),
                          p=[[round(x + x0 - 1, 1), round(y + y0 - 1, 1)] for y, x in c[:-1]]))
    return sorted(cells, key=lambda c: c["id"])


def build(P, D, L, um_per_px, outline=im.OURS, expert=None, paint=True, seed=7):
    """Everything the Section view draws, from working-scale PolyT, DAPI (or None), labels and optional expert labels."""
    L = L.astype(np.int32)
    lut = im.cell_lut(int(L.max()) + 1)
    ids = np.stack([L & 255, (L >> 8) & 255, (L >> 16) & 255], -1).astype(np.uint8)   # exact cell id per pixel
    out = dict(size=[int(L.shape[0]), int(L.shape[1])], um_per_px=round(float(um_per_px), 4),
               cells_n=int(len(np.unique(L)) - (1 if (L == 0).any() else 0)),
               images=dict(polyt=im.data_url(im.gray(P)), labels=im.data_url(im.label_rgb(L, lut)),
                           ids=im.data_url(ids), outlines=im.data_url(im.outline_rgba(L, outline, width=1))))
    if D is not None:
        out["images"]["dapi"] = im.data_url(im.gray(D))
    if paint:
        t = time.time()
        r = R.render(L, R.default_cfg(p_wild=0.0), np.random.default_rng(seed))
        out["images"]["polyt_gen"] = im.data_url(im.gray(r["polyt"]), "jpeg")
        out["images"]["dapi_gen"] = im.data_url(im.gray(r["dapi"]), "jpeg")
        out["paint_ms"] = round((time.time() - t) * 1000)
    if expert is not None:
        m = im.match_counts(L, expert)
        out["score"] = dict(ap_strict=round(m["tp"] / max(1, m["tp"] + m["fp"] + m["fn"]), 3), **m,
                            expert_cells=int(len(np.unique(expert)) - 1),
                            note="this crop only, at working scale; the official number is over whole samples")
        out["images"]["expert"] = im.data_url(im.outline_rgba(expert, im.EXPERT, width=1))
    out["cells"] = contours(L, lut)
    return out
