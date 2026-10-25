"""Cell Studio API: the live half of the web app. Everything heavy is psi/ code, called as-is.

    PYTHONPATH=$PWD .venv/bin/uvicorn server.app:app --port 8000          # API only (use with `npm run dev`)
    cd web && npm run build && cd .. && PYTHONPATH=$PWD .venv/bin/uvicorn server.app:app --port 8000
                                                                            # API + built site on one port

Routes (all JSON; images come back as data: URLs):
  GET  /api/health    device, models, meshes
  POST /api/slice     cut a mesh with a plane → outline mask (+ painted PolyT / DAPI with chosen layers)
  POST /api/segment   run a card on a recorded sample or an uploaded PolyT (+ DAPI, + expert mask, + transcripts)
                      → outlines + the trust check (cell sizes, large cells, RNA in cells, score)
  POST /api/cancel    stop a running model script (Cancel button)
  GET  /api/export/{run_id}/{mask.tif|cells.geojson|cell_by_gene.csv}   a run's cells as files
  POST /api/mesh      upload a labelled .ply → mesh id for /api/slice and /api/generate
  POST /api/paint     a label mask (+ the real PolyT of the same cells) → painted PolyT/DAPI + intensity histograms
  POST /api/generate  N training pairs as a zip, from a mesh or a mask
The web app falls back to recorded files in web/public/data whenever this server isn't running.
"""
import io as _io
import json
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

import numpy as np
import tifffile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from psi import geometry as G, render as R, io as pio
from server import cells, generate as gen, imaging as im
from server.models import GPU, ROOT, Registry

MAX_SIDE = 2048                               # native px per side for uploads (a ~220 µm crop)
DISPLAY_SIDE = 800                            # images are sent back at most this wide
# Built-in real windows (y0, x0, size in native px). callus_2 is the recorded default (export_assets.py,
# record_segment.py): its PolyT and DAPI differ visibly (tissue correlation 0.37), unlike the callus_1 window (0.97).
SAMPLE = dict(callus_2=dict(n=2, window=(4800, 3600, 2400)),
              callus_1=dict(n=1, window=(3000, 4200, 2400)))
DEFAULT_SAMPLE = "callus_2"
MESHES = {"root": ROOT / "data/3d/tutorial.npz"}
MESHES.update({p.stem: p for p in (ROOT / "data/3d").glob("*.npz") if p.stem not in ("tutorial",)})
DEFAULT_NORMAL = (0.35, 0.25, 1.0)

app = FastAPI(title="Cell Studio API")
registry = Registry()


def device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


@app.get("/api/health")
def health():
    return dict(ok=True, device=device(), models=registry.public(),
                meshes=[dict(id=k, ready=p.exists()) for k, p in MESHES.items()])


# ---------------------------------------------------------------- slicing + painting

@lru_cache(maxsize=4)
def mesh(mid):
    p = MESHES.get(mid)
    if p is None or not p.exists():
        raise HTTPException(404, f"Mesh '{mid}' isn't on this machine. Copy its .npz into data/3d/ and restart.")
    V, F, L = G.load_mesh(p)                  # .npz, or a labelled .ply (cached as .npz next to it)
    z = np.load(p) if p.suffix == ".npz" else None
    lut = z["lut"].astype(np.float64) if z is not None and "lut" in z.files else im.cell_lut(int(L.max()) + 1)
    return V, F, L, V.astype(np.float64).mean(0), lut       # callus: colour = cell size (web/scripts/callus_mesh.py)


class SliceReq(BaseModel):
    mesh: str = "callus" if (ROOT / "data/3d/callus.npz").exists() else "root"
    offset_um: float = Field(0.0, ge=-400, le=400, description="plane position along the normal, from the centre")
    normal: tuple[float, float, float] = DEFAULT_NORMAL
    paint: bool = True
    layers: dict[str, bool] = {}
    seed: int = 7


@app.post("/api/slice")
def slice_(req: SliceReq):
    V, F, L, c, lut = mesh(req.mesh)
    n = np.asarray(req.normal, float)
    if not np.isfinite(n).all() or np.linalg.norm(n) < 1e-6:
        raise HTTPException(422, "The plane's direction is zero. Send a non-zero normal, e.g. [0, 0, 1].")
    n /= np.linalg.norm(n)
    t = time.time()
    polys = G.drop_envelopes(G.segments_to_polygons(*G.section_segments(V, F, L, c + req.offset_um * n, n)))
    if len(polys) < 3:
        return dict(cells=len(polys), empty=True, message="This cut misses the tissue. Move it towards the centre.")
    mask = G.rasterize(polys)
    out = dict(cells=len(polys), slice_ms=round((time.time() - t) * 1000), w=int(mask.shape[1]), h=int(mask.shape[0]),
               um_per_px=G.UM_PER_PX, mask=im.data_url(im.label_rgb(mask, lut, walls=True)),
               cap=im.data_url(im.cap_rgba(mask, lut)),             # the same cut, drawn on the 3D cut face
               corners=G.raster_corners(polys, req.offset_um * n, n))
    if req.paint:
        unknown = set(req.layers) - set(R.LAYERS)
        if unknown:
            raise HTTPException(422, f"Unknown paint layer(s) {sorted(unknown)}. Known layers: {list(R.LAYERS)}.")
        t = time.time()
        cfg = R.default_cfg()
        cfg["layers"].update(req.layers)
        r = R.render(mask, cfg, np.random.default_rng(req.seed))
        out.update(render_ms=round((time.time() - t) * 1000), polyt=im.data_url(im.gray(r["polyt"]), "jpeg"),
                   dapi=im.data_url(im.gray(r["dapi"]), "jpeg"), layers=cfg["layers"])
    return out


# ---------------------------------------------------------------- generate: your tissue → training pairs

UPLOADS = ROOT / "data" / "3d" / "uploads"


@app.post("/api/mesh")
def upload_mesh(file: UploadFile = File(...)):
    """A MorphoGraphX-style .ply with a per-face 'label' (one number per cell) → a mesh id for /api/slice and /api/generate."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(file.filename or "mesh").stem)[:40] or "mesh"
    if not (file.filename or "").lower().endswith(".ply"):
        raise HTTPException(422, "Send a .ply mesh exported from MorphoGraphX (faces carry a 'label' per cell).")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{stem}.ply"
    path.write_bytes(file.file.read())
    (UPLOADS / f"{stem}.npz").unlink(missing_ok=True)
    try:
        V, F, L = G.load_mesh(path)
    except Exception:
        path.unlink(missing_ok=True)
        raise HTTPException(422, "That .ply has no per-face 'label'. Export the mesh from MorphoGraphX with cell labels.")
    mid = f"up_{stem}"
    MESHES[mid] = path
    mesh.cache_clear()
    return dict(id=mid, name=file.filename, faces=int(len(F)), cells=int(len(np.unique(L[L > 0]))),
                size_um=[round(float(x), 1) for x in (V.max(0) - V.min(0))])


def read_mask_upload(f: UploadFile, scale: str):
    a = read_tiff(f, "Mask").astype(np.int32)
    return gen.to_work(a) if scale == "native" else a


@app.post("/api/paint")
def paint(mask: UploadFile = File(...), real: Optional[UploadFile] = File(None), scale: str = Form("native"),
          layers: str = Form("{}"), seed: int = Form(7)):
    """Your label mask (+ optionally the real PolyT of the same cells) → painted PolyT/DAPI, side by side with the real
    image and both intensity histograms. scale: 'native' (0.108 µm/px, shrunk 3×) or 'work' (already ≈ 0.32 µm/px)."""
    M = read_mask_upload(mask, scale)
    Rl = None
    if real is not None:
        Rn = read_tiff(real, "Real PolyT").astype(np.float32)
        Rl = pio.down_image(Rn, pio.F) if scale == "native" else Rn
        Rl = Rl[:M.shape[0], :M.shape[1]]
        if Rl.shape != M.shape:
            raise HTTPException(422, "The real PolyT and the mask must cover the same region at the same size.")
    t = time.time()
    p = gen.paint(M, json.loads(layers or "{}"), seed, Rl)
    out = dict(cells=int(len(np.unique(M)) - 1), w=int(M.shape[1]), h=int(M.shape[0]), render_ms=round((time.time() - t) * 1000),
               um_per_px=im.UM_PER_PX_NATIVE * pio.F, mask=im.data_url(im.outline_rgba(M, im.EXPERT)),
               polyt=im.data_url(im.gray(p["polyt"])), dapi=im.data_url(im.gray(p["dapi"])))
    if Rl is not None:
        out.update(real=im.data_url(im.gray(Rl)), hist=p["hist"])
    return out


@app.post("/api/generate")
def generate(n: int = Form(20), mesh_id: Optional[str] = Form(None), mask: Optional[UploadFile] = File(None),
             scale: str = Form("native"), layers: str = Form("{}"), seed: int = Form(0)):
    """N training pairs as a zip: random cuts through a mesh (mesh_id), or one mask painted N times."""
    from fastapi.responses import Response
    n = max(1, min(int(n), 100))
    lay = json.loads(layers or "{}")
    if mesh_id:
        if mesh_id not in MESHES or not MESHES[mesh_id].exists():
            raise HTTPException(404, f"Mesh '{mesh_id}' isn't on this machine. Upload it again.")
        data, k = gen.generate_zip(n, mesh_path=MESHES[mesh_id], layers=lay, seed=seed)
    elif mask is not None:
        data, k = gen.generate_zip(n, mask_w=read_mask_upload(mask, scale), layers=lay, seed=seed)
    else:
        raise HTTPException(422, "Pick a mesh (mesh_id) or send a label mask (mask).")
    return Response(data, media_type="application/zip", headers={
        "Content-Disposition": f'attachment; filename="wallflower_pairs_{k}.zip"', "X-Pairs": str(k)})


# ---------------------------------------------------------------- segmentation

def read_tiff(f: UploadFile, what: str):
    try:
        a = tifffile.imread(_io.BytesIO(f.file.read()))
    except Exception:
        raise HTTPException(422, f"{what}: that file isn't a TIFF. Export the {what} plane as .tif and try again.")
    a = np.squeeze(a)
    if a.ndim != 2:
        raise HTTPException(422, f"{what}: expected one 2D plane, got shape {a.shape}. Export a single channel and "
                                 f"a single z-plane.")
    if max(a.shape) > MAX_SIDE:
        raise HTTPException(413, f"{what}: {a.shape[1]}×{a.shape[0]} px is larger than {MAX_SIDE} px on a side. Crop a "
                                 f"region first (≈ {MAX_SIDE * im.UM_PER_PX_NATIVE:.0f} µm at 0.108 µm/px).")
    return a


def load_sample(name):
    s = SAMPLE.get(name)
    if s is None:
        raise HTTPException(404, f"Unknown sample '{name}'. Known: {list(SAMPLE)}.")
    y0, x0, N = s["window"]
    base = ROOT / "data/callus"
    full = base / f"images/callus_{s['n']}_polyt.tif"
    win = ROOT / f"data/demo/callus{s['n']}_y{y0}_x{x0}_{N}"          # this window, cut from the full images
    crop = ROOT / f"data/demo/callus{s['n']}_polyt_2048.tif"      # the 2,048 px top-left of the same window
    if full.exists():
        cut = lambda p: np.asarray(tifffile.memmap(p, mode="r")[y0:y0 + N, x0:x0 + N])
        polyt, dapi = cut(full), cut(base / f"images/callus_{s['n']}_dapi.tif")
        mask = cut(base / f"masks/callus_{s['n']}_masks.tif").astype(np.int32)
    elif Path(f"{win}_polyt.tif").exists():
        polyt, dapi, mask = (tifffile.imread(f"{win}_{k}.tif") for k in ("polyt", "dapi", "masks"))
        mask = mask.astype(np.int32)
    elif crop.exists():
        N = 2048
        polyt, dapi, mask = (tifffile.imread(ROOT / f"data/demo/callus{s['n']}_{k}_2048.tif") for k in ("polyt", "dapi", "masks"))
        mask = mask.astype(np.int32)
    else:
        raise HTTPException(404, f"Callus {s['n']} isn't on this machine. Copy data/callus/ (the full images) or "
                                 f"data/demo/callus{s['n']}_*_2048.tif here, or upload a PolyT TIFF instead.")
    x, y, gene = sample_transcripts(s["n"])
    k = (x >= x0) & (x < x0 + N) & (y >= y0) & (y < y0 + N)
    return polyt, dapi, mask, (x[k] - x0, y[k] - y0, gene[k])


@lru_cache(maxsize=2)
def sample_transcripts(n):
    """(x, y, gene) of a sample's filtered MERSCOPE transcripts, native px; empty if the file isn't here."""
    p = ROOT / f"data/callus/data/callus_{n}_transcripts_merscope_filtered.txt"
    if not p.exists():          # else a window's own rows (same columns, full-image coordinates), from data/demo/
        p = next(iter(sorted((ROOT / "data/demo").glob(f"callus{n}_y*_transcripts_filtered.txt"))), p)
    if not p.exists():
        return np.zeros(0), np.zeros(0), np.zeros(0, str)
    g = np.loadtxt(p, skiprows=1, usecols=(0,), dtype=str)
    xy = np.loadtxt(p, skiprows=1, usecols=(2, 3))
    return xy[:, 0], xy[:, 1], g


@app.post("/api/cancel")
def cancel():
    """Stop a running model script (Cancel button). Stock Cellpose runs in-process and finishes in seconds."""
    from psi import card as cards
    return dict(stopped=cards.cancel_scripts())


def script_predict(card, P, D):
    """Run a script card's own predict.py on native-resolution TIFFs, exactly as on the cluster → (labels, seconds)."""
    import tempfile
    from psi import card as cards
    with tempfile.TemporaryDirectory(prefix="cellstudio-") as tmp:
        tmp = Path(tmp)
        tifffile.imwrite(tmp / "polyt.tif", P)
        if D is not None:
            tifffile.imwrite(tmp / "dapi.tif", D)
        try:
            return cards.run_script(card, tmp / "polyt.tif", tmp / "dapi.tif" if D is not None else None,
                                    tmp / "pred.tif", log=lambda *a: None)
        except cards.CardError as e:
            if str(e).endswith("cancelled"):
                raise HTTPException(409, "Cancelled.") from e
            raise HTTPException(500, str(e).splitlines()[0] + " See the server log for the script's output.") from e


RUNS = {}                                     # run_id → (labels, µm/px, transcripts): the last few runs, for /export
BIG_COLOR = (251, 146, 60)                    # orange = "possibly two cells merged", as in Compare models


@app.post("/api/segment")
def segment(model: str = Form("stock"), sample: Optional[str] = Form(None),
            polyt: Optional[UploadFile] = File(None), dapi: Optional[UploadFile] = File(None),
            mask: Optional[UploadFile] = File(None), transcripts: Optional[UploadFile] = File(None)):
    tx = None
    if sample:
        P, D, M, tx = load_sample(sample)
    elif polyt is not None:
        P = read_tiff(polyt, "PolyT")
        D = read_tiff(dapi, "DAPI") if dapi is not None else None
        M = read_tiff(mask, "Expert mask").astype(np.int32) if mask is not None else None
        for other, what in ((D, "DAPI"), (M, "Expert mask")):
            if other is not None and other.shape != P.shape:
                raise HTTPException(422, f"{what} is {other.shape[1]}×{other.shape[0]} px but PolyT is "
                                         f"{P.shape[1]}×{P.shape[0]}. They must be the same region.")
        if transcripts is not None:
            try:
                tx = cells.read_transcripts(transcripts.file.read())
            except (ValueError, IndexError) as e:
                raise HTTPException(422, f"Transcripts: {e}.")
    else:
        raise HTTPException(422, "Send a PolyT TIFF (field 'polyt') or pick a recorded sample (field 'sample').")

    try:
        card, runner = registry.runner(model)
    except KeyError as e:
        raise HTTPException(404, e.args[0])
    if card["channels"] == "both" and D is None:
        raise HTTPException(422, f"Model '{model}' looks at PolyT and DAPI. Add the DAPI TIFF too.")
    with GPU:                                               # the laptop GPU serves one request at a time
        t = time.time()
        pred, cp_secs = script_predict(card, P, D) if runner is None else runner.run(P, D)
        secs = time.time() - t

    pred = pred.astype(np.int32)
    um = im.UM_PER_PX_NATIVE
    chk = cells.check(pred, um, M, tx)
    run_id = f"r{int(time.time() * 1000)}"
    RUNS[run_id] = (pred, um, tx)
    while len(RUNS) > 6:
        RUNS.pop(next(iter(RUNS)))

    f = max(1, int(np.ceil(max(P.shape) / DISPLAY_SIDE)))
    down = (lambda a: pio.down_mask(a, f)) if f > 1 else (lambda a: a)
    Pd = pio.down_image(P, f) if f > 1 else P.astype(np.float32)
    pred_d = down(pred)
    big_d = np.where(np.isin(pred_d, chk["big_cells"]), pred_d, 0)
    name = next(r for r in registry.public() if r["id"] == model)
    out = dict(run_id=run_id, model=model, describe=name["describe"], device=device(), seconds=round(secs, 1),
               cells=chk["cells"], size=[int(P.shape[0]), int(P.shape[1])], display_scale=f, um_per_px_display=um * f,
               polyt=im.data_url(im.gray(Pd)),
               outlines=im.data_url(im.outline_rgba(pred_d, im.STOCK if model == "stock" else im.OURS)),
               big=im.data_url(im.outline_rgba(big_d, BIG_COLOR)), check=chk,
               exports=["mask.tif", "cells.geojson"] + (["cell_by_gene.csv"] if tx is not None and len(tx[0]) else []))
    if D is not None:
        out["dapi"] = im.data_url(im.gray(pio.down_image(D, f) if f > 1 else D.astype(np.float32)))
    if M is not None:
        out["expert"] = im.data_url(im.outline_rgba(down(M), im.EXPERT))
        out["expert_check"] = cells.check(M, um, None, tx)
    if tx is not None and len(tx[0]):
        out["tx_dots"] = im.data_url(tx_dots(tx, P.shape, f))
    return out


def tx_dots(tx, shape, f):
    """RGBA image of the three most common genes' molecules at display size (like the recorded transcripts.png)."""
    x, y, gene = tx
    h, w = (shape[0] + f - 1) // f, (shape[1] + f - 1) // f
    img = np.zeros((h, w, 4), np.uint8)
    names, counts = np.unique(gene, return_counts=True)
    for g, col in zip(names[np.argsort(-counts)][:3], [(255, 200, 40), (80, 200, 255), (140, 255, 140)]):
        k = gene == g
        img[np.clip((y[k] / f).astype(int), 0, h - 1), np.clip((x[k] / f).astype(int), 0, w - 1)] = (*col, 255)
    return img


@app.get("/api/export/{run_id}/{name}")
def export(run_id: str, name: str):
    """Download a run's cells: mask.tif (label image, 0 = background), cells.geojson (polygons in µm) or
    cell_by_gene.csv (one row per cell, one column per gene)."""
    from fastapi.responses import Response
    if run_id not in RUNS:
        raise HTTPException(404, "That run is no longer on the server (it keeps the last 6). Run the image again.")
    L, um, tx = RUNS[run_id]
    head = {"Content-Disposition": f'attachment; filename="wallflower_{run_id}_{name}"'}
    if name == "mask.tif":
        buf = _io.BytesIO()
        tifffile.imwrite(buf, L.astype(np.uint32), compression="zlib")
        return Response(buf.getvalue(), media_type="image/tiff", headers=head)
    if name == "cells.geojson":
        return Response(cells.geojson(L, um), media_type="application/geo+json", headers=head)
    if name == "cell_by_gene.csv":
        if tx is None or not len(tx[0]):
            raise HTTPException(404, "This run has no transcripts. Add a transcript table (gene, x, y) to get a cell × gene table.")
        return Response(cells.cell_by_gene(L, um, tx), media_type="text/csv", headers=head)
    raise HTTPException(404, f"Unknown export '{name}'. Use mask.tif, cells.geojson or cell_by_gene.csv.")


# ---------------------------------------------------------------- the built site (optional)

DIST = ROOT / "web" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="site")
