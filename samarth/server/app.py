"""Cell Studio API: the live half of the web app. Everything heavy is psi/ code, called as-is.

    PYTHONPATH=$PWD .venv/bin/uvicorn server.app:app --port 8000          # API only (use with `npm run dev`)
    cd web && npm run build && cd .. && PYTHONPATH=$PWD .venv/bin/uvicorn server.app:app --port 8000
                                                                            # API + built site on one port

Routes (all JSON; images come back as data: URLs):
  GET  /api/health    device, models, meshes
  POST /api/slice     cut a mesh with a plane → outline mask (+ painted PolyT / DAPI with chosen layers)
  POST /api/segment   run a card on a recorded sample or an uploaded PolyT (+ DAPI, + expert mask) TIFF
The web app falls back to recorded files in web/public/data whenever this server isn't running.
"""
import io as _io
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
from server import imaging as im
from server.models import GPU, ROOT, Registry

MAX_SIDE = 2048                               # native px per side for uploads (a ~220 µm crop)
DISPLAY_SIDE = 800                            # images are sent back at most this wide
SAMPLE = dict(callus_1=dict(n=1, window=(3000, 4200, 2400)))   # = the recorded window (export_assets.py)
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
    z = np.load(p)
    V, F, L = z["vertices"], z["faces"], z["labels"]
    return V, F, L, V.astype(np.float64).mean(0), im.cell_lut(int(L.max()) + 1)


class SliceReq(BaseModel):
    mesh: str = "root"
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
               um_per_px=G.UM_PER_PX, mask=im.data_url(im.label_rgb(mask, lut)))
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
    cut = lambda p: np.asarray(tifffile.memmap(p)[y0:y0 + N, x0:x0 + N])
    polyt, dapi = cut(base / f"images/callus_{s['n']}_polyt.tif"), cut(base / f"images/callus_{s['n']}_dapi.tif")
    mask = cut(base / f"masks/callus_{s['n']}_masks.tif").astype(np.int32)
    tx = base / f"data/callus_{s['n']}_transcripts_merscope_filtered.txt"
    xy = np.loadtxt(tx, skiprows=1, usecols=(2, 3)) if tx.exists() else np.zeros((0, 2))
    k = (xy[:, 0] >= x0) & (xy[:, 0] < x0 + N) & (xy[:, 1] >= y0) & (xy[:, 1] < y0 + N)
    return polyt, dapi, mask, (xy[k, 0] - x0, xy[k, 1] - y0)


@app.post("/api/segment")
def segment(model: str = Form("stock"), sample: Optional[str] = Form(None), advise: bool = Form(True),
            polyt: Optional[UploadFile] = File(None), dapi: Optional[UploadFile] = File(None),
            mask: Optional[UploadFile] = File(None)):
    rna = None
    if sample:
        P, D, M, rna = load_sample(sample)
    elif polyt is not None:
        P = read_tiff(polyt, "PolyT")
        D = read_tiff(dapi, "DAPI") if dapi is not None else None
        M = read_tiff(mask, "Expert mask").astype(np.int32) if mask is not None else None
        for other, what in ((D, "DAPI"), (M, "Expert mask")):
            if other is not None and other.shape != P.shape:
                raise HTTPException(422, f"{what} is {other.shape[1]}×{other.shape[0]} px but PolyT is "
                                         f"{P.shape[1]}×{P.shape[0]}. They must be the same region.")
    else:
        raise HTTPException(422, "Send a PolyT TIFF (field 'polyt') or pick a recorded sample (field 'sample').")

    try:
        card, runner = registry.runner(model)
    except KeyError as e:
        raise HTTPException(404, e.args[0])
    if card["channels"] == "both" and D is None:
        raise HTTPException(422, f"Model '{model}' looks at PolyT and DAPI. Add the DAPI TIFF too.")
    if runner is None:
        raise HTTPException(501, f"Model '{model}' runs its own script; the live server doesn't run scripts yet.")

    with GPU:                                               # the laptop GPU serves one request at a time
        t = time.time()
        pred, cp_secs = runner.run(P, D)
        cellprob = None
        if advise:
            s = pio.F
            x = pio.down_image(P, s) if card["channels"] == "polyt" else np.stack(
                [pio.down_image(P, s), pio.down_image(D, s)], -1)
            res = runner.net.eval(x.astype(np.float32), channel_axis=-1 if x.ndim == 3 else None, diameter=None,
                                  batch_size=16, cellprob_threshold=card["cellprob_threshold"],
                                  flow_threshold=card["flow_threshold"])
            cellprob = np.asarray(res[1][2], np.float32)
        secs = time.time() - t

    f = max(1, int(np.ceil(max(P.shape) / DISPLAY_SIDE)))
    Pd = pio.down_image(P, f) if f > 1 else P.astype(np.float32)
    pred_d = pio.down_mask(pred, f) if f > 1 else pred
    out = dict(model=model, describe=registry.public()[[r["id"] for r in registry.public()].index(model)]["describe"],
               device=device(), seconds=round(secs, 1), cellpose_seconds=round(cp_secs, 1),
               cells=int(len(np.unique(pred)) - 1), size=[int(P.shape[0]), int(P.shape[1])], display_scale=f,
               um_per_px_display=im.UM_PER_PX_NATIVE * f,
               polyt=im.data_url(im.gray(Pd)), outlines=im.data_url(im.outline_rgba(pred_d, im.OURS if model != "stock"
                                                                                    else im.STOCK)))
    if D is not None:
        out["dapi"] = im.data_url(im.gray(pio.down_image(D, f) if f > 1 else D.astype(np.float32)))
    if M is not None:
        from psi import evaluate as ev
        sc, _ = ev.score_arrays(M, pred, [1e9, 2e9])
        s5 = sc["iou0.5"]
        out["score"] = dict(ap_strict=round(s5["AP_strict"], 3), tp=s5["TP"], fp=s5["FP_all"], fn=s5["FN"],
                            recall_by_size=s5["recall_team_bins"], expert_cells=sc["n_true"],
                            note="this crop only, strict AP@0.5; the official number is over whole samples")
        out["expert"] = im.data_url(im.outline_rgba(pio.down_mask(M, f) if f > 1 else M, im.EXPERT))
    if cellprob is not None:
        s = pio.F
        truth_w = pio.down_mask(M, s) if M is not None else None
        pred_w = pio.down_mask(pred, s)
        out["advisor"] = im.unsure_tiles(pio.down_image(P, s), cellprob[:pred_w.shape[0], :pred_w.shape[1]],
                                         pred_w, truth_w)
    if rna is not None and M is not None and len(rna[0]):
        out["rna"] = dict(molecules=int(len(rna[0])), same_cell_as_expert=round(im.same_cell_share(pred, M, *rna), 4))
    return out


# ---------------------------------------------------------------- the built site (optional)

DIST = ROOT / "web" / "dist"
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="site")
