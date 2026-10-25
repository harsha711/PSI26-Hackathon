"""What a biologist checks before trusting a segmentation, and the files they take away.

Shared by the live server (POST /api/segment, GET /api/export/...) and the recorder (web/scripts/record_segment.py), so
a recorded run and a live run report the same numbers and write the same files.

  check()          cell count, size histogram, unusually large cells (often two merged), transcripts per cell,
                   RNA in the same cell as the expert, score against the expert
  geojson()        one polygon per cell, in µm (QuPath / Xenium Ranger / napari read GeoJSON)
  cell_by_gene()   CSV: one row per cell, area, centre, total transcripts, then one column per gene
  read_transcripts()  a transcript table (gene, x, y in image pixels; MERSCOPE's filtered file has these columns)
"""
import io as _io
import json

import numpy as np
from skimage.measure import approximate_polygon, find_contours, regionprops

from server import imaging as im

AREA_BINS_UM2 = np.geomspace(20, 20000, 25)        # log bins: callus cells span ~100 to >10,000 µm²
TX_BINS = [0, 1, 5, 10, 20, 50, 100, 200, 500, 1000, 1e9]
BIG = 4.0                                          # "unusually large" = area above BIG × the median cell


def _areas(L):
    a = np.bincount(L.ravel())
    a[0] = 0
    return a


def check(L, um_per_px, expert=None, tx=None):
    """L: label image (0 = background). expert: label image of the same shape or None.
    tx: (x, y, gene) arrays in L's pixel frame or None. → JSON-ready dict."""
    a = _areas(L)
    ids = np.nonzero(a)[0]
    area = a[ids] * um_per_px ** 2
    med = float(np.median(area)) if len(area) else 0.0
    big = ids[area > BIG * med] if med else ids[:0]
    out = dict(cells=int(len(ids)), area_um2_median=round(med, 1),
               area_hist=np.histogram(area, AREA_BINS_UM2)[0].tolist(), area_bins_um2=[round(b, 1) for b in AREA_BINS_UM2],
               big_cells=[int(i) for i in big], big_rule=f"more than {BIG:g}× the median cell area")
    if expert is not None:
        from psi import evaluate as ev
        sc, _ = ev.score_arrays(expert, L, [1e9, 2e9])
        s5 = sc["iou0.5"]
        out["score"] = dict(ap_strict=round(s5["AP_strict"], 3), tp=s5["TP"], fp=s5["FP_all"], fn=s5["FN"],
                            expert_cells=sc["n_true"], recall_by_size=s5["recall_team_bins"])
    if tx is not None and len(tx[0]):
        x, y = np.asarray(tx[0]), np.asarray(tx[1])
        xi = np.clip(x.astype(int), 0, L.shape[1] - 1)
        yi = np.clip(y.astype(int), 0, L.shape[0] - 1)
        cell = L[yi, xi]
        per = np.bincount(cell, minlength=len(a))[ids]
        out["transcripts"] = dict(molecules=int(len(x)), in_a_cell=round(float((cell > 0).mean()), 4),
                                  per_cell_median=float(np.median(per)) if len(per) else 0.0,
                                  per_cell_hist=np.histogram(per, TX_BINS)[0].tolist(),
                                  per_cell_bins=[b if b < 1e9 else None for b in TX_BINS])
        if expert is not None:
            out["transcripts"]["same_cell_as_expert"] = round(im.same_cell_share(L, expert, x, y), 4)
    return out


def geojson(L, um_per_px, tolerance=1.0):
    """FeatureCollection with one Polygon per cell; coordinates in µm (x right, y down, origin = image corner)."""
    feats = []
    for r in regionprops(L):
        y0, x0 = r.bbox[:2]
        cs = find_contours(np.pad(r.image, 1).astype(np.uint8), 0.5)
        if not cs:
            continue
        c = approximate_polygon(max(cs, key=len), tolerance)
        ring = [[round((x0 + p[1] - 1) * um_per_px, 2), round((y0 + p[0] - 1) * um_per_px, 2)] for p in c]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        feats.append(dict(type="Feature", id=int(r.label), properties=dict(cell_id=int(r.label),
                          area_um2=round(r.area * um_per_px ** 2, 1)), geometry=dict(type="Polygon", coordinates=[ring])))
    return json.dumps(dict(type="FeatureCollection", features=feats), separators=(",", ":"))


def cell_by_gene(L, um_per_px, tx):
    """CSV text: cell_id, area_um2, centre_x_um, centre_y_um, transcripts, <gene columns…>. tx = (x, y, gene)."""
    props = regionprops(L)
    x, y, gene = tx
    xi = np.clip(np.asarray(x).astype(int), 0, L.shape[1] - 1)
    yi = np.clip(np.asarray(y).astype(int), 0, L.shape[0] - 1)
    cell = L[yi, xi]
    keep = cell > 0
    genes, gidx = np.unique(np.asarray(gene)[keep], return_inverse=True)
    row = {r.label: i for i, r in enumerate(props)}
    M = np.zeros((len(props), len(genes)), np.int32)
    np.add.at(M, (np.array([row[c] for c in cell[keep]], int), gidx), 1)
    buf = _io.StringIO()
    buf.write(",".join(["cell_id", "area_um2", "centre_x_um", "centre_y_um", "transcripts", *genes]) + "\n")
    for i, r in enumerate(props):
        cy, cx = r.centroid
        buf.write(f"{r.label},{r.area * um_per_px ** 2:.1f},{cx * um_per_px:.2f},{cy * um_per_px:.2f},{M[i].sum()},"
                  + ",".join(map(str, M[i])) + "\n")
    return buf.getvalue()


def read_transcripts(data: bytes):
    """A CSV/TSV with a header containing gene, x, y (pixels of the uploaded image). → (x, y, gene) or ValueError."""
    text = data.decode("utf-8", "replace").splitlines()
    if not text:
        raise ValueError("the transcript file is empty")
    sep = "\t" if "\t" in text[0] else ","
    head = [h.strip().strip('"').lower() for h in text[0].split(sep)]
    try:
        gi, xi, yi = head.index("gene"), head.index("x"), head.index("y")
    except ValueError:
        raise ValueError(f"the transcript table needs columns gene, x, y (in pixels of your image); found {head[:6]}")
    rows = [ln.split(sep) for ln in text[1:] if ln.strip()]
    gene = np.array([r[gi].strip().strip('"') for r in rows])
    x = np.array([float(r[xi]) for r in rows])
    y = np.array([float(r[yi]) for r in rows])
    return x, y, gene
