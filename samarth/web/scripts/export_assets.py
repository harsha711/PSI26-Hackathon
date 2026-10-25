"""Export the real data the Cell Studio web mock replays (no backend needed).

    PYTHONPATH=$PWD .venv/bin/python web/scripts/export_assets.py [--skip-cellpose] [--skip-mesh] [--skip-segment]
        [--mesh callus|root] [--axes tilted,x,y,top]

Writes web/public/data/:
  segment/   callus 1 window at 1/3 size: PolyT + DAPI channels, expert / stock outline overlays,
             transcript dots, uncertainty tiles, numbers (segment.json)
  mesh/      the 3D mesh decimated cell by cell → <mesh>.glb (vertex colour = cell colour)
  sweep/     30 parallel cuts through it: label mask + painted PolyT / DAPI per cut (sweep.json names the mesh)
  sweep_x/, sweep_y/, sweep_top/   the same along X, Y and from the top (the 3D view's Section choices)
The default mesh is callus (data/3d/callus.npz, made by web/scripts/callus_mesh.py); --mesh root uses tutorial.npz.
Everything comes from psi/ (slicer, painter, Cellpose wrapper); nothing is hand-drawn.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile
import imageio.v3 as iio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from psi import geometry as G, render as R, io  # noqa: E402

from server.imaging import (EXPERT, STOCK, UM_PER_PX_NATIVE, cap_rgba, cell_lut, gray, label_rgb, norm,  # noqa: E402
                            outline_rgba, same_cell_share, unsure_tiles)
from server.imaging import match_counts as match_f1  # noqa: E402

OUT = ROOT / "web" / "public" / "data"
Y0, X0, N = 3000, 4200, 2400                  # dense, fully annotated callus 1 window (native px); = server SAMPLE
F = io.F                                      # working scale (3×)
GENES = {"gene_57": (255, 200, 40), "gene_480": (80, 200, 255), "gene_59": (140, 255, 140)}


def segment_assets(skip_cellpose):
    out = OUT / "segment"
    out.mkdir(parents=True, exist_ok=True)
    p = tifffile.memmap(ROOT / "data/callus/images/callus_1_polyt.tif")
    d = tifffile.memmap(ROOT / "data/callus/images/callus_1_dapi.tif")
    m = tifffile.memmap(ROOT / "data/callus/masks/callus_1_masks.tif")
    P = io.down_image(np.asarray(p[Y0:Y0 + N, X0:X0 + N], np.float32), F)
    D = io.down_image(np.asarray(d[Y0:Y0 + N, X0:X0 + N], np.float32), F)
    M = io.down_mask(np.asarray(m[Y0:Y0 + N, X0:X0 + N]), F)
    iio.imwrite(out / "polyt.png", gray(P))
    iio.imwrite(out / "dapi.png", gray(D))
    iio.imwrite(out / "expert.png", outline_rgba(M, EXPERT))
    info = dict(sample="callus_1", window_native=[Y0, X0, N], scale=F, size=list(P.shape),
                um_per_px=UM_PER_PX_NATIVE * F, expert_cells=int(len(np.unique(M)) - 1))

    # transcripts: dots for the 3 most common genes + "same cell as expert" for stock
    t = np.loadtxt(ROOT / "data/callus/data/callus_1_transcripts_merscope_filtered.txt", skiprows=1, usecols=(2, 3))
    g = np.loadtxt(ROOT / "data/callus/data/callus_1_transcripts_merscope_filtered.txt", skiprows=1, usecols=(0,), dtype=str)
    sel = (t[:, 0] >= X0) & (t[:, 0] < X0 + N) & (t[:, 1] >= Y0) & (t[:, 1] < Y0 + N)
    tx, ty, tg = (t[sel, 0] - X0) / F, (t[sel, 1] - Y0) / F, g[sel]
    dots = np.zeros(P.shape + (4,), np.uint8)
    for gene, c in GENES.items():
        k = tg == gene
        yy, xx = ty[k].astype(int).clip(0, P.shape[0] - 2), tx[k].astype(int).clip(0, P.shape[1] - 2)
        for dy in (0, 1):
            for dx in (0, 1):
                dots[yy + dy, xx + dx] = (*c, 255)
    iio.imwrite(out / "transcripts.png", dots)
    yi, xi = ty.astype(int).clip(0, M.shape[0] - 1), tx.astype(int).clip(0, M.shape[1] - 1)
    exp_lab = M[yi, xi]
    info["transcripts"] = dict(in_window=int(sel.sum()), genes=int(len(set(tg))),
                               in_expert_cell=round(float((exp_lab > 0).mean()), 4),
                               top=[dict(gene=k, n=int((tg == k).sum())) for k in GENES])

    if not skip_cellpose:
        from psi import cp
        t0 = time.time()
        net = cp.model(gpu=True)
        res = net.eval(P.astype(np.float32), diameter=None, batch_size=16)
        S = res[0].astype(np.int32)
        cellprob = np.asarray(res[1][2], np.float32)
        secs = time.time() - t0
        iio.imwrite(out / "stock.png", outline_rgba(S, STOCK))
        # where would more annotation help? share of tissue pixels where the model is unsure
        tissue = norm(P, gamma=1) > 0.08
        unsure = (np.abs(cellprob) < 1.5) & tissue
        k = 6
        h, w = P.shape[0] // k, P.shape[1] // k
        tiles = []
        for r in range(k):
            for c in range(k):
                sl = (slice(r * h, (r + 1) * h), slice(c * w, (c + 1) * w))
                u = float(unsure[sl].mean())
                sm = match_f1(S[sl], M[sl])
                f1 = 2 * sm["tp"] / max(1, 2 * sm["tp"] + sm["fp"] + sm["fn"])
                tiles.append(dict(r=r, c=c, unsure=round(u, 4), stock_f1=round(f1, 3)))
        order = sorted(range(len(tiles)), key=lambda i: -tiles[i]["unsure"])
        for rank, i in enumerate(order[:9]):
            tiles[i]["rank"] = rank + 1
        u = np.array([t_["unsure"] for t_ in tiles]); f = np.array([t_["stock_f1"] for t_ in tiles])
        rho = float(np.corrcoef(np.argsort(np.argsort(u)), np.argsort(np.argsort(f)))[0, 1])
        sm = match_f1(S, M)
        lab = S[yi, xi]
        # same-cell agreement: map each stock cell to the expert cell it overlaps most
        best = {}
        kk = (S > 0) & (M > 0)
        pairs, cnt = np.unique(np.stack([S[kk], M[kk]]), axis=1, return_counts=True)
        for (a, b), n_ in zip(pairs.T, cnt):
            if n_ > best.get(a, (0, 0))[1]:
                best[a] = (b, n_)
        mapped = np.array([best.get(l, (0, 0))[0] if l > 0 else 0 for l in lab])
        same = float(((mapped == exp_lab) & (exp_lab > 0)).mean())
        info["stock"] = dict(cells=int(len(np.unique(S)) - 1), seconds=round(secs, 1), tp=sm["tp"], fp=sm["fp"],
                             fn=sm["fn"], ap50_window=round(sm["tp"] / max(1, sm["tp"] + sm["fp"] + sm["fn"]), 3),
                             rna_same_cell_as_expert=round(same, 4))
        info["advisor"] = dict(grid=k, tiles=tiles, rule="share of tissue pixels with |cellprob| < 1.5 (stock model)",
                               spearman_unsure_vs_f1=round(rho, 3))
        print(f"stock: {info['stock']}  advisor rho={rho:.2f}")
    elif (out / "segment.json").exists():          # keep the recorded Cellpose numbers when skipping the model
        prev = json.loads((out / "segment.json").read_text())
        info.update({k: prev[k] for k in ("stock", "advisor") if k in prev})
    (out / "segment.json").write_text(json.dumps(info, indent=1))


MESH_NPZ = {"callus": ROOT / "data/3d/callus.npz", "root": ROOT / "data/3d/tutorial.npz"}


def mesh_lut(z):
    """The mesh's own colour table (callus: by cell size, from callus_mesh.py), else muted random colours."""
    return z["lut"].astype(np.float64) if "lut" in z.files else cell_lut(int(z["labels"].max()) + 1)


def mesh_assets(name):
    """The 3D model for Generate: every cell at full slicing detail (≈ 830 triangles per cell for callus, cuts match the
    delivered mesh at 99 %), packed as delivered (no shrink), one merged mesh. Vertex colour = the cell's colour;
    custom attribute _cid = cell label, which the viewer turns into cell-boundary lines. Compressed with meshopt
    (gltf-transform), which three.js / drei decode."""
    import subprocess
    import trimesh
    out = OUT / "mesh"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(MESH_NPZ[name])
    V, Fc, L = z["vertices"].astype(np.float64), z["faces"].astype(np.int64), z["labels"]
    c = V.mean(0)
    lut = mesh_lut(z)
    t0 = time.time()
    vlab = np.zeros(len(V), np.int64)
    vlab[Fc.ravel()] = np.repeat(L, 3)
    fn = np.cross(V[Fc[:, 1]] - V[Fc[:, 0]], V[Fc[:, 2]] - V[Fc[:, 0]])
    acc = np.zeros_like(V)
    for k in range(3):
        np.add.at(acc, Fc[:, k], fn)
    N = acc / np.maximum(np.linalg.norm(acc, axis=1, keepdims=True), 1e-12)
    col = np.concatenate([(lut[vlab] * 255).astype(np.uint8), np.full((len(V), 1), 255, np.uint8)], 1)
    m = trimesh.Trimesh((V - c).astype(np.float32), Fc, vertex_normals=N, vertex_colors=col, process=False)
    m.vertex_attributes["_cid"] = vlab.astype(np.uint16)
    raw = out / f"{name}_raw.glb"
    raw.write_bytes(trimesh.exchange.gltf.export_glb(trimesh.Scene(m), include_normals=True))
    subprocess.run(["npx", "--yes", "@gltf-transform/cli@4.2.1", "meshopt", str(raw), str(out / f"{name}.glb")],
                   check=True, capture_output=True)
    raw.unlink()
    print(f"mesh: {len(Fc):,} triangles, {len(np.unique(L)):,} cells, {time.time() - t0:.0f}s, "
          f"{(out / f'{name}.glb').stat().st_size / 1e6:.1f} MB")
    return c, lut


# Section directions offered by the 3D view. Each normal points toward the default camera, so the cut face faces it.
AXES = {"tilted": ("sweep", [0.35, 0.25, 1.0]), "x": ("sweep_x", [1, 0, 0]), "y": ("sweep_y", [0, -1, 0]),
        "top": ("sweep_top", [0, 0, 1])}


def sweep_assets(name, c, lut, axis="tilted", n_frames=30):
    folder, n = AXES[axis]
    out = OUT / folder
    if out.exists():
        for f in out.iterdir():
            f.unlink()
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(MESH_NPZ[name])
    V, Fc, L = z["vertices"], z["faces"], z["labels"]
    n = np.array(n, np.float64); n /= np.linalg.norm(n)
    s = (V - c) @ n
    lo, hi = np.percentile(s, [8, 92])
    frames = []
    for i, off in enumerate(np.linspace(lo, hi, n_frames)):
        t0 = time.time()
        lab, p1, p2 = G.section_segments(V, Fc, L, c + off * n, n)
        polys = G.drop_envelopes(G.segments_to_polygons(lab, p1, p2))
        if len(polys) < 3:
            continue
        mask = G.rasterize(polys)
        secs = time.time() - t0
        iio.imwrite(out / f"mask_{i:02d}.png", label_rgb(mask, lut, walls=True))
        iio.imwrite(out / f"cap_{i:02d}.png", cap_rgba(mask, lut))
        corners = G.raster_corners(polys, off * n, n)          # relative to the mesh centre, like the 3D model
        r = R.render(mask, R.default_cfg(), np.random.default_rng(7))
        iio.imwrite(out / f"polyt_{i:02d}.jpg", gray(r["polyt"]), quality=88)
        iio.imwrite(out / f"dapi_{i:02d}.jpg", gray(r["dapi"]), quality=88)
        frames.append(dict(i=i, offset_um=round(float(off), 2), cells=len(polys), w=mask.shape[1], h=mask.shape[0], corners=corners,
                           slice_seconds=round(secs, 3)))
        print(f"cut {i:02d}: offset {off:+.1f} µm, {len(polys)} cells, {secs:.2f}s")
    info = json.loads(MESH_NPZ[name].with_suffix(".json").read_text()) if MESH_NPZ[name].with_suffix(".json").exists() else {}
    cs = info.get("cell_size_um")
    if cs:      # legend stops for the viewer: the same viridis range callus_mesh.py coloured the cells with
        from matplotlib import colormaps
        ts = np.linspace(0, 1, 6)
        cs = {**cs, "stops": ["#%02x%02x%02x" % tuple(int(255 * x) for x in colormaps["viridis"](1.0 + t * (0.18 - 1.0))[:3]) for t in ts]}
    (out / "sweep.json").write_text(json.dumps(dict(mesh=name, axis=axis, glb=f"/data/mesh/{name}.glb", info=info, legend=cs,
                                                    cells=int(len(np.unique(L))), normal=n.round(5).tolist(), center=c.round(3).tolist(),
                                                    um_per_px=G.UM_PER_PX, frames=frames), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cellpose", action="store_true")
    ap.add_argument("--skip-mesh", action="store_true")
    ap.add_argument("--skip-segment", action="store_true")
    ap.add_argument("--mesh", default="callus", choices=sorted(MESH_NPZ))
    ap.add_argument("--axes", default="tilted", help="comma list of " + ",".join(AXES))
    a = ap.parse_args()
    if not a.skip_segment:
        segment_assets(a.skip_cellpose)
    if not a.skip_mesh:
        c, lut = mesh_assets(a.mesh)
    else:
        z = np.load(MESH_NPZ[a.mesh])
        c, lut = z["vertices"].astype(np.float64).mean(0), mesh_lut(z)
    for axis in a.axes.split(","):
        sweep_assets(a.mesh, c, lut, axis)


if __name__ == "__main__":
    main()
