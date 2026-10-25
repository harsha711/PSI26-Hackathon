"""Export the real data the Cell Studio web mock replays (no backend needed).

    PYTHONPATH=$PWD .venv/bin/python web/scripts/export_assets.py [--skip-cellpose] [--skip-mesh]

Writes web/public/data/:
  segment/   callus 1 window at 1/3 size: PolyT + DAPI channels, expert / stock outline overlays,
             transcript dots, uncertainty tiles, numbers (segment.json)
  mesh/      root mesh decimated cell by cell → root.glb (vertex colour = cell colour)
  sweep/     30 parallel cuts through the root mesh: label mask + painted PolyT / DAPI per cut (sweep.json)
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

from server.imaging import (EXPERT, STOCK, UM_PER_PX_NATIVE, cell_lut, gray, label_rgb, norm,  # noqa: E402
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


def mesh_assets():
    import trimesh
    import fast_simplification as fs
    out = OUT / "mesh"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(ROOT / "data/3d/tutorial.npz")
    V, Fc, L = z["vertices"].astype(np.float64), z["faces"], z["labels"]
    c = V.mean(0)
    lut = cell_lut(L.max() + 1)
    parts = []
    t0 = time.time()
    for lab in np.unique(L):
        f = Fc[L == lab]
        if len(f) < 4:
            continue
        used, inv = np.unique(f, return_inverse=True)
        v = V[used] - c
        f2 = inv.reshape(-1, 3)
        if len(f2) > 120:
            v, f2 = fs.simplify(v.astype(np.float32), f2.astype(np.int32), target_reduction=0.88)
        col = np.tile(np.append((lut[lab] * 255).astype(np.uint8), 255), (len(v), 1))
        parts.append(trimesh.Trimesh(v, f2, vertex_colors=col, process=False))
    mesh = trimesh.util.concatenate(parts)
    mesh.export(out / "root.glb")
    print(f"mesh: {len(Fc)} → {len(mesh.faces)} faces, {time.time() - t0:.0f}s, "
          f"{(out / 'root.glb').stat().st_size / 1e6:.1f} MB")
    return c, lut


def sweep_assets(c, lut, n_frames=30):
    out = OUT / "sweep"
    out.mkdir(parents=True, exist_ok=True)
    z = np.load(ROOT / "data/3d/tutorial.npz")
    V, Fc, L = z["vertices"], z["faces"], z["labels"]
    n = np.array([0.35, 0.25, 1.0]); n /= np.linalg.norm(n)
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
        iio.imwrite(out / f"mask_{i:02d}.png", label_rgb(mask, lut))
        r = R.render(mask, R.default_cfg(), np.random.default_rng(7))
        iio.imwrite(out / f"polyt_{i:02d}.jpg", gray(r["polyt"]), quality=88)
        iio.imwrite(out / f"dapi_{i:02d}.jpg", gray(r["dapi"]), quality=88)
        frames.append(dict(i=i, offset_um=round(float(off), 2), cells=len(polys), w=mask.shape[1], h=mask.shape[0],
                           slice_seconds=round(secs, 3)))
        print(f"cut {i:02d}: offset {off:+.1f} µm, {len(polys)} cells, {secs:.2f}s")
    (out / "sweep.json").write_text(json.dumps(dict(normal=n.round(5).tolist(), center=c.round(3).tolist(),
                                                    um_per_px=G.UM_PER_PX, frames=frames), indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-cellpose", action="store_true")
    ap.add_argument("--skip-mesh", action="store_true")
    a = ap.parse_args()
    segment_assets(a.skip_cellpose)
    if not a.skip_mesh:
        c, lut = mesh_assets()
    else:
        V = np.load(ROOT / "data/3d/tutorial.npz")["vertices"].astype(np.float64)
        c, lut = V.mean(0), cell_lut(int(np.load(ROOT / "data/3d/tutorial.npz")["labels"].max()) + 1)
    sweep_assets(c, lut)


if __name__ == "__main__":
    main()
