"""Geometry for the 3D tissue view (web/src/lib/wallLight.ts), from the labelled callus mesh.

    PYTHONPATH=$PWD ../../.venv/bin/python web/scripts/tissue3d_assets.py [--mesh callus]

Each cell in the MorphoGraphX mesh is its own closed shell. Per cell: gentle decimation, then Taubin smoothing, which
also softens the facets (aggressive decimation leaves spikes). Loose cells and small clumps not attached to the main
tissue are dropped. The model is centred on the mesh's vertex mean, the same frame as mesh/<mesh>.glb and the
sweep*.json cuts, so cut offsets in µm line up with the recorded 2D cuts.

Writes web/public/data/tissue3d/: <mesh>.json (meta + per-cell stats and lut colour) and <mesh>_{pos,idx,cell}.bin
(positions quantized to uint16 over the bounding box, uint32 triangle indices, uint16 cell index per vertex).
"""
import argparse
import json
from pathlib import Path

import fast_simplification
import numpy as np
import trimesh
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "data" / "tissue3d"
MESH_NPZ = {"callus": ROOT / "data/3d/callus.npz", "root": ROOT / "data/3d/tutorial.npz"}

KEEP = 0.25         # fraction of triangles kept per cell
MIN_TRIS = 160      # small cells keep at least this many
EXTERIOR_GAP = 3.0  # µm; a vertex with no other cell this close is on the tissue's outer skin
CONTACT = 1.5       # µm; two cells whose shells come this close are neighbours
MIN_CLUMP = 20      # drop loose cells and small clumps not attached to the main tissue


def cell_shells(V, F, L):
    order = np.argsort(L, kind="stable")
    F, L = F[order], L[order]
    starts = np.flatnonzero(np.r_[True, L[1:] != L[:-1]])
    for s, e in zip(starts, np.r_[starts[1:], len(L)]):
        used, inv = np.unique(F[s:e], return_inverse=True)
        yield L[s], V[used], inv.reshape(-1, 3).astype(np.int64)


def main(name):
    z = np.load(MESH_NPZ[name])
    V, F, L = z["vertices"].astype(np.float64), z["faces"], z["labels"]
    center = V.mean(0)
    lut = z["lut"].astype(np.float64) if "lut" in z.files else np.full((int(L.max()) + 1, 3), 0.55)

    # outer-skin vertices: no other cell nearby
    vlab = np.zeros(len(V), np.int64)
    vlab[F.ravel()] = np.repeat(L, 3)
    d, j = cKDTree(V).query(V, k=24, distance_upper_bound=EXTERIOR_GAP)
    jj = np.minimum(j, len(V) - 1)
    exterior = ~((vlab[jj] != vlab[:, None]) & np.isfinite(d)).any(1)
    skin = cKDTree(V[exterior][:: max(1, exterior.sum() // 200000)])
    outer = set(np.unique(vlab[exterior]).tolist())

    # contact graph → neighbour counts, and which cells belong to a clump big enough to keep
    rows, cols = np.nonzero((d < CONTACT) & (vlab[jj] != vlab[:, None]))
    a, b = vlab[rows], vlab[jj[rows, cols]]
    pairs = np.unique(np.stack([np.minimum(a, b), np.maximum(a, b)], 1), axis=0)
    n = int(L.max()) + 1
    neighbours = np.bincount(pairs.ravel(), minlength=n)
    _, comp = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)), directed=False)
    keep = np.bincount(comp, minlength=n)[comp] >= MIN_CLUMP

    pos, idx, cid, stats = [], [], [], []
    nv = 0
    for label, v, f in cell_shells(V, F, L):
        if not keep[label]:
            continue
        m = trimesh.Trimesh(v, f, process=False)
        if m.volume < 0:
            m.invert()
        target = 1 - max(KEEP, min(1.0, MIN_TRIS / len(m.faces)))
        if target > 0.05:  # agg < 5 barely decimates (fast_simplification stops early)
            v2, f2 = fast_simplification.simplify(m.vertices, m.faces, target_reduction=target, agg=5)
            m = trimesh.Trimesh(v2, f2, process=False)
        trimesh.smoothing.filter_taubin(m, iterations=8)
        c = m.vertices.mean(0)
        ev = np.sort(np.linalg.eigvalsh(np.cov((m.vertices - c).T)))
        vol = abs(m.volume)
        stats.append({
            "label": int(label),
            "volume": round(float(vol), 1),
            "diameter": round(float((6 * vol / np.pi) ** (1 / 3)), 2),
            "elongation": round(float(np.sqrt(ev[2] / max(ev[0], 1e-9))), 3),
            "depth": round(float(skin.query(c)[0]), 2),
            "neighbours": int(neighbours[label]),
            "outer": int(label) in outer,
            "color": [round(float(x), 4) for x in lut[label]],
        })
        pos.append(m.vertices - center)
        idx.append(m.faces + nv)
        cid.append(np.full(len(m.vertices), len(stats) - 1))
        nv += len(m.vertices)

    P = np.concatenate(pos)
    lo, hi = P.min(0), P.max(0)
    OUT.mkdir(parents=True, exist_ok=True)
    np.round((P - lo) / (hi - lo) * 65535).astype(np.uint16).tofile(OUT / f"{name}_pos.bin")
    np.concatenate(idx).astype(np.uint32).tofile(OUT / f"{name}_idx.bin")
    np.concatenate(cid).astype(np.uint16).tofile(OUT / f"{name}_cell.bin")
    meta = {"mesh": name, "center": center.round(3).tolist(), "lo": lo.round(4).tolist(), "hi": hi.round(4).tolist(),
            "cells": len(stats), "vertices": len(P), "triangles": int(sum(len(i) for i in idx)), "units": "µm",
            "files": {k: f"{name}_{k}.bin" for k in ("pos", "idx", "cell")}, "stats": stats}
    (OUT / f"{name}.json").write_text(json.dumps(meta))
    mb = sum((OUT / f).stat().st_size for f in meta["files"].values()) / 1e6
    print(f"{name}: {len(stats)} cells (dropped {len(np.unique(L)) - len(stats)} loose), {len(P):,} vertices, "
          f"{meta['triangles']:,} triangles, {mb:.1f} MB")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mesh", default="callus", choices=sorted(MESH_NPZ))
    main(ap.parse_args().mesh)
