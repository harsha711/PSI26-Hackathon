"""The callus 3D mesh for Generate: organizers' callus.ply → a demo-sized mesh the laptop can cut live.

    PYTHONPATH=$PWD ../.venv/bin/python web/scripts/callus_mesh.py ~/Downloads/callus.ply

callus.ply (MorphoGraphX 2.0 "Marching Cube 3D" export: one smoothed, closed surface per segmented cell of a
700 × 1024 × 1024 confocal stack; 2,048 labels, 36 M triangles, 1.7 GB text) is parsed once to
data/3d/full/callus_full.npz. Its coordinates are stack voxels centred on 0 (x and y span exactly 1024), not µm.
  - Label 525 is dropped: it is the segmented background around the tissue, not a cell (training dropped it with
    geometry.drop_envelopes).
  - Label 2056 is dropped: ≈ 122 µm across and wrapping other cells in cuts (drop_envelopes removes it from cuts too).
  - Cells that touch the edge of the scanned volume are dropped: the stack cut them, so they end in flat caps
    (the box-shaped sides, and straight edges in 2D cuts).
  - Voxels → µm: the mesh is scaled until the median cut cell matches the median expert cell of the callus 1 window
    (112 µm²). That gives ≈ 0.39 µm per voxel, the team's estimate of the stack's voxel size; the TIFF stores none.
  - Each cell's size (equivalent diameter from its enclosed volume) is stored with a colour table (viridis: small =
    light, large = dark), so the 3D view and the 2D cut maps colour cells by size. Small cells sit at the surface,
    large vacuolated ones inside.
Each cell's surface is simplified on its own (≈ 900 triangles instead of ≈ 6,800), which keeps every cell a closed
surface, so cuts stay exact polygons; check_cuts() compares a few cuts against the full mesh.
Output: data/3d/callus.npz (vertices in µm, centred; faces; labels; size_um and lut indexed by label) + callus.json,
which the server lists as mesh "callus".
"""
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from psi import geometry as G  # noqa: E402

FULL = ROOT / "data/3d/full/callus_full.npz"
OUT = ROOT / "data/3d/callus.npz"
ENVELOPE = 525
# Label 2056 isn't a cell either: ≈ 122 µm across (every other label ≤ ~45 µm) and, in cuts, its outline wraps other
# cells, so geometry.drop_envelopes removes it from every training cut. Dropped here too, so the 3D view and the cuts agree.
NONCELLS = (2056,)
REAL_MEDIAN_AREA = 112.0                      # µm², expert cells in the callus 1 window (Segment → Check)
NORMAL = np.array([0.35, 0.25, 1.0]) / np.linalg.norm([0.35, 0.25, 1.0])   # = server DEFAULT_NORMAL
KEEP = 0.13                                   # share of each cell's triangles kept
BOX = (np.array([-511.5, -511.5, -349.5]), np.array([512.5, 512.5, 350.5]))   # the stack, in voxels (1024² × 700)
EDGE = 1.5                                    # voxels: a cell this close to the box was cut by it
CMAP = (1.0, 0.18)                            # viridis range used: small cells → 1.0 (yellow), large → 0.18 (indigo)


def parse_ply(src):
    """ASCII MorphoGraphX PLY (vertex: x y z label signal; face: 3 a b c label) → V, F, L. Both element lines carry
    five numbers, so the whole body parses as one flat array (~1 min for callus.ply)."""
    with open(src, "rb") as f:
        while (line := f.readline().strip()) != b"end_header":
            if line.startswith(b"element vertex"):
                nv = int(line.split()[-1])
            if line.startswith(b"element face"):
                nf = int(line.split()[-1])
        body = f.read()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = np.fromstring(body, dtype=np.float64, sep=" ")
    assert a.size == 5 * (nv + nf), "expected 'x y z label signal' vertices and '3 a b c label' faces"
    v, fc = a[: 5 * nv].reshape(nv, 5), a[5 * nv:].reshape(nf, 5)
    return v[:, :3].astype(np.float32), fc[:, 1:4].astype(np.int32), fc[:, 4].astype(np.int32)


def simplify_cells(V, F, L):
    import fast_simplification as fs
    vs, fs_, ls, off = [], [], [], 0
    order = np.argsort(L, kind="stable")
    labs, start = np.unique(L[order], return_index=True)
    for lab, a, b in zip(labs, start, list(start[1:]) + [len(order)]):
        f = F[order[a:b]]
        used, inv = np.unique(f, return_inverse=True)
        v, f2 = V[used], inv.reshape(-1, 3).astype(np.int32)
        if len(f2) > 400:
            v, f2 = fs.simplify(v.astype(np.float32), f2, target_reduction=1 - KEEP)
        vs.append(v); fs_.append(f2 + off); ls.append(np.full(len(f2), lab, np.int32)); off += len(v)
    return np.concatenate(vs).astype(np.float32), np.concatenate(fs_).astype(np.int32), np.concatenate(ls)


def at_box_edge(V, F, L):
    """Labels with any vertex within EDGE voxels of the scanned volume's sides."""
    lo, hi = BOX
    near = ((V - lo) < EDGE).any(1) | ((hi - V) < EDGE).any(1)
    return np.unique(L[near[F].any(1)])


def volumes(V, F, L):
    """Enclosed volume per label (closed surfaces: sum of signed tetrahedra against the origin)."""
    a, b, c = (V[F[:, k]].astype(np.float64) for k in range(3))
    t = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    labs, inv = np.unique(L, return_inverse=True)
    return labs, np.abs(np.bincount(inv, t))


def size_lut(labs, size_um):
    """Colour per label by cell size: viridis over the 5th–95th percentile, small = light. Index = label."""
    from matplotlib import colormaps
    lo, hi = np.percentile(size_um, [5, 95])
    t = np.clip((size_um - lo) / (hi - lo), 0, 1)
    lut = np.full((int(labs.max()) + 1, 3), 0.35)
    lut[labs] = colormaps["viridis"](CMAP[0] + t * (CMAP[1] - CMAP[0]))[:, :3]
    return lut, float(lo), float(hi)


def cut(V, F, L, c, off):
    return G.drop_envelopes(G.segments_to_polygons(*G.section_segments(V, F, L, c + off * NORMAL, NORMAL)))


def median_area(V, F, L, c, offs):
    a = [p.area for off in offs for ps in cut(V, F, L, c, off).values() for p in ps[:1]]
    return float(np.median(a))


def check_cuts(full, small, c, offs):
    """Same planes through the full and the simplified mesh: cells found and outline overlap per cell."""
    rows = []
    for off in offs:
        a, b = cut(*full, c, off), cut(*small, c, off)
        ious = []
        for k in set(a) & set(b):
            pa, pb = a[k][0], b[k][0]
            u = pa.union(pb).area
            ious.append(pa.intersection(pb).area / u if u else 0)
        rows.append((off, len(a), len(b), float(np.median(ious)) if ious else 0))
        print(f"   cut {off:+6.0f} µm: {len(a)} cells full, {len(b)} simplified, median outline overlap {rows[-1][3]:.3f}")
    return rows


def main(src):
    t = time.time()
    if not FULL.exists():
        FULL.parent.mkdir(parents=True, exist_ok=True)
        V, F, L = parse_ply(src)
        np.savez(FULL, vertices=V, faces=F, labels=L)
        print(f"parsed {src}: {len(V):,} vertices, {len(F):,} faces ({time.time() - t:.0f}s)")
    z = np.load(FULL)
    V, F, L = z["vertices"], z["faces"], z["labels"]
    edge = at_box_edge(V, F, L)
    keep = (L != ENVELOPE) & ~np.isin(L, edge) & ~np.isin(L, NONCELLS)
    F, L = F[keep], L[keep]
    print(f"dropped label {ENVELOPE} (background), labels {NONCELLS} (wrap other cells) and "
          f"{len(edge) - (ENVELOPE in edge)} cells cut by the stack's edge")
    c = V.astype(np.float64).mean(0)
    Vs, Fs, Ls = simplify_cells(V, F, L)
    print(f"simplified: {len(F):,} → {len(Fs):,} triangles, {len(np.unique(Ls)):,} cells ({time.time() - t:.0f}s)")
    s_all = (Vs - c) @ NORMAL
    offs = np.percentile(s_all, [30, 45, 55, 70])
    check_cuts((V, F, L), (Vs, Fs, Ls), c, offs)
    a1 = median_area(Vs, Fs, Ls, c, offs)
    scale = float(np.sqrt(REAL_MEDIAN_AREA / a1))
    Vd = ((Vs - c) * scale).astype(np.float32)           # centred at 0, in µm
    labs, vol = volumes(Vd, Fs, Ls)
    size_um = (6 * vol / np.pi) ** (1 / 3)
    lut, lo, hi = size_lut(labs, size_um)
    size_by_label = np.zeros(len(lut), np.float32)
    size_by_label[labs] = size_um
    np.savez(OUT, vertices=Vd, faces=Fs, labels=Ls, size_um=size_by_label, lut=lut.astype(np.float32))
    info = dict(source=Path(src).name, cells=int(len(labs)), triangles=int(len(Fs)), um_per_voxel=round(scale, 4),
                median_cut_area_voxels=round(a1, 1), target_median_area_um2=REAL_MEDIAN_AREA, dropped_label=ENVELOPE, dropped_noncells=list(NONCELLS),
                dropped_edge_cells=int(len(edge) - (ENVELOPE in edge)),
                size_um=[round(float(x), 1) for x in (Vd.max(0) - Vd.min(0))],
                cell_size_um=dict(median=round(float(np.median(size_um)), 1), lo=round(lo, 1), hi=round(hi, 1),
                                  colormap="viridis", small="light", large="dark"))
    depth_table(Vd, Fs, Ls, labs, size_um)
    (OUT.with_suffix(".json")).write_text(json.dumps(info, indent=1))
    print(f"{scale:.3f} µm per voxel (median cut cell {a1:.0f} voxels² → {REAL_MEDIAN_AREA:.0f} µm²) → {OUT}: {info} "
          f"({time.time() - t:.0f}s)")


def depth_table(V, F, L, labs, size_um):
    """Cell size against depth below the tissue surface (distance from the cell centre to the convex hull of all
    cell centres): the pattern the size colours show."""
    from scipy.spatial import ConvexHull
    cen = np.stack([np.bincount(np.searchsorted(labs, L), V[F].mean(1)[:, k], len(labs))
                    / np.bincount(np.searchsorted(labs, L), minlength=len(labs)) for k in range(3)], 1)
    eq = ConvexHull(cen).equations
    depth = (-(cen @ eq[:, :3].T + eq[:, 3])).min(1)
    for a, b in [(0, 15), (15, 40), (40, 80), (80, 1e9)]:
        k = (depth >= a) & (depth < b)
        if k.any():
            print(f"   depth {a:>3.0f}-{b if b < 1e9 else '':>3} µm: {k.sum():4d} cells, median size {np.median(size_um[k]):.1f} µm")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else str(Path.home() / "Downloads/callus.ply"))
