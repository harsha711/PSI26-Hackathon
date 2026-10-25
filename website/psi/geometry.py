"""3D labelled mesh → 2D labelled cell masks (virtual sections).

Same idea as starter/sectioning.py (organizer notebook 01), but the
triangle-plane intersection is vectorized, meshes are cached as .npz,
and sections are scaled/stretched so synthetic cell shapes match the real
size and elongation statistics (AGENTS.md trap 2).

Mesh units are µm. Working scale: UM_PER_PX = 0.108 µm/px (assumed MERSCOPE
pixel) × io.F.
"""
import os
from pathlib import Path

import numpy as np
import trimesh
from shapely import affinity
from shapely.geometry import LineString
from shapely.ops import polygonize, unary_union
from skimage.draw import polygon as draw_polygon

from . import io

UM_PER_PX = 0.108 * io.F


def load_mesh(path):
    """Return (vertices float32 (n,3), faces int32 (m,3), face_labels int32 (m,)), cached as .npz."""
    path = Path(path)
    # PSI_MESH_CACHE: writable cache dir (Hazel's data mirror is read-only)
    cdir = Path(os.environ["PSI_MESH_CACHE"]) if "PSI_MESH_CACHE" in os.environ else path.parent
    cdir.mkdir(parents=True, exist_ok=True)
    cache = cdir / (path.stem + ".npz")
    if cache.exists():
        z = np.load(cache)
        return z["vertices"], z["faces"], z["labels"]
    mesh = trimesh.load(path, process=False)
    labels = mesh.metadata["_ply_raw"]["face"]["data"]["label"].ravel().astype(np.int32)
    V, F = np.asarray(mesh.vertices, np.float32), np.asarray(mesh.faces, np.int32)
    np.savez(cache, vertices=V, faces=F, labels=labels)
    return V, F, labels


def plane_basis(normal):
    n = np.asarray(normal, float)
    n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def section_segments(V, F, L, origin, normal):
    """Intersect every triangle with the plane at once.

    Returns (labels (k,), p1 (k,2), p2 (k,2)): one 2D segment per crossing
    triangle, in µm plane coordinates.
    """
    u, v, n = plane_basis(normal)
    d = (V - origin) @ n                     # signed distance per vertex
    df = d[F]                                # (m, 3)
    cross = (df.min(1) < 0) & (df.max(1) > 0)
    Fc, dc, lab = F[cross], df[cross], L[cross]
    pts = np.zeros((len(Fc), 3, 3), np.float64)
    ok = np.zeros((len(Fc), 3), bool)
    for e, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
        di, dj = dc[:, i], dc[:, j]
        ok[:, e] = di * dj < 0
        t = np.where(ok[:, e], di / np.where(ok[:, e], di - dj, 1), 0)[:, None]
        vi, vj = V[Fc[:, i]], V[Fc[:, j]]
        pts[:, e] = vi + t * (vj - vi)
    good = ok.sum(1) == 2                    # generic case: exactly two crossing edges
    order = np.argsort(~ok[good], axis=1, kind="stable")[:, :2]
    p = np.take_along_axis(pts[good], order[:, :, None], axis=1) - origin
    to2d = np.stack([u, v], 1)               # (3, 2)
    return lab[good], p[:, 0] @ to2d, p[:, 1] @ to2d


def segments_to_polygons(lab, p1, p2, snap=1e-3, min_area=0.5):
    """Group segments by cell label and close them into polygons (µm²)."""
    p1 = np.round(p1 / snap) * snap
    p2 = np.round(p2 / snap) * snap
    order = np.argsort(lab, kind="stable")
    lab, p1, p2 = lab[order], p1[order], p2[order]
    cuts = np.flatnonzero(np.diff(lab)) + 1
    polys = {}
    for s, e in zip(np.r_[0, cuts], np.r_[cuts, len(lab)]):
        lines = [LineString([a, b]) for a, b in zip(p1[s:e], p2[s:e]) if (a != b).any()]
        if not lines:
            continue
        cell = [pg for pg in polygonize(unary_union(lines)) if pg.area >= min_area]
        if cell:
            polys[int(lab[s])] = cell
    return polys


def transform_polygons(polys, scale=1.0, stretch=1.0, angle=0.0):
    """Isotropic scale, then stretch along a direction at `angle` degrees.

    Used to push synthetic cell size/elongation toward the real statistics.
    """
    out = {}
    for k, ps in polys.items():
        q = []
        for pg in ps:
            pg = affinity.scale(pg, scale, scale, origin=(0, 0))
            pg = affinity.rotate(pg, -angle, origin=(0, 0))
            pg = affinity.scale(pg, stretch, 1.0, origin=(0, 0))
            q.append(affinity.rotate(pg, angle, origin=(0, 0)))
        out[k] = q
    return out


def rasterize(polys, um_per_px=UM_PER_PX, pad=4):
    """Labelled polygons → int32 mask, 0 = background. Larger polygons are drawn first
    so small cells nested inside are not overwritten."""
    allp = [pg for ps in polys.values() for pg in ps]
    x0, y0 = min(p.bounds[0] for p in allp), min(p.bounds[1] for p in allp)
    x1, y1 = max(p.bounds[2] for p in allp), max(p.bounds[3] for p in allp)
    H = int(np.ceil((y1 - y0) / um_per_px)) + 2 * pad
    W = int(np.ceil((x1 - x0) / um_per_px)) + 2 * pad
    mask = np.zeros((H, W), np.int32)
    items = sorted(((pg.area, k, pg) for k, ps in polys.items() for pg in ps), key=lambda t: -t[0])
    for _, k, pg in items:
        xy = np.asarray(pg.exterior.coords)
        rr, cc = draw_polygon((y1 - xy[:, 1]) / um_per_px + pad, (xy[:, 0] - x0) / um_per_px + pad, (H, W))
        mask[rr, cc] = k
    return mask


def raster_corners(polys, origin, normal, um_per_px=UM_PER_PX, pad=4):
    """The 3D corners of the image rasterize() makes from these section polygons (same bounds and padding), so the 2D
    cut can be drawn back onto the cut plane in 3D. → dict(tl, tr, bl, br) of xyz lists (image top-left = tl)."""
    u, v, _ = plane_basis(normal)
    allp = [pg for ps in polys.values() for pg in ps]
    x0, y0 = min(p.bounds[0] for p in allp), min(p.bounds[1] for p in allp)
    x1, y1 = max(p.bounds[2] for p in allp), max(p.bounds[3] for p in allp)
    H = int(np.ceil((y1 - y0) / um_per_px)) + 2 * pad
    W = int(np.ceil((x1 - x0) / um_per_px)) + 2 * pad
    o = np.asarray(origin, float)

    def at(col, row):
        x, y = x0 + (col - pad) * um_per_px, y1 - (row - pad) * um_per_px
        return [round(float(t), 3) for t in o + x * u + y * v]
    return dict(tl=at(0, 0), tr=at(W, 0), bl=at(0, H), br=at(W, H))


def random_plane(V, rng, margin=0.15):
    """Uniform origin inside the shrunken bounding box; mostly random normals,
    sometimes axis-aligned (real sections are often longitudinal/transverse)."""
    lo, hi = V.min(0), V.max(0)
    span = hi - lo
    origin = lo + margin * span + rng.random(3) * (1 - 2 * margin) * span
    if rng.random() < 0.3:
        normal = np.eye(3)[rng.integers(3)] + rng.normal(0, 0.1, 3)
    else:
        normal = rng.normal(size=3)
    return origin, normal / np.linalg.norm(normal)


def tiles(mask, size=256, min_cells=5, max_tiles=8, rng=None, min_fg=0.5):
    """Random crops with ≥ min_cells whole-ish cells and ≥ min_fg foreground."""
    rng = rng or np.random.default_rng()
    H, W = mask.shape
    if H < size or W < size:
        return []
    out = []
    for _ in range(max_tiles * 6):
        y, x = rng.integers(0, H - size + 1), rng.integers(0, W - size + 1)
        t = mask[y:y + size, x:x + size]
        if (t > 0).mean() < min_fg or len(np.unique(t)) - 1 < min_cells:
            continue
        out.append(t.copy())
        if len(out) >= max_tiles:
            break
    return out


def drop_small(mask, min_px=60):
    """Remove sliver cells (grazing cuts through cell tips). Real masks have no
    cells under ~66 working px (594 full-res px), so neither should ours."""
    cnt = np.bincount(mask.ravel())
    small = np.flatnonzero(cnt < min_px)
    mask[np.isin(mask, small[small > 0])] = 0
    return mask


def log_uniform(rng, lo, hi):
    return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))


# Calibrated 2026-10-24 on the root mesh vs callus_9/callus_1 (working px):
#   synthetic eqd p5/25/50/75/95 ≈ 19/29/43/60/104, aspect p50/90 ≈ 1.95/3.4
#   real      eqd p5/25/50/75/95 ≈ 19-23/28-34/38-45/53-62/128-133, aspect ≈ 2.0/3.9-4.2
# v1.3: tail widened (was (1.3, 3.2), p=0.25) because the v1 audit found no big-cell tiles
#   (per-tile median eqd p90 57 vs real 98); now cell p95 ≈ 150, tile p90 ≈ 74
SIZE_BODY, SIZE_TAIL, P_TAIL = (0.75, 1.3), (1.5, 4.0), 0.35
STRETCH = (1.0, 3.0)
MIN_CELL_PX = 200


ROOT_MEDIAN_EQD = 37.5  # root mesh via calibrate() itself (size=1, stretch=1, slivers dropped) → root factor = 1


def calibrate(V, F, L, n=10, seed=0):
    """Size factor that makes this mesh's cells come out like the root mesh's at size=1,
    so the calibrated SIZE ranges transfer to any tissue (callus cells are much bigger)."""
    rng = np.random.default_rng(seed)
    med = []
    for _ in range(n * 3):
        s = sample_section(V, F, L, rng, size=1.0, stretch=1.0, min_cells=10)
        if s is not None:
            a = np.bincount(s[0].ravel())[1:]
            a = a[a > 0]
            med.append(np.median(np.sqrt(4 * a / np.pi)))
        if len(med) >= n:
            break
    return ROOT_MEDIAN_EQD / float(np.median(med)) if med else 1.0


def drop_envelopes(polys, min_inside=3):
    """Remove labels that are not cells but wrap other cells, e.g. callus.ply label 525, the
    tissue envelope (found by harsha's mesh_slice.py). A label is dropped when its polygons
    contain the centroids of ≥ min_inside other labels. Only unusually large labels are tested."""
    from shapely.prepared import prep
    if len(polys) < 4:
        return polys
    area = {k: sum(p.area for p in ps) for k, ps in polys.items()}
    big = [k for k, a in area.items() if a > 8 * np.median(list(area.values()))]
    if not big:
        return polys
    cents = {k: max(ps, key=lambda p: p.area).representative_point() for k, ps in polys.items()}
    drop = set()
    for k in big:
        shapes = [prep(p) for p in polys[k]]
        inside = sum(1 for j, c in cents.items() if j != k and any(s.contains(c) for s in shapes))
        if inside >= min_inside:
            drop.add(k)
    return {k: v for k, v in polys.items() if k not in drop}


def sample_section(V, F, L, rng, size=None, stretch=None, min_cells=30, base=1.0):
    """One random section → (mask at working scale, metadata) or None.

    `size` sets overall cell size and `stretch` elongation along a random
    direction; scale = size/√stretch keeps the two independent. Defaults are
    random draws from the calibrated ranges above (a 25% heavy-size tail
    supplies the giant vacuolated cells callus has and the root mesh lacks).
    """
    origin, normal = random_plane(V, rng)
    polys = drop_envelopes(segments_to_polygons(*section_segments(V, F, L, origin, normal)))
    if len(polys) < min_cells:
        return None
    if stretch is None:
        stretch = log_uniform(rng, *STRETCH)
    if size is None:
        size = log_uniform(rng, *(SIZE_TAIL if rng.random() < P_TAIL else SIZE_BODY))
    angle = float(rng.uniform(0, 180))
    polys = transform_polygons(polys, base * size / np.sqrt(stretch), stretch, angle)
    meta = dict(origin=origin.tolist(), normal=normal.tolist(), size=size, stretch=stretch, base=base,
                angle=angle, n_cells=len(polys), um_per_px=UM_PER_PX)
    return drop_small(rasterize(polys), MIN_CELL_PX), meta
