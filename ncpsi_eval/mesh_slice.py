"""Label-preserving virtual sections of MorphoGraphX meshes -> 2D cell masks at the training scale.

python mesh_slice.py --meshes <im_tip_1.ply> <sam_1.ply> ... --scale-from crops_callus_ds3/train \
    --n-per-mesh 10 --size 1024 --out slices/mesh_ds3
python render.py --masks slices/mesh_ds3 --calibrate crops_callus_ds3/train --mesh-sources <same meshes> ...

Same method as the starter notebook's section_mesh() (plane x labelled triangles -> per-cell
segments -> shapely polygons -> raster), vectorised over triangles.

Scale: the notebook's pixel_size decides how big cells come out. Here it is set PER SLICE so the
slice's median cell diameter (px) equals a target drawn from the real TRAIN cells' diameters at the
training scale (--scale-from, a TRAIN crops folder at ds3 or ds2), within --size-quantiles (default
the 10th-50th percentile of whole cells: small dense cells are the gap). Fakes therefore teach real cell sizes.
Never pass leaf meshes (test organ): train.py's guard rejects synthetic sets made from them.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import tifffile


def load_mgx(path):
    import trimesh
    mesh = trimesh.load(path, process=False)
    labels = mesh.metadata["_ply_raw"]["face"]["data"]["label"].ravel().astype(np.int64)
    return np.asarray(mesh.vertices, np.float64)[np.asarray(mesh.faces)], labels


def plane_basis(n):
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u)


def section(tris, labels, origin, n):
    """Segments (label, p1, p2) in plane coordinates for every triangle the plane cuts."""
    d = (tris - origin) @ n                                   # (F, 3) signed distances
    cut = (d.min(1) < 0) & (d.max(1) > 0)
    t, d, lab = tris[cut], d[cut], labels[cut]
    ii, jj = np.array([0, 1, 2]), np.array([1, 2, 0])
    di, dj = d[:, ii], d[:, jj]
    cross = di * dj < 0                                       # which of the 3 edges cross
    w = np.where(cross, di / np.where(cross, di - dj, 1), 0)[..., None]
    pts = t[:, ii] + w * (t[:, jj] - t[:, ii])                # (F, 3 edges, 3)
    ok = cross.sum(1) == 2
    order = np.argsort(~cross[ok], axis=1, kind="stable")[:, :2]
    p = pts[ok][np.arange(ok.sum())[:, None], order]          # (F', 2, 3)
    u, v = plane_basis(n)
    q = np.stack([(p - origin) @ u, (p - origin) @ v], -1)    # (F', 2, 2)
    return lab[ok], q


def polygons(lab, segs, snap=1e-4):
    """Largest closed polygon per cell label."""
    from shapely.geometry import MultiLineString
    from shapely.ops import polygonize, unary_union
    out = {}
    segs = np.round(segs / snap) * snap
    order = np.argsort(lab, kind="stable")
    lab, segs = lab[order], segs[order]
    starts = np.r_[0, np.flatnonzero(np.diff(lab)) + 1, len(lab)]
    for a, b in zip(starts[:-1], starts[1:]):
        s = segs[a:b]
        s = s[np.linalg.norm(s[:, 0] - s[:, 1], axis=1) > snap]
        if len(s) < 3 or lab[a] <= 0:
            continue
        polys = list(polygonize(unary_union(MultiLineString([tuple(map(tuple, x)) for x in s]))))
        if polys:
            out[int(lab[a])] = max(polys, key=lambda g: g.area)
    return out


def rasterize(polys, pixel_size, size, rng, min_side=256, pad=16):
    """Label image fitted to the section (min_side..size px per side, so training patches land on
    tissue, not background); a random window when the section is bigger than size."""
    from skimage.draw import polygon as draw_polygon
    b = np.array([g.bounds for g in polys.values()])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    W, H = (x1 - x0) / pixel_size, (y1 - y0) / pixel_size
    cw = int(np.clip(np.ceil(W) + 2 * pad, min_side, size))
    ch = int(np.clip(np.ceil(H) + 2 * pad, min_side, size))
    # canvas origin (in section px): random window over big sections, small ones placed inside
    ox = rng.uniform(0, W - cw) if W > cw else -rng.uniform(0, cw - W)
    oy = rng.uniform(0, H - ch) if H > ch else -rng.uniform(0, ch - H)
    mask = np.zeros((ch, cw), np.int32)
    size = max(ch, cw)
    k = 0
    for g in polys.values():
        c = np.asarray(g.exterior.coords)
        cc = (c[:, 0] - x0) / pixel_size - ox
        rr = (y1 - c[:, 1]) / pixel_size - oy
        if cc.max() < 0 or rr.max() < 0 or cc.min() >= mask.shape[1] or rr.min() >= mask.shape[0]:
            continue
        r, cl = draw_polygon(rr, cc, shape=mask.shape)
        if len(r):
            k += 1
            mask[r, cl] = k
    return mask


def real_diameters(folder):
    """Diameters of WHOLE real cells (cells cut by the crop edge would read as tiny cells)."""
    eqd = []
    for f in sorted(Path(folder).glob("*_img_masks.tif")):
        m = tifffile.imread(f)
        area = np.bincount(m.ravel()).astype(float)
        edge = np.unique(np.concatenate([m[0], m[-1], m[:, 0], m[:, -1]]))
        area[edge] = 0
        area = area[1:]
        eqd.append(2 * np.sqrt(area[area > 0] / np.pi))
    return np.concatenate(eqd)


def slice_mesh(job):
    path, n_slices, size, targets, seed, min_cells = job
    rng = np.random.default_rng(seed)
    tris, labels = load_mgx(path)
    ctr = tris.reshape(-1, 3).mean(0)
    out, tries = [], 0
    while len(out) < n_slices and tries < n_slices * 6:
        tries += 1
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        ext = (tris.reshape(-1, 3) - ctr) @ n
        origin = ctr + n * rng.uniform(0.35 * ext.min(), 0.35 * ext.max())   # through the tissue
        lab, segs = section(tris, labels, origin, n)
        polys = polygons(lab, segs)
        if len(polys) < min_cells:
            continue
        eqd_mesh = np.median([2 * np.sqrt(g.area / np.pi) for g in polys.values()])
        target = float(rng.choice(targets))
        mask = rasterize(polys, eqd_mesh / target, size, rng)
        if mask.max() < min_cells:
            continue
        area = np.bincount(mask.ravel())[1:]
        out.append((mask, {"mesh": Path(path).name, "normal": np.round(n, 4).tolist(),
                           "origin": np.round(origin, 3).tolist(), "pixel_size": round(eqd_mesh / target, 5),
                           "target_median_diam_px": round(target, 1), "n_cells": int(mask.max()),
                           "median_diam_px": round(float(np.median(2 * np.sqrt(area[area > 0] / np.pi))), 1)}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--meshes", nargs="+", required=True)
    ap.add_argument("--scale-from", required=True, help="TRAIN crops folder at the training scale")
    ap.add_argument("--size-quantiles", nargs=2, type=float, default=[0.1, 0.5],
                    help="target median diameter drawn from this quantile range of real train cells")
    ap.add_argument("--n-per-mesh", type=int, default=10)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--min-cells", type=int, default=30)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from guard import Split, find_split, organ_of
    from render import check_train_only
    sp = Split(find_split(a.scale_from))
    scale_samples = check_train_only(a.scale_from, sp, "scale folder")
    bad = [m for m in a.meshes if organ_of(Path(m).stem.split("_tip")[0]) in sp.test_organs]
    if bad:
        raise SystemExit(f"meshes of test organs {bad}: not allowed")

    eqd = real_diameters(a.scale_from)
    lo, hi = np.quantile(eqd, a.size_quantiles)
    targets = eqd[(eqd >= lo) & (eqd <= hi)]
    print(f"real TRAIN cell diameters at this scale: median {np.median(eqd):.1f} px; "
          f"slice targets drawn from {lo:.1f}-{hi:.1f} px (quantiles {a.size_quantiles})")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(m, a.n_per_mesh, a.size, targets, [a.seed, i], a.min_cells) for i, m in enumerate(a.meshes)]
    meta = []
    with ProcessPoolExecutor(a.workers) as ex:
        for res in ex.map(slice_mesh, jobs):
            for k, (mask, info) in enumerate(res):
                stem = f"{Path(info['mesh']).stem}_s{k:02d}"
                tifffile.imwrite(out / f"{stem}_img_masks.tif", mask, compression="zlib")
                meta.append({"crop": stem, **info})
            if res:
                print(f"{res[0][1]['mesh']}: {len(res)} slices, cells/slice {[m['n_cells'] for _, m in res]}", flush=True)
    json.dump({"scale_from": a.scale_from, "scale_samples": scale_samples, "size_quantiles": a.size_quantiles,
               "target_range_px": [round(float(lo), 1), round(float(hi), 1)],
               "mesh_sources": [Path(m).name for m in a.meshes], "slices": meta},
              open(out / "slices_manifest.json", "w"), indent=1)
    print(f"wrote {len(meta)} slice masks -> {out}")


if __name__ == "__main__":
    main()
