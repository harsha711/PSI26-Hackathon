"""3D rendering lab: geometry for comparing ways to draw the callus (web/lab3d.html). Not used by the app.

    PYTHONPATH=$PWD ../.venv/bin/python web/scripts/mesh_lab.py

Reads the organizers' mesh as delivered (data/3d/full/callus_full.npz, from callus.ply) and the slicing mesh
(data/3d/callus.npz). Nothing is smoothed or remeshed; coordinates are only converted voxels → µm (× um_per_voxel,
centred exactly as callus_mesh.py does), so every variant sits in the same space as the app's cuts.

Writes web/public/data/mesh-lab/ (raw little-endian buffers + lab.json):
  skin_*      the tissue's outer surface = every cell face that coincides with the background label 525 (which wraps
              the tissue). Full original resolution. Normals are averaged across cell borders (welded positions), so the
              surface shades as one continuous skin while each cell keeps its own patch (id per vertex).
  solid_*     every cell as a closed solid from callus.npz (≈ 830 triangles per cell, 99 % cut overlap with the original),
              no shrink; normals per cell.
  cap.png     the section at the lab's cut (offset 0 along the app's cut direction) through the delivered mesh: cells
              filled with their colour, walls as light lines; plus its four corners in 3D (lab.json).
  skin_s_*    the same skin after Taubin smoothing (volume-preserving: alternating shrink/inflate steps, open border
              fixed). It removes the stair-steps left by the stack's slices; how far each point moved is reported in
              lab.json (smoothing) so the change is explicit. The original skin stays available.
  lut         colour per label by cell size (enclosed volume → equivalent diameter, same scale as callus_mesh.py).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import imageio.v3 as iio

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from psi import geometry as G  # noqa: E402
from skimage.morphology import dilation, disk  # noqa: E402
from skimage.segmentation import find_boundaries  # noqa: E402

FULL = ROOT / "data/3d/full/callus_full.npz"
DEMO = ROOT / "data/3d/callus.npz"
OUT = ROOT / "web/public/data/mesh-lab"
BG = 525
NORMAL = np.array([0.35, 0.25, 1.0]) / np.linalg.norm([0.35, 0.25, 1.0])   # the app's cut direction
CAP_UM_PER_PX = 0.25
CMAP = (1.0, 0.3)                             # viridis range: small cells → 1.0 (yellow), large → 0.3 (blue, not near-black)
TAUBIN = (0.5, -0.53, 200)                    # λ, μ, iterations (200: removes the stack's slice steps, see lab.json)


def face_normals(V, F):
    return np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])          # area-weighted


def vertex_normals(V, F, weld=None):
    """Sum of adjacent face normals per vertex; with `weld` (vertex → welded id) the sum runs over the welded vertex,
    so patches that meet at a cell border share one normal (no shading seam)."""
    fn = face_normals(V, F)
    ids = weld if weld is not None else np.arange(len(V))
    acc = np.zeros((ids.max() + 1, 3))
    for k in range(3):
        np.add.at(acc, ids[F[:, k]], fn)
    n = acc[ids]
    return (n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)).astype(np.float32)


def compact(V, F):
    used, inv = np.unique(F, return_inverse=True)
    return V[used], inv.reshape(-1, 3).astype(np.uint32), used


def size_lut(V, F, L, lo, hi):
    from matplotlib import colormaps
    a, b, c = (V[F[:, k]].astype(np.float64) for k in range(3))
    t = np.einsum("ij,ij->i", a, np.cross(b, c)) / 6
    labs, inv = np.unique(L, return_inverse=True)
    vol = np.abs(np.bincount(inv, t))
    size = (6 * vol / np.pi) ** (1 / 3)
    s = np.clip((size - lo) / (hi - lo), 0, 1)
    lut = np.full((int(labs.max()) + 1, 3), 0.5)
    lut[labs] = colormaps["viridis"](CMAP[0] + s * (CMAP[1] - CMAP[0]))[:, :3]
    return lut, labs, size


def taubin(W, Fw, lam, mu, iters):
    """Taubin smoothing on welded vertices W (n,3) with faces Fw; vertices on the open border don't move."""
    import scipy.sparse as sp
    e = np.concatenate([Fw[:, [0, 1]], Fw[:, [1, 2]], Fw[:, [2, 0]]])
    es = np.sort(e, 1)
    u, cnt = np.unique(es, axis=0, return_counts=True)
    border = np.zeros(len(W), bool)
    border[u[cnt == 1].ravel()] = True
    A = sp.coo_matrix((np.ones(len(u) * 2), (np.r_[u[:, 0], u[:, 1]], np.r_[u[:, 1], u[:, 0]])), shape=(len(W), len(W))).tocsr()
    deg = np.asarray(A.sum(1)).ravel()
    X = W.astype(np.float64).copy()
    move = ~border & (deg > 0)
    for _ in range(iters):
        for f in (lam, mu):
            lap = A @ X / np.maximum(deg, 1)[:, None] - X
            X[move] += f * lap[move]
    return X


def cap(V, F, L, lut, offset=0.0):
    """Section through the delivered mesh at the lab cut → RGBA image + its corners in 3D (same maths as the app)."""
    u, v, n = G.plane_basis(NORMAL)
    origin = offset * n
    polys = G.drop_envelopes(G.segments_to_polygons(*G.section_segments(V, F, L, origin, n)))
    pad = 4
    mask = G.rasterize(polys, um_per_px=CAP_UM_PER_PX, pad=pad)
    allp = [pg for ps in polys.values() for pg in ps]
    x0, y1 = min(p.bounds[0] for p in allp), max(p.bounds[3] for p in allp)
    H, W = mask.shape
    rgba = np.zeros((H, W, 4), np.uint8)
    rgba[..., :3] = (lut[mask] * 0.92 * 255).astype(np.uint8)
    rgba[..., 3] = np.where(mask > 0, 255, 0)
    walls = dilation(find_boundaries(mask, mode="thick"), disk(1))
    rgba[walls] = (236, 244, 240, 255)
    rgba[walls & (dilation(mask == 0, disk(2)))] = (236, 244, 240, 255)

    def at(col, row):
        x, y = x0 + (col - pad) * CAP_UM_PER_PX, y1 - (row - pad) * CAP_UM_PER_PX
        return (origin + x * u + y * v).tolist()
    corners = dict(tl=at(0, 0), tr=at(W, 0), bl=at(0, H), br=at(W, H))
    return rgba, corners, len(polys)


def save(name, arr):
    arr.tofile(OUT / f"{name}.bin")
    return dict(file=f"{name}.bin", dtype=str(arr.dtype), shape=list(arr.shape))


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    info = json.loads((ROOT / "data/3d/callus.json").read_text())
    scale = info["um_per_voxel"]
    z = np.load(FULL)
    Vv, F, L = z["vertices"], z["faces"], z["labels"]
    c = Vv.astype(np.float64).mean(0)                       # = callus_mesh.py's centre
    V = ((Vv - c) * scale).astype(np.float32)
    cs = info["cell_size_um"]
    cells = L != BG
    lut, labs, size = size_lut(V, F[cells], L[cells], cs["lo"], cs["hi"])
    print(f"sizes for {len(labs)} cells ({time.time() - t0:.0f}s)")

    # outer skin: cell faces whose three corners all sit on the background surface
    key = lambda P: np.round(P.astype(np.float64) * 1000).astype(np.int64)          # 1 nm grid in µm
    kb = key(V[np.unique(F[L == BG])])
    bgkeys = set(map(tuple, kb))
    cv = np.unique(F[cells])
    on = np.zeros(len(V), bool)
    on[cv] = np.fromiter((tuple(k) in bgkeys for k in key(V[cv])), bool, len(cv))
    skin = cells & on[F].all(1)
    Fs, Ls = F[skin], L[skin]
    Vs, Fs2, used = compact(V, Fs)
    vid = np.zeros(len(V), np.int64); vid[F[skin].ravel()] = np.repeat(Ls, 3)
    ids = vid[used].astype(np.uint16)
    kk = key(Vs)
    _, weld = np.unique(kk, axis=0, return_inverse=True)
    Ns = vertex_normals(Vs, Fs2.astype(np.int64), weld.ravel())
    print(f"skin: {len(Fs2):,} triangles, {len(Vs):,} vertices, {len(np.unique(Ls))} surface cells ({time.time() - t0:.0f}s)")
    wu, first = np.unique(weld.ravel(), return_index=True)
    Fw = weld.ravel()[Fs2.astype(np.int64)]
    Ws = taubin(Vs[first].astype(np.float64), Fw, *TAUBIN)
    Vss = Ws[weld.ravel()].astype(np.float32)
    shift = np.linalg.norm(Vss - Vs, axis=1)
    Nss = vertex_normals(Vss, Fs2.astype(np.int64), weld.ravel())
    smoothing = dict(method="Taubin", lam=TAUBIN[0], mu=TAUBIN[1], iterations=TAUBIN[2],
                     shift_um=dict(median=round(float(np.median(shift)), 3), p95=round(float(np.percentile(shift, 95)), 3),
                                   p99=round(float(np.percentile(shift, 99)), 3), max=round(float(shift.max()), 3)),
                     voxel_um=scale)
    print(f"smoothed skin: points moved median {smoothing['shift_um']['median']} µm, 95 % under {smoothing['shift_um']['p95']} µm, "
          f"max {smoothing['shift_um']['max']} µm (one voxel = {scale} µm) ({time.time() - t0:.0f}s)")

    # every cell as a solid (slicing mesh)
    d = np.load(DEMO)
    Vd, Fd, Ld = d["vertices"], d["faces"].astype(np.int64), d["labels"]
    vlab = np.zeros(len(Vd), np.int64)
    vlab[Fd.ravel()] = np.repeat(Ld, 3)
    Nd = vertex_normals(Vd, Fd)
    print(f"solids: {len(Fd):,} triangles, {len(np.unique(Ld))} cells ({time.time() - t0:.0f}s)")

    img, corners, ncap = cap(V, F[cells], L[cells], lut)
    iio.imwrite(OUT / "cap.png", img)
    print(f"cap: {ncap} cells in the section, {img.shape[1]}×{img.shape[0]} px ({time.time() - t0:.0f}s)")

    lab = dict(
        normal=NORMAL.round(6).tolist(), offset=0.0, um_per_voxel=scale, cap=dict(file="cap.png", corners=corners),
        lut=(lut * 255).round().astype(int).tolist(),
        skin=dict(position=save("skin_pos", Vs.astype(np.float32)), normal=save("skin_nrm", Ns), id=save("skin_id", ids),
                  index=save("skin_idx", Fs2), triangles=int(len(Fs2)), cells=int(len(np.unique(Ls)))),
        skin_s=dict(position=save("skin_s_pos", Vss), normal=save("skin_s_nrm", Nss), id=save("skin_id", ids),
                    index=save("skin_idx", Fs2), triangles=int(len(Fs2)), cells=int(len(np.unique(Ls)))),
        smoothing=smoothing,
        solid=dict(position=save("solid_pos", Vd.astype(np.float32)), normal=save("solid_nrm", Nd),
                   id=save("solid_id", vlab.astype(np.uint16)), index=save("solid_idx", Fd.astype(np.uint32)),
                   triangles=int(len(Fd)), cells=int(len(np.unique(Ld)))),
        sizes=dict(median=float(np.median(size)), lo=cs["lo"], hi=cs["hi"]))
    (OUT / "lab.json").write_text(json.dumps(lab))
    mb = sum(p.stat().st_size for p in OUT.iterdir()) / 1e6
    print(f"→ {OUT} ({mb:.0f} MB, {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
