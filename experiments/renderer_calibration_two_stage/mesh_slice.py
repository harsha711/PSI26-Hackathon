"""Fast, label-preserving virtual sectioning of a MorphoGraphX 3D cell mesh into 2D uint32 label masks.

Pipeline per section (all vectorized NumPy, no per-cell Python loops):
  1. cull:   label-aligned 256-face blocks (faces Morton-sorted inside each cell, cached once) are tested
             against the plane slab -> only faces near the plane are touched (~2-4% of 36M).
  2. cut:    signed vertex distances (d >= 0 counts as "above": simulation of simplicity) -> crossing faces
             -> exactly 2 crossing edges each.  Edge endpoints are put in lexicographic coordinate order before
             interpolating, so the duplicated, coincident walls MGX stores for two neighbouring cells give
             bit-identical segments: neighbours share boundaries exactly (no gaps, no overlaps).
  3. fill:   even-odd scanline fill per label straight from the unordered segments (no loop chaining or
             polygonize; holes and multi-piece cross-sections come out right by construction).
  4. own:    overlaps resolved deterministically (smaller cell wins via np.maximum.at on a size rank);
             labels mostly covered by other cells (envelope / background objects) are dropped.
  5. clean:  split every label into 4-connected pieces (each piece -> own id), drop slivers < min_area_px,
             absorb small enclosed background pinholes into the neighbouring cell, relabel 1..N.

Library use:
    from mesh_slice import MeshSlicer
    ms = MeshSlicer('~/psi_work/mesh/callus_mesh.npz', '~/psi_work/sections/cache')
    lab, info = ms.section(origin, normal, pixel_size=DEFAULT_PIXEL_SIZE, shape=(1536, 1536), angle=0.3)
or, on raw arrays (no cache; scans all faces in chunks, slower):
    lab = section(verts, faces, face_label, origin, normal, pixel_size, shape)

CLI (run on the VM with ~/venvs/psi/bin/python -I):
    mesh_slice.py cache <mesh.npz> <cache_dir>                       # one-off, ~1 min
    mesh_slice.py one   <mesh.npz> <cache_dir> [nx ny nz]             # timing of single sections
    mesh_slice.py bank  <mesh.npz> <cache_dir> <out_dir> [n=50] [seed=0] [pixel_size] [ps_lo ps_hi (relative)]
    (MESH_SLICE_WARM=1 pre-reads the memmapped arrays sequentially before slicing)
"""
import json
import os
import sys
import time
import zipfile

import numpy as np
from scipy import ndimage

# Mesh units (= voxels of callus_stack.tif) per output pixel such that the median equivalent diameter of section
# cells equals the pooled real DEV median at 4x downsampling (29.6 px; mesh_slice_qc.py calib, 30 random sections:
# 32.6 units -> 1.10).  Per DEV sample: callus 9 -> 1.14, callus 4 -> 1.17, callus 3 -> 0.75; matching the real
# area-weighted (giant-cell) median instead needs ~0.65.  Assuming MERSCOPE 0.108 um/px native (0.432 um/px at 4x),
# 1 mesh unit ~ 0.432 / 1.10 ~ 0.39 um.
DEFAULT_PIXEL_SIZE = 1.10
# Real DEV masks have ~no cells below ~10 px equivalent diameter at 4x (0.1-0.3% < 9 px) whereas plane sections
# produce many grazing "caps"; caps below this area are dropped and absorbed by the neighbouring cell.
DEFAULT_MIN_AREA_PX = 80
DEFAULT_HOLE_PX = 120
BLOCK = 256
PS_LO, PS_HI = 0.6, 1.1    # bank: pixel_size ~ log-uniform(PS_LO, PS_HI) * DEFAULT_PIXEL_SIZE (0.66-1.21):
                           # covers all DEV sample medians and the giant-cell (area-weighted) match


# ----------------------------------------------------------------------------------------------- I/O
def npz_memmap(path, key):
    """Memory-map one array stored *uncompressed* inside an .npz (np.load cannot mmap npz members)."""
    with zipfile.ZipFile(path) as z:
        info = z.getinfo(key + '.npy')
        if info.compress_type != 0:
            raise ValueError(f'{key} is compressed; cannot memory-map')
    with open(path, 'rb') as f:
        f.seek(info.header_offset)
        h = f.read(30)
        start = info.header_offset + 30 + int.from_bytes(h[26:28], 'little') + int.from_bytes(h[28:30], 'little')
        f.seek(start)
        ver = np.lib.format.read_magic(f)
        rd = np.lib.format.read_array_header_1_0 if ver == (1, 0) else np.lib.format.read_array_header_2_0
        shape, fortran, dtype = rd(f)
        off = f.tell()
    return np.memmap(path, dtype=dtype, mode='r', offset=off, shape=shape, order='F' if fortran else 'C')


def _morton30(q):
    """Interleave three 10-bit integer coordinates (n,3) -> 30-bit Morton code."""
    out = np.zeros(len(q), np.uint64)
    for k in range(3):
        x = q[:, k].astype(np.uint64) & np.uint64(0x3FF)
        x = (x | (x << np.uint64(16))) & np.uint64(0x030000FF)
        x = (x | (x << np.uint64(8))) & np.uint64(0x0300F00F)
        x = (x | (x << np.uint64(4))) & np.uint64(0x030C30C3)
        x = (x | (x << np.uint64(2))) & np.uint64(0x09249249)
        out |= x << np.uint64(k)
    return out


def build_cache(npz_path, cache_dir, block=BLOCK, batch=2_000_000):
    """Re-order faces spatially (Morton order of centroids) *within* each cell's contiguous run and store
    label-aligned block bounding boxes.  face_label is unchanged by this permutation (faces are sorted by
    label in the MGX export; asserted)."""
    os.makedirs(cache_dir, exist_ok=True)
    t0 = time.time()
    V = npz_memmap(npz_path, 'verts')
    F = npz_memmap(npz_path, 'faces')
    fl = np.asarray(npz_memmap(npz_path, 'face_label'))
    nf = len(fl)
    starts = np.r_[0, np.flatnonzero(fl[1:] != fl[:-1]) + 1]
    ends = np.r_[starts[1:], nf]
    if not np.all(np.diff(fl[starts]) > 0):
        raise ValueError('face_label is not sorted into one contiguous run per label')
    vlo = np.asarray(V.min(axis=0), np.float64)
    vhi = np.asarray(V.max(axis=0), np.float64)
    scale = 1023.0 / np.maximum(vhi - vlo, 1e-9)
    out = np.lib.format.open_memmap(os.path.join(cache_dir, 'faces_sorted.npy'), mode='w+', dtype=np.int32,
                                    shape=(nf, 3))
    bstart, blen, blab, blo, bhi = [], [], [], [], []
    r = 0
    while r < len(starts):
        r2 = r + 1
        while r2 < len(starts) and ends[r2] - starts[r] <= batch:
            r2 += 1
        s, e = starts[r], ends[r2 - 1]
        f = np.asarray(F[s:e])
        tri = V[f]                                                   # (k,3,3) float32
        tmin, tmax = tri.min(axis=1), tri.max(axis=1)
        q = np.clip(((tri.mean(axis=1) - vlo) * scale), 0, 1023).astype(np.uint32)
        del tri
        run_id = np.repeat(np.arange(r2 - r, dtype=np.uint64), ends[r:r2] - starts[r:r2])
        order = np.argsort((run_id << np.uint64(32)) | _morton30(q), kind='stable')
        del q, run_id
        out[s:e] = f[order]
        tmin, tmax = tmin[order], tmax[order]
        bs = np.concatenate([np.arange(starts[j], ends[j], block) for j in range(r, r2)])
        be = np.concatenate([np.minimum(np.arange(starts[j], ends[j], block) + block, ends[j])
                             for j in range(r, r2)])
        bstart.append(bs)
        blen.append(be - bs)
        blab.append(np.concatenate([np.full(len(range(starts[j], ends[j], block)), fl[starts[j]], np.int32)
                                    for j in range(r, r2)]))
        blo.append(np.minimum.reduceat(tmin, bs - s, axis=0))      # blocks tile [s, e) exactly
        bhi.append(np.maximum.reduceat(tmax, bs - s, axis=0))
        r = r2
    out.flush()
    del out
    np.savez(os.path.join(cache_dir, 'blocks.npz'), start=np.concatenate(bstart).astype(np.int64),
             length=np.concatenate(blen).astype(np.int32), label=np.concatenate(blab),
             lo=np.concatenate(blo), hi=np.concatenate(bhi), vol_lo=vlo, vol_hi=vhi, block=block,
             source=os.path.abspath(npz_path))
    print(f'cache built in {time.time() - t0:.1f}s: {sum(map(len, bstart)):,} blocks of <= {block} faces')


# ------------------------------------------------------------------------------------------ geometry
def plane_basis(normal, angle=0.0):
    """Orthonormal (u, v, n) for a plane; same convention as notebook 01, plus an in-plane rotation."""
    n = np.asarray(normal, np.float64)
    n = n / np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    if angle:
        ca, sa = np.cos(angle), np.sin(angle)
        u, v = ca * u + sa * v, -sa * u + ca * v
    return u, v, n


def plane_segments(verts, faces, labels, origin, u, v, n, box_planes=()):
    """Intersect faces (k,3 vertex ids) with the plane.  Returns 2D segment endpoints (k',2) x2, labels and a
    per-segment flag 'cut by a box plane' (face lies flat on one of `box_planes` = [(axis, value), ...]).

    Deterministic by construction: identical 3D edges (also the coincident duplicated walls of two
    neighbouring cells, which use different vertex ids) give bit-identical intersection points."""
    o = np.asarray(origin, np.float64)
    m = len(faces)
    d = np.empty((m, 3), np.float64)
    for k in range(3):
        p = verts[faces[:, k]].astype(np.float64)
        d[:, k] = (p[:, 0] - o[0]) * n[0] + (p[:, 1] - o[1]) * n[1] + (p[:, 2] - o[2]) * n[2]
    s = d >= 0
    cross = s.any(axis=1) & ~s.all(axis=1)
    idx = np.flatnonzero(cross)
    if len(idx) == 0:
        z = np.zeros((0, 2))
        return z, z, np.zeros(0, labels.dtype), np.zeros(0, bool)
    fc, dc, sc, lab = faces[idx], d[idx], s[idx], np.asarray(labels[idx])
    P = verts[fc].astype(np.float64)                               # (k,3,3)
    k = len(idx)
    on_box = np.zeros(k, bool)
    for ax, val in box_planes:
        on_box |= np.all(np.abs(P[:, :, ax] - val) < 1e-3, axis=1)
    pts = np.empty((k, 3, 3))
    ce = np.empty((k, 3), bool)
    with np.errstate(divide='ignore', invalid='ignore'):
        for e, (i, j) in enumerate(((0, 1), (1, 2), (2, 0))):
            A, B, da, db = P[:, i], P[:, j], dc[:, i], dc[:, j]
            swap = (A[:, 0] > B[:, 0]) | ((A[:, 0] == B[:, 0]) & (
                (A[:, 1] > B[:, 1]) | ((A[:, 1] == B[:, 1]) & (A[:, 2] > B[:, 2]))))
            A, B = np.where(swap[:, None], B, A), np.where(swap[:, None], A, B)
            da, db = np.where(swap, db, da), np.where(swap, da, db)
            t = da / (da - db)
            pts[:, e] = A + t[:, None] * (B - A)
            ce[:, e] = sc[:, i] != sc[:, j]
    ar = np.arange(k)
    e0 = np.argmax(ce, axis=1)
    e1 = 2 - np.argmax(ce[:, ::-1], axis=1)
    q0 = pts[ar, e0] - o
    q1 = pts[ar, e1] - o
    p0 = np.stack([q0[:, 0] * u[0] + q0[:, 1] * u[1] + q0[:, 2] * u[2],
                   q0[:, 0] * v[0] + q0[:, 1] * v[1] + q0[:, 2] * v[2]], axis=1)
    p1 = np.stack([q1[:, 0] * u[0] + q1[:, 1] * u[1] + q1[:, 2] * u[2],
                   q1[:, 0] * v[0] + q1[:, 1] * v[1] + q1[:, 2] * v[2]], axis=1)
    return p0, p1, lab, on_box


def _close_open_chains(p0, p1, li):
    """Fallback for non-watertight cells: pair up odd-degree segment endpoints per label (greedy nearest)."""
    pts = np.concatenate([p0, p1])
    labs = np.concatenate([li, li])
    key = np.concatenate([labs[:, None].astype(np.float64), pts], axis=1)
    uk, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    odd = np.flatnonzero(cnt % 2 == 1)
    add0, add1, addl = [], [], []
    for lab in np.unique(uk[odd, 0]):
        q = uk[odd[uk[odd, 0] == lab], 1:].copy()
        alive = np.ones(len(q), bool)
        for a in range(len(q)):
            if not alive[a]:
                continue
            alive[a] = False
            cand = np.flatnonzero(alive)
            if len(cand) == 0:
                break
            b = cand[np.argmin(((q[cand] - q[a]) ** 2).sum(axis=1))]
            alive[b] = False
            add0.append(q[a])
            add1.append(q[b])
            addl.append(int(lab))
    if not addl:
        return p0, p1, li, 0
    return (np.concatenate([p0, np.array(add0)]), np.concatenate([p1, np.array(add1)]),
            np.concatenate([li, np.array(addl, li.dtype)]), len(addl))


def _scanline_spans(p0, p1, li, shape, pixel_size):
    """Even-odd scanline fill of all labels at once.  Pixel (r,c) centre sits at plane coords
    x = (c + 0.5 - W/2) * ps,  y = (H/2 - r - 0.5) * ps  (image centred on the plane origin, rows down).
    Returns spans (label_index, row, c_start, c_end_exclusive) and the number of odd-parity (label,row) groups."""
    H, W = shape
    c0 = p0[:, 0] / pixel_size + (W / 2 - 0.5)
    r0 = (H / 2 - 0.5) - p0[:, 1] / pixel_size
    c1 = p1[:, 0] / pixel_size + (W / 2 - 0.5)
    r1 = (H / 2 - 0.5) - p1[:, 1] / pixel_size
    # canonical segment orientation (by row, then col) so duplicated walls give identical crossings
    sw = (r0 > r1) | ((r0 == r1) & (c0 > c1))
    r0, r1 = np.where(sw, r1, r0), np.where(sw, r0, r1)
    c0, c1 = np.where(sw, c1, c0), np.where(sw, c0, c1)
    a = np.clip(np.ceil(r0), 0, H).astype(np.int64)     # rows r with r0 <= r < r1 (half-open)
    b = np.clip(np.ceil(r1), 0, H).astype(np.int64)
    cnt = b - a
    keep = cnt > 0
    if not keep.any():
        e = np.zeros(0, np.int64)
        return e, e, e, e, 0
    r0, r1, c0, c1, a, cnt, li = r0[keep], r1[keep], c0[keep], c1[keep], a[keep], cnt[keep], li[keep]
    seg = np.repeat(np.arange(len(cnt)), cnt)
    rows = a[seg] + (np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt))
    xs = c0[seg] + (rows - r0[seg]) * ((c1 - c0) / (r1 - r0))[seg]
    labs = li[seg]
    order = np.lexsort((xs, rows, labs))
    xs, rows, labs = xs[order], rows[order], labs[order]
    newgrp = np.r_[True, (rows[1:] != rows[:-1]) | (labs[1:] != labs[:-1])]
    gstart = np.flatnonzero(newgrp)
    gsize = np.diff(np.r_[gstart, len(xs)])
    n_odd = int((gsize % 2).sum())
    if n_odd:  # drop the unmatched last crossing of odd groups (only if the fallback could not close loops)
        drop = np.zeros(len(xs), bool)
        drop[(gstart + gsize - 1)[gsize % 2 == 1]] = True
        xs, rows, labs = xs[~drop], rows[~drop], labs[~drop]
    cs = np.clip(np.ceil(xs[0::2]), 0, W).astype(np.int64)
    ce = np.clip(np.ceil(xs[1::2]), 0, W).astype(np.int64)
    ok = ce > cs
    return labs[0::2][ok], rows[0::2][ok], cs[ok], ce[ok], n_odd


def _paint(span_lab, span_row, cs, ce, n_lab, shape, max_overlap):
    """Rasterise spans; overlaps -> the cell with the smaller filled area wins (deterministic).
    Labels with > max_overlap of their area covered by other cells (envelope-like objects) are dropped."""
    H, W = shape
    length = ce - cs
    claimed = np.bincount(span_lab, weights=length, minlength=n_lab)
    rank = np.empty(n_lab, np.int64)                       # larger area -> lower rank (painted under)
    rank[np.lexsort((np.arange(n_lab), -claimed))] = np.arange(1, n_lab + 1)
    rank_to_lab = np.zeros(n_lab + 1, np.int64)
    rank_to_lab[rank] = np.arange(n_lab)
    tot = int(length.sum())
    pix = np.repeat(span_row * W + cs - np.cumsum(length) + length, length) + np.arange(tot)
    owner = np.zeros(H * W, np.int64)
    np.maximum.at(owner, pix, np.repeat(rank[span_lab], length))
    lab_img = np.where(owner > 0, rank_to_lab[owner] + 1, 0)    # label index + 1
    owned = np.bincount(lab_img, minlength=n_lab + 1)[1:]
    frac_lost = 1 - owned / np.maximum(claimed, 1)
    bad = np.flatnonzero((frac_lost > max_overlap) & (claimed > 0))
    if len(bad):
        drop = np.zeros(n_lab + 1, bool)
        drop[bad + 1] = True
        lab_img[drop[lab_img]] = 0
    return lab_img.reshape(H, W), bad, int((owned < claimed).sum())


def _finalize(lab_img, min_area_px, hole_px):
    """Split into 4-connected pieces, drop slivers, absorb small enclosed background holes, relabel 1..N.
    Returns (uint32 labels, source label index per output id (index+1 into the label array), stats)."""
    from skimage.measure import label as cc_label
    cc = cc_label(lab_img, background=0, connectivity=1)
    ncc = int(cc.max())
    src = np.zeros(ncc + 1, np.int64)
    src[cc.ravel()] = lab_img.ravel()
    area = np.bincount(cc.ravel(), minlength=ncc + 1)
    pieces = np.bincount(src[1:], minlength=int(lab_img.max()) + 1)
    small = area < min_area_px
    small[0] = False
    cc[small[cc]] = 0
    n_holes = 0
    if hole_px > 0:
        bgc, nb = ndimage.label(cc == 0)
        if nb:
            bsz = np.bincount(bgc.ravel())
            hsel = bsz <= hole_px
            hsel[0] = False
            hole = hsel[bgc]
            n_holes = int(hsel.sum())
            for _ in range(32):
                left = hole & (cc == 0)
                if not left.any():
                    break
                grown = ndimage.grey_dilation(cc, size=3)
                fill = left & (grown > 0)
                cc[fill] = grown[fill]
    keep = np.unique(cc)
    keep = keep[keep > 0]
    fw = np.zeros(ncc + 1, np.uint32)
    fw[keep] = np.arange(1, len(keep) + 1, dtype=np.uint32)
    out = fw[cc]
    stats = {'n_slivers_dropped': int(small.sum()), 'n_holes_filled': int(n_holes),
             'n_labels_split': int((pieces[1:] > 1).sum()), 'n_pieces': int(ncc)}
    return out, src[keep], stats


def section_from_faces(verts, faces, face_label, origin, normal, pixel_size, shape, *, angle=0.0,
                       exclude_labels=(), min_area_px=DEFAULT_MIN_AREA_PX, hole_px=DEFAULT_HOLE_PX,
                       max_overlap=0.5, box_planes=()):
    """Core: section from an (already culled) face subset.  Returns (labels uint32 (H,W), info).
    Cells whose cross-section in *this* plane contains a cap lying on one of `box_planes` (i.e. cells visibly
    truncated by the edge of the imaged volume -> straight cut edges) are left out of this section."""
    t0 = time.perf_counter()
    u, v, n = plane_basis(normal, angle)
    faces = np.asarray(faces)
    face_label = np.asarray(face_label)
    if len(exclude_labels):
        keep = ~np.isin(face_label, np.asarray(exclude_labels))
        faces, face_label = faces[keep], face_label[keep]
    p0, p1, lab, cap = plane_segments(verts, faces, face_label, origin, u, v, n, box_planes)
    trunc = np.unique(lab[cap])
    if len(trunc):
        keep = ~np.isin(lab, trunc)
        p0, p1, lab = p0[keep], p1[keep], lab[keep]
    t1 = time.perf_counter()
    labels, li = np.unique(lab, return_inverse=True)
    spans = _scanline_spans(p0, p1, li, shape, pixel_size)
    n_closed = 0
    if spans[4]:                                           # open (non-watertight) cross-sections: repair
        p0, p1, li, n_closed = _close_open_chains(p0, p1, li)
        spans = _scanline_spans(p0, p1, li, shape, pixel_size)
    lab_img, dropped, n_overlap = _paint(*spans[:4], len(labels), shape, max_overlap)
    t2 = time.perf_counter()
    out, src, st = _finalize(lab_img, min_area_px, hole_px)
    t3 = time.perf_counter()
    area = np.bincount(out.ravel())[1:]
    info = {
        'origin': [float(x) for x in origin], 'normal': n.tolist(), 'angle': float(angle),
        'u': u.tolist(), 'v': v.tolist(), 'pixel_size': float(pixel_size), 'shape': [int(shape[0]), int(shape[1])],
        'n_cells': int(out.max()), 'n_mgx_cut': int(len(labels)), 'n_segments': int(len(p0)),
        'n_truncated_dropped': int(len(trunc)),
        'n_faces_tested': int(len(faces)), 'n_odd_rows': int(spans[4]), 'n_chain_closures': int(n_closed),
        'n_overlapping_labels': n_overlap, 'dropped_envelope_like': [int(x) for x in labels[dropped]],
        'fg_frac': float((out > 0).mean()),
        'eqd_px_median': float(np.median(2 * np.sqrt(area / np.pi))) if len(area) else 0.0,
        'mgx_labels': [int(x) for x in labels[src - 1]],
        't_cut': t1 - t0, 't_fill': t2 - t1, 't_clean': t3 - t2,
    }
    info.update(st)
    return out, info


def section(verts, faces, face_label, origin, normal, pixel_size, shape, *, chunk=4_000_000, **kw):
    """Requested raw-array API: plane through `origin` with `normal`, `pixel_size` mesh units per pixel,
    image of `shape` centred on the origin.  Scans all faces in chunks (no cache).  Returns uint32 labels."""
    u, v, n = plane_basis(normal)
    o = np.asarray(origin, np.float64)
    keep = []
    for s in range(0, len(faces), chunk):                   # cheap pre-filter on the plane distance
        f = np.asarray(faces[s:s + chunk])
        d = np.empty(f.shape, np.float32)
        for k in range(3):
            p = verts[f[:, k]]
            d[:, k] = (p[:, 0] - o[0]) * n[0] + (p[:, 1] - o[1]) * n[1] + (p[:, 2] - o[2]) * n[2]
        keep.append(s + np.flatnonzero((d.min(axis=1) <= 1e-3) & (d.max(axis=1) >= -1e-3)))
    keep = np.concatenate(keep)
    lab, _ = section_from_faces(verts, np.asarray(faces[keep]), np.asarray(face_label[keep]), origin, normal,
                                pixel_size, shape, **kw)
    return lab


# --------------------------------------------------------------------------------------------- slicer
def find_envelope_labels(cell_label, lo, hi, vol_lo, vol_hi, frac=0.85):
    """Labels whose bbox spans >= frac of the volume along >= 2 axes (outer envelope / background object)."""
    rel = (hi - lo) / np.maximum(np.asarray(vol_hi) - np.asarray(vol_lo), 1e-9)
    return cell_label[(rel >= frac).sum(axis=1) >= 2]


def find_box_labels(lo, hi, cell_label, vol_lo, vol_hi, tol=1.0):
    """Cells touching the faces of the imaged volume: truncated by the stack border (straight cut faces)."""
    return cell_label[((lo <= np.asarray(vol_lo) + tol) | (hi >= np.asarray(vol_hi) - tol)).any(axis=1)]


class MeshSlicer:
    def __init__(self, npz_path, cache_dir, exclude_labels=None, drop_box_cells=False, drop_truncated=True):
        npz_path = os.path.expanduser(npz_path)
        cache_dir = os.path.expanduser(cache_dir)
        if not os.path.exists(os.path.join(cache_dir, 'blocks.npz')):
            build_cache(npz_path, cache_dir)
        self.verts = npz_memmap(npz_path, 'verts')
        self.face_label = npz_memmap(npz_path, 'face_label')
        self.faces = np.load(os.path.join(cache_dir, 'faces_sorted.npy'), mmap_mode='r')
        with np.load(os.path.join(cache_dir, 'blocks.npz')) as b:
            self.bstart, self.blen, self.blab = b['start'], b['length'].astype(np.int64), b['label']
            lo, hi = b['lo'].astype(np.float64), b['hi'].astype(np.float64)
            self.vol_lo, self.vol_hi = b['vol_lo'], b['vol_hi']
        self.bc, self.bh = (lo + hi) / 2, (hi - lo) / 2
        with np.load(npz_path) as z:
            self.cell_label, self.cell_lo, self.cell_hi = z['cell_label'], z['cell_bbox_lo'], z['cell_bbox_hi']
            self.cell_nfaces = z['cell_nfaces']
        if exclude_labels is None:
            exclude_labels = find_envelope_labels(self.cell_label, self.cell_lo, self.cell_hi,
                                                  self.vol_lo, self.vol_hi)
        self.envelope = np.asarray(exclude_labels, np.int32)
        self.box_cells = np.setdiff1d(find_box_labels(self.cell_lo, self.cell_hi, self.cell_label, self.vol_lo,
                                                      self.vol_hi), self.envelope) if drop_box_cells else \
            np.zeros(0, np.int32)
        self.exclude = np.union1d(self.envelope, self.box_cells).astype(np.int32)
        self.box_planes = [(a, float(b)) for a in range(3) for b in (self.vol_lo[a], self.vol_hi[a])] \
            if drop_truncated else []
        self.bok = ~np.isin(self.blab, self.exclude)
        keep = ~np.isin(self.cell_label, self.exclude)
        self.cell_center = ((self.cell_lo + self.cell_hi) / 2)[keep].astype(np.float64)
        self.cell_ext = (self.cell_hi - self.cell_lo)[keep].astype(np.float64)

    def warm(self, chunk=1 << 26):
        """Sequentially pre-read the memory-mapped arrays into the page cache (else the first sections are
        I/O bound on random page faults: seen 5-35 s instead of ~0.1 s for the cull step on a busy VM)."""
        t0 = time.perf_counter()
        for a in (self.verts, self.faces, self.face_label):
            flat = a.reshape(-1)
            step = max(chunk // flat.itemsize, 1)
            for s in range(0, flat.shape[0], step):
                flat[s:s + step].max()
        return time.perf_counter() - t0

    def candidate_faces(self, origin, u, v, n, half_height):
        """Blocks whose bbox meets the plane and whose rows can fall inside the image."""
        rel = self.bc - np.asarray(origin, np.float64)
        rad_n = self.bh @ np.abs(n)
        hit = self.bok & (np.abs(rel @ n) <= rad_n + 1e-3)
        hit &= np.abs(rel @ v) <= half_height + self.bh @ np.abs(v) + 1e-3
        st, ln = self.bstart[hit], self.blen[hit]
        tot = int(ln.sum())
        return np.repeat(st - np.cumsum(ln) + ln, ln) + np.arange(tot)

    def section(self, origin, normal, pixel_size=DEFAULT_PIXEL_SIZE, shape=(1536, 1536), angle=0.0, **kw):
        t0 = time.perf_counter()
        u, v, n = plane_basis(normal, angle)
        ids = self.candidate_faces(origin, u, v, n, shape[0] / 2 * pixel_size)
        faces = self.faces[ids]
        flab = self.face_label[ids]
        t1 = time.perf_counter()
        kw.setdefault('box_planes', self.box_planes)
        lab, info = section_from_faces(self.verts, faces, flab, origin, normal, pixel_size, shape, angle=angle,
                                       **kw)
        info['t_cull'] = t1 - t0
        info['t_total'] = time.perf_counter() - t0
        return lab, info

    # ---- plane sampling for banks ----
    def tissue_extent(self, n):
        p = self.cell_center @ n
        return np.percentile(p, [2, 98])

    def random_plane(self, rng, pixel_size, axis_frac=0.25, inner=0.8):
        """Random normal (25% within 12 deg of an axis, else uniform on the sphere), random offset through
        the inner `inner` fraction of the tissue along n, image centred on the tissue, random in-plane angle."""
        if rng.random() < axis_frac:
            a = np.zeros(3)
            a[rng.integers(3)] = rng.choice([-1, 1])
            n = a + rng.normal(0, np.tan(np.deg2rad(12)) / 1.5, 3) * (1 - np.abs(a))
        else:
            n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        lo, hi = self.tissue_extent(n)
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * inner
        off = rng.uniform(mid - half, mid + half)
        c = self.cell_center.mean(axis=0)
        origin = c + (off - c @ n) * n
        angle = rng.uniform(0, 2 * np.pi)
        u, v, _ = plane_basis(n, angle)
        near = np.abs((self.cell_center - origin) @ n) <= self.cell_ext.max(axis=1) / 2
        if near.any():
            rel = self.cell_center[near] - origin
            ext = np.abs(rel @ u).max() + 60, np.abs(rel @ v).max() + 60
            side = int(np.clip(np.ceil(2 * max(ext) / pixel_size / 64) * 64, 1024, 2048))
        else:
            side = 1024
        return origin, n, angle, (side, side)


# ------------------------------------------------------------------------------------------------ CLI
def crop_to_tissue(lab, min_side=1024, margin=48):
    """Crop a section to the labelled bbox + margin (each side >= min_side when the frame allows).
    Returns (crop, [y0, x0]): pixel (r, c) of the crop is (r + y0, c + x0) in the full plane-centred frame."""
    H, W = lab.shape
    rows, cols = np.flatnonzero((lab > 0).any(axis=1)), np.flatnonzero((lab > 0).any(axis=0))
    if len(rows) == 0:
        return lab, [0, 0]
    out = []
    for lo_, hi_, n_ in ((rows[0], rows[-1] + 1, H), (cols[0], cols[-1] + 1, W)):
        a, b = max(lo_ - margin, 0), min(hi_ + margin, n_)
        if b - a < min(min_side, n_):
            grow = min(min_side, n_) - (b - a)
            a = max(a - grow // 2, 0)
            b = a + min(min_side, n_) if a + min(min_side, n_) <= n_ else n_
            a = b - max(b - a, min(min_side, n_))
        out.append((a, b))
    (y0, y1), (x0, x1) = out
    return lab[y0:y1, x0:x1], [int(y0), int(x0)]


def _write_tif(path, lab):
    import tifffile
    tifffile.imwrite(path, lab.astype(np.uint32), compression='zlib')


def main(argv):
    cmd = argv[1]
    if cmd == 'cache':
        build_cache(argv[2], argv[3])
        return
    ms = MeshSlicer(argv[2], argv[3])
    print(f'excluded: envelope {ms.envelope.tolist()}, {len(ms.box_cells)} box-touching cells globally; '
          f'per-section drop of cells cut by the volume box: {bool(ms.box_planes)}', flush=True)
    if os.environ.get('MESH_SLICE_WARM') == '1':      # opt-in: helps on a quiet VM, hurts under heavy disk I/O
        print(f'page-cache warm-up {ms.warm():.1f}s', flush=True)
    if cmd == 'one':
        normals = [tuple(map(float, argv[4:7]))] if len(argv) >= 7 else [(0, 0, 1), (1, 0, 0), (0.3, -0.5, 0.8)]
        c = ms.cell_center.mean(axis=0)
        for nrm in normals:
            for rep in range(2):
                lab, info = ms.section(c, nrm, DEFAULT_PIXEL_SIZE, (1536, 1536))
                print(json.dumps({k: (round(x, 3) if isinstance(x, float) else x) for k, x in info.items()
                                  if k not in ('mgx_labels', 'u', 'v')}), flush=True)
        return
    if cmd == 'bank':
        out_dir = os.path.expanduser(argv[4])
        n_want = int(argv[5]) if len(argv) > 5 else 50
        seed = int(argv[6]) if len(argv) > 6 else 0
        ps0 = float(argv[7]) if len(argv) > 7 else DEFAULT_PIXEL_SIZE
        global PS_LO, PS_HI
        if len(argv) > 9:
            PS_LO, PS_HI = float(argv[8]), float(argv[9])
        os.makedirs(out_dir, exist_ok=True)
        rng = np.random.default_rng(seed)
        manifest, tries, t_all = [], 0, time.time()
        while len(manifest) < n_want and tries < 4 * n_want:
            tries += 1
            ps = float(ps0 * np.exp(rng.uniform(np.log(PS_LO), np.log(PS_HI))))
            origin, n, angle, shape = ms.random_plane(rng, ps)
            lab, info = ms.section(origin, n, ps, shape, angle=angle)
            lab, info['crop_y0x0'] = crop_to_tissue(lab)
            info['frame_shape'], info['shape'] = info['shape'], list(lab.shape)
            info['fg_frac'] = float((lab > 0).mean())
            if info['n_cells'] < 40 or info['fg_frac'] < 0.2:
                print(f'skip near-empty: cells {info["n_cells"]} fg {info["fg_frac"]:.2f}', flush=True)
                continue
            name = f'sec_{len(manifest):03d}.tif'
            _write_tif(os.path.join(out_dir, name), lab)
            info['file'] = name
            manifest.append(info)
            print(f'{name} shape {lab.shape} ps {ps:.3f} n {np.round(n, 2).tolist()} cells {info["n_cells"]} '
                  f'trunc-dropped {info["n_truncated_dropped"]} fg {info["fg_frac"]:.2f} '
                  f'eqd_med {info["eqd_px_median"]:.1f}px '
                  f't {info["t_total"]:.2f}s (cull {info["t_cull"]:.2f} cut {info["t_cut"]:.2f} '
                  f'fill {info["t_fill"]:.2f} clean {info["t_clean"]:.2f})', flush=True)
        with open(os.path.join(out_dir, 'manifest.json'), 'w') as f:
            json.dump({'mesh': os.path.abspath(os.path.expanduser(argv[2])), 'default_pixel_size': ps0,
                       'geometry': 'pixel (r,c) of a mask = (r+y0, c+x0) of the frame (H,W) = frame_shape centred '
                                   'on origin; plane coords x=(c+x0+0.5-W/2)*ps, y=(H/2-(r+y0)-0.5)*ps; '
                                   '3D point = origin + x*u + y*v',
                       'pixel_size_range': [PS_LO * ps0, PS_HI * ps0], 'seed': seed,
                       'min_area_px': DEFAULT_MIN_AREA_PX, 'envelope_labels': ms.envelope.tolist(),
                       'box_cells_excluded': ms.box_cells.tolist(), 'sections': manifest}, f)
        tt = [m['t_total'] for m in manifest]
        print(f'wrote {len(manifest)} sections ({tries} tried) in {time.time() - t_all:.0f}s; '
              f'section time median {np.median(tt):.2f}s max {np.max(tt):.2f}s')


if __name__ == '__main__':
    main(sys.argv)
