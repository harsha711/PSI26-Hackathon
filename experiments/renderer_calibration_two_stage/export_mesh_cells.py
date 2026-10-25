"""Export the MorphoGraphX mesh cells behind saved mesh-section training crops, for the frontend's real 3D->2D view.

For each crop: gather every face of the 3D cells that appear in it, re-cut them at the recorded plane and check the
result against the saved section (full resolution and after decimation), then write the cells in plane coordinates
(x along u, y along v, z along the normal; the crop spans [-1, 1] in x and y, row 0 at y = +1).

usage (VM, CPU only): nice -n 19 ~/venvs/psi/bin/python -I export_mesh_cells.py <mesh.npz> <sections_dir> <cache_dir>
                      <crops.json> <out_dir> [max_faces=150000]
crops.json: [{"id": ..., "source": "sec_039.tif", "crop": [y, x, h, w]}, ...]  (crop box in the 4/3-zoomed section)
"""
import json
import os
import sys
import time

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mesh_slice import npz_memmap, section_from_faces  # noqa: E402

ZOOM = 4 / 3          # build_synth_dataset.py --mask-zoom used for the section sets
BOX_MARGIN = 1.1      # keep faces whose centroid is within 1.1x the crop half-size in-plane
DEPTH = 1.0           # ... and within 1.0x the crop half-size along the normal


def zoom_nearest(m, z):
    """Same as build_synth_dataset.zoom_nearest (that module parses argv on import)."""
    H, W = m.shape
    rows = np.minimum((np.arange(int(round(H * z))) / z).astype(np.int64), H - 1)
    cols = np.minimum((np.arange(int(round(W * z))) / z).astype(np.int64), W - 1)
    return m[rows][:, cols]


def recut_agreement(verts, faces, flab, info, box_planes, saved_mgx_crop, crop):
    """Re-cut at the recorded plane; share of labelled crop pixels whose 3D cell matches the saved mask."""
    lab, cut = section_from_faces(verts, faces, flab, info['origin'], info['normal'], info['pixel_size'],
                                  tuple(info['frame_shape']), angle=info['angle'], box_planes=box_planes)
    lut = np.zeros(int(lab.max()) + 1, np.int64)
    lut[1:] = cut['mgx_labels']
    mgx = lut[lab]
    y0, x0 = info['crop_y0x0']
    H, W = info['shape']
    cy, cx, h, w = crop
    got = zoom_nearest(mgx[y0:y0 + H, x0:x0 + W], ZOOM)[cy:cy + h, cx:cx + w]
    fg = saved_mgx_crop > 0
    return float((got[fg] == saved_mgx_crop[fg]).mean()), float((got[~fg] == 0).mean()) if (~fg).any() else 1.0


def cluster(verts, faces, flab, g):
    """Vertex-clustering decimation on a grid of g mesh units; drops collapsed and duplicate faces."""
    key = np.floor(verts / g).astype(np.int64)
    uk, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((len(uk), 3))
    np.add.at(sums, inv, verts)
    nv = sums / np.bincount(inv, minlength=len(uk))[:, None]
    f = inv[faces]
    ok = (f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])
    f, fl = f[ok], flab[ok]
    srt = np.sort(f, axis=1)
    _, first = np.unique(np.c_[srt, fl], axis=0, return_index=True)
    first = np.sort(first)
    return nv, f[first], fl[first]


def main(argv):
    mesh_path, sec_dir, cache_dir, crops_path, out_dir = map(os.path.expanduser, argv[1:6])
    max_faces = int(argv[6]) if len(argv) > 6 else 150_000
    os.makedirs(out_dir, exist_ok=True)
    t0 = time.time()
    V = npz_memmap(mesh_path, 'verts')
    F = npz_memmap(mesh_path, 'faces')
    FL = np.asarray(npz_memmap(mesh_path, 'face_label'))
    starts = np.r_[0, np.flatnonzero(FL[1:] != FL[:-1]) + 1]
    run_label = FL[starts]
    run_end = np.r_[starts[1:], len(FL)]
    with np.load(os.path.join(cache_dir, 'blocks.npz')) as b:
        vol_lo, vol_hi = b['vol_lo'], b['vol_hi']
    box_planes = [(a, float(v)) for a in range(3) for v in (vol_lo[a], vol_hi[a])]
    manifest = {s['file']: s for s in json.load(open(os.path.join(sec_dir, 'manifest.json')))['sections']}
    print(f'mesh opened in {time.time() - t0:.1f}s', flush=True)
    summary = []
    for item in json.load(open(crops_path)):
        t1 = time.time()
        info = manifest[item['source']]
        cy, cx, h, w = item['crop']
        sec = tifffile.imread(os.path.join(sec_dir, item['source']))
        sec_lut = np.r_[0, np.asarray(info['mgx_labels'], np.int64)]
        saved = sec_lut[zoom_nearest(sec, ZOOM)[cy:cy + h, cx:cx + w]]
        cells = np.unique(saved[saved > 0])
        runs = np.searchsorted(run_label, cells)
        assert np.all(run_label[runs] == cells), 'crop cell missing from mesh'
        fidx = np.concatenate([np.arange(starts[r], run_end[r]) for r in runs])
        faces_g = np.asarray(F[fidx])
        flab = FL[fidx]
        used, local = np.unique(faces_g, return_inverse=True)
        verts = np.asarray(V[used], np.float64)
        faces = local.reshape(-1, 3)
        full_fg, full_bg = recut_agreement(verts, faces, flab, info, box_planes, saved, item['crop'])

        o, u, v, n = (np.asarray(info[k], np.float64) for k in ('origin', 'u', 'v', 'normal'))
        rel = verts - o
        pc = np.c_[rel @ u, rel @ v, rel @ n]
        y0, x0 = info['crop_y0x0']
        Hf, Wf = info['frame_shape']
        ps = info['pixel_size']
        x_lo, x_hi = (cx / ZOOM + x0 - Wf / 2) * ps, ((cx + w) / ZOOM + x0 - Wf / 2) * ps
        y_hi, y_lo = (Hf / 2 - (cy / ZOOM + y0)) * ps, (Hf / 2 - ((cy + h) / ZOOM + y0)) * ps
        xc, yc, half = (x_lo + x_hi) / 2, (y_lo + y_hi) / 2, (x_hi - x_lo) / 2
        cen = pc[faces].mean(axis=1)
        near = (np.abs(cen[:, 0] - xc) <= BOX_MARGIN * half) & (np.abs(cen[:, 1] - yc) <= BOX_MARGIN * half) & \
               (np.abs(cen[:, 2]) <= DEPTH * half)
        bf, bl = faces[near], flab[near]

        g = 1.0
        dv, df, dl = cluster(verts, bf, bl, g)
        while len(df) > max_faces:
            g *= 1.25
            dv, df, dl = cluster(verts, bf, bl, g)
        dec_fg, _ = recut_agreement(dv, df, dl, info, box_planes, saved, item['crop'])

        out_v = ((np.c_[(dv - o) @ u, (dv - o) @ v, (dv - o) @ n] - [xc, yc, 0]) / half).astype(np.float32)
        out_f = df.astype(np.uint32)
        out_l = dl.astype(np.uint16)
        name = item['id']
        with open(os.path.join(out_dir, f'{name}.bin'), 'wb') as fh:
            fh.write(out_v.tobytes())
            fh.write(out_f.tobytes())
            fh.write(out_l.tobytes())
        meta = {'id': name, 'source': item['source'], 'crop': item['crop'], 'n_verts': int(len(out_v)),
                'n_faces': int(len(out_f)), 'cells': cells.tolist(), 'grid_units': round(g, 3),
                'half_size_units': half, 'pixel_size': ps, 'full_res_faces': int(len(faces)),
                'faces_near_crop': int(len(bf)), 'recut_agreement_full': full_fg,
                'recut_background_agreement_full': full_bg, 'recut_agreement_decimated': dec_fg,
                'layout': 'float32 verts (n_verts,3) | uint32 faces (n_faces,3) | uint16 mgx label per face'}
        with open(os.path.join(out_dir, f'{name}.json'), 'w') as fh:
            json.dump(meta, fh)
        summary.append(meta)
        print(f"{name} {item['source']}: {len(cells)} cells, {len(faces):,} faces -> {len(bf):,} near crop -> "
              f"{len(out_f):,} at grid {g:.2f}; recut agreement full {full_fg:.4f} (bg {full_bg:.4f}), "
              f"decimated {dec_fg:.4f}; {time.time() - t1:.1f}s", flush=True)
    with open(os.path.join(out_dir, 'summary.json'), 'w') as fh:
        json.dump(summary, fh, indent=1)
    print(f'done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv)
