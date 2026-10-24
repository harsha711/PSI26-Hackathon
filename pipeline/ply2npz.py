"""Convert a MorphoGraphX ASCII PLY (triangle faces with a per-face label) into a compact .npz
and print per-cell size stats for scale matching. Streams the file in chunks (peak RAM ~1.5 GB
for the 36M-face callus mesh).

usage: python -I ply2npz.py <in.ply> <out.npz>
"""
import itertools
import sys
import time

import numpy as np

src, dst = sys.argv[1:3]
CHUNK = 2_000_000
t0 = time.time()


def chunks(f, nrows, ncols, dtype):
    left = nrows
    while left:
        n = min(CHUNK, left)
        a = np.fromstring(''.join(itertools.islice(f, n)), dtype=dtype, sep=' ')
        assert a.size == n * ncols, (a.size, n, ncols)
        yield nrows - left, a.reshape(n, ncols)
        left -= n


with open(src, 'r', encoding='ascii', errors='replace') as f:
    elems = []
    while True:
        tok = f.readline().split()
        if tok == ['end_header']:
            break
        if tok[:1] == ['format']:
            assert tok[1] == 'ascii', tok
        elif tok[:1] == ['element']:
            elems.append((tok[1], int(tok[2]), []))
        elif tok[:1] == ['property']:
            elems[-1][2].append(tok[-1])
    print('header', elems, flush=True)
    (vname, nv, vprops), (fname, nf, fprops) = elems
    assert vname == 'vertex' and vprops == ['x', 'y', 'z', 'label', 'signal'], vprops
    assert fname == 'face' and fprops == ['vertex_index', 'label'], fprops

    verts = np.empty((nv, 3), np.float32)
    vlabel = np.empty(nv, np.int32)
    vsignal = np.empty(nv, np.float32)
    for s, a in chunks(f, nv, 5, np.float64):
        verts[s:s + len(a)] = a[:, :3]
        vlabel[s:s + len(a)] = a[:, 3]
        vsignal[s:s + len(a)] = a[:, 4]
    print(f'vertices read {time.time() - t0:.0f}s', flush=True)

    faces = np.empty((nf, 3), np.int32)
    flabel = np.empty(nf, np.int32)
    for s, a in chunks(f, nf, 5, np.int64):  # "3 i j k label"
        assert (a[:, 0] == 3).all(), 'non-triangle faces present'
        faces[s:s + len(a)] = a[:, 1:4]
        flabel[s:s + len(a)] = a[:, 4]
    print(f'faces read {time.time() - t0:.0f}s', flush=True)

# per-cell bounding boxes from face vertices, chunk by chunk
lmin, lmax = int(flabel.min()), int(flabel.max())
off = -min(lmin, 0)
lo = np.full((lmax + off + 1, 3), np.inf, np.float32)
hi = np.full((lmax + off + 1, 3), -np.inf, np.float32)
nfaces = np.bincount(flabel + off, minlength=lmax + off + 1)
for s in range(0, nf, CHUNK):
    tri = verts[faces[s:s + CHUNK]]
    lab = flabel[s:s + CHUNK] + off
    order = np.argsort(lab, kind='stable')
    u, st = np.unique(lab[order], return_index=True)
    np.minimum.at(lo, u, np.minimum.reduceat(tri.min(axis=1)[order], st))
    np.maximum.at(hi, u, np.maximum.reduceat(tri.max(axis=1)[order], st))
present = nfaces > 0
labs = np.nonzero(present)[0] - off
lo, hi, nfaces = lo[present], hi[present], nfaces[present]

np.savez(dst, verts=verts, faces=faces, face_label=flabel, vertex_label=vlabel, vertex_signal=vsignal,
         cell_label=labs.astype(np.int32), cell_bbox_lo=lo, cell_bbox_hi=hi, cell_nfaces=nfaces)

ext = (hi - lo)[labs > 0]
geo = np.cbrt(np.prod(np.maximum(ext, 1e-6), axis=1))
print(f'saved {dst} in {time.time() - t0:.0f}s')
print(f'vertices {nv:,}  faces {nf:,}  labels {len(labs):,} (<=0: {int((labs <= 0).sum())})')
print('mesh bbox lo', verts.min(axis=0).round(1).tolist(), 'hi', verts.max(axis=0).round(1).tolist())
print('cell bbox geometric-mean extent p5/25/50/75/95/max:',
      np.percentile(geo, [5, 25, 50, 75, 95, 100]).round(1).tolist())
print('cell longest extent p50/p95/max:', np.percentile(ext.max(axis=1), [50, 95, 100]).round(1).tolist())
print('faces per cell p5/50/95:', np.percentile(nfaces[labs > 0], [5, 50, 95]).astype(int).tolist())
