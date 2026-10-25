"""Read-only QC of callus masks: label structure, cell sizes, tissue coverage, overlay PNGs.

usage: python -I mask_qc.py <callus_root> <out_dir> <comma-separated sample numbers>
"""
import json
import os
import struct
import sys
import time
import zlib

import numpy as np
import tifffile
from scipy import ndimage, stats

ROOT, OUT = sys.argv[1], sys.argv[2]
SAMPLES = [int(s) for s in sys.argv[3].split(',')]
STRIP = 500
OV = 15  # overview downsample: 12000 -> 800
BIG = np.iinfo(np.int64).max
os.makedirs(OUT, exist_ok=True)


def write_png(path, rgb):
    h, w, _ = rgb.shape
    raw = b''.join(b'\x00' + rgb[y].tobytes() for y in range(h))

    def chunk(tag, data):
        return (struct.pack('>I', len(data)) + tag + data
                + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff))

    with open(path, 'wb') as f:
        f.write(b'\x89PNG\r\n\x1a\n'
                + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 2, 0, 0, 0))
                + chunk(b'IDAT', zlib.compress(raw, 6))
                + chunk(b'IEND', b''))


def to_u8(img, lo=1, hi=99.5):
    a, b = np.percentile(img, [lo, hi])
    return (np.clip((img - a) / max(b - a, 1e-6), 0, 1) * 255).astype(np.uint8)


def outline(lab):
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]
    b[1:] |= lab[1:] != lab[:-1]
    b[:-1] |= lab[:-1] != lab[1:]
    return b & (lab > 0)


def overlay(gray, lab, tint=False):
    rgb = np.repeat(gray[..., None], 3, axis=2).astype(np.float32)
    if tint:
        fg = lab > 0
        rgb[fg] = rgb[fg] * 0.7 + np.array([0, 255, 0], np.float32) * 0.3
    rgb[outline(lab)] = (255, 40, 40)
    return rgb.astype(np.uint8)


def otsu(x):
    hist, edges = np.histogram(x, 256)
    c = (edges[:-1] + edges[1:]) / 2
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    s0 = np.cumsum(hist * c)
    m0 = s0 / np.maximum(w0, 1)
    m1 = (s0[-1] - s0) / np.maximum(w1, 1)
    return c[np.argmax(w0 * w1 * (m0 - m1) ** 2)]


def analyze(n):
    t0 = time.time()
    m = tifffile.memmap(f'{ROOT}/masks/callus_{n}_masks.tif', mode='r')
    p = tifffile.memmap(f'{ROOT}/images/callus_{n}_polyt.tif', mode='r')
    H, W = m.shape
    assert p.shape == m.shape, (p.shape, m.shape)
    mn = min(int(m[y:y + STRIP].min()) for y in range(0, H, STRIP))
    mx = max(int(m[y:y + STRIP].max()) for y in range(0, H, STRIP))
    if mn < 0 or mx > 20_000_000:
        return {'sample': n, 'error': f'label range {mn}..{mx}'}
    L = mx + 1
    area = np.zeros(L, np.int64)
    sy = np.zeros(L)
    sx = np.zeros(L)
    first = np.full(L, -1, np.int64)
    ll = lb = thin_gap = 0
    prev = None
    cols = np.arange(W, dtype=np.float64)
    for y0 in range(0, H, STRIP):
        s = np.asarray(m[y0:y0 + STRIP]).astype(np.int64)
        h = s.shape[0]
        flat = s.ravel()
        area += np.bincount(flat, minlength=L)
        sy += np.bincount(flat, weights=np.repeat(np.arange(y0, y0 + h, dtype=np.float64), W), minlength=L)
        sx += np.bincount(flat, weights=np.tile(cols, h), minlength=L)
        u, idx = np.unique(flat, return_index=True)
        new = first[u] < 0
        first[u[new]] = y0 * W + idx[new]
        pairs = [(s[:, :-1], s[:, 1:]), (s[:-1], s[1:])]
        if prev is not None:
            pairs.append((prev, s[0]))
        for a, b in pairs:
            fa, fb = a > 0, b > 0
            ll += int(np.count_nonzero((a != b) & fa & fb))
            lb += int(np.count_nonzero(fa ^ fb))
        prev = s[-1].copy()
        # background pixels lying in a thin (<=4 px) gap between two different cells
        hi = ndimage.maximum_filter(s, size=5)
        lo = ndimage.minimum_filter(np.where(s > 0, s, BIG), size=5)
        thin_gap += int(np.count_nonzero((s == 0) & (hi > 0) & (lo < BIG) & (hi != lo)))

    labels = np.nonzero(area[1:])[0] + 1
    a = area[labels]
    nl = len(labels)
    cy, cx = sy[labels] / a, sx[labels] / a
    eqd = 2 * np.sqrt(a / np.pi)
    fi = first[labels]

    # connected components and holes on a random subset of labels
    try:
        objs = ndimage.find_objects(m)
    except Exception:
        objs = ndimage.find_objects(np.asarray(m).astype(np.int32))
    rng = np.random.default_rng(0)
    multi = holes = 0
    pick = rng.choice(labels, size=min(300, nl), replace=False)
    for lab in pick:
        sl = objs[lab - 1]
        crop = np.asarray(m[sl]) == lab
        multi += ndimage.label(crop)[1] > 1
        holes += int(ndimage.binary_fill_holes(crop).sum() - crop.sum()) > 0

    # overview + tissue coverage
    Ho, Wo = H // OV, W // OV
    pov = np.zeros((Ho, Wo), np.float32)
    for i in range(0, Ho, 40):
        blk = np.asarray(p[i * OV:(i + 40) * OV, :Wo * OV], dtype=np.float32)
        r = blk.shape[0] // OV
        pov[i:i + r] = blk[:r * OV].reshape(r, OV, Wo, OV).mean(axis=(1, 3))
    mov = np.asarray(m[OV // 2::OV, OV // 2::OV])[:Ho, :Wo]
    lg = np.log1p(pov)
    sm = ndimage.gaussian_filter(lg, 3)
    tissue = ndimage.binary_fill_holes(ndimage.binary_closing(sm > otsu(sm), iterations=3))
    lab_ov = mov > 0
    coverage = float((tissue & lab_ov).sum() / max(tissue.sum(), 1))
    outside = float((lab_ov & ~tissue).sum() / max(lab_ov.sum(), 1))

    def zoom(cy0, cx0, size, step):
        y0 = int(np.clip(cy0 - size // 2, 0, H - size))
        x0 = int(np.clip(cx0 - size // 2, 0, W - size))
        lab = np.asarray(m[y0:y0 + size:step, x0:x0 + size:step])
        img = np.asarray(p[y0:y0 + size, x0:x0 + size], dtype=np.float32)
        if step > 1:
            img = img.reshape(size // step, step, size // step, step).mean(axis=(1, 3))
        return overlay(to_u8(img), lab), [y0, x0, size]

    small = eqd <= np.median(eqd)
    gy, gx = cy[small].mean(), cx[small].mean()
    j1 = np.argmin((cy - gy) ** 2 + (cx - gx) ** 2 + np.where(small, 0, 1e18))
    j2 = np.argsort(a)[int(0.975 * (nl - 1))]
    z1, box1 = zoom(cy[j1], cx[j1], 800, 1)
    z2, box2 = zoom(cy[j2], cx[j2], 1600, 2)
    ov = overlay(to_u8(lg), mov, tint=True)
    sep = np.full((800, 8, 3), 255, np.uint8)
    write_png(f'{OUT}/callus_{n}_qc.png', np.concatenate([ov, sep, z1, sep, z2], axis=1))

    pct = np.percentile(eqd, [1, 5, 25, 50, 75, 95, 99])
    return {
        'sample': n, 'dtype': str(m.dtype), 'shape': [H, W],
        'n_labels': int(nl), 'max_label': int(mx), 'consecutive': bool(mx == nl),
        'labelled_frac': round(float(a.sum() / (H * W)), 4),
        'tissue_coverage': round(coverage, 3), 'labelled_outside_tissue': round(outside, 3),
        'eqdiam_p1_5_25_50_75_95_99': [round(float(v), 1) for v in pct],
        'eqdiam_max': round(float(eqd.max()), 1),
        'n_lt15px': int((a < 15).sum()), 'n_lt200px': int((a < 200).sum()),
        'contact_cell_cell_frac': round(ll / max(ll + lb, 1), 3),
        'thin_gap_bg_px_per_cell': round(thin_gap / max(nl, 1), 1),
        'raster_order_frac': round(float(np.mean(np.diff(fi) > 0)), 3),
        'spearman_label_vs_area': round(float(stats.spearmanr(labels, a).statistic), 3),
        'spearman_label_vs_centroid_y': round(float(stats.spearmanr(labels, cy).statistic), 3),
        'sampled_multi_component_frac': round(multi / len(pick), 3),
        'sampled_with_holes_frac': round(holes / len(pick), 3),
        'zoom_dense_yx_size': box1, 'zoom_large_yx_size_step2': box2,
        'seconds': round(time.time() - t0, 1),
    }


results = []
for n in SAMPLES:
    r = analyze(n)
    results.append(r)
    print(json.dumps(r), flush=True)
    with open(f'{OUT}/stats.json', 'w') as f:
        json.dump(results, f, indent=1)
