"""QC + scale calibration for mesh_slice.py (CPU, cv2-only figures; run on the VM with -I).

  mesh_slice_qc.py real  <callus_root> <out_dir> [9,3,4]            # DEV mask cell sizes (4x px) + 4x crops
  mesh_slice_qc.py calib <mesh.npz> <cache_dir> <out_dir> [n=30]    # section cell sizes at pixel_size=1 unit/px
  mesh_slice_qc.py figs  <bank_dir> <out_dir>                       # QC mosaic, size distributions, scale check

out_dir (e.g. ~/psi_work/sections/qc) receives real_stats.json, calib.json, *.npy crops and sections_*.png.
"""
import json
import os
import sys
import time

import cv2
import numpy as np

DEV = {9, 3, 4}          # the only real samples this tool may open
DS = 4                   # working scale: real masks downsampled 4x
MIN_AREA = 80            # px at working scale; same cutoff for real and synthetic (= DEFAULT_MIN_AREA_PX)
SURF = (251, 252, 252)   # BGR of #fcfcfb
INK, INK2, GRID = (11, 11, 11), (78, 81, 82), (226, 226, 224)
SERIES = [(214, 120, 42), (52, 104, 235), (122, 175, 27), (0, 161, 237), (164, 123, 232)]
# BGR of #2a78d6 #eb6834 #1baf7a #eda100 #e87ba4 (validated: adjacent CVD dE >= 9.1, normal-vision >= 19.6)


def eqd(area):
    return 2 * np.sqrt(np.asarray(area, np.float64) / np.pi)


# ----------------------------------------------------------------------------------------------- real
def real_stats(root, out_dir, samples):
    import tifffile
    os.makedirs(out_dir, exist_ok=True)
    res = {}
    for n in samples:
        assert n in DEV, f'callus {n} is not a DEV sample'
        t0 = time.time()
        m = tifffile.memmap(f'{root}/masks/callus_{n}_masks.tif', mode='r')
        H, W = m.shape
        area = np.zeros(1, np.int64)
        for y in range(0, H, 500):
            b = np.bincount(np.asarray(m[y:y + 500]).ravel().astype(np.int64))
            if len(b) > len(area):
                area = np.pad(area, (0, len(b) - len(area)))
            area[:len(b)] += b
        a4 = area[1:][area[1:] > 0] / DS ** 2                     # areas at 4x downsampling
        small = np.asarray(m[DS // 2::DS, DS // 2::DS])           # nearest 4x downsample (3000x3000)
        crop, box = best_window(small, 768)
        np.save(f'{out_dir}/real_crop_{n}.npy', crop.astype(np.int32))
        keep = a4 >= MIN_AREA
        d = eqd(a4[keep])
        res[str(n)] = {'n_cells': int(len(a4)), 'n_ge_min': int(keep.sum()), 'area4': np.round(a4[keep], 2).tolist(),
                       'eqd4_pct_5_25_50_75_95_99': np.percentile(d, [5, 25, 50, 75, 95, 99]).round(1).tolist(),
                       'eqd4_max': round(float(d.max()), 1), 'labelled_frac': float(a4.sum() * DS * DS / (H * W)),
                       'crop_yx_at_4x': box}
        print(n, {k: v for k, v in res[str(n)].items() if k != 'area4'}, f'{time.time() - t0:.0f}s', flush=True)
    with open(f'{out_dir}/real_stats.json', 'w') as f:
        json.dump(res, f)


def best_window(lab, size, stride=64):
    """Window with the highest labelled fraction (ties -> more cells): a representative dense crop."""
    fg = (lab > 0).astype(np.float64)
    ii = np.pad(fg.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    best, box = -1, (0, 0)
    for y in range(0, lab.shape[0] - size + 1, stride):
        for x in range(0, lab.shape[1] - size + 1, stride):
            s = ii[y + size, x + size] - ii[y, x + size] - ii[y + size, x] + ii[y, x]
            if s > best:
                best, box = s, (y, x)
    y, x = box
    return lab[y:y + size, x:x + size], [int(y), int(x)]


# ---------------------------------------------------------------------------------------------- calib
def calib(npz, cache, out_dir, n_sec=30, seed=1):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mesh_slice import MeshSlicer
    os.makedirs(out_dir, exist_ok=True)
    ms = MeshSlicer(npz, cache)
    rng = np.random.default_rng(seed)
    areas, times, per = [], [], []
    while len(per) < n_sec:
        origin, n, angle, shape = ms.random_plane(rng, 1.0)
        lab, info = ms.section(origin, n, 1.0, shape, angle=angle)
        if info['n_cells'] < 40 or info['fg_frac'] < 0.15:
            continue
        a = np.bincount(lab.ravel())[1:]
        areas.append(a)
        times.append(info['t_total'])
        per.append({'n_cells': info['n_cells'], 'eqd_med_units': float(np.median(eqd(a))), 'shape': shape,
                    't': round(info['t_total'], 3)})
        print(per[-1], flush=True)
    a = np.concatenate(areas)
    d = eqd(a)
    out = {'pixel_size': 1.0, 'n_sections': n_sec, 'n_cells': int(len(a)), 'area_units2': a.tolist(),
           'eqd_units_pct_5_25_50_75_95_99': np.percentile(d, [5, 25, 50, 75, 95, 99]).round(2).tolist(),
           'eqd_units_max': float(d.max()), 'section_time_median_s': float(np.median(times)), 'per_section': per}
    real_p = f'{out_dir}/real_stats.json'
    if os.path.exists(real_p):
        real = json.load(open(real_p))
        ra = {k: np.asarray(v['area4']) for k, v in real.items()}
        ra = {k: v[v >= MIN_AREA] for k, v in ra.items()}
        rm = {k: float(np.median(eqd(v))) for k, v in ra.items()}
        pooled = float(np.median(eqd(np.concatenate(list(ra.values())))))
        sec_med = float(np.median(d))
        out['real_median_eqd4'] = rm
        out['real_median_eqd4_pooled'] = pooled
        out['suggested_pixel_size'] = sec_med / pooled
        out['pixel_size_per_sample'] = {k: sec_med / v for k, v in rm.items()}
        # area-weighted median (the size that splits tissue area in half) as a second view
        def awm(x, w):
            o = np.argsort(x)
            return float(x[o][np.searchsorted(np.cumsum(w[o]), w.sum() / 2)])
        ra = np.concatenate(list(ra.values()))
        out['real_area_weighted_median_eqd4'] = awm(eqd(ra), ra)
        out['sec_area_weighted_median_eqd_units'] = awm(d, a.astype(np.float64))
        print('suggested pixel_size', out['suggested_pixel_size'], 'per sample', out['pixel_size_per_sample'])
    with open(f'{out_dir}/calib.json', 'w') as f:
        json.dump(out, f)
    print({k: v for k, v in out.items() if k not in ('area_units2', 'per_section')})


# ----------------------------------------------------------------------------------------------- figs
def colorize(lab, seed=0):
    rng = np.random.default_rng(seed)
    lut = rng.integers(70, 245, (int(lab.max()) + 1, 3)).astype(np.uint8)
    lut[0] = SURF
    rgb = lut[lab]
    b = np.zeros(lab.shape, bool)
    b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    b[1:] |= lab[1:] != lab[:-1]
    rgb[b & (lab > 0)] = (40, 40, 40)
    return rgb


def text(img, s, xy, scale=0.5, color=INK, thick=1):
    cv2.putText(img, s, (int(xy[0]), int(xy[1])), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def mosaic(bank, out_png, k=8, tile=560):
    man = json.load(open(f'{bank}/manifest.json'))
    secs = man['sections']
    # pick k sections spread over orientations: sort by |n_z| and take evenly spaced ones
    order = np.argsort([abs(s['normal'][2]) for s in secs])
    pick = [secs[i] for i in order[np.linspace(0, len(order) - 1, k).round().astype(int)]]
    cols = 4
    rows = (k + cols - 1) // cols
    head = 44
    canvas = np.full((head + rows * (tile + 46), cols * tile + (cols + 1) * 8, 3), SURF, np.uint8)
    text(canvas, f'Virtual sections of the callus mesh (random colour per cell; {len(secs)}-section bank, '
                 f'default pixel_size {man["default_pixel_size"]:.2f} mesh units/px)', (10, 28), 0.7, INK, 2)
    import tifffile
    for i, s in enumerate(pick):
        lab = tifffile.imread(f'{bank}/{s["file"]}')
        h, w = lab.shape
        f = tile / max(h, w)
        small = cv2.resize(lab.astype(np.float32), (int(w * f), int(h * f)), interpolation=cv2.INTER_NEAREST)
        rgb = colorize(small.astype(np.int64), i)
        r, c = divmod(i, cols)
        y0, x0 = head + r * (tile + 46) + 40, 8 + c * (tile + 8)
        canvas[y0:y0 + rgb.shape[0], x0:x0 + rgb.shape[1]] = rgb
        cv2.rectangle(canvas, (x0, y0), (x0 + rgb.shape[1] - 1, y0 + rgb.shape[0] - 1), GRID, 1)
        nn = np.round(s['normal'], 2)
        text(canvas, f'{s["file"]}  n=({nn[0]:+.2f},{nn[1]:+.2f},{nn[2]:+.2f})', (x0, y0 - 24), 0.45, INK)
        text(canvas, f'{s["n_cells"]} cells  {h}x{w}px  ps {s["pixel_size"]:.2f}  med d {s["eqd_px_median"]:.0f}px  '
                     f'{s["t_total"]:.2f}s', (x0, y0 - 7), 0.42, INK2)
    cv2.imwrite(out_png, canvas)


def hist_panel(img, rect, series, weighted, title):
    x0, y0, w, h = rect
    lo, hi = np.log10(4), np.log10(800)
    bins = np.linspace(lo, hi, 43)
    ys = []
    for s in series:
        d = np.log10(s['eqd'])
        wt = s['area'] / s['area'].sum() if weighted else np.full(len(d), 1 / len(d))
        ys.append(np.histogram(d, bins, weights=wt)[0])
    ymax = max(y.max() for y in ys) * 1.1
    X = lambda v: int(x0 + (v - lo) / (hi - lo) * w)
    Y = lambda v: int(y0 + h - v / ymax * h)
    for t in (5, 10, 20, 50, 100, 200, 500):
        cv2.line(img, (X(np.log10(t)), y0), (X(np.log10(t)), y0 + h), GRID, 1)
        text(img, str(t), (X(np.log10(t)) - 8, y0 + h + 18), 0.45, INK2)
    for fr in np.linspace(0, ymax, 5)[1:]:
        cv2.line(img, (x0, Y(fr)), (x0 + w, Y(fr)), GRID, 1)
        text(img, f'{fr:.2f}', (x0 - 42, Y(fr) + 4), 0.4, INK2)
    cv2.line(img, (x0, y0 + h), (x0 + w, y0 + h), INK2, 1)
    text(img, title, (x0, y0 - 12), 0.55, INK, 1)
    text(img, 'equivalent diameter (px at 4x downsampling, log scale)', (x0 + w // 2 - 200, y0 + h + 40), 0.45, INK2)
    cx = (bins[:-1] + bins[1:]) / 2
    for s, y in zip(series, ys):
        pts = np.stack([[X(a), Y(b)] for a, b in zip(cx, y)]).astype(np.int32)
        cv2.polylines(img, [pts], False, s['color'], 3 if s.get('bold') else 2, cv2.LINE_AA)
        if weighted:
            o = np.argsort(s['eqd'])
            med = s['eqd'][o][np.searchsorted(np.cumsum(s['area'][o]), s['area'].sum() / 2)]
        else:
            med = np.median(s['eqd'])
        mx = X(np.log10(med))
        for yy in range(y0, y0 + h, 10):
            cv2.line(img, (mx, yy), (mx, min(yy + 5, y0 + h)), s['color'], 1)
        s.setdefault('meds', []).append(med)


def size_figure(bank, real_json, out_png, calib_json=None):
    import tifffile
    man = json.load(open(f'{bank}/manifest.json'))
    area = np.concatenate([np.bincount(tifffile.imread(f'{bank}/{s["file"]}').ravel())[1:]
                           for s in man['sections']]).astype(np.float64)
    area = area[area >= MIN_AREA]
    real = json.load(open(real_json))
    ps0 = man['default_pixel_size']
    lo, hi = man['pixel_size_range']
    series = [{'name': f'synthetic bank (n={len(man["sections"])}, {len(area):,} cells, pixel_size {lo:.2f}-{hi:.2f})',
               'eqd': eqd(area), 'area': area, 'color': SERIES[0], 'bold': True}]
    for i, k in enumerate(sorted(real, key=int, reverse=True)):
        a = np.asarray(real[k]['area4'], np.float64)
        a = a[a >= MIN_AREA]
        series.append({'name': f'real callus {k} mask (DEV, {len(a):,} cells)', 'eqd': eqd(a), 'area': a,
                       'color': SERIES[1 + i]})
    if calib_json and os.path.exists(calib_json):
        c = json.load(open(calib_json))
        a = np.asarray(c['area_units2'], np.float64) / ps0 ** 2
        a = a[a >= MIN_AREA]
        series.append({'name': f'calibration sections at default pixel_size {ps0:.2f} (n={c["n_sections"]}, '
                               f'{len(a):,} cells)', 'eqd': eqd(a), 'area': a, 'color': SERIES[4]})
    W, H = 1500, 560 + 28 * len(series)
    img = np.full((H, W, 3), SURF, np.uint8)
    text(img, f'Cell size: synthetic sections vs real DEV masks (cells >= {MIN_AREA} px; dashed = median)', (20, 30),
         0.7, INK, 2)
    hist_panel(img, (80, 90, 600, 380), series, False, 'Fraction of cells')
    hist_panel(img, (820, 90, 600, 380), series, True, 'Fraction of tissue area (area-weighted)')
    ly = 545
    for i, s in enumerate(series):
        x, y = 80, ly + i * 28
        cv2.line(img, (x, y - 5), (x + 34, y - 5), s['color'], 3 if s.get('bold') else 2, cv2.LINE_AA)
        text(img, f'{s["name"]}: median {s["meds"][0]:.0f} px, area-weighted median {s["meds"][1]:.0f} px',
             (x + 44, y), 0.47, INK)
    cv2.imwrite(out_png, img)
    return {s['name']: [round(float(m), 1) for m in s['meds']] for s in series}


def scale_figure(bank, out_dir, out_png, real_n):
    import tifffile
    man = json.load(open(f'{bank}/manifest.json'))
    ps0 = man['default_pixel_size']
    secs = sorted(man['sections'], key=lambda s: (abs(np.log(s['pixel_size'] / ps0)) > 0.08, -s['n_cells']))
    s = secs[0]
    syn, _ = best_window(tifffile.imread(f'{bank}/{s["file"]}'), 768)
    tiles = [(colorize(syn.astype(np.int64), 1), f'synthetic {s["file"]} (ps {s["pixel_size"]:.2f} units/px)')]
    for n in real_n:
        p = f'{out_dir}/real_crop_{n}.npy'
        if os.path.exists(p):
            tiles.append((colorize(np.load(p).astype(np.int64), 2), f'real callus {n} mask, 4x downsampled'))
    pad = 12
    img = np.full((768 + 80, len(tiles) * (768 + pad) + pad, 3), SURF, np.uint8)
    text(img, 'Same scale check: 768x768 px crops at the 4x working scale', (pad, 30), 0.7, INK, 2)
    for i, (t, name) in enumerate(tiles):
        x = pad + i * (768 + pad)
        img[70:70 + 768, x:x + 768] = t
        text(img, name, (x, 60), 0.5, INK)
    cv2.imwrite(out_png, img)


def main(argv):
    cmd = argv[1]
    if cmd == 'real':
        real_stats(argv[2], argv[3], [int(x) for x in (argv[4] if len(argv) > 4 else '9,3,4').split(',')])
    elif cmd == 'calib':
        calib(argv[2], argv[3], argv[4], int(argv[5]) if len(argv) > 5 else 30)
    elif cmd == 'figs':
        bank, out = argv[2], argv[3]
        os.makedirs(out, exist_ok=True)
        mosaic(bank, f'{out}/sections_qc.png')
        meds = size_figure(bank, f'{out}/real_stats.json', f'{out}/sections_sizes.png', f'{out}/calib.json')
        scale_figure(bank, out, f'{out}/sections_scale.png', [9, 3, 4])
        print(json.dumps(meds, indent=1))


if __name__ == '__main__':
    main(sys.argv)
