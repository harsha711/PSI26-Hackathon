"""demo_render.py -- real DEV crops vs synthetic renders of the SAME real masks (renderer v1 check).

Runs on hack04. Reads only DEV samples (callus 9, 3, 4) through memmaps, cuts 4096^2 native crops,
downsamples 4x (masks: nearest = strided centre pixel, images: 4x4 block mean) to 1024^2, renders
each real mask with render.py, prints real vs synthetic statistics side by side, writes PNGs:

  render_<crop>.png       real DAPI | synth DAPI | real PolyT | synth PolyT   (full 1024^2 panels)
  render_<crop>_zoom.png  same, central 320^2 region shown 2x
  render_naive.png        real vs render_naive (ablation baseline), one row per crop
  render_variety.png      one mask, 4 random parameter draws (domain randomisation)
  render_stats.json       all numbers + timings + example params

usage:
  CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I ~/psi_work/scripts/demo_render.py \
      /srv/hackathon-data/callus ~/psi_work/render [n_seeds]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import tifffile
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I drops the script dir
import render as R  # noqa: E402

DEV = {9, 3, 4}            # never open validation (1, 2) or test candidates (5-8, 10, 11)
SIZE, FAC = 4096, 4        # native crop size, downsampling factor -> 1024^2 working-scale crops
CROPS = [                  # name, sample, y0, x0 (native px)
    ('core', 9, 3000, 3400),    # dense small-cell core of the callus cap
    ('giant', 9, 3300, 7600),   # giant vacuolated cells on the cap periphery
    ('stalk', 9, 7900, 4700),   # elongated cells of the stalk
]
DBINS = [(0, 0.5), (0.5, 1.5), (1.5, 2.5), (2.5, 4.5), (4.5, 8.5), (8.5, 16.5), (16.5, 1e9)]
DLAB = ['0', '1', '2', '3-4', '5-8', '9-16', '>16']
SMALL, LARGE = 40, 80      # eq. diameter (working px) of 'small' / 'large' cells


def load_crop(root, n, y0, x0):
    assert n in DEV, f'callus {n} is not a DEV sample'
    m = tifffile.memmap(f'{root}/masks/callus_{n}_masks.tif', mode='r')
    H, W = m.shape
    y0, x0 = min(max(y0, 0), H - SIZE), min(max(x0, 0), W - SIZE)
    o = FAC // 2
    mask = np.ascontiguousarray(m[y0 + o:y0 + SIZE:FAC, x0 + o:x0 + SIZE:FAC]).astype(np.int32)
    del m
    imgs = []
    for ch in ('dapi', 'polyt'):
        a = tifffile.memmap(f'{root}/images/callus_{n}_{ch}.tif', mode='r')
        x = np.asarray(a[y0:y0 + SIZE, x0:x0 + SIZE], dtype=np.float32)
        imgs.append(x.reshape(SIZE // FAC, FAC, SIZE // FAC, FAC).mean(axis=(1, 3), dtype=np.float32))
        del x, a
    return imgs[0], imgs[1], mask, (y0, x0)


def _mean(x):
    return float(x.mean()) if x.size else float('nan')


def measure(dapi, polyt, mask):
    """Relative-contrast statistics (Cellpose sees percentile-normalised images, so every
    intensity is expressed in units of the image's own p1..p99 range)."""
    g = R.geometry(mask)
    lab, fg, d, dmax, diam, dout = g['lab'], g['fg'], g['d'], g['dmax'], g['diam'], g['dout']
    valid = (dapi > 0) & (polyt > 0)                 # exclude zero-filled mosaic padding
    cells = fg & valid
    bg = ~fg & valid & (dout > 10)
    near, far = ~fg & valid & (dout > 2) & (dout <= 15), ~fg & valid & (dout > 60)
    out = {'n_cells': int(g['n']), 'median_diam': float(np.median(diam[1:])) if g['n'] else 0.0,
           'bg_frac': float((~fg).mean())}
    for name, img in (('dapi', dapi), ('polyt', polyt)):
        x = img.astype(np.float32)
        lo, hi = np.percentile(x[valid], [1, 99])
        out[f'{name}.raw_p1'] = float(lo)
        out[f'{name}.raw_p99/p1'] = float(hi / max(lo, 1))
        xn = (x - lo) / max(hi - lo, 1e-6)
        out[f'{name}.cell_mean'] = _mean(xn[cells])
        out[f'{name}.bg_mean'] = _mean(xn[bg]) if bg.sum() > 500 else float('nan')
        out[f'{name}.glow(near-far bg)'] = (_mean(xn[near]) - _mean(xn[far])
                                            if far.sum() > 500 and near.sum() > 500 else float('nan'))
        inner = cells & (d >= 2) & (d <= 4)
        out[f'{name}.wall-inner(2-4px)'] = _mean(xn[g['wcc'] & valid]) - _mean(xn[inner])
        # tolerant of +-1-2 px annotation offset: 0-2 px band vs 4-8 px inside
        out[f'{name}.wallband(0-2)-inner(4-8)'] = (_mean(xn[cells & (d <= 2)])
                                                   - _mean(xn[cells & (d >= 4) & (d <= 8)]))
        for sname, selc in (('small', diam < SMALL), ('large', diam > LARGE)):
            pix = cells & selc[lab]
            out[f'{name}.{sname}.profile'] = [round(_mean(xn[pix & (d >= a) & (d < b)]), 3)
                                              for a, b in DBINS]
            rim = pix & (d >= 1) & (d <= 3)
            core = pix & (d >= 0.5 * dmax[lab]) & (d >= 4)
            nl = len(diam)
            cr, cc = np.bincount(lab[rim], minlength=nl), np.bincount(lab[core], minlength=nl)
            sr = np.bincount(lab[rim], xn[rim], minlength=nl)
            sc = np.bincount(lab[core], xn[core], minlength=nl)
            ok = (cr >= 10) & (cc >= 10)
            diff = sr[ok] / cr[ok] - sc[ok] / cc[ok]
            out[f'{name}.{sname}.rim-core'] = float(np.median(diff)) if ok.any() else float('nan')
            # per-cell mean intensity spread (cell-to-cell heterogeneity)
            ca = np.bincount(lab[pix], minlength=nl)
            sa = np.bincount(lab[pix], xn[pix], minlength=nl)
            okc = ca >= 20
            cm = sa[okc] / ca[okc]
            out[f'{name}.{sname}.cellmean_iqr'] = (float(np.subtract(*np.percentile(cm, [75, 25])))
                                                   if okc.sum() > 3 else float('nan'))
        hp = xn - ndi.uniform_filter(xn, 3)
        for rname, reg in (('bg', bg), ('cell', cells & (d >= 4))):
            v = hp[reg]
            out[f'{name}.noise_{rname}'] = (float(1.4826 * np.median(np.abs(v - np.median(v))) / 0.943)
                                            if v.size > 500 else float('nan'))
    both = cells
    if both.sum() > 1000:
        out['corr(dapi,polyt) cells'] = float(np.corrcoef(dapi[both], polyt[both])[0, 1])
    return out


# ------------------------------------------------------------------------------ figures
def to_u8(x, lo=1, hi=99.5):
    v = x[x > 0] if (x > 0).sum() > 100 else x.ravel()   # ignore zero padding when normalising
    a, b = np.percentile(v, [lo, hi])
    return (np.clip((x.astype(np.float32) - a) / max(b - a, 1e-6), 0, 1) * 255).astype(np.uint8)


def row(panels, titles, sep=8, bar=34, scale=0.8):
    cols = []
    for i, (im, t) in enumerate(zip(panels, titles)):
        top = np.zeros((bar, im.shape[1]), np.uint8)
        cv2.putText(top, t, (8, bar - 10), cv2.FONT_HERSHEY_SIMPLEX, scale, 255, 2, cv2.LINE_AA)
        cols.append(np.vstack([top, im]))
        if i < len(panels) - 1:
            cols.append(np.full((im.shape[0] + bar, sep), 255, np.uint8))
    return np.hstack(cols)


def zoom(img, c=320, f=2):
    """Central c x c region, re-normalised to its own 1-99.5 percentiles, shown f x."""
    h, w = img.shape
    y0, x0 = (h - c) // 2, (w - c) // 2
    return np.repeat(np.repeat(to_u8(img[y0:y0 + c, x0:x0 + c]), f, 0), f, 1)


def fmt(v):
    if isinstance(v, list):
        return '[' + ' '.join(f'{x:5.2f}' for x in v) + ']'
    return f'{v:9.3f}' if isinstance(v, float) else str(v)


def main():
    root, out_dir = sys.argv[1], os.path.expanduser(sys.argv[2])
    n_seeds = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    os.makedirs(out_dir, exist_ok=True)
    stats, times, naive_rows = {}, [], []
    variety_src = None
    for ci, (name, n, y0, x0) in enumerate(CROPS):
        t0 = time.time()
        rd, rp, mask, (y0, x0) = load_crop(root, n, y0, x0)
        t_load = time.time() - t0
        real = measure(rd, rp, mask)
        synth, first = [], None
        for s in range(n_seeds):
            rng = np.random.default_rng(1000 * ci + s)
            t1 = time.time()
            sd, sp, used = R.render(mask, rng)
            times.append(time.time() - t1)
            synth.append(measure(sd.astype(np.float32), sp.astype(np.float32), mask))
            if first is None:
                first = (sd, sp, used)
        t1 = time.time()
        nd, npl = R.render_naive(mask, np.random.default_rng(99 + ci))
        t_naive = time.time() - t1
        sd, sp, used = first
        # ---- stats table ----
        print(f'\n=== {name}: callus {n} y0={y0} x0={x0} (native)  load {t_load:.1f}s  '
              f'cells={real["n_cells"]} median_diam={real["median_diam"]:.1f}px  '
              f'bg_frac={real["bg_frac"]:.2f}  nuclei(seed0)={used["n_nuclei"]}')
        print(f'{"metric":34s} {"real":>9s} | synth mean (min..max over {n_seeds} seeds)')
        rec = {'sample': n, 'y0': y0, 'x0': x0, 'real': real, 'synth': synth, 'params_seed0': used}
        for k, v in real.items():
            if k in ('n_cells', 'median_diam', 'bg_frac'):
                continue
            sv = [m[k] for m in synth]
            if isinstance(v, list):
                mean = [float(np.nanmean([q[i] for q in sv])) for i in range(len(v))]
                print(f'{k:34s} real  {fmt(v)}\n{"":34s} synth {fmt(mean)}   (d bins {" ".join(DLAB)})')
            else:
                arr = np.array(sv, float)
                print(f'{k:34s} {v:9.3f} | {np.nanmean(arr):9.3f} ({np.nanmin(arr):.3f}..{np.nanmax(arr):.3f})')
        stats[name] = rec
        # ---- figures ----
        panels = [to_u8(rd), to_u8(sd), to_u8(rp), to_u8(sp)]
        titles = ['real DAPI', 'synthetic DAPI', 'real PolyT', 'synthetic PolyT']
        cv2.imwrite(f'{out_dir}/render_{name}.png', row(panels, [f'{t} ({name})' for t in titles]))
        cv2.imwrite(f'{out_dir}/render_{name}_zoom.png', row([zoom(q) for q in (rd, sd, rp, sp)], titles))
        naive = [to_u8(rd), to_u8(nd), to_u8(rp), to_u8(npl)]
        naive_rows.append(row([cv2.resize(q, (512, 512), interpolation=cv2.INTER_AREA) for q in naive],
                              [f'real DAPI {name}', 'naive DAPI', 'real PolyT', 'naive PolyT'],
                              scale=0.6, bar=28))
        rec['t_naive'] = t_naive
        if name == 'core':
            variety_src = (rd, rp, mask)
        print(f'render time seed0..: {", ".join(f"{t:.2f}" for t in times[-n_seeds:])} s;'
              f' naive {t_naive:.2f} s')
    sep = np.full((10, naive_rows[0].shape[1]), 255, np.uint8)
    cv2.imwrite(f'{out_dir}/render_naive.png',
                np.vstack(sum([[r_, sep] for r_ in naive_rows], [])[:-1]))
    if variety_src is not None:   # domain randomisation: same mask, 4 parameter draws
        rd, rp, mask = variety_src
        c = slice(256, 768)
        dr, pr = [to_u8(rd[c, c])], [to_u8(rp[c, c])]
        for s in range(4):
            sd, sp, _ = R.render(mask, np.random.default_rng(500 + s))
            dr.append(to_u8(sd[c, c]))
            pr.append(to_u8(sp[c, c]))
        t = ['real'] + [f'draw {s + 1}' for s in range(4)]
        top = row(dr, [f'DAPI {q}' for q in t], scale=0.7)
        bot = row(pr, [f'PolyT {q}' for q in t], scale=0.7)
        cv2.imwrite(f'{out_dir}/render_variety.png',
                    np.vstack([top, np.full((10, top.shape[1]), 255, np.uint8), bot]))
    summ = {'render_s_mean': float(np.mean(times)), 'render_s_max': float(np.max(times)),
            'n_renders': len(times)}
    print(f'\nrender(): mean {summ["render_s_mean"]:.2f}s  max {summ["render_s_max"]:.2f}s '
          f'per 1024^2 mask ({len(times)} renders, 1 core)')
    stats['timing'] = summ
    with open(f'{out_dir}/render_stats.json', 'w') as f:
        json.dump(stats, f, indent=1, default=float)


if __name__ == '__main__':
    main()
