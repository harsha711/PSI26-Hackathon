"""demo_render_v2.py -- renderer v1 vs v2 on the SAME real DEV crops (callus 9, 3, 4 only).

Masks: cached 4x masks ~/psi_work/tissue/real_ds4/callus_{n}_ds4.tif (native rows/cols 2::4, same
convention as demo_render.py). Images: only the needed full-width row bands are read ONCE, with
sequential reads (the TIFFs are single uncompressed strips; memmap page faults were ~0.6 MB/s on the
contended disk), 4x block-meaned in 512-row chunks, and the crops cached as uint16 in
<out>/cache_v2/. Crops: callus 9 core/giant/stalk 1024^2 (same as the v1 demo) + auto-picked core
(smallest mean cell diameter) and giant (largest) 640^2 windows for callus 3 and 4.

Writes figs <out>/render_v2_<crop>.png (real DAPI | v1 DAPI | v2 DAPI | real PolyT | v2 PolyT),
<out>/render_v2_<crop>_zoom.png (centre 320^2, x2) and <out>/render_v2_stats.json; prints tables.

usage (inside tmux `psi`):
  CUDA_VISIBLE_DEVICES='' nice -n 19 ~/venvs/psi/bin/python -I scripts/demo_render_v2.py \
      /srv/hackathon-data/callus ~/psi_work/render [n_seeds]
"""
import json
import os
import sys
import time

import cv2
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # -I drops the script dir
import render_v1 as R1  # noqa: E402
import render_v2 as R2  # noqa: E402
from demo_render import measure, row, to_u8, zoom  # noqa: E402  (same metrics as the v1 demo)

DEV = (9, 3, 4)            # never use 1, 2 (validation) or open 5-8, 10, 11 (test pool)
S4, FAC = 1024, 4          # crop size at 4x, downsampling factor
MASKS = os.path.expanduser('~/psi_work/tissue/real_ds4/callus_{}_ds4.tif')
C9 = [('9core', 750, 850), ('9giant', 825, 1900), ('9stalk', 1975, 1175)]   # 4x coords (v1 crops)
METRICS = ['dapi.cell_mean', 'dapi.bg_mean', 'dapi.wall-inner(2-4px)', 'dapi.wallband(0-2)-inner(4-8)',
           'dapi.small.cellmean_iqr', 'dapi.large.cellmean_iqr', 'dapi.large.rim-core',
           'dapi.noise_cell', 'corr(dapi,polyt) cells', 'polyt.cell_mean', 'polyt.large.rim-core',
           'polyt.wallband(0-2)-inner(4-8)']


def pick_crops(m4, S4=S4):
    """Auto-pick core / giant / stalk S4^2 windows (4x coords) from a 3000^2 4x mask."""
    s = m4[::2, ::2]
    lab, nl = R2.relabel(s)
    H, W = s.shape
    li = lab.ravel()
    a = np.maximum(np.bincount(li, minlength=nl + 1).astype(np.float64), 1)
    yy = np.repeat(np.arange(H, dtype=np.float64), W)
    xx = np.tile(np.arange(W, dtype=np.float64), H)
    my, mx = np.bincount(li, yy, nl + 1) / a, np.bincount(li, xx, nl + 1) / a
    syy = np.bincount(li, yy * yy, nl + 1) / a - my ** 2
    sxx = np.bincount(li, xx * xx, nl + 1) / a - mx ** 2
    sxy = np.bincount(li, yy * xx, nl + 1) / a - my * mx
    del yy, xx
    tr, det = syy + sxx, syy * sxx - sxy ** 2
    disc = np.sqrt(np.maximum(tr ** 2 / 4 - det, 0))
    el = np.clip(np.sqrt((tr / 2 + disc) / np.maximum(tr / 2 - disc, 1e-3)), 1, 10)
    logd = np.log(2 * 2 * np.sqrt(a / np.pi))          # eq. diameter at 4x
    fg = (lab > 0).astype(np.float64)
    out, w, st = {}, S4 // 2, 16

    def wsum(img):
        ii = np.pad(img.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        ys = np.arange(0, H - w + 1, st)
        xs = np.arange(0, W - w + 1, st)
        return (ii[ys[:, None] + w, xs[None, :] + w] - ii[ys[:, None], xs[None, :] + w]
                - ii[ys[:, None] + w, xs[None, :]] + ii[ys[:, None], xs[None, :]]), ys, xs
    cov, ys, xs = wsum(fg)
    sl, _, _ = wsum(logd[lab] * fg)
    se, _, _ = wsum(el[lab] * fg)
    cov = cov / w ** 2
    mlog = sl / np.maximum(cov * w ** 2, 1)
    mel = se / np.maximum(cov * w ** 2, 1)
    big = -1e9
    ok_core = cov >= min(0.85, 0.9 * cov.max())
    i = np.unravel_index(np.argmin(np.where(ok_core, mlog, 1e9)), cov.shape)
    out['core'] = (int(2 * ys[i[0]]), int(2 * xs[i[1]]))
    ok = cov >= min(0.5, 0.9 * cov.max())
    j = np.unravel_index(np.argmax(np.where(ok, mlog, big)), cov.shape)
    out['giant'] = (int(2 * ys[j[0]]), int(2 * xs[j[1]]))
    # stalk: most elongated cells, away from the giant window
    far = (np.abs(ys[:, None] - ys[j[0]]) > w // 2) | (np.abs(xs[None, :] - xs[j[1]]) > w // 2)
    k = np.unravel_index(np.argmax(np.where(ok & far, mel, big)), cov.shape)
    out['stalk'] = (int(2 * ys[k[0]]), int(2 * xs[k[1]]))
    return out


def read_band4(path, r0, nrows, W=12000, off=256):
    """Native rows r0..r0+nrows (multiples of 4), full width, sequential reads -> 4x block mean."""
    out = np.empty((nrows // FAC, W // FAC), np.float32)
    with open(path, 'rb') as f:
        for i in range(0, nrows, 512):
            n = min(512, nrows - i)
            f.seek(off + (r0 + i) * W * 2)
            buf = np.frombuffer(f.read(n * W * 2), dtype='<u2').reshape(n, W)
            out[i // FAC:(i + n) // FAC] = buf.reshape(n // FAC, FAC, W // FAC, FAC).mean(
                axis=(1, 3), dtype=np.float32)
    return out


def load_crops(root, n, crops, cache):
    """crops: list of (name, y4, x4, s4). Returns {name: (dapi4, polyt4)}; merged row bands, cached."""
    got, todo = {}, []
    for name, y4, x4, s4 in crops:
        f = f'{cache}/c{n}_{y4}_{x4}_{s4}.npz'
        if os.path.exists(f):
            z = np.load(f)
            got[name] = (z['dapi'].astype(np.float32), z['polyt'].astype(np.float32))
        else:
            todo.append((name, y4, x4, s4))
    iv = []   # merge row intervals (4x units)
    for _, y4, _, s4 in sorted(todo, key=lambda c: c[1]):
        if iv and y4 <= iv[-1][1]:
            iv[-1][1] = max(iv[-1][1], y4 + s4)
        else:
            iv.append([y4, y4 + s4])
    for a, b in iv:
        bands = [read_band4(f'{root}/images/callus_{n}_{ch}.tif', FAC * a, FAC * (b - a))
                 for ch in ('dapi', 'polyt')]
        for name, y4, x4, s4 in todo:
            if a <= y4 and y4 + s4 <= b:
                dd, pp = (q[y4 - a:y4 - a + s4, x4:x4 + s4].copy() for q in bands)
                np.savez(f'{cache}/c{n}_{y4}_{x4}_{s4}.npz', dapi=np.rint(dd).astype(np.uint16),
                         polyt=np.rint(pp).astype(np.uint16))
                got[name] = (dd, pp)
        del bands
    return got


def main():
    root, out = sys.argv[1], os.path.expanduser(sys.argv[2])
    S = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    cache, figs = f'{out}/cache_v2', out
    os.makedirs(cache, exist_ok=True)
    res, times = {}, {'v1': [], 'v2': []}
    for n in DEV:
        m4 = tifffile.imread(MASKS.format(n))
        H4, W4 = m4.shape
        if n == 9:
            crops = [(c, y, x, S4) for c, y, x in C9]
        else:
            pc = pick_crops(m4, 640)
            crops = [(f'{n}{k}', *pc[k], 640) for k in ('core', 'giant')]
        crops = [(c, min(max(y, 0), H4 - s), min(max(x, 0), W4 - s), s) for c, y, x, s in crops]
        t0 = time.time()
        imgs = load_crops(root, n, crops, cache)
        tl = time.time() - t0
        print(f'callus {n}: crops {crops} loaded in {tl:.1f}s', flush=True)
        for name, y4, x4, s4 in crops:
            mask = np.ascontiguousarray(m4[y4:y4 + s4, x4:x4 + s4]).astype(np.int32)
            rd, rp = imgs[name]
            rec = {'sample': n, 'y4': y4, 'x4': x4, 'real': measure(rd, rp, mask), 'v1': [], 'v2': []}
            first = {}
            for ver, R in (('v1', R1), ('v2', R2)):
                for s in range(S):
                    t1 = time.time()
                    sd, sp, used = R.render(mask, np.random.default_rng(7000 + 97 * len(res) + s))
                    times[ver].append(time.time() - t1)
                    rec[ver].append(measure(sd.astype(np.float32), sp.astype(np.float32), mask))
                    if s == 0:
                        first[ver] = (sd, sp, used)
            res[name] = rec
            r = rec['real']
            print(f'\n=== {name}: callus {n} 4x y={y4} x={x4} (load {tl:.1f}s) cells={r["n_cells"]} '
                  f'median_diam={r["median_diam"]:.1f}px bg_frac={r["bg_frac"]:.2f}', flush=True)
            print(f'{"metric":32s} {"real":>8s} {"v1":>8s} {"v2":>8s}   (synthetic = mean of {S} draws)')
            for k in METRICS:
                v1 = np.nanmean([q.get(k, np.nan) for q in rec['v1']])
                v2 = np.nanmean([q.get(k, np.nan) for q in rec['v2']])
                print(f'{k:32s} {r.get(k, np.nan):8.3f} {v1:8.3f} {v2:8.3f}')
            for k in ('dapi.small.profile', 'dapi.large.profile'):
                pr = lambda v: ' '.join(f'{x:5.2f}' for x in v)  # noqa: E731
                print(f'{k:20s} real [{pr(r[k])}]\n{"":20s} v1   [{pr(np.nanmean([q[k] for q in rec["v1"]], 0))}]'
                      f'\n{"":20s} v2   [{pr(np.nanmean([q[k] for q in rec["v2"]], 0))}]')
            # figures
            d1, _, _ = first['v1']
            d2, p2, u2 = first['v2']
            rs = lambda q: cv2.resize(to_u8(q), (640, 640), interpolation=cv2.INTER_AREA)  # noqa: E731
            cv2.imwrite(f'{figs}/render_v2_{name}.png',
                        row([rs(rd), rs(d1), rs(d2), rs(rp), rs(p2)],
                            [f'real DAPI {name}', 'v1 DAPI', 'v2 DAPI', 'real PolyT', 'v2 PolyT'], scale=0.7))
            cv2.imwrite(f'{figs}/render_v2_{name}_zoom.png',
                        row([zoom(q) for q in (rd, d1, d2, rp, p2)],
                            ['real DAPI', 'v1 DAPI', 'v2 DAPI', 'real PolyT', 'v2 PolyT'], scale=0.7))
        del m4
    # ---- summary: real range over crops, synthetic crop means, mean |synthetic - real| per crop
    print('\n=== SUMMARY over', len(res), 'crops (synthetic per crop = mean of draws)')
    print(f'{"metric":32s} {"real range":>15s} {"v1 range":>15s} {"v2 range":>15s} {"MAE v1":>7s} {"MAE v2":>7s} {"v2 in real rng":>14s}')
    summ = {}
    for k in METRICS:
        rv = np.array([res[c]['real'].get(k, np.nan) for c in res])
        a1 = np.array([np.nanmean([q.get(k, np.nan) for q in res[c]['v1']]) for c in res])
        a2 = np.array([np.nanmean([q.get(k, np.nan) for q in res[c]['v2']]) for c in res])
        ok = ~np.isnan(rv)
        lo, hi = np.nanmin(rv), np.nanmax(rv)
        inr = int(np.sum((a2[ok] >= lo) & (a2[ok] <= hi)))
        m1, m2 = np.nanmean(np.abs(a1 - rv)), np.nanmean(np.abs(a2 - rv))
        summ[k] = dict(real=[float(lo), float(hi)], v1=[float(np.nanmin(a1)), float(np.nanmax(a1))],
                       v2=[float(np.nanmin(a2)), float(np.nanmax(a2))], mae_v1=float(m1), mae_v2=float(m2),
                       v2_in_range=f'{inr}/{int(ok.sum())}')
        print(f'{k:32s} {lo:6.3f}..{hi:6.3f}  {np.nanmin(a1):6.3f}..{np.nanmax(a1):6.3f}  '
              f'{np.nanmin(a2):6.3f}..{np.nanmax(a2):6.3f} {m1:7.3f} {m2:7.3f} {inr:>8d}/{int(ok.sum())}')
    tm = {v: (float(np.mean(t)), float(np.max(t))) for v, t in times.items()}
    print(f'render time per 1024^2 (mean, max s): v1 {tm["v1"]}, v2 {tm["v2"]}')
    with open(f'{out}/render_v2_stats.json', 'w') as f:
        json.dump({'crops': res, 'summary': summ, 'times': tm}, f, indent=1, default=float)


if __name__ == '__main__':
    main()
