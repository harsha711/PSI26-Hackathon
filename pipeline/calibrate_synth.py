"""Calibrated synthetic set: render many candidates, keep only those whose image statistics look like real crops.

Targets come from stat_range_check.py's per-crop statistics of REAL crops (DEV 9, 3, 4 + train_extra 6, 10, 512^2 at 3x);
only those numbers are needed, no real images. Per statistic and crop type (small-cell / large-cell, split at the real
median cell diameter), the target range is the real 2.5-97.5 percentile; the six borderline statistics from the
leave-one-sample-out check get --extend of the range width added on their harder side only.

Acceptance rule: a candidate is kept if (1) none of the --key-stats is out of range and (2) it has no more out-of-range
statistics in total than the --real-quantile (default 90%) of real crops have against the same ranges. The key statistics
are the five where 600 uncalibrated render_v2b candidates were mostly off (in range 38-80% vs 95% for real crops);
the same rule keeps ~80% of real crops and ~12% of candidates, and moves crop content toward real (Sat 12:50 am analysis).

Candidates: same crop rules as build_synth_dataset.py (512^2 at 3x, >= 30% tissue, >= 5 cells; masks zoomed by --mask-zoom).
Renderer: render_v2c (= v2b images + nucleus mask). Writes, for accepted candidates only, {id}_img.tif (2, H, W)
[PolyT, DAPI] uint16, {id}_masks.tif, {id}_nuclei.tif (nucleus label = id of its cell), manifest.jsonl; plus
candidates.jsonl (every candidate's statistics, violations and accept flag) and calibration_summary.json.

usage (laptop or VM, CPU only):
  python -I calibrate_synth.py --masks 'tissue_masks/tissue_*.tif' --real-stats stat_range_check.json \
      --out data/synth_cal_tissue --n-accept 300 --max-candidates 4000 --workers 6
"""
import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import fastremap
import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import demo_render  # noqa: E402
import render_v2c as R  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--masks', required=True, help='glob of label-mask TIFFs (tissues or sections)')
p.add_argument('--mask-zoom', type=float, default=4 / 3)
p.add_argument('--px-scale', type=float, default=4 / 3)
p.add_argument('--real-stats', required=True, help='stat_range_check.json')
p.add_argument('--borderline', default='dapi.bg_mean,polyt.bg_mean,dapi.wallband(0-2)-inner(4-8),'
               'polyt.wallband(0-2)-inner(4-8),polyt.noise_bg,polyt.glow(near-far bg)')
p.add_argument('--extend', type=float, default=0.15, help='harder-side extension for borderline statistics (x width)')
p.add_argument('--real-quantile', type=float, default=0.9)
p.add_argument('--key-stats', default='dapi.cell_mean,dapi.wall-inner(2-4px),dapi.wallband(0-2)-inner(4-8),'
               'polyt.wallband(0-2)-inner(4-8),polyt.wall-inner(2-4px)', help='must all be in range')
p.add_argument('--out', required=True)
p.add_argument('--n-accept', type=int, default=300)
p.add_argument('--max-candidates', type=int, default=4000)
p.add_argument('--per-source', type=int, default=6)
p.add_argument('--crop', type=int, default=512)
p.add_argument('--min-cells', type=int, default=5)
p.add_argument('--min-fg', type=float, default=0.3)
p.add_argument('--workers', type=int, default=6)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--measure-only', action='store_true', help='only write candidates.jsonl (to choose the acceptance rule)')
args = p.parse_args()
SCALE = 4 / 3  # statistics measured at 3x, thresholds rescaled exactly as in stat_range_check.py

# ---------------------------------------------------------------- targets from real crop statistics
real = json.load(open(args.real_stats))
HARDER = real['harder']  # same statistics and harder sides as stat_range_check.py
APPEARANCE = [k for k in real['report']['all'] if k not in ('median_diam', 'bg_frac', 'n_cells')]
split = real['split_diam']
crops = [c for n in real['crops'].values() for c in n]
border = set(args.borderline.split(','))


def ranges_for(rows):
    out = {}
    for k in APPEARANCE:
        v = np.array([r[k] for r in rows], np.float64)
        v = v[np.isfinite(v)]
        if v.size < 20:
            continue
        lo, hi = (float(x) for x in np.percentile(v, [2.5, 97.5]))
        if k in border and HARDER.get(k):
            w = hi - lo
            lo, hi = (lo - args.extend * w, hi) if HARDER[k] == 'low' else (lo, hi + args.extend * w)
        out[k] = (lo, hi)
    return out


def violations(st, rng_):
    return [k for k, (lo, hi) in rng_.items() if np.isfinite(st.get(k, np.nan)) and not lo <= st[k] <= hi]


RANGES = {'small-cell': ranges_for([c for c in crops if c['median_diam'] <= split]),
          'large-cell': ranges_for([c for c in crops if c['median_diam'] > split])}
stratum = lambda st: 'small-cell' if st['median_diam'] <= split else 'large-cell'  # noqa: E731
real_viol = np.array([len(violations(c, RANGES[stratum(c)])) for c in crops])
MAX_VIOL = int(np.quantile(real_viol, args.real_quantile))
KEY = set(args.key_stats.split(','))
accept_rule = lambda v: len(v) <= MAX_VIOL and not (set(v) & KEY)  # noqa: E731
REAL_PASS = float(np.mean([accept_rule(violations(c, RANGES[stratum(c)])) for c in crops]))

# ---------------------------------------------------------------- candidates
names = sorted(glob.glob(args.masks))
assert names, f'no masks match {args.masks}'


def zoom_nearest(m, z):
    if z == 1.0:
        return m
    H, W = m.shape
    rows = np.minimum((np.arange(int(round(H * z))) / z).astype(np.int64), H - 1)
    cols = np.minimum((np.arange(int(round(W * z))) / z).astype(np.int64), W - 1)
    return m[rows][:, cols]


def candidate(i):
    """Render and measure candidate i (deterministic in (seed, i)). Returns dict or None."""
    rng = np.random.default_rng([args.seed, i])
    src = names[int(rng.integers(len(names)))]
    m = zoom_nearest(tifffile.imread(src), args.mask_zoom)
    H, W = m.shape
    s = args.crop
    for _ in range(50):
        y, x = int(rng.integers(0, max(H - s, 0) + 1)), int(rng.integers(0, max(W - s, 0) + 1))
        c = m[y:y + s, x:x + s]
        if (c > 0).mean() >= args.min_fg and len(fastremap.unique(c)) - 1 >= args.min_cells:
            break
    else:
        return None
    mask = fastremap.renumber(np.ascontiguousarray(c).astype(np.uint32), preserve_zero=True)[0]
    r = np.random.default_rng([args.seed, i, 1])
    dapi, polyt, params, nuc = R.render_full(mask, r, R.sample_params(r, px_scale=args.px_scale))
    demo_render.SMALL, demo_render.LARGE = 40 * SCALE, 80 * SCALE
    st = demo_render.measure(dapi.astype(np.float32), polyt.astype(np.float32), mask.astype(np.int32))
    st = {k: (float(v) if np.isscalar(v) else v) for k, v in st.items() if k in APPEARANCE or k in ('median_diam', 'n_cells')}
    v = violations(st, RANGES[stratum(st)])
    ok = accept_rule(v)
    return {'i': i, 'source': os.path.basename(src), 'box': [y, x, s, s], 'stats': st, 'violations': v,
            'accept': ok, 'params': params, 'arrays': (polyt, dapi, mask, nuc) if ok else None}


def main():
    os.makedirs(args.out, exist_ok=True)
    tag = os.path.basename(args.out.rstrip('/'))
    t0, n_acc, n_cand = time.time(), 0, 0
    man = open(os.path.join(args.out, 'manifest.jsonl'), 'w')
    cand = open(os.path.join(args.out, 'candidates.jsonl'), 'w')
    viol_counts = {}
    with Pool(args.workers) as pool:
        for res in pool.imap(candidate, range(args.max_candidates), chunksize=4):
            if res is None:
                continue
            n_cand += 1
            arrays = res.pop('arrays')
            for k in res['violations']:
                viol_counts[k] = viol_counts.get(k, 0) + 1
            cand.write(json.dumps({k: v for k, v in res.items() if k != 'params'}, default=float) + '\n')
            if res['accept'] and n_acc < args.n_accept and not args.measure_only:
                polyt, dapi, mask, nuc = arrays
                sid = f'{tag}_{n_acc:05d}'
                tifffile.imwrite(os.path.join(args.out, f'{sid}_img.tif'), np.stack([polyt, dapi]).astype(np.uint16),
                                 compression='zlib')
                tifffile.imwrite(os.path.join(args.out, f'{sid}_masks.tif'), mask, compression='zlib')
                tifffile.imwrite(os.path.join(args.out, f'{sid}_nuclei.tif'), nuc.astype(np.uint32), compression='zlib')
                man.write(json.dumps({'id': sid, 'candidate': res['i'], 'source': res['source'], 'box': res['box'],
                                      'n_cells': int(mask.max()), 'seed': [args.seed, res['i'], 1], 'renderer': 'render_v2c',
                                      'px_scale': args.px_scale, 'mask_zoom': args.mask_zoom, 'violations': res['violations'],
                                      'params': res['params']}, default=lambda o: o.item() if hasattr(o, 'item') else str(o)) + '\n')
                n_acc += 1
            if n_cand % 100 == 0:
                print(f'{n_cand} candidates, {n_acc} accepted ({n_acc / n_cand:.0%}), {time.time() - t0:.0f}s', flush=True)
            if n_acc >= args.n_accept and not args.measure_only:
                pool.terminate()
                break
    man.close()
    cand.close()
    summ = {'args': vars(args), 'max_violations_allowed': MAX_VIOL, 'key_stats': sorted(KEY),
            'real_crops_passing_rule': REAL_PASS,
            'real_violations_quantiles_50_90_99': [float(q) for q in np.quantile(real_viol, [.5, .9, .99])],
            'n_candidates': n_cand, 'n_accepted': n_acc, 'accept_rate': n_acc / max(n_cand, 1),
            'violation_rate_per_stat_all_candidates': {k: v / max(n_cand, 1) for k, v in sorted(viol_counts.items(), key=lambda kv: -kv[1])},
            'ranges': RANGES, 'seconds': time.time() - t0}
    with open(os.path.join(args.out, 'calibration_summary.json'), 'w') as fh:
        json.dump(summ, fh, indent=1)
    print(f'\nreal crops: violations p50/p90/p99 = {summ["real_violations_quantiles_50_90_99"]} -> allow <= {MAX_VIOL}, '
          f'none of {len(KEY)} key stats; {REAL_PASS:.0%} of real crops pass this rule')
    print(f'{n_acc} accepted of {n_cand} candidates ({summ["accept_rate"]:.1%}) in {summ["seconds"]:.0f}s')
    print('most often out of range (all candidates):')
    for k, v in list(summ['violation_rate_per_stat_all_candidates'].items())[:10]:
        print(f'  {k:34s} {v:.0%}')


if __name__ == '__main__':
    main()
