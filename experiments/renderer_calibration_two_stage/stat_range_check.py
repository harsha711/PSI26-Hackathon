"""Leave-one-sample-out check: does a range of real image statistics measured on some samples cover
an unseen sample? Decides whether (and on which side) synthetic-appearance ranges need widening.

Samples: DEV 9, 3, 4 + train_extra 6, 10 (splits.json). Never validation (1, 2) or test (5, 7, 8, 11).
Crops: 512^2 at the 3x training scale, same filter as build_synth_dataset.py (>= 30% tissue, >= 5 cells),
up to --per-sample per sample. Statistics: demo_render.measure (relative contrast in units of each crop's
own p1..p99, i.e. what Cellpose sees after normalisation), size thresholds rescaled from 4x to 3x.

For each held-out sample, the range is the 2.5-97.5 percentile of the crops of the other samples, so a
held-out sample drawn from the same distribution has ~5% of its crops outside. Excess = distance beyond
the range in units of its width; 'widen' = 90th percentile of the excess (cover 90% of unseen crops).
Run on all crops and separately on small-cell / large-cell crops (split at the pooled median cell
diameter), because crop content changes these statistics as much as imaging does. Reported per statistic:
median and worst held-out sample, how many held-out samples agree on a side, and which side is harder for
segmentation (HARDER; None = no clear direction), so widening goes only where it adds difficulty.
Verdict: ok if the median held-out sample has <= 10% of crops outside; otherwise widen each side that at
least one held-out sample misses by more than AGREE_OUT (misses on both sides = range too narrow overall).

usage (on the VM, from ~/psi_work; CPU only):
  CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I scripts/stat_range_check.py
"""
import argparse
import json
import os
import sys
import time

import fastremap
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import demo_render  # noqa: E402
import evalkit  # noqa: E402

ALLOWED = {9, 3, 4, 6, 10}
APPEARANCE = [f'{c}.{k}' for c in ('dapi', 'polyt') for k in (
    'raw_p99/p1', 'cell_mean', 'bg_mean', 'glow(near-far bg)', 'wall-inner(2-4px)', 'wallband(0-2)-inner(4-8)',
    'small.rim-core', 'large.rim-core', 'small.cellmean_iqr', 'large.cellmean_iqr', 'noise_bg', 'noise_cell')
] + ['corr(dapi,polyt) cells']
GEOMETRY = ['median_diam', 'bg_frac', 'n_cells']
# side of each statistic that makes cell boundaries harder to see (after per-crop percentile normalisation)
HARDER = {f'{c}.{k}': side for c in ('dapi', 'polyt') for k, side in (
    ('raw_p99/p1', 'low'), ('bg_mean', 'high'), ('glow(near-far bg)', 'high'), ('wall-inner(2-4px)', 'low'),
    ('wallband(0-2)-inner(4-8)', 'low'), ('small.rim-core', 'low'), ('large.rim-core', 'low'),
    ('noise_bg', 'high'), ('noise_cell', 'high'))}
AGREE_OUT = 0.15  # a held-out sample 'votes' for a side when more than this fraction of its crops is outside

p = argparse.ArgumentParser()
p.add_argument('--samples', default='9,3,4,6,10')
p.add_argument('--factor', type=int, default=3)
p.add_argument('--crop', type=int, default=512)
p.add_argument('--stride', type=int, default=384)
p.add_argument('--per-sample', type=int, default=60)
p.add_argument('--min-fg', type=float, default=0.3)
p.add_argument('--min-cells', type=int, default=5)
p.add_argument('--seed', type=int, default=0)
p.add_argument('--out', default='runs/stat_range_check.json')
args = p.parse_args()
samples = [int(s) for s in args.samples.split(',')]
assert set(samples) <= ALLOWED, f'only DEV + train_extra samples allowed, got {samples}'
demo_render.SMALL, demo_render.LARGE = (v * 4 / args.factor for v in (demo_render.SMALL, demo_render.LARGE))
rng = np.random.default_rng(args.seed)


def crops_of(n):
    img = evalkit.load_image(n, 'dapi+polyt', args.factor)
    msk = evalkit.load_mask(n, args.factor)
    H, W = msk.shape
    s = args.crop
    boxes = []
    for y in range(0, H - s + 1, args.stride):
        for x in range(0, W - s + 1, args.stride):
            m = msk[y:y + s, x:x + s]
            if (m > 0).mean() >= args.min_fg and len(fastremap.unique(m)) - 1 >= args.min_cells:
                boxes.append((y, x))
    if len(boxes) > args.per_sample:
        boxes = [boxes[i] for i in sorted(rng.choice(len(boxes), args.per_sample, replace=False))]
    rows = []
    for y, x in boxes:
        m = fastremap.renumber(np.ascontiguousarray(msk[y:y + s, x:x + s]).astype(np.uint32), preserve_zero=True)[0]
        st = demo_render.measure(img[y:y + s, x:x + s, 0], img[y:y + s, x:x + s, 1], m.astype(np.int32))
        rows.append({'y': y, 'x': x, **{k: st.get(k, float('nan')) for k in APPEARANCE + GEOMETRY}})
    return rows


t0 = time.time()
data = {}
for n in samples:
    data[n] = crops_of(n)
    print(f'callus {n}: {len(data[n])} crops measured ({time.time() - t0:.0f}s)', flush=True)


split_diam = float(np.median([r['median_diam'] for n in samples for r in data[n]]))
STRATA = {'all': lambda r: True,
          'small-cell': lambda r: r['median_diam'] <= split_diam,
          'large-cell': lambda r: r['median_diam'] > split_diam}


def vals(n, k, keep):
    v = np.array([r[k] for r in data[n] if keep(r)], dtype=np.float64)
    return v[np.isfinite(v)]


def loso(k, keep):
    per = {}
    for h in samples:
        held = vals(h, k, keep)
        rest = np.concatenate([vals(n, k, keep) for n in samples if n != h])
        if held.size < 5 or rest.size < 20:
            continue
        lo, hi = np.percentile(rest, [2.5, 97.5])
        w = max(hi - lo, 1e-9)
        ex_lo, ex_hi = np.maximum(lo - held, 0) / w, np.maximum(held - hi, 0) / w
        per[h] = {'n': int(held.size), 'range': [float(lo), float(hi)],
                  'out_low': float((held < lo).mean()), 'out_high': float((held > hi).mean()),
                  'widen_low': float(np.percentile(ex_lo, 90)), 'widen_high': float(np.percentile(ex_hi, 90)),
                  'median': float(np.median(held))}
    if len(per) < 3:
        return None
    out = [per[h]['out_low'] + per[h]['out_high'] for h in per]
    votes = {s: sum(per[h][f'out_{s}'] > AGREE_OUT for h in per) for s in ('low', 'high')}
    harder = HARDER.get(k)
    sides = [s for s in ('low', 'high') if votes[s]]
    if np.median(out) <= 0.10:
        verdict = 'ok'
    elif not sides:
        verdict = 'borderline (misses spread thinly)'
    else:
        verdict = 'widen ' + ', '.join(
            f'{s} ({"no clear harder side" if harder is None else "harder" if s == harder else "easier"})'
            for s in sides)
    return {'n_heldout': len(per), 'outside_median': float(np.median(out)), 'outside_max': float(max(out)),
            'widen_low_median': float(np.median([per[h]['widen_low'] for h in per])),
            'widen_low_max': max(per[h]['widen_low'] for h in per),
            'widen_high_median': float(np.median([per[h]['widen_high'] for h in per])),
            'widen_high_max': max(per[h]['widen_high'] for h in per),
            'votes': votes, 'harder_side': harder, 'verdict': verdict,
            'sample_medians': {str(h): per[h]['median'] for h in per}, 'per_heldout': {str(h): per[h] for h in per}}


report = {}
print(f'\nLeave-one-sample-out over {samples} at {args.factor}x, {args.crop}^2 crops; small/large-cell split at '
      f'median cell diameter {split_diam:.1f} px. If unseen samples looked like the others, ~5% of their crops '
      f'would be outside. widen = extra range (fraction of its width) to cover 90% of a held-out sample\'s crops; '
      f'votes = held-out samples with >{AGREE_OUT:.0%} of crops outside on that side.')
for sname, keep in STRATA.items():
    report[sname] = {k: r for k in APPEARANCE + GEOMETRY if (r := loso(k, keep)) is not None}
    nc = {n: sum(map(keep, data[n])) for n in samples}
    print(f'\n=== {sname} crops {nc}')
    print(f'{"statistic":34s} {"harder":>6s} {"out med":>7s} {"out max":>7s} {"widen lo med/max":>17s} '
          f'{"widen hi med/max":>17s} {"votes lo/hi":>11s}  verdict')
    for k, r in report[sname].items():
        tag = '  [geometry, not widened]' if k in GEOMETRY else ''
        print(f'{k:34s} {r["harder_side"] or "-":>6s} {100 * r["outside_median"]:6.0f}% {100 * r["outside_max"]:6.0f}% '
              f'{r["widen_low_median"]:8.2f}/{r["widen_low_max"]:<8.2f} {r["widen_high_median"]:8.2f}/{r["widen_high_max"]:<8.2f} '
              f'{r["votes"]["low"]:>5d}/{r["votes"]["high"]:<5d}  {r["verdict"]}{tag}')
os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
with open(args.out, 'w') as fh:
    json.dump({'args': vars(args), 'split_diam': split_diam, 'harder': HARDER, 'report': report,
               'crops': {str(n): data[n] for n in data}}, fh, indent=1)
print(f'wrote {args.out} ({time.time() - t0:.0f}s)')
