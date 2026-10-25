"""Sample-level vs crop-level variation (read-only check of Codex's point, Sat 1:55 pm).
1) 23 appearance statistics of real 512^2 windows at 3x (DEV 9, 3, 4 + spares 6, 10): share of variance between samples (eta^2).
2) Paired probe crops (same real masks, real vs v3): DAPI/PolyT edge and contact contrast; how much of the per-crop v3 error
   a per-sample correction would remove vs a single global correction."""
import json, sys, collections
import numpy as np
RD, PROBE = sys.argv[1], sys.argv[2]
STATS = [f'{c}.{k}' for c in ('dapi', 'polyt') for k in (
    'cell_mean', 'bg_mean', 'glow(near-far bg)', 'wall-inner(2-4px)', 'wallband(0-2)-inner(4-8)', 'small.rim-core',
    'large.rim-core', 'small.cellmean_iqr', 'large.cellmean_iqr', 'noise_bg', 'noise_cell')] + ['corr(dapi,polyt) cells']
files = {9: 'windows_9_w512s256.json', 3: 'windows_3_w512s256.json', 4: 'windows_4_w512s256.json',
         6: 'windows_6_w512s384.json', 10: 'windows_10_w512s384.json'}
S = {n: np.array([w['s'] for w in json.load(open(f'{RD}/{f}'))], float) for n, f in files.items()}

def eta2(groups):
    groups = [g[np.isfinite(g)] for g in groups]
    groups = [g for g in groups if len(g) > 1]
    allv = np.concatenate(groups)
    gm = allv.mean()
    ssb = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
    sst = ((allv - gm) ** 2).sum()
    return ssb / sst if sst > 0 else np.nan

print('1) real windows per sample:', {n: len(v) for n, v in S.items()})
e = [(STATS[i], eta2([S[n][:, i] for n in S])) for i in range(len(STATS))]
for name, v in sorted(e, key=lambda t: -t[1]):
    print(f'   {name:34s} between-sample share {v:.2f}')
print(f'   median over 23 statistics: {np.nanmedian([v for _, v in e]):.2f}')

rows = json.load(open(PROBE))['rows']
by = collections.defaultdict(dict)
for r in rows:
    by[(r['sample'], r['crop'], r['channel'], r['size'], r['location'])][r['source']] = r['contrast']
print('\n2) paired probe crops (real vs v3 on the same real masks)')
print('   group                 n  between-sample share: real  v3-real gap | mean |error| per crop: none  global  per-sample(LOO)')
for ch in ('dapi', 'polyt'):
    for loc in ('edge', 'contact'):
        for size in ('medium', 'large'):
            pts = [(k[0], v['real'], v['v3']) for k, v in by.items() if k[2] == ch and k[3] == size and k[4] == loc
                   and 'real' in v and 'v3' in v and np.isfinite(v['real']) and np.isfinite(v['v3'])]
            if len(pts) < 10:
                continue
            smp = np.array([p[0] for p in pts]); real = np.array([p[1] for p in pts]); v3 = np.array([p[2] for p in pts])
            gap = v3 - real
            er_none = np.abs(gap).mean()
            er_glob = np.abs(gap - gap.mean()).mean()
            loo = []
            for i in range(len(gap)):
                same = (smp == smp[i]); same[i] = False
                loo.append(abs(gap[i] - (gap[same].mean() if same.any() else gap.mean())))
            groups_r = [real[smp == n] for n in sorted(set(smp))]
            groups_g = [gap[smp == n] for n in sorted(set(smp))]
            print(f'   {ch:5s} {loc:7s} {size:6s} {len(pts):4d}   {eta2(groups_r):.2f}        {eta2(groups_g):.2f}      '
                  f'          {er_none:.3f}  {er_glob:.3f}  {np.mean(loo):.3f}')
            if ch == 'dapi' and loc == 'edge':
                print('      per-sample mean gap (v3 - real): ' + ', '.join(f'{n}: {gap[smp == n].mean():+.3f} (n={int((smp == n).sum())})'
                                                                    for n in sorted(set(smp))))
