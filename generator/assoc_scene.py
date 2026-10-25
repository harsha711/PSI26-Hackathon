"""Does crop-level scene context (tissue coverage, number of edge cells/pixels) explain the per-crop edge gap?"""
import json, sys, collections
import numpy as np
from scipy.stats import spearmanr
rows = json.load(open(sys.argv[1]))['rows']
by = collections.defaultdict(dict)
for r in rows:
    by[(r['sample'], r['crop'], r['channel'], r['size'], r['location'])][r['source']] = r
for ch in ('dapi', 'polyt'):
    for size in ('medium', 'large'):
        pts = [(k[0], v['real']['contrast'], v['v3']['contrast'], v['real']['coverage'], v['real']['n_cells'], v['real']['n_boundary_px'])
               for k, v in by.items() if k[2] == ch and k[3] == size and k[4] == 'edge' and 'real' in v and 'v3' in v]
        a = np.array([p[1:] for p in pts], float); smp = np.array([p[0] for p in pts])
        ok = np.isfinite(a).all(1); a, smp = a[ok], smp[ok]
        real, v3, cov, nc, nb = a.T; gap = v3 - real
        # within-sample (sample-centred) correlations, so sample identity is removed
        def centre(x):
            y = x.copy()
            for n in set(smp):
                y[smp == n] -= x[smp == n].mean()
            return y
        out = []
        for name, x in (('coverage', cov), ('edge cells', nc), ('edge px', nb)):
            r1 = spearmanr(x, real).correlation; r2 = spearmanr(x, gap).correlation
            r3 = spearmanr(centre(x), centre(gap)).correlation
            out.append(f'{name}: real {r1:+.2f}, gap {r2:+.2f}, gap within-sample {r3:+.2f}')
        print(f'{ch} edge {size} (n={len(gap)}): ' + '; '.join(out))
