"""Transcript step 1: score segmentations by how they assign transcripts to cells.

For each sample, every transcript (UNFILTERED file, so transcripts a model drops into background count)
gets a ground-truth cell (native mask) and a predicted cell (prediction at 1/f, pixel (r, c) -> pred[r//f, c//f],
the same convention as evalkit.overlap). Coordinates: x = column, y = row, native pixels (verified in tx_check.py).

Per model, over transcripts that lie in a ground-truth cell:
  correct   assigned to the predicted cell matched (IoU >= 0.5, one-to-one) to their true cell
  lost      predicted background
  completeness  transcript-weighted share of each true cell's transcripts that sit in its single best predicted cell
  purity        transcript-weighted share of each predicted cell's transcripts that come from its single best true cell
                (transcripts on true background count as impure)
  expr_corr     median Pearson correlation of log1p gene counts, matched cell pairs with >= --min-tx transcripts
  matched_tx    share of in-cell transcripts whose true cell has a matched prediction
A ground-truth-vs-itself row is included as a sanity check (must give correct = 1, lost = 0).

usage (on the VM, from ~/psi_work; CPU only, ~1 GB RAM): validation only unless this is the final test run.
  CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I scripts/tx_assign.py --samples 1,2 \
      --model stock_polyt_f3=baseline/preds/callus_{n}_polyt_f3.tif@3 \
      --model real_only_polyt_f3=runs/real_only_polyt/preds/real_only_polyt_callus_{n}_polyt_f3.tif@3
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import tifffile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

_here = os.path.dirname(os.path.abspath(__file__))
SPLITS = json.load(open(next(f for f in (os.path.join(_here, 'splits.json'), os.path.join(_here, '..', 'splits.json'))
                             if os.path.exists(f))))  # laptop: pipeline/; VM: ~/psi_work/
p = argparse.ArgumentParser()
p.add_argument('--samples', default='1,2')
p.add_argument('--model', action='append', default=[], help='TAG=PATH_PATTERN@F; {n} in the pattern = sample number')
p.add_argument('--min-tx', type=int, default=20)
p.add_argument('--final-test', action='store_true', help='required to score test samples (final run only)')
p.add_argument('--out', default='runs/tx_assign_val.json')
args = p.parse_args()
samples = [int(s) for s in args.samples.split(',')]
if set(samples) & set(SPLITS['test']):
    assert args.final_test, 'test samples are scored once, in the final test run only (--final-test)'
models = {}
for m in args.model:
    tag, rest = m.split('=', 1)
    path, f = rest.rsplit('@', 1)
    models[tag] = (path, int(f))


def assign_metrics(g, pr, gene, ov, n_genes, min_tx):
    """g, pr: true / predicted cell per transcript (0 = background); ov: evalkit.overlap matrix."""
    inc = g > 0
    n_in = int(inc.sum())
    # one-to-one matching at IoU >= 0.5 (as evalkit.score)
    area_t, area_p = ov.sum(axis=1), ov.sum(axis=0)
    it, ip = np.nonzero(ov[1:, 1:])
    it, ip = it + 1, ip + 1
    inter = ov[it, ip]
    iou = inter / (area_t[it] + area_p[ip] - inter)
    sel = iou >= 0.5
    match_p2t = np.zeros(ov.shape[1], np.int64)
    match_p2t[ip[sel]] = it[sel]
    has_match_t = np.zeros(ov.shape[0], bool)
    has_match_t[it[sel]] = True
    correct = float((match_p2t[pr[inc]] == g[inc]).mean())
    lost = float((pr[inc] == 0).mean())
    # completeness / purity from (true, pred) transcript counts
    P = int(pr.max()) + 1
    key, cnt = np.unique(g.astype(np.int64) * P + pr, return_counts=True)
    kg, kp = key // P, key % P
    df = pd.DataFrame({'g': kg, 'p': kp, 'n': cnt})
    tin = df[df.g > 0]
    best_t = tin[tin.p > 0].groupby('g').n.max()
    completeness = float(best_t.sum() / max(n_in, 1))
    pin = df[df.p > 0]
    best_p = pin[pin.g > 0].groupby('p').n.max()
    purity = float(best_p.sum() / max(int(pin.n.sum()), 1))
    # expression correlation for matched pairs
    tcount = np.bincount(g[inc], minlength=ov.shape[0])
    pairs = [(t, q) for t, q in zip(it[sel], ip[sel]) if tcount[t] >= min_tx]
    corrs = []
    if pairs:
        T = np.array([t for t, _ in pairs])
        Q = np.array([q for _, q in pairs])
        rt = {t: i for i, t in enumerate(T)}
        rq = {q: i for i, q in enumerate(Q)}
        Gt = np.zeros((len(T), n_genes))
        Gp = np.zeros((len(Q), n_genes))
        mt = np.isin(g, T)
        np.add.at(Gt, (np.array([rt[v] for v in g[mt]]), gene[mt]), 1)
        mq = np.isin(pr, Q)
        np.add.at(Gp, (np.array([rq[v] for v in pr[mq]]), gene[mq]), 1)
        a, b = np.log1p(Gt), np.log1p(Gp)
        a -= a.mean(1, keepdims=True)
        b -= b.mean(1, keepdims=True)
        den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
        corrs = ((a * b).sum(1) / np.where(den > 0, den, np.nan)).tolist()
    return {'n_tx_in_cells': n_in, 'correct': correct, 'lost': lost, 'completeness': completeness, 'purity': purity,
            'matched_tx': float(has_match_t[g[inc]].mean()), 'n_matched_pairs_min_tx': len(pairs),
            'expr_corr_median': float(np.nanmedian(corrs)) if corrs else float('nan'),
            'n_pred_cells': int((area_p[1:] > 0).sum()), 'n_true_cells': int((area_t[1:] > 0).sum())}


res, t0 = {}, time.time()
for n in samples:
    gt = evalkit.gt_native(n)
    H, W = gt.shape
    tx = pd.read_csv(f'{evalkit.ROOT}/data/callus_{n}_transcripts_merscope.txt', sep='\t',
                     usecols=['gene', 'x', 'y'], dtype={'gene': 'category', 'x': np.float64, 'y': np.float64})
    r, c = np.floor(tx.y.to_numpy()).astype(np.int64), np.floor(tx.x.to_numpy()).astype(np.int64)
    ok = (r >= 0) & (r < H) & (c >= 0) & (c < W)
    r, c = r[ok], c[ok]
    gene = tx.gene.cat.codes.to_numpy()[ok].astype(np.int64)
    n_genes = len(tx.gene.cat.categories)
    g = gt[r, c].astype(np.int64)
    res[n] = {'n_tx': int(ok.sum()), 'frac_tx_on_true_cells': float((g > 0).mean())}
    runs = {'gt_self (sanity)': (gt, 1)}
    for tag, (path, f) in models.items():
        runs[tag] = (tifffile.imread(path.format(n=n)), f)
    for tag, (pred, f) in runs.items():
        pr = pred[r // f, c // f].astype(np.int64)
        ov = evalkit.overlap(gt, pred, f)
        m = assign_metrics(g, pr, gene, ov, n_genes, args.min_tx)
        m['spurious_of_pred_tx'] = float(((g == 0) & (pr > 0)).sum() / max(int((pr > 0).sum()), 1))
        res[n][tag] = m
        print(f'callus {n} {tag:28s} correct {m["correct"]:.3f}  lost {m["lost"]:.3f}  complete {m["completeness"]:.3f}  '
              f'pure {m["purity"]:.3f}  matched {m["matched_tx"]:.3f}  expr_corr {m["expr_corr_median"]:.3f} '
              f'({m["n_matched_pairs_min_tx"]} pairs)  [{time.time() - t0:.0f}s]', flush=True)
    del gt

# pooled over samples, weighted by in-cell transcripts
tags = [t for t in res[samples[0]] if isinstance(res[samples[0]][t], dict)]
pooled = {}
for tag in tags:
    w = np.array([res[n][tag]['n_tx_in_cells'] for n in samples], np.float64)
    pooled[tag] = {k: float(np.average([res[n][tag][k] for n in samples], weights=w))
                   for k in ('correct', 'lost', 'completeness', 'purity', 'matched_tx', 'spurious_of_pred_tx')}
    pooled[tag]['expr_corr_median_mean'] = float(np.nanmean([res[n][tag]['expr_corr_median'] for n in samples]))
print(f'\nPooled over callus {samples} (weighted by transcripts in true cells):')
for tag, m in pooled.items():
    print(f'  {tag:28s} correct {m["correct"]:.3f}  lost {m["lost"]:.3f}  complete {m["completeness"]:.3f}  '
          f'pure {m["purity"]:.3f}  matched {m["matched_tx"]:.3f}  expr_corr {m["expr_corr_median_mean"]:.3f}')
with open(args.out, 'w') as fh:
    json.dump({'args': vars(args), 'per_sample': {str(k): v for k, v in res.items()}, 'pooled': pooled}, fh, indent=1)
print(f'wrote {args.out}')
