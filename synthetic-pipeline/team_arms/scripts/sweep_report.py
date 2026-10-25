"""Summarize runs_infer/sweep.jsonl (VALIDATION only): what thresholds, test-time augmentation, scale and
ensembling add for each model, pooled over the validation samples exactly like evalkit.pooled.

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/sweep_report.py
"""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402

rows = {}
for line in open('runs_infer/sweep.jsonl'):
    r = json.loads(line)
    rows[(r['tag'], r['sample'], r['factor'], r['augment'], r['cpt'], r['ft'])] = r  # later rows win (reruns)
groups = defaultdict(list)
for (tag, n, f, aug, c, ft), r in rows.items():
    groups[(tag, f, aug, c, ft)].append(r)
pooled = {k: (len(v), evalkit.pooled(v)) for k, v in groups.items()}
tags = sorted({k[0] for k in pooled})
print(f"{'model':40s} {'default 3x':>10s} {'best 3x no-TTA':>15s} {'best 3x TTA':>12s} {'best any':>9s}  best setting")
summary = {}
for t in tags:
    full = {k: v[1] for k, v in pooled.items() if k[0] == t and v[0] == 2}  # both samples present
    if not full:
        continue
    get = lambda f, a: max(((k, v) for k, v in full.items() if k[1] == f and k[2] == a), key=lambda kv: kv[1]['all_AP50'], default=(None, {'all_AP50': float('nan')}))  # noqa: E731
    d = full.get((t, 3, 0, 0.0, 0.4), {'all_AP50': float('nan')})
    b0, b1 = get(3, 0), get(3, 1)
    best = max(full.items(), key=lambda kv: kv[1]['all_AP50'])
    (_, f, a, c, ft), s = best
    print(f"{t:40s} {d['all_AP50']:10.3f} {b0[1]['all_AP50']:15.3f} {b1[1]['all_AP50']:12.3f} {s['all_AP50']:9.3f}  "
          f"f={f} TTA={a} cellprob={c} flow={ft}  AP75={s['all_AP75']:.3f} recall S/M/L="
          f"{s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}")
    summary[t] = {'default_3x': d['all_AP50'], 'best': {'factor': f, 'augment': a, 'cpt': c, 'ft': ft, **s}}
json.dump(summary, open('runs_infer/sweep_summary.json', 'w'), indent=1)
print(f"\n{len(rows)} unique rows; complete models: {len(summary)}/{len(tags)}")
