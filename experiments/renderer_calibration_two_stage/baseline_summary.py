"""Print the stock-Cellpose baseline table and the two-pass merge results, pooled over samples.

usage (on the VM, from ~/psi_work): ~/venvs/psi/bin/python -I scripts/baseline_summary.py [--samples 1,2]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--samples', default='1,2')
p.add_argument('--results', default='baseline/results.jsonl')
args = p.parse_args()
samples = [int(s) for s in args.samples.split(',')]

rows = [json.loads(line) for line in open(args.results)]
print(f'stock cpsam_v2, samples {samples} pooled | AP50  AP75 | recall50 small / medium / large')
for ch in ('polyt', 'dapi', 'polyt+dapi'):
    for f in (2, 3, 4, 6, 8):
        rs = [r for r in rows if r['channels'] == ch and r['factor'] == f and r['sample'] in samples]
        if len(rs) == len(samples):
            s = evalkit.pooled(rs)
            print(f"{ch:10s} {f}x | {s['all_AP50']:.3f} {s['all_AP75']:.3f} | "
                  f"{s['small_recall50']:.2f} {s['medium_recall50']:.2f} {s['large_recall50']:.2f}")

for ch in ('polyt', 'dapi', 'polyt+dapi'):
    path = f'baseline/merge_val_{ch}.json'
    if not os.path.exists(path):
        continue
    pooled = json.load(open(path))['pooled']
    best = [s for s in pooled if s['mode'] == 'merge'][:3]
    print(f'\ntwo-pass {ch}: best 3 merges')
    for s in best:
        print(f"  fine {s['fine']}x + coarse {s['coarse']}x, cells >= {s['area_thr']} px2 | "
              f"{s['all_AP50']:.3f} {s['all_AP75']:.3f} | "
              f"{s['small_recall50']:.2f} {s['medium_recall50']:.2f} {s['large_recall50']:.2f}")
