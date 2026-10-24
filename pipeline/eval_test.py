"""Final TEST evaluation: run ONCE per model, with inference settings frozen on validation.

usage (on the VM, inside tmux, from ~/psi_work):
  ~/venvs/psi/bin/python -I scripts/eval_test.py --tag stock --channels polyt --factors 3,6
  ~/venvs/psi/bin/python -I scripts/eval_test.py --tag synth_plus_real_polyt \
      --model runs/synth_plus_real_polyt/models/synth_plus_real_polyt --channels polyt --factors 3,6
two-pass, with the area threshold frozen on validation:
  ~/venvs/psi/bin/python -I scripts/merge_passes.py --preds runs_test/preds --tag synth_plus_real_polyt \
      --samples 5,7,8,11 --channels polyt --fine 3 --coarse 6 --area-thr <frozen> --out runs_test/merge_<tag>.json
Test images are not cached yet, so the first run reads the full TIFFs (slow on the shared disk).
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I drops the script dir
import evalkit  # noqa: E402
from cellpose import models  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument('--tag', required=True)
p.add_argument('--model', default='', help='fine-tuned model path; empty = stock cpsam_v2')
p.add_argument('--channels', default='polyt', choices=['polyt', 'dapi', 'polyt+dapi'])
p.add_argument('--factors', default='3,6')
p.add_argument('--samples', default='', help='default: the test samples in splits.json')
p.add_argument('--out', default='runs_test')
args = p.parse_args()

splits = json.load(open(os.path.expanduser('~/psi_work/splits.json')))
samples = [int(s) for s in args.samples.split(',')] if args.samples else splits['test']
factors = [int(f) for f in args.factors.split(',')]
model = (models.CellposeModel(gpu=True, pretrained_model=args.model, use_bfloat16=False) if args.model
         else models.CellposeModel(gpu=True, use_bfloat16=False))
rows = evalkit.run_eval(model, samples, args.channels, factors, args.out, tag=args.tag)
summary = {'tag': args.tag, 'model': args.model or 'stock cpsam_v2', 'channels': args.channels, 'samples': samples,
           'pooled': {f'f{f}': evalkit.pooled([r for r in rows if r['factor'] == f]) for f in factors}}
with open(os.path.join(args.out, f'{args.tag}_summary.json'), 'w') as fh:
    json.dump(summary, fh, indent=1)
for f in factors:
    s = summary['pooled'][f'f{f}']
    print(f"[{args.tag}] TEST {samples} f={f}: AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} "
          f"recall50 S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}")
