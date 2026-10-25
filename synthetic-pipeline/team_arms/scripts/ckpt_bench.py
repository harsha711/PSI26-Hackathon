"""Stock checkpoint benchmark on VALIDATION 1,2 (no training): which Cellpose model is the best starting point?

usage (from ~/psi_work): ~/venvs/psi/bin/python -I scripts/ckpt_bench.py cpsam,cpsam_v2
(cpdino / cpdino-vitb need the Python 3.11 env with dinov3)
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import models  # noqa: E402

for name in sys.argv[1].split(','):
    model = models.CellposeModel(gpu=True, pretrained_model=name, use_bfloat16=False)
    rows = evalkit.run_eval(model, [1, 2], 'polyt', [3, 6], 'runs_ckpt', tag=f'stock_{name}')
    for f in (3, 6):
        s = evalkit.pooled([r for r in rows if r['factor'] == f])
        print(f"[ckpt] stock {name} VAL f={f}: AP50={s['all_AP50']:.3f} AP75={s['all_AP75']:.3f} "
              f"recall50 S/M/L={s['small_recall50']:.2f}/{s['medium_recall50']:.2f}/{s['large_recall50']:.2f}",
              flush=True)
