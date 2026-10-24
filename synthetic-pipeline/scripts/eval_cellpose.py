"""Score a Cellpose model on real images against manual masks.

Example:
  python scripts/eval_cellpose.py --split train --factors 2 4 8 --channels polyt dapi polyt+dapi
"""
import argparse, csv, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import SPLITS, load_mask, model_input, score

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--organs", nargs="+", default=["callus"])
ap.add_argument("--factors", nargs="+", type=int, help="default: the organ's locked factor in splits.json")
ap.add_argument("--channels", nargs="+", help="e.g. polyt dapi polyt+dapi; default: the organ's channels")
ap.add_argument("--model", default="cpsam", help="'cpsam' (stock) or path to fine-tuned weights")
ap.add_argument("--tag", default="stock")
ap.add_argument("--out", default="results/eval.csv")
args = ap.parse_args()

from cellpose import models
model = models.CellposeModel(gpu=True, pretrained_model=args.model)
log = open("eval.log", "a")
rows = []
for organ in args.organs:
    for sample in SPLITS[organ][args.split]:
        for factor in args.factors or [SPLITS[organ]["factor"]]:
            gt = load_mask(organ, sample, factor)
            for chan in args.channels or SPLITS[organ]["channels"]:
                t0 = time.time()
                x = model_input(organ, sample, chan.split("+"), factor)
                pred = model.eval(x, diameter=None, channel_axis=-1 if x.ndim == 3 else None, batch_size=64)[0]
                r = dict(tag=args.tag, organ=organ, sample=sample, split=args.split, factor=factor, channels=chan,
                         **score(gt, pred), seconds=round(time.time() - t0, 1))
                rows.append(r)
                msg = (f"[{args.tag}] {sample} f={factor} {chan}: AP@0.5={r['AP@0.5']:.3f} F1@0.5={r['F1@0.5']:.3f} "
                       f"P={r['precision@0.5']:.2f} R={r['recall@0.5']:.2f} gt={r['n_gt']} pred={r['n_pred']} ({r['seconds']}s)")
                print(msg, flush=True); log.write(time.strftime("%H:%M ") + msg + "\n"); log.flush()

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
new = not Path(args.out).exists()
with open(args.out, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    if new:
        w.writeheader()
    w.writerows(rows)
