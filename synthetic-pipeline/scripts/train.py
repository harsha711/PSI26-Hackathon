"""Fine-tune stock Cellpose-SAM (cpsam) on one or more datasets built by build_dataset.py.

A random 5% of the training tiles is held out to monitor validation loss
(never real test samples).

  python scripts/train.py synth_only --datasets synth_calibrated --epochs 100
  python scripts/train.py synth_plus_real --datasets synth_calibrated real_train
"""
import argparse, csv, logging, sys, time
from pathlib import Path

import numpy as np
import tifffile

ap = argparse.ArgumentParser()
ap.add_argument("name")
ap.add_argument("--datasets", nargs="+", required=True)
ap.add_argument("--max_per_dataset", type=int, default=6000)
ap.add_argument("--epochs", type=int, default=100)
ap.add_argument("--nimg_per_epoch", type=int, default=400)
ap.add_argument("--batch_size", type=int, default=8)
ap.add_argument("--lr", type=float, default=1e-5)
ap.add_argument("--seed", type=int, default=0)
args = ap.parse_args()

logging.basicConfig(filename="train.log", level=logging.INFO, format=f"%(asctime)s [{args.name}] %(message)s",
                    datefmt="%H:%M")
log = logging.getLogger("psi")
rng = np.random.default_rng(args.seed)

imgs, masks = [], []
for ds in args.datasets:
    rows = list(csv.DictReader(open(f"/ephemeral/work/datasets/{ds}/manifest.csv")))
    rows = [rows[i] for i in rng.permutation(len(rows))[: args.max_per_dataset]]
    for r in rows:
        imgs.append(tifffile.imread(f"/ephemeral/work/datasets/{ds}/{r['name']}.tif").astype(np.float32))
        masks.append(tifffile.imread(f"/ephemeral/work/datasets/{ds}/{r['name']}_masks.tif").astype(np.int32))
    log.info(f"loaded {len(rows)} pairs from {ds}")

perm = rng.permutation(len(imgs))
n_val = max(len(imgs) // 20, 8)
val, tr = perm[:n_val], perm[n_val:]

from cellpose import models, train

model = models.CellposeModel(gpu=True)
t0 = time.time()
log.info(f"training on {len(tr)} tiles, validating on {n_val}, {args.epochs} epochs x {args.nimg_per_epoch} imgs")
path, train_losses, val_losses = train.train_seg(
    model.net,
    train_data=[imgs[i] for i in tr], train_labels=[masks[i] for i in tr],
    test_data=[imgs[i] for i in val], test_labels=[masks[i] for i in val],
    batch_size=args.batch_size, n_epochs=args.epochs, nimg_per_epoch=args.nimg_per_epoch,
    learning_rate=args.lr, weight_decay=0.1, normalize=True, min_train_masks=5,
    save_path="/ephemeral/work", model_name=args.name,
)
log.info(f"done in {(time.time() - t0) / 60:.1f} min -> {path}; final train={train_losses[-1]:.4f}")
np.savez(f"/ephemeral/work/models/{args.name}_losses.npz", train=train_losses, val=val_losses)
