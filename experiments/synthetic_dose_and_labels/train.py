"""Fine-tune Cellpose-SAM on one or more crop folders (real and/or synthetic).

python train.py --train crops/train --val crops/val --channels 0,1 --name real_only
python train.py --train crops/train synth/realgeom --val crops/val --channels 0,1 --name synth_plus_real \
    --synth-share 0.5     # half of all training patches from synthetic folders (mixing ratio, tune on VAL)

Defaults follow the official Cellpose-SAM recipe (lr 1e-5, wd 0.1, 100 epochs, batch 1),
with min_train_masks=1 so crops holding only a few giant cells are NOT silently skipped.
Validation here is only Cellpose's loss; the real check is run_cellpose.py + evaluate.py on VAL.

Sampling (train_probs): every real SAMPLE gets an equal share of the real patches, however many
crops it has; every synthetic folder (one with synth_manifest.json) gets an equal share of the
synthetic patches. --synth-share sets synthetic vs real. The number of optimizer steps is
epochs x nimg_per_epoch / batch_size, so keep those three fixed across runs you compare.

Scale matters: Cellpose-SAM learned cells ~7.5-120 px across. Train on crops where cells are
in that range (use make_crops.py --downsample for samples with giant cells).
"""
import argparse
import inspect
import json
import time
from collections import Counter
from importlib.metadata import version
from pathlib import Path

import numpy as np
import tifffile


def load(folders, ch, min_masks=0, aux=False):
    """Images, labels and a group per crop: the real sample name, 'synth:<folder>', or 'aux:<folder>' (aux=True)."""
    from guard import sample_of_crop
    X, Y, groups = [], [], []
    for folder in folders:
        synth = (Path(folder) / "synth_manifest.json").exists()
        n = skipped = 0
        for f in sorted(Path(folder).glob("*_img.tif")):
            m = f.with_name(f.name.replace("_img.tif", "_img_masks.tif"))
            if not m.exists():
                continue
            y = tifffile.imread(m).astype(np.int32)
            if len(np.unique(y)) - 1 < min_masks:   # train_seg would drop it and skew the shares
                skipped += 1
                continue
            img = tifffile.imread(f)
            img = img[None] if img.ndim == 2 else img
            x = img[ch].astype(np.float32)
            X.append(x[0] if len(ch) == 1 else x)
            Y.append(y)
            groups.append(f"synth:{folder}" if synth else f"aux:{folder}" if aux else sample_of_crop(f.name))
            n += 1
        print(f"{folder}: {n} crops{' (synthetic)' if synth else ''}"
              + (f", {skipped} skipped (< {min_masks} masks)" if skipped else ""))
    return X, Y, groups


def train_probs(groups, synth_share, aux_share=0.0):
    """Equal weight per real sample and per synthetic folder; synth_share of the mass to synthetic.
    aux_share (only with --aux): share of the mass to auxiliary REAL folders (other tissues), equal per folder;
    the primary real samples keep 1 - synth_share - aux_share. Without --aux this is the original behaviour."""
    groups = np.array(groups)
    kind = np.where(np.char.startswith(groups, "synth:"), "synth", np.where(np.char.startswith(groups, "aux:"), "aux", "real"))
    present = {k: bool((kind == k).any()) for k in ("synth", "aux", "real")}
    share = {"synth": synth_share if present["synth"] else 0.0, "aux": aux_share if present["aux"] else 0.0}
    share["real"] = 1.0 - share["synth"] - share["aux"]
    if not present["real"]:   # no primary real data: split everything over what is there
        tot = share["synth"] + share["aux"]
        share = {k: (v / tot if tot else 0.0) for k, v in share.items()}
    count = Counter(groups)
    n_groups = {k: len({g for g, kk in zip(groups, kind) if kk == k}) for k in ("synth", "aux", "real")}
    p = np.array([share[k] / n_groups[k] / count[g] for g, k in zip(groups, kind)], np.float64)
    return p / p.sum(), {g: round(float(p[groups == g].sum() / p.sum()), 4) for g in sorted(count)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--synth-share", type=float, default=0.5,
                    help="share of training patches drawn from synthetic folders (if any are given)")
    ap.add_argument("--aux", nargs="*", default=[],
                    help="auxiliary REAL crop folders (other tissues, already in the 2-channel layout); guard-checked like --train")
    ap.add_argument("--aux-share", type=float, default=0.0, help="share of training patches drawn from --aux folders")
    ap.add_argument("--val", required=True)
    ap.add_argument("--channels", default="0,1")
    ap.add_argument("--init", default="cpsam", help="start from cpsam / cpsam_v2 or a previous checkpoint")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--min-train-masks", type=int, default=1)
    ap.add_argument("--bsize", type=int, default=None, help="training tile size; cpdino only (cpsam is fixed at 256)")
    ap.add_argument("--nimg-per-epoch", type=int, default=100,
                    help="random 256-px patches per epoch, drawn with train_probs; keep fixed across "
                         "compared runs so they get the same number of optimizer steps")
    ap.add_argument("--seed", type=int, default=0,
                    help="replicate seed. Cellpose reseeds numpy with the epoch number every epoch, so without "
                         "an offset every run draws the same patches (team fix, harsha train_arms.py)")
    ap.add_argument("--save-every", type=int, default=None,
                    help="also keep a checkpoint every N epochs (<name>_epoch_XXXX) in case the job is preempted")
    ap.add_argument("--save-dir", default="models")
    ap.add_argument("--name", required=True)
    ap.add_argument("--split", default=None, help="path to split.json (default: search upwards)")
    ap.add_argument("--allow-heldout-organ-meshes", action="store_true")
    a = ap.parse_args()

    from guard import Split, check_training_sources, find_split, heldout_kind
    sp = Split(a.split or find_split(a.val))
    if heldout_kind(a.val, sp) != "val":
        raise SystemExit("--val must be the VAL crops; monitoring training on test data is leakage")
    held_dirs = [a.val] + [d for d in [Path(a.val).parent / "test"] if d.exists()]
    for note in check_training_sources(a.train + a.aux, sp, heldout_crop_dirs=held_dirs,
                                       allow_heldout_organ_meshes=a.allow_heldout_organ_meshes):
        print("[guard]", note)
    print("[guard] training sources clean: no val/test samples, no near-copies of held-out crops")

    import torch
    from cellpose import models, train

    torch.manual_seed(a.seed)
    if a.seed:   # seed 0 stays bit-comparable with earlier runs
        _np_seed = np.random.seed
        np.random.seed = lambda s=None: _np_seed(None if s is None else s + 1000 * a.seed)

    ch = [int(c) for c in a.channels.split(",")]
    Xtr, Ytr, groups = load(a.train, ch, a.min_train_masks)
    if a.aux:
        Xa, Ya, ga = load(a.aux, ch, a.min_train_masks, aux=True)
        Xtr, Ytr, groups = Xtr + Xa, Ytr + Ya, groups + ga
    Xva, Yva, _ = load([a.val], ch)
    probs, shares = train_probs(groups, a.synth_share, a.aux_share if a.aux else 0.0)
    print("patch share per group:", shares)
    if a.nimg_per_epoch == len(Xtr) and not np.allclose(probs, probs[0]):
        # train_seg only samples with train_probs when nimg_per_epoch != number of images;
        # otherwise it silently shuffles uniformly
        raise SystemExit(f"--nimg-per-epoch equals the number of training crops ({len(Xtr)}), so Cellpose "
                         f"would ignore train_probs. Pick another value (and use it for every compared run).")

    model = models.CellposeModel(gpu=True, pretrained_model=a.init, use_bfloat16=False)   # fp32, as the team
    kw = dict(train_data=Xtr, train_labels=Ytr, test_data=Xva, test_labels=Yva, train_probs=probs,
              learning_rate=a.lr, weight_decay=a.wd, n_epochs=a.epochs, batch_size=a.batch_size,
              min_train_masks=a.min_train_masks, model_name=a.name, save_path=a.save_dir,
              nimg_per_epoch=a.nimg_per_epoch)
    if len(ch) > 1:
        kw["channel_axis"] = 0
    if a.bsize:
        kw["bsize"] = a.bsize
    if a.save_every:
        kw.update(save_every=a.save_every, save_each=True)
    accepted = inspect.signature(train.train_seg).parameters
    dropped = [k for k in kw if k not in accepted]
    if dropped:
        print(f"note: this cellpose version's train_seg ignores {dropped}")
    kw = {k: v for k, v in kw.items() if k in accepted}

    Path(a.save_dir).mkdir(parents=True, exist_ok=True)   # train_seg only makes <save_dir>/models
    t0 = time.time()
    out = train.train_seg(model.net, **kw)
    model_path = out[0]
    json.dump({**vars(a), "model_path": str(model_path), "minutes": round((time.time() - t0) / 60, 1),
               "cellpose_version": version("cellpose"), "torch_version": version("torch"),
               "init_resolved": str(model.pretrained_model) if hasattr(model, "pretrained_model") else a.init,
               "optimizer_steps": a.epochs * -(-a.nimg_per_epoch // a.batch_size),
               "n_train_crops": len(Xtr), "patch_share": shares,
               "train_losses": np.asarray(out[1]).tolist(), "val_losses": np.asarray(out[2]).tolist()},
              open(Path(a.save_dir) / f"{a.name}_trainlog.json", "w"), indent=1)
    print(f"saved {model_path} in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
