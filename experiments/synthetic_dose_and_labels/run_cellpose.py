"""Run a Cellpose model over a crops folder and save predictions.

Baseline sweep (pretrained cpsam, pick the best setting on VAL, never on TEST):
  python run_cellpose.py --crops crops/val --out preds --channels 0 --diameter 0
  python run_cellpose.py --crops crops/val --out preds --channels 0 --diameter 120
  python run_cellpose.py --crops crops/val --out preds --channels 0,1 --diameter 400 --tile-norm 128
Two-pass (native + downscaled, merged):
  python run_cellpose.py --crops crops/val --out preds --channels 1 --diameter 0 --two-pass 500
Three passes (native + two coarser ones, merged fine to coarse):
  python run_cellpose.py --crops crops/val --out preds --channels 1 --diameter 0 --two-pass 60 130 --max-size-fraction 0.9
Giant cells: also pass --max-size-fraction 0.9 (Cellpose's default 0.4 deletes big masks).
Fine-tuned model:
  python run_cellpose.py --crops crops/val --out preds --model ~/models/plant_synth --channels 0,1

--channels picks rows of the (C, Y, X) crop, in the order given to make_crops --stains.
--diameter 0 means "let Cellpose decide" (no rescale). Each run writes preds/<run_name>/.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile


def run_name(a):
    m = Path(a.model).name if a.model != "cpsam" else "cpsam"
    n = f"{m}_ch{a.channels.replace(',', '')}_d{a.diameter:g}"
    if a.two_pass:
        n += f"_{len(a.two_pass) + 1}p" + "-".join(f"{d:g}" for d in a.two_pass)
    if a.tile_norm:
        n += f"_tn{a.tile_norm}"
    if a.max_size_fraction != 0.4:
        n += f"_msf{a.max_size_fraction:g}"
    if a.flow != 0.4 or a.cellprob != 0.0:
        n += f"_f{a.flow:g}_cp{a.cellprob:g}"
    return a.name or n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--crops", required=True)
    ap.add_argument("--out", default="preds")
    ap.add_argument("--model", default="cpsam", help="'cpsam' or path to a fine-tuned checkpoint")
    ap.add_argument("--channels", default="0,1")
    ap.add_argument("--diameter", type=float, default=0)
    ap.add_argument("--two-pass", type=float, nargs="*", default=[],
                    help="diameter(s) for extra coarse (large-cell) passes, merged in order from fine to "
                         "coarse; e.g. '60' = 2 passes, '60 130' = 3 passes")
    ap.add_argument("--flow", type=float, default=0.4)
    ap.add_argument("--cellprob", type=float, default=0.0)
    ap.add_argument("--tile-norm", type=int, default=0, help="tile_norm_blocksize, 0 = default percentile norm")
    ap.add_argument("--max-size-fraction", type=float, default=0.4,
                    help="Cellpose deletes masks bigger than this fraction of the image (default 0.4). "
                         "Raise to ~0.9 for downscaled / giant-cell passes")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--name", default="")
    ap.add_argument("--split", default=None)
    ap.add_argument("--final", action="store_true", help="required to run on TEST (logged)")
    a = ap.parse_args()

    from guard import Split, find_split, gate_test_access
    sp = Split(a.split or find_split(a.crops))
    gate_test_access(a.crops, sp, a.final, what=f"predict {run_name(a)} config={vars(a)}")

    from cellpose import models  # slow import, keep it here
    from merge import merge_two_pass

    model = models.CellposeModel(gpu=True, pretrained_model=a.model)
    ch = [int(c) for c in a.channels.split(",")]
    norm = {"tile_norm_blocksize": a.tile_norm} if a.tile_norm else True
    out = Path(a.out) / run_name(a)
    out.mkdir(parents=True, exist_ok=True)
    import torch
    from importlib.metadata import version
    resolved = Path(a.model) if Path(a.model).exists() else models.MODEL_DIR / a.model
    json.dump({**vars(a), "model_name": Path(a.model).name, "model_resolved": str(resolved),
               "model_bytes": resolved.stat().st_size if resolved.exists() else None,
               "cellpose_version": version("cellpose"), "torch_version": version("torch"),
               "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None},
              open(out / "config.json", "w"), indent=2)

    def seg(img, diameter):
        x = img[ch].astype(np.float32)
        x = x[0] if len(ch) == 1 else x
        kw = dict(flow_threshold=a.flow, cellprob_threshold=a.cellprob, normalize=norm, batch_size=a.batch_size,
                  max_size_fraction=a.max_size_fraction)
        if diameter:
            kw["diameter"] = diameter
        if x.ndim == 3:
            kw["channel_axis"] = 0
        masks, *_ = model.eval(x, **kw)
        return masks.astype(np.int32)

    files = sorted(Path(a.crops).glob("*_img.tif"))
    t0 = time.time()
    for i, f in enumerate(files):
        img = tifffile.imread(f)
        img = img[None] if img.ndim == 2 else img
        pred = seg(img, a.diameter)
        for d in a.two_pass:                       # each coarser pass merged onto the result so far
            pred = merge_two_pass(pred, seg(img, d))
        tifffile.imwrite(out / f.name.replace("_img.tif", "_pred.tif"), pred, compression="zlib")
        print(f"[{i + 1}/{len(files)}] {f.name}: {pred.max()} cells ({time.time() - t0:.0f}s)", flush=True)
    print(f"predictions -> {out}")


if __name__ == "__main__":
    main()
