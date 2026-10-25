"""Follow-up to infer_new.py (2026-10-25 03:00): can a native-resolution (1x) pass recover small cells? First results
showed the 2x pass misses most small cells (< 5,000 native px^2): admitting every small 2x cell (N2c) changed nothing.
At 1x a small cell is ~30-80 px across, the size cpsam handles best.

python infer_f1.py --model <checkpoint> --tag <name> --samples 1 --out runs_new

Reuses infer_new.py's saved masks (runs_new/<tag>/labels_callus_<n>.npz); one extra 1x TTA network pass per sample.
  N6_R1_1x   R1 (our model + Adit's inference) + 1x cells < 5,000 px^2 with mean logit >= 1.0 on >= 80% free pixels
  N6_N1_1x   same on top of N1 (shifted-grid)
  N6_C1_1x   same on top of C1 (shifted-grid + confident small 2x)
  N6p_R1_1x_all  probe: R1 + every 1x cell < 5,000 px^2 (any logit)
Settings fixed before the run. Writes runs_new/<tag>/rows_f1_callus_<n>.jsonl. TEST samples are refused.
"""
import argparse
import json
import time
from pathlib import Path

import fastremap
import numpy as np
import torch

import evalkit
from infer_ms import flows, masks
from infer_new import CONF_LOGIT, add_where, mean_logit

SMALL = 5000


def native(lab, shape):
    """2x-grid labels -> native grid (repeat, pad/crop to shape)."""
    n = np.repeat(np.repeat(lab, 2, axis=0), 2, axis=1)
    out = np.zeros(shape, n.dtype)
    h, w = min(shape[0], n.shape[0]), min(shape[1], n.shape[1])
    out[:h, :w] = n[:h, :w]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--samples", default="1,2,6,10")
    ap.add_argument("--channels", default="dapi+polyt")
    ap.add_argument("--out", default="runs_new")
    a = ap.parse_args()
    from guard import LeakageError, Split, find_split
    sp = Split(find_split("."))
    samples = [int(s) for s in a.samples.split(",")]
    if any(sp.split_of(f"callus_{n}") != "val" for n in samples):
        raise LeakageError("infer_f1.py scores VAL samples only")
    from cellpose import models
    dev = torch.device("cuda")
    model = models.CellposeModel(gpu=True, pretrained_model=a.model, use_bfloat16=False)
    out = Path(a.out) / a.tag
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    for n in samples:
        gt = evalkit.gt_native(n)
        lab = np.load(out / f"labels_callus_{n}.npz")
        x = np.asarray(evalkit.load_image(n, a.channels, 1), dtype=np.float32)
        t = time.time(); d, c = flows(model, x, True); net = time.time() - t
        t = time.time(); p1 = masks(d, c, dev); mk = time.time() - t
        lg = mean_logit(p1, c)
        del d, c, x
        a1 = np.bincount(p1.ravel())
        print(f"callus_{n} f1: tta {net:.0f}s masks {mk:.0f}s, {len(a1) - 1} cells, {(a1[1:] < SMALL).sum()} small", flush=True)
        rows_old = {json.loads(l)["mode"]: json.loads(l) for l in open(out / f"rows_callus_{n}.jsonl")}
        V = {}
        for name, base, thr in (("N6_R1_1x", "R1_adit_ms_tta", CONF_LOGIT), ("N6_N1_1x", "N1_shift", CONF_LOGIT),
                                ("N6_C1_1x", "C1_shift_small", CONF_LOGIT), ("N6p_R1_1x_all", "R1_adit_ms_tta", None)):
            b = native(lab[base].astype(np.int64), gt.shape)
            keep = (a1 < SMALL) & (np.ones(len(a1), bool) if thr is None else (lg >= thr))
            V[name] = (fastremap.renumber(add_where(b, p1, keep), preserve_zero=True)[0],
                       rows_old[base]["infer_sec"] + net + mk)
        rows = []
        for mode, (m, s) in V.items():
            r = evalkit.score(evalkit.overlap(gt, m, 1))
            tp, fp, fn = r["all_tp50"], r["all_fp50"], r["all_fn50"]
            r.update({"tag": a.tag, "sample": n, "mode": mode, "precision50": tp / max(tp + fp, 1),
                      "recall50": tp / max(tp + fn, 1), "infer_sec": round(s, 1)})
            rows.append(r)
            print(f"[{a.tag}] callus_{n} {mode:14s} AP50 {r['all_AP50']:.3f} AP75 {r['all_AP75']:.3f} P {r['precision50']:.2f} "
                  f"R {r['recall50']:.2f} S/M/L {r['small_recall50']:.2f}/{r['medium_recall50']:.2f}/{r['large_recall50']:.2f} "
                  f"FP {fp} ({s:.0f}s)", flush=True)
        with open(out / f"rows_f1_callus_{n}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
