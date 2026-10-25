"""Inference engineering on our EXISTING cpsam checkpoints (no training, weights read-only): Adit's adit_v2/v3
multiscale pipeline (synthetic-pipeline/final_candidate_v3/predict.py) ported to our 2-channel [DAPI, PolyT] models,
scored with the unchanged strict team evalkit on VAL samples.

python infer_ms.py --model <checkpoint> --tag <name> --samples 1 --out runs_ms

Per sample, the network runs once per (scale, input, TTA) and every variant is built from those outputs:
  v0_two_pass   3x + 6x plain, team merge (team_eval.team_two_pass): must reproduce runs_team/<tag> two_pass_3_6
  v1_ms         3x, 6x, 4x, 2x plain, Adit's merge on the 2x grid (keep 3x; 6x cells >= 50,000 native px^2 replace
                3x cells > 50% inside them; add 4x cells >= 80% on free pixels; add 2x cells >= 4,000 px^2 >= 80% free)
  v2_ms_tta     same, Cellpose test-time augmentation (augment=True)
  v3_ms_tta_clahe  same, flows + cell probability averaged over the plain and a CLAHE input (per channel:
                percentile 1-99.8, CLAHE clip 2.0, tiles of ~1536 native px, as Adit)
Masks from flows: cellprob 0.0, flow 0.4, niter 200, min_size 15, max_size_fraction 0.4 (Cellpose defaults, as Adit).
Writes runs_ms/<tag>/rows_callus_<n>.jsonl (strict evalkit rows + precision, recall, seconds per variant).
TEST samples are refused.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

import evalkit
from team_eval import team_two_pass, up

GIANT, COVER, MIN2 = 50000, 0.8, 4000


def clahe(x, f):
    """Adit's CLAHE input, per channel. cv2 if present (as Adit), else skimage's equivalent (recorded)."""
    tile = max(1536 // f, 64)
    out = np.empty(x.shape, np.float32)
    for c in range(x.shape[-1]):
        ch = x[..., c].astype(np.float32)
        lo, hi = np.percentile(ch[::4, ::4], [1, 99.8])
        ch = np.clip((ch - lo) / max(hi - lo, 1e-6), 0, 1)
        try:
            import cv2
            cl = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(max(ch.shape[1] // tile, 1), max(ch.shape[0] // tile, 1)))
            out[..., c] = cl.apply((ch * 65535).astype(np.uint16)).astype(np.float32) / 65535
            clahe.backend = "cv2"
        except ImportError:
            from skimage.exposure import equalize_adapthist
            out[..., c] = equalize_adapthist(ch, kernel_size=tile, clip_limit=0.01)
            clahe.backend = "skimage"
    return out


clahe.backend = "?"


def flows(model, x, tta):
    _, fl, _ = model.eval(x, channel_axis=-1, diameter=None, augment=tta, compute_masks=False)
    torch.cuda.synchronize()
    return fl[1], fl[2]


def masks(dP, cp, dev):
    from cellpose import dynamics
    return dynamics.resize_and_compute_masks(dP, cp, niter=200, cellprob_threshold=0.0, flow_threshold=0.4, resize=None,
                                             min_size=15, max_size_fraction=0.4, device=dev).astype(np.int64)


def add_free(out, p, min_area):
    a = np.bincount(p.ravel())
    on_bg = np.bincount(p[out == 0].ravel(), minlength=len(a))
    keep = (on_bg >= COVER * np.maximum(a, 1)) & (a * 4 >= min_area)     # 2x grid -> native px^2
    keep[0] = False
    sel = keep[p] & (out == 0)
    out[sel] = p[sel] + out.max() + 1
    return out


def adit_merge(p3, p6, p4, p2):
    """Adit's merge on the 2x grid (p3, p6, p4 already resampled onto p2's grid)."""
    area6 = np.bincount(p6.ravel()) * 4
    big_lut = area6 >= GIANT
    big_lut[0] = False
    big = big_lut[p6]
    fa = np.bincount(p3.ravel())
    inside = np.bincount(p3[big].ravel(), minlength=len(fa))
    drop = inside > 0.5 * np.maximum(fa, 1)
    drop[0] = False
    out = np.where(drop[p3], 0, p3)
    fill = big & (out == 0)
    out[fill] = p6[fill] + out.max() + 1
    out = add_free(out, p4, 0)
    return add_free(out, p2, MIN2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--samples", default="1,2,6,10")
    ap.add_argument("--channels", default="dapi+polyt")
    ap.add_argument("--out", default="runs_ms")
    a = ap.parse_args()
    from guard import LeakageError, Split, find_split
    sp = Split(find_split("."))
    samples = [int(s) for s in a.samples.split(",")]
    if any(sp.split_of(f"callus_{n}") != "val" for n in samples):
        raise LeakageError("infer_ms.py scores VAL samples only")
    from cellpose import models
    dev = torch.device("cuda")
    model = models.CellposeModel(gpu=True, pretrained_model=a.model, use_bfloat16=False)
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    for n in samples:
        gt = evalkit.gt_native(n)
        p, sec = {}, {}
        for f in (3, 6, 4, 2):
            x = np.asarray(evalkit.load_image(n, a.channels, f), dtype=np.float32)
            t = time.time(); d0, c0 = flows(model, x, False); sec[f"plain_f{f}"] = time.time() - t
            t = time.time(); d1, c1 = flows(model, x, True); sec[f"tta_f{f}"] = time.time() - t
            t = time.time(); xc = clahe(x, f); d2, c2 = flows(model, xc, True); sec[f"clahe_tta_f{f}"] = time.time() - t
            t = time.time()
            p[("plain", f)] = masks(d0, c0, dev)
            p[("tta", f)] = masks(d1, c1, dev)
            p[("tta_clahe", f)] = masks((d1 + d2) / 2, (c1 + c2) / 2, dev)
            sec[f"masks_f{f}"] = (time.time() - t) / 3
            print(f"callus_{n} f{f}: plain {sec[f'plain_f{f}']:.0f}s tta {sec[f'tta_f{f}']:.0f}s clahe+tta "
                  f"{sec[f'clahe_tta_f{f}']:.0f}s masks {sec[f'masks_f{f}']:.0f}s/variant", flush=True)
        rows = []

        def score(mode, m, f, s):
            r = evalkit.score(evalkit.overlap(gt, m, f))
            tp, fp, fn = r["all_tp50"], r["all_fp50"], r["all_fn50"]
            r.update({"tag": a.tag, "sample": n, "mode": mode, "precision50": tp / max(tp + fp, 1),
                      "recall50": tp / max(tp + fn, 1), "infer_sec": round(s, 1), "clahe_backend": clahe.backend})
            rows.append(r)
            print(f"[{a.tag}] callus_{n} {mode:16s} AP50 {r['all_AP50']:.3f} AP75 {r['all_AP75']:.3f} P {r['precision50']:.2f} "
                  f"R {r['recall50']:.2f} S/M/L {r['small_recall50']:.2f}/{r['medium_recall50']:.2f}/{r['large_recall50']:.2f} "
                  f"({s:.0f}s)", flush=True)

        ms = lambda keys: sum(sec[k] for k in keys)
        score("v0_two_pass", team_two_pass(p[("plain", 3)], 3, p[("plain", 6)], 50000, 0.5), 3,
              ms(["plain_f3", "plain_f6"]) + 2 * sec["masks_f3"])
        for mode, kind, keys in (("v1_ms", "plain", "plain"), ("v2_ms_tta", "tta", "tta"),
                                 ("v3_ms_tta_clahe", "tta_clahe", "clahe")):
            p2 = p[(kind, 2)]
            grid = lambda f: up(p[(kind, f)], p2.shape).astype(np.int64)
            m = adit_merge(grid(3), grid(6), grid(4), p2)
            cost = sum(sec[f"{'tta' if kind != 'plain' else 'plain'}_f{f}"] for f in (2, 3, 4, 6))
            if kind == "tta_clahe":
                cost += sum(sec[f"clahe_tta_f{f}"] for f in (2, 3, 4, 6))
            score(mode, m, 2, cost + 4 * sec["masks_f2"])
        with open(out / f"rows_callus_{n}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
