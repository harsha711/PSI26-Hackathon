"""New inference techniques on our EXISTING cpsam checkpoints (user, 2026-10-25 02:45; plan in HANDOFF.md "QUEUED FOR
LATER"). No training, weights read-only, VAL only, strict team evalkit. Every setting below was fixed before any run.

python infer_new.py --model <checkpoint> --tag <name> --samples 1 --out runs_new

The network runs once per (scale, input) per sample; every variant is built from those outputs. References:
  R0_two_pass      team two-pass (plain 3x + 6x): our model as reported
  R1_adit_ms_tta   Adit's multiscale + TTA (infer_ms.py v2_ms_tta): our model + Adit's inference
New (all on top of R1's TTA network passes, merged on the 2x grid, scored at native resolution):
  N1_shift         shifted-grid: per scale, flows + cell probability averaged over the image and the image shifted by
                   half a 256 px tile (reflect pad top/left, outputs cropped back), then Adit's merge
  N2a_conf_fusion  confidence-aware fusion of all 4 scales' cells: score = sigmoid(mean cellprob logit) *
                   (0.5 + 0.5 * best IoU with any other scale's cell); greedy by score, a cell is kept if >= 80% of it
                   is free and score >= 0.366 (= a single-scale cell needs mean logit >= 1.0, as N2b); only its
                   free pixels are painted
  N2b_small_conf   Adit's merge, but 2x cells below 4,000 px^2 are also added (>= 80% free) when their mean cellprob
                   logit >= 1.0 (Adit drops every 2x cell < 4,000 native px^2; small = < 5,000)
  N2c_small_all    same, every 2x cell >= min_size (probe: are small cells in the 2x output at all?)
  N3_split         R1, then each kept cell >= 5,000 px^2 is replaced by 2x cells when >= 2 of them (each >= 1,000 px^2,
                   >= 80% inside it) cover >= 70% of it (2x boundaries as split evidence)
  N4a_flowfuse     flow fusion across scales before dynamics: 2x/3x/4x/6x TTA flows and logits bilinearly resampled
                   onto the 2x grid and averaged (equal weights), then one mask pass. Vectors need no rescaling: the
                   network outputs 5 * unit direction (dynamics divides by 5), which is grid-independent
  N4b_flowfuse_w   same, flows weighted per pixel by sigmoid(logit) of each scale
  N4c_adit_plus_ff R1 + N4b cells on free pixels (>= 80% free)
  N5_polyt         R1 + cells of the PolyT-only model (real_only_polyt_ds3, team two-pass from its saved
                   runs_team preds) on free pixels (>= 80% free)
  C1_shift_small   N1 + N2b (combination declared before the run)
Masks from flows: cellprob 0.0, flow 0.4, niter 200, min_size 15, max_size_fraction 0.4 (as infer_ms.py).
Writes runs_new/<tag>/rows_callus_<n>.jsonl and labels_callus_<n>.npz (every variant's mask on the 2x grid, for overlays).
TEST samples are refused.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
import torch

import evalkit
from infer_ms import COVER, MIN2, adit_merge, add_free, flows, masks
from team_eval import team_two_pass, up

SHIFT, CONF_LOGIT = 128, 1.0
SCORE_MIN = 0.5 / (1 + np.exp(-CONF_LOGIT))   # 0.366: a cell seen at one scale only needs mean logit >= CONF_LOGIT
SPLIT_PARENT, SPLIT_CHILD, SPLIT_COVER = 5000, 1000, 0.7
POLYT = "runs_team/real_only_polyt_ds3/preds"


def shifted(model, x, s=SHIFT):
    d, c = flows(model, np.pad(x, ((s, 0), (s, 0), (0, 0)), mode="reflect"), True)
    return d[:, s:, s:], c[s:, s:]


def mean_logit(lab, c):
    a = np.bincount(lab.ravel())
    return np.bincount(lab.ravel(), weights=c.ravel().astype(np.float64), minlength=len(a)) / np.maximum(a, 1)


def add_where(out, p, keep):
    """Add p's cells flagged in keep that are >= COVER on free pixels (painted on free pixels only)."""
    a = np.bincount(p.ravel())
    keep = np.full(len(a), bool(keep[0])) if keep.size == 1 else keep[:len(a)].copy()
    on_bg = np.bincount(p[out == 0].ravel(), minlength=len(a))
    keep = keep & (on_bg >= COVER * np.maximum(a, 1))
    keep[0] = False
    sel = keep[p] & (out == 0)
    out = out.copy()
    out[sel] = p[sel] + out.max() + 1
    return out


def adit_small(g, p2, logit2, thr):
    """Adit's merge with extra 2x cells < MIN2: admitted when mean logit >= thr (thr=None: all)."""
    out = adit_merge(g[3], g[6], g[4], p2)
    a4 = np.bincount(p2.ravel()) * 4
    small = (a4 < MIN2) & (np.ones_like(logit2, bool) if thr is None else (logit2 >= thr))
    return add_where(out, p2, small)


def best_iou(A, B):
    """Per label of A: max IoU with any label of B (same grid)."""
    aa, ab = np.bincount(A.ravel()), np.bincount(B.ravel())
    m = (A > 0) & (B > 0)
    nb = int(B.max()) + 1
    u, cnt = np.unique(A[m].astype(np.int64) * nb + B[m], return_counts=True)
    ia, ib = u // nb, u % nb
    out = np.zeros(len(aa))
    np.maximum.at(out, ia, cnt / (aa[ia] + ab[ib] - cnt))
    return out


def conf_fusion(g, logit):
    """N2a: greedy fusion of all scales' cells (on the 2x grid) by confidence * cross-scale agreement."""
    from scipy.ndimage import find_objects
    fs = sorted(g)
    cand = []
    for f in fs:
        agree = np.zeros(len(logit[f]))
        for h in fs:
            if h != f:
                b = best_iou(g[f], g[h])[:len(agree)]
                agree[:len(b)] = np.maximum(agree[:len(b)], b)
        sc = 1 / (1 + np.exp(-logit[f])) * (0.5 + 0.5 * agree)
        for i, sl in enumerate(find_objects(g[f]), 1):
            if i >= len(sc):
                break
            if sl is not None and sc[i] >= SCORE_MIN:
                cand.append((sc[i], f, i, sl))
    cand.sort(key=lambda t: -t[0])
    out = np.zeros(g[fs[0]].shape, np.int64)
    k = 0
    for _, f, i, sl in cand:
        cell = g[f][sl] == i
        o = out[sl]
        free = cell & (o == 0)
        if free.sum() >= COVER * cell.sum():
            k += 1
            o[free] = k
    return out


def split(out, p2):
    """N3: replace a big kept cell by >= 2 2x cells that lie inside it and jointly cover most of it."""
    ao, a2 = np.bincount(out.ravel()), np.bincount(p2.ravel())
    m = (out > 0) & (p2 > 0)
    nb = int(p2.max()) + 1
    u, cnt = np.unique(out[m].astype(np.int64) * nb + p2[m], return_counts=True)
    io, i2 = u // nb, u % nb
    child = (cnt >= 0.8 * a2[i2]) & (a2[i2] * 4 >= SPLIT_CHILD) & (ao[io] * 4 >= SPLIT_PARENT)
    n_ch = np.bincount(io[child], minlength=len(ao))
    cov = np.bincount(io[child], weights=cnt[child], minlength=len(ao))
    par = (n_ch >= 2) & (cov >= SPLIT_COVER * np.maximum(ao, 1))
    par[0] = False
    is_child = np.zeros(len(a2), bool)
    is_child[i2[child & par[io]]] = True
    res = out.copy()
    inpar = par[out]
    res[inpar] = 0
    sel = inpar & is_child[p2]
    res[sel] = p2[sel] + out.max() + 1
    return res, int(par.sum())


def fuse(fl, shape, weighted, dev):
    """N4: resample each scale's (dP, logit) onto shape (bilinear) and average."""
    import torch.nn.functional as F
    dsum = torch.zeros((2,) + shape, device=dev)
    csum = torch.zeros(shape, device=dev)
    wsum = torch.zeros(shape, device=dev)
    for d, c in fl.values():
        dt = F.interpolate(torch.from_numpy(d)[None].float().to(dev), size=shape, mode="bilinear", align_corners=False)[0]
        ct = F.interpolate(torch.from_numpy(c)[None, None].float().to(dev), size=shape, mode="bilinear", align_corners=False)[0, 0]
        w = torch.sigmoid(ct) if weighted else torch.ones_like(ct)
        dsum += dt * w
        wsum += w
        csum += ct
    return (dsum / wsum.clamp_min(1e-6)).cpu().numpy(), (csum / len(fl)).cpu().numpy()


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
        raise LeakageError("infer_new.py scores VAL samples only")
    from cellpose import models
    dev = torch.device("cuda")
    model = models.CellposeModel(gpu=True, pretrained_model=a.model, use_bfloat16=False)
    out = Path(a.out) / a.tag
    out.mkdir(parents=True, exist_ok=True)
    print("gpu:", torch.cuda.get_device_name(0), flush=True)
    for n in samples:
        gt = evalkit.gt_native(n)
        sec, plain, tta, sft, fl, logit = {}, {}, {}, {}, {}, {}
        for f in (3, 6, 4, 2):
            x = np.asarray(evalkit.load_image(n, a.channels, f), dtype=np.float32)
            if f in (3, 6):
                t = time.time(); d, c = flows(model, x, False); plain[f] = masks(d, c, dev); sec[f"plain{f}"] = time.time() - t
            t = time.time(); d1, c1 = flows(model, x, True); sec[f"tta_net{f}"] = time.time() - t
            t = time.time(); tta[f] = masks(d1, c1, dev); sec[f"mask{f}"] = time.time() - t
            logit[f] = mean_logit(tta[f], c1)
            t = time.time(); d2, c2 = shifted(model, x); sec[f"shift_net{f}"] = time.time() - t
            sft[f] = masks((d1 + d2) / 2, (c1 + c2) / 2, dev)
            fl[f] = (d1, c1)
            if f == 2:
                logit2s = mean_logit(sft[2], (c1 + c2) / 2)
            del d2, c2
            print(f"callus_{n} f{f}: tta {sec[f'tta_net{f}']:.0f}s shift {sec[f'shift_net{f}']:.0f}s masks {sec[f'mask{f}']:.0f}s",
                  flush=True)
        shape2 = tta[2].shape
        G = lambda p: {f: (up(p[f], shape2).astype(np.int64) if f != 2 else p[f]) for f in (3, 6, 4, 2)}
        gt_, gs = G(tta), G(sft)
        tta_cost = sum(sec[f"tta_net{f}"] + sec[f"mask{f}"] for f in (2, 3, 4, 6))
        sft_cost = tta_cost + sum(sec[f"shift_net{f}"] + sec[f"mask{f}"] for f in (2, 3, 4, 6))
        V, cost, extra = {}, {}, {}
        V["R0_two_pass"] = (team_two_pass(plain[3], 3, plain[6], 50000, 0.5), 3)
        cost["R0_two_pass"] = sec["plain3"] + sec["plain6"]
        t = time.time(); r1 = adit_merge(gt_[3], gt_[6], gt_[4], gt_[2]); V["R1_adit_ms_tta"] = (r1, 2)
        cost["R1_adit_ms_tta"] = tta_cost + time.time() - t
        t = time.time(); V["N1_shift"] = (adit_merge(gs[3], gs[6], gs[4], gs[2]), 2); cost["N1_shift"] = sft_cost + time.time() - t
        t = time.time(); V["N2a_conf_fusion"] = (conf_fusion(gt_, {f: logit[f] for f in gt_}), 2)
        cost["N2a_conf_fusion"] = tta_cost + time.time() - t
        t = time.time(); V["N2b_small_conf"] = (adit_small(gt_, gt_[2], logit[2], CONF_LOGIT), 2)
        cost["N2b_small_conf"] = tta_cost + time.time() - t
        t = time.time(); V["N2c_small_all"] = (adit_small(gt_, gt_[2], logit[2], None), 2)
        cost["N2c_small_all"] = tta_cost + time.time() - t
        t = time.time(); s3, extra["N3_split"] = split(r1, gt_[2]); V["N3_split"] = (s3, 2)
        cost["N3_split"] = cost["R1_adit_ms_tta"] + time.time() - t
        for name, w in (("N4a_flowfuse", False), ("N4b_flowfuse_w", True)):
            t = time.time(); d, c = fuse(fl, shape2, w, dev); V[name] = (masks(d, c, dev), 2); del d, c
            cost[name] = tta_cost + time.time() - t
        t = time.time(); V["N4c_adit_plus_ff"] = (add_where(r1, V["N4b_flowfuse_w"][0], np.ones(1, bool)), 2)
        cost["N4c_adit_plus_ff"] = cost["N4b_flowfuse_w"] + cost["R1_adit_ms_tta"] - tta_cost + time.time() - t
        pt3 = tifffile.imread(f"{POLYT}/callus_{n}_f3.tif").astype(np.int64)
        pt6 = tifffile.imread(f"{POLYT}/callus_{n}_f6.tif").astype(np.int64)
        pt = up(team_two_pass(pt3, 3, pt6, 50000, 0.5).astype(np.int64), shape2)
        V["N5_polyt"] = (add_where(r1, pt, np.ones(1, bool)), 2)
        cost["N5_polyt"] = cost["R1_adit_ms_tta"] + 20      # + PolyT two-pass inference (~20 s, from saved preds)
        t = time.time(); V["C1_shift_small"] = (adit_small(gs, gs[2], logit2s, CONF_LOGIT), 2)
        cost["C1_shift_small"] = sft_cost + time.time() - t
        rows = []
        import fastremap
        V = {k: (fastremap.renumber(m, preserve_zero=True)[0], f) for k, (m, f) in V.items()}
        for mode, (m, f) in V.items():
            r = evalkit.score(evalkit.overlap(gt, m, f))
            tp, fp, fn = r["all_tp50"], r["all_fp50"], r["all_fn50"]
            r.update({"tag": a.tag, "sample": n, "mode": mode, "precision50": tp / max(tp + fp, 1),
                      "recall50": tp / max(tp + fn, 1), "infer_sec": round(cost[mode], 1), "extra": extra.get(mode)})
            rows.append(r)
            print(f"[{a.tag}] callus_{n} {mode:17s} AP50 {r['all_AP50']:.3f} AP75 {r['all_AP75']:.3f} P {r['precision50']:.2f} "
                  f"R {r['recall50']:.2f} S/M/L {r['small_recall50']:.2f}/{r['medium_recall50']:.2f}/{r['large_recall50']:.2f} "
                  f"FP {fp} ({cost[mode]:.0f}s)", flush=True)
        np.savez_compressed(out / f"labels_callus_{n}.npz", **{k: (up(m, shape2) if f != 2 else m).astype(np.uint32)
                                                               for k, (m, f) in V.items()})
        with open(out / f"rows_callus_{n}.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
