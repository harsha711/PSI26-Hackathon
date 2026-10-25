"""Presentation figures for the judges (user, 2026-10-25 05:00): every model / renderer side by side and every pair.

python showcase_figs.py models --out figs/showcase     # CPU: callus VAL 1 + 2, saved predictions only
python showcase_figs.py leaf   --out figs/showcase     # GPU: held-out leaf_2 blocks (user-approved leaf experiment)
python showcase_figs.py synth  --out figs/showcase     # CPU: renderers on the SAME TRAIN masks

models: VAL callus 1 and 2 (the team's val; the only fair VAL for Adit's model, trained on callus 6 and 10). Windows of
  2,048 native px picked from the ground truth only (coverage >= 50%, cell-count quantiles 0.2 / 0.5 / 0.8 / 1.0), never
  from model results. Outlines: green = predicted cell matched to a ground-truth cell at IoU >= 0.5 (strict team
  evalkit matching on the whole sample, native resolution), red = false positive, blue = missed ground-truth cell.
  Titles give the whole-sample strict AP@0.5 and the window's TP / FP / FN.
  Models: stock cpsam_v2 (team two-pass), ours real-only 100 ep (fr_real_e100_s2, the final-model rule) and 200 ep
  (fr_real_e200_s1), each with the team two-pass and with Adit's multiscale + TTA inference (runs_new R1 labels), and
  Adit v3 (his DINO model + pipeline; Samarth's saved VAL predictions, final_candidates/adit_v3).
leaf: 4 of the 12 fixed leaf_2 eval blocks (cell-count quantiles), models never trained on leaf_2: stock, callus only,
  callus + IM + SAM (75/12.5/12.5 and 33% each), callus + leaf_1, everything + leaf_1; two-pass at 5x + 10x.
synth: all 18 TRAIN crops; real | old v4 | v5 calibrated | v5 hard-case | v5 failure-targeted | v5 own-specimen,
  each rendered on the crop's own hand-drawn mask.
Outputs: <out>/<part>/grid/*.png (all side by side), <out>/<part>/pairs/<A>_vs_<B>/*.png (every pair).
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np
import tifffile
from skimage.segmentation import find_boundaries

F32 = np.float32
GREEN, RED, BLUE, YELLOW = [0.1, 0.9, 0.2], [1.0, 0.15, 0.15], [0.25, 0.55, 1.0], [1, 1, 0]


def _n(x):
    lo, hi = np.percentile(x[::2, ::2], [1, 99.5])
    return np.clip((x.astype(F32) - lo) / max(float(hi - lo), 1e-6), 0, 1)


def comp(d, p):
    d, p = _n(d), _n(p)
    return np.stack([d, p, d], -1)


def match_ids(gt, pred, f):
    """Strict evalkit matching on the whole sample: matched pred ids, matched gt ids, (tp, fp, fn)."""
    import evalkit
    ov = evalkit.overlap(gt, pred, f)
    at, ap_ = ov.sum(1), ov.sum(0)
    it, ip = np.nonzero(ov[1:, 1:])
    inter = ov[1:, 1:][it, ip]
    sel = inter / (at[1:][it] + ap_[1:][ip] - inter) >= 0.5
    mp = np.zeros(len(ap_), bool); mp[ip[sel] + 1] = True
    mg = np.zeros(len(at), bool); mg[it[sel] + 1] = True
    tp = int(sel.sum()); fp = int((ap_[1:] > 0).sum()) - tp; fn = int((at[1:] > 0).sum()) - tp
    return mp, mg, (tp, fp, fn)


def edges(lab):
    """Cell outlines 2-3 px wide, so they stay visible when a panel is shown at slide size."""
    from scipy.ndimage import binary_dilation
    return binary_dilation(find_boundaries(lab, mode="inner")) & (lab > 0)


def draw(c, pred, gt, mp, mg):
    im = c.copy()
    bg = edges(gt) & ~mg[gt]
    im[bg] = BLUE
    b = edges(pred)
    im[b & mp[pred]] = GREEN
    im[b & ~mp[pred]] = RED
    tp = len(set(np.unique(pred[mp[pred] & (pred > 0)])))
    fp = len(set(np.unique(pred[~mp[pred] & (pred > 0)])))
    fn = len(set(np.unique(gt[~mg[gt] & (gt > 0)])))
    return im, (tp, fp, fn)


def save(plt, panels, title, path, ncol=None, size=5.2):
    n = len(panels)
    ncol = ncol or n
    nrow = -(-n // ncol)
    fig, ax = plt.subplots(nrow, ncol, figsize=(size * ncol, (size + 0.8) * nrow + 0.8), squeeze=False,
                           layout="constrained")
    for a in ax.ravel():
        a.axis("off")
    for a, (p, t) in zip(ax.ravel(), panels):
        a.imshow(p, interpolation="antialiased")
        a.set_title(t, fontsize=12)
    fig.suptitle(title, fontsize=13)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=90)
    plt.close(fig)


def windows(g, size, k_q=(0.2, 0.5, 0.8, 1.0), min_cov=0.5):
    cand = []
    for y in range(0, g.shape[0] - size + 1, size):
        for x in range(0, g.shape[1] - size + 1, size):
            w = g[y:y + size, x:x + size]
            if (w > 0).mean() >= min_cov:
                cand.append((len(np.unique(w)) - 1, y, x))
    cand.sort()
    return [cand[min(int(q * (len(cand) - 1) + 0.5), len(cand) - 1)][1:] for q in k_q]


def pairs_and_grid(plt, out, key, c, gtw, preds, legend, title, unit="sample"):
    """preds: list of (short, label, predw, mp, mg, ap of the whole sample / block). Writes the grid and every pair."""
    gt_panel = (np.where(edges(gtw)[..., None], YELLOW, c), f"ground truth ({len(np.unique(gtw)) - 1} cells)")
    drawn = []
    for short, lab, pw, mp, mg, sap in preds:
        im, (tp, fp, fn) = draw(c, pw, gtw, mp, mg)
        drawn.append((short, (im, f"{lab}\n{unit} AP@0.5 {sap:.3f} | window TP {tp} FP {fp} FN {fn}")))
    save(plt, [(c, "image (DAPI magenta, PolyT green)"), gt_panel] + [d for _, d in drawn], f"{title}\n{legend}",
         out / "grid" / f"{key}.png", ncol=4)
    for (sa, da), (sb, db) in itertools.combinations(drawn, 2):
        save(plt, [(c, "image"), da, db], f"{title}\n{legend}", out / "pairs" / f"{sa}_vs_{sb}" / f"{key}.png", size=6.2)


LEGEND = "green = correct cell (IoU >= 0.5), red = false positive, blue = missed ground-truth cell (strict team evalkit)"


def models(out, plt):
    import evalkit
    from team_eval import team_two_pass, up
    out = out / "models_callus_val12"
    M = [("stock", "stock Cellpose-SAM (team two-pass)"),
         ("ours100", "ours real-only 100 ep (team two-pass)"),
         ("ours100_adit", "ours 100 ep + Adit's inference"),
         ("ours200", "ours real-only 200 ep (team two-pass)"),
         ("ours200_adit", "ours 200 ep + Adit's inference"),
         ("adit_v3", "Adit v3 (DINO, 5 specimens, his pipeline)")]
    summary = {}
    for n in (1, 2):
        gt = evalkit.gt_native(n)
        tp_ = lambda t: (team_two_pass(tifffile.imread(f"runs_team/{t}/preds/callus_{n}_f3.tif").astype(np.int64), 3,
                                       tifffile.imread(f"runs_team/{t}/preds/callus_{n}_f6.tif").astype(np.int64), 50000, 0.5), 3)
        r1 = lambda t: (np.load(f"runs_new/{t}/labels_callus_{n}.npz")["R1_adit_ms_tta"].astype(np.int64), 2)
        P = {"stock": tp_("stock_cpsam_v2"), "ours100": tp_("fr_real_e100_s2"), "ours100_adit": r1("fr_real_e100_s2"),
             "ours200": tp_("fr_real_e200_s1"), "ours200_adit": r1("fr_real_e200_s1"),
             "adit_v3": (np.load(f"/gpfs_common/share01/nwiai/psi_hackathon/runs/psi_samarth/v3/final_preds/val/"
                                 f"adit_v3__callus_{n}.npz")["mask"].astype(np.int64), 3)}
        img = np.asarray(evalkit.load_image(n, "dapi+polyt", 2))
        g2 = np.asarray(evalkit.load_mask(n, 2)).astype(np.int64)
        H, W = g2.shape
        info = {}
        for k, (lab, f) in P.items():
            mp, mg, (tp, fp, fn) = match_ids(gt, lab, f)
            info[k] = (up(lab, (H, W)).astype(np.int64) if f != 2 else lab[:H, :W], mp, mg, tp / max(tp + fp + fn, 1))
            summary.setdefault(k, [0, 0, 0])
            summary[k] = [a + b for a, b in zip(summary[k], (tp, fp, fn))]
            print(f"callus_{n} {k}: strict AP@0.5 {info[k][3]:.3f} (TP {tp} FP {fp} FN {fn})", flush=True)
        # whole-sample overviews (every 3rd pixel of the 2x grid)
        c_full = comp(img[::3, ::3, 0], img[::3, ::3, 1])
        for k, lab in M:
            pw, mp, mg, sap = info[k]
            im, _ = draw(c_full, pw[::3, ::3], g2[::3, ::3], mp, mg)
            save(plt, [(im, f"{lab}: strict AP@0.5 {sap:.3f}")], f"VAL callus {n}, whole sample\n{LEGEND}",
                 out / "whole_sample" / f"callus_{n}_{k}.png", size=11)
        for wi, (y, x) in enumerate(windows(g2, 1024)):
            sl = (slice(y, y + 1024), slice(x, x + 1024))
            c = comp(img[sl][..., 0], img[sl][..., 1])
            preds = [(k, lab, info[k][0][sl], info[k][1], info[k][2], info[k][3]) for k, lab in M]
            pairs_and_grid(plt, out, f"callus_{n}_w{wi + 1}", c, g2[sl], preds, LEGEND,
                           f"VAL callus {n}, window {wi + 1} (2,048 native px, shown at 2x)")
            print(f"-> callus_{n} window {wi + 1}", flush=True)
    pooled = {k: round(v[0] / max(sum(v), 1), 4) for k, v in summary.items()}
    json.dump({"strict_AP50_val_1_2_pooled": pooled, "counts": summary}, open(out / "check.json", "w"), indent=1)
    print("VAL 1 + 2 pooled strict AP@0.5:", pooled, flush=True)


def leaf(out, plt):
    import os
    import time

    import torch
    from cellpose import models as cpm

    import evalkit
    from team_eval import team_two_pass
    with open("logs/test_access.log", "a") as fh:
        fh.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{os.environ.get('USER')},{os.environ.get('SLURM_JOB_ID', '-')},"
                 f"showcase_figs leaf (user-approved leaf experiment, figures)\n")
    out = out / "leaf_heldout"
    S = json.load(open("runs_leaf/stats.json"))
    M = [("stock", "stock Cellpose-SAM", "cpsam_v2"),
         ("callus", "callus only (our model)", "fr_real_e100_s2"),
         ("cl_imsam", "callus + IM + SAM (no leaf)", "tx_imsam25_s0"),
         ("cl_imsam_eq", "callus + IM + SAM, 33% each (no leaf)", "lf_imsam_eq_s0"),
         ("cl_leaf", "callus + leaf_1 (50/50)", "lf_cl_leaf1_s0"),
         ("everything", "everything: callus + IM + SAM + leaf_1", "lf_all_leaf1_s0")]
    blocks = sorted(S["leaf_2"]["eval_blocks"], key=lambda b: b["n_cells"])
    pick = [blocks[i] for i in sorted({int(q * (len(blocks) - 1) + 0.5) for q in (0.2, 0.5, 0.8, 1.0)})]
    f, B = 5, S["block"]
    data = []
    for b in pick:
        gt = np.load(f"runs_leaf/gt_blocks/leaf_2_y{b['y']}_x{b['x']}.npz")["a"].astype(np.int64)
        chans = [evalkit.block_mean(np.asarray(tifffile.memmap(f"/gpfs_common/share01/nwiai/psi_hackathon/data/"
                                                                  f"hackathon-data/leaf/images/leaf_2_{c}.tif", mode="r")
                                               [b["y"]:b["y"] + B, b["x"]:b["x"] + B]), ff)
                 for c in ("dapi", "polyt") for ff in (f, 2 * f)]
        data.append((b, gt, np.stack(chans[0::2], -1), np.stack(chans[1::2], -1)))
    preds = {}
    for short, _, tag in M:
        mpath = tag if tag == "cpsam_v2" else json.load(open(f"models/{tag}_trainlog.json"))["model_path"]
        net = cpm.CellposeModel(gpu=True, pretrained_model=mpath, use_bfloat16=False)
        for i, (b, gt, x5, x10) in enumerate(data):
            p5 = net.eval(x5, channel_axis=-1, diameter=None)[0].astype(np.int64)
            p10 = net.eval(x10, channel_axis=-1, diameter=None)[0].astype(np.int64)
            preds[(short, i)] = team_two_pass(p5, f, p10, 50000 * (f / 3) ** 2, 0.5).astype(np.int64)
        del net
        torch.cuda.empty_cache()
        print(f"-> leaf preds {short}", flush=True)
    for i, (b, gt, x5, _) in enumerate(data):
        c = comp(x5[..., 0], x5[..., 1])
        g5 = gt[::f, ::f][:c.shape[0], :c.shape[1]]
        pl = []
        for short, lab, _ in M:
            p = preds[(short, i)]
            mp, mg, (tp, fp, fn) = match_ids(gt, p, f)
            pl.append((short, lab, p[:c.shape[0], :c.shape[1]], mp, mg, tp / max(tp + fp + fn, 1)))
        pairs_and_grid(plt, out, f"leaf_2_y{b['y']}_x{b['x']}", c, g5, pl, LEGEND,
                       f"held-out leaf_2, eval block y{b['y']} x{b['x']} (6,000 native px, shown at 5x); no model "
                       f"saw leaf_2 in training; two-pass 5x + 10x", unit="block")
        print(f"-> leaf block {i + 1}", flush=True)


def synth(out, plt):
    import pandas as pd

    import render as v4
    import render_cal as v5
    from side_by_side2 import densest
    out = out / "synthetic_renderers"
    crops = "crops_callus_ds3/train"
    cal4, cal5 = v4.calibrate(crops), v5.calibrate(crops)
    w = pd.read_csv("runs_realism/loso_weights.csv")
    calt = v5.calibrate(crops, {(r.crop, int(r.label)): float(r.weight) for r in w.itertuples()})
    own = {s: v5.calibrate(f"crops_sub/c{s}") for s in (3, 4, 9)}
    R = [("real", "REAL (hand-labelled)"), ("v4_old", "OLD renderer v4"), ("v5", "NEW v5 calibrated (3 specimens)"),
         ("v5_hard", "NEW v5 hard-case"), ("v5_targeted", "NEW v5 failure-targeted"), ("v5_own", "NEW v5 own-specimen only")]
    for k, m in enumerate(sorted(Path(crops).glob("*_img_masks.tif"))):
        mask = tifffile.imread(m)
        real = tifffile.imread(str(m).replace("_img_masks.tif", "_img.tif"))
        spec = int(m.name.split("_")[1])
        rng = lambda j: np.random.default_rng([29, k, j])
        ims = dict(zip([r[0] for r in R], [real, v4.render(mask, rng(1), cal4)[0], v5.render_cal(mask, rng(2), cal5)[0],
                                           v5.render_cal(mask, rng(3), cal5, hard=1.0)[0], v5.render_cal(mask, rng(4), calt)[0],
                                           v5.render_cal(mask, rng(5), own[spec])[0]]))
        (y, x), = densest(mask, 256)
        name = m.name.replace("_img_masks.tif", "")
        pan = {}
        for key, lab in R:
            im = ims[key]
            c = comp(im[0], im[1])
            patch = c[y:y + 256, x:x + 256]
            pan[key] = [(c, f"{lab}: full crop"), (patch, f"{lab}: 256 px training patch"),
                        (np.where(edges(mask[y:y + 256, x:x + 256])[..., None], YELLOW, patch),
                         f"{lab}: patch + mask")]
        title = (f"{name}: every renderer on the SAME hand-drawn mask (DAPI magenta, PolyT green; yellow = mask)")
        save(plt, [p for key, _ in R for p in pan[key]], title, out / "grid" / f"{k:02d}_{name}.png", ncol=3, size=4.6)
        for (a, _), (b, _) in itertools.combinations(R, 2):
            save(plt, [pan[a][0], pan[b][0], pan[a][1], pan[b][1]], title, out / "pairs" / f"{a}_vs_{b}" / f"{k:02d}_{name}.png",
                 ncol=2, size=5.5)
        print(f"-> synth {k:02d} {name}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("part", choices=["models", "leaf", "synth"])
    ap.add_argument("--out", default="figs/showcase")
    a = ap.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    {"models": models, "leaf": leaf, "synth": synth}[a.part](Path(a.out), plt)


if __name__ == "__main__":
    main()
