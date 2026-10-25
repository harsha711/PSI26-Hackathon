"""Presentation figures (16:9 PNG) for the whole project, built from the scored results (no new inference).

python make_figures.py --out figs/sprint/presentation

Headline protocol = the TEAM protocol: strict team evalkit on VAL callus 1 + 2; panels marked "all 4 VAL" add
callus 6 + 10. Numbers are read from runs_team/<tag>/summary.json, realism.csv, runs_realism/, runs_tissue/.
Quoted (not recomputed here): the team's own results (their branches) and stock-Cellpose rows from section 7 of
EXPERIMENT_LOG.md. Palette: blue = real-only, orange = synthetic, aqua = extra real tissue, gray = reference.
"""
import argparse
import json
import os
import statistics as st
from pathlib import Path

import numpy as np

INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e0", "#fcfcfb"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
SEEDS = (0, 1, 2)
G12, G4 = "team_val_1_2", "val_1_2_6_10"


# ------------------------------------------------------------------ data
def summ(tag):
    f = f"runs_team/{tag}/summary.json"
    if not os.path.exists(f) and tag.startswith("sp_tgt25_"):
        f = f"runs_team/{tag.replace('sp_tgt25_', 'sp_tgt25b_')}/summary.json"
    return json.load(open(f)) if os.path.exists(f) else None


def ap(tag, group=G12, mode="two_pass_3_6", key="all_AP50"):
    s = summ(tag)
    try:
        return s[group][mode][key]
    except (TypeError, KeyError):
        return None


def vals(pat, group=G12, mode="two_pass_3_6", key="all_AP50"):
    return [v for v in (ap(pat.format(s=s), group, mode, key) for s in SEEDS) if v is not None]


def diffs(pat, ctrl, group=G12, mode="two_pass_3_6"):
    out = []
    for s in SEEDS:
        a, c = ap(pat.format(s=s), group, mode), ap(ctrl.format(s=s), group, mode)
        if a is not None and c is not None:
            out.append(a - c)
    return out


def msd(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (np.nan, 0.0)


# ------------------------------------------------------------------ style
def slide(plt, title, subtitle=None, size=(13.33, 7.5)):
    fig = plt.figure(figsize=size, facecolor=SURF)
    fig.text(0.04, 0.93, title, fontsize=24, color=INK, weight="bold", ha="left", va="bottom")
    if subtitle:
        fig.text(0.04, 0.895, subtitle, fontsize=13, color=INK2, ha="left", va="bottom")
    return fig


def axstyle(ax, ygrid=True):
    ax.set_facecolor(SURF)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=INK2, labelsize=11)
    if ygrid:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)


def foot(fig, text):
    fig.text(0.04, 0.025, text, fontsize=9.5, color=MUTED, ha="left")


def save(fig, out, name):
    fig.savefig(out / name, dpi=150, facecolor=SURF)
    print(f"-> {out / name}", flush=True)


def _n(x):
    lo, hi = np.percentile(x[::2, ::2], [1, 99.5])
    return np.clip((x.astype(np.float32) - lo) / max(float(hi - lo), 1e-6), 0, 1)


def composite(img, mask=None):
    from skimage.segmentation import find_boundaries
    d, p = _n(img[0]), _n(img[1])
    c = np.stack([d, p, d], -1)
    if mask is not None:
        c[find_boundaries(mask, mode="inner")] = [1, 1, 0]
    return c


# ------------------------------------------------------------------ figures
def f01_task(plt, out):
    import tifffile
    fig = slide(plt, "Task: segment every cell in real plant callus images",
                "DAPI + PolyT fluorescence; hand-drawn masks; Cellpose-SAM fine-tuned on 3 labelled specimens")
    crop = "crops_callus_ds3/train/callus_3_y3072_x3072"
    img, m = tifffile.imread(crop + "_img.tif"), tifffile.imread(crop + "_img_masks.tif")
    for i, (im, lab) in enumerate(((composite(img), "Image (DAPI magenta, PolyT green)"),
                                    (composite(img, m), "Hand-drawn masks (yellow outlines)"))):
        ax = fig.add_axes([0.04 + i * 0.25, 0.12, 0.23, 0.70])
        ax.imshow(im)
        ax.set_title(lab, fontsize=12, color=INK2)
        ax.axis("off")
    ax = fig.add_axes([0.56, 0.12, 0.41, 0.72])
    ax.axis("off")
    rows = [("TRAIN", "callus 9, 3, 4  (18 crops, 1024 px at 3x)", BLUE),
            ("VAL (team)", "callus 1, 2  - all model choices", INK),
            ("VAL (extra)", "callus 6, 10 - diagnostics", INK2),
            ("TEST (sealed)", "callus 5, 7, 8, 11 + leaf - never touched", MUTED)]
    for k, (a, b, c) in enumerate(rows):
        y = 0.92 - k * 0.15
        ax.text(0.0, y, a, fontsize=15, color=c, weight="bold", transform=ax.transAxes)
        ax.text(0.33, y, b, fontsize=13, color=INK2, transform=ax.transAxes)
    ax.text(0.0, 0.25, "Metric: strict team evalkit", fontsize=15, color=INK, weight="bold", transform=ax.transAxes)
    ax.text(0.0, 0.05, "whole sample at native resolution, every prediction counts\n"
            "AP = TP / (TP + FP + FN) at IoU 0.5 (also 0.75), size-binned recall\n"
            "split frozen + leakage guard in code; seeds and equal step budgets",
            fontsize=12, color=INK2, transform=ax.transAxes, va="bottom")
    save(fig, out, "01_task_data_split.png")


def f02_baseline(plt, out):
    fig = slide(plt, "Fine-tuning on 3 real specimens triples stock Cellpose",
                "Strict team evalkit, VAL callus 1 + 2 (team protocol), AP@0.5")
    r100 = msd(vals("fr_real_e100_s{s}", mode="ms_2_3"))
    r200 = msd(vals("fr_real_e200_s{s}", mode="ms_2_3"))
    bars = [("Stock Cellpose-SAM\n(cpsam_v2, PolyT, 3x)", 0.150, 0, GRAY, "quoted"),
            ("Stock, both stains,\nbest inference", 0.189, 0, GRAY, "quoted"),
            ("Team real-only\n(their recipe)", 0.404, 0, GRAY, "team, quoted"),
            ("Adit v3 (team best)\nDINO, 5 specimens", 0.493, 0, GRAY, "team, quoted"),
            ("Ours real-only\n100 ep", r100[0], r100[1], BLUE, "3 seeds"),
            ("Ours real-only\n200 ep", r200[0], r200[1], BLUE, "3 seeds")]
    ax = fig.add_axes([0.07, 0.16, 0.88, 0.66])
    axstyle(ax)
    x = np.arange(len(bars))
    ax.bar(x, [b[1] for b in bars], width=0.6, color=[b[3] for b in bars])
    ours = [i for i, b in enumerate(bars) if b[2] > 0]
    ax.errorbar(ours, [bars[i][1] for i in ours], yerr=[bars[i][2] for i in ours], fmt="none", ecolor=INK2, capsize=4, lw=1)
    for i, b in enumerate(bars):
        ax.text(i, b[1] + 0.012, f"{b[1]:.3f}", ha="center", fontsize=13, color=INK, weight="bold" if b[3] == BLUE else None)
    ax.set_xticks(x, [b[0] for b in bars], fontsize=11, color=INK2)
    ax.set_ylim(0, 0.55)
    ax.set_ylabel("AP@0.5 (VAL 1 + 2)", color=INK2, fontsize=12)
    foot(fig, "Ours: 3 labelled specimens, init cpsam, DAPI + PolyT; inference ds2 + ds3 merge. Gray: quoted. Adit v3 uses a "
              "different backbone, 5 labelled specimens and tuned 4-scale inference: not like-for-like (slide 11).")
    save(fig, out, "02_baseline_vs_finetuned.png")


def f03_length_and_inference(plt, out):
    fig = slide(plt, "Training length and inference mode (real-only)",
                "Real-only, init cpsam, 3 seeds each; strict team evalkit, VAL callus 1 + 2")
    ax = fig.add_axes([0.07, 0.14, 0.40, 0.68])
    axstyle(ax)
    eps = [100, 200, 300]
    for mode, lab, c, mk in (("two_pass_3_6", "team two-pass (3x + 6x)", GRAY, "s"), ("ms_2_3", "ds2 + ds3 merge", BLUE, "o")):
        m = [msd(vals(f"fr_real_e{e}_s{{s}}", mode=mode)) for e in eps]
        ax.errorbar(eps, [a for a, _ in m], yerr=[b for _, b in m], color=c, marker=mk, ms=8, lw=2, capsize=4, label=lab)
        ax.annotate(f"{m[1][0]:.3f}", (200, m[1][0]), xytext=(8, 6), textcoords="offset points", color=INK2, fontsize=11)
    ax.set_xticks(eps, [f"{e} ep" for e in eps])
    ax.set_ylabel("AP@0.5", color=INK2, fontsize=12)
    ax.set_title("Training length (10k / 20k / 30k steps)", fontsize=13, color=INK2, loc="left")
    ax.legend(frameon=False, fontsize=11, labelcolor=INK2)
    ax2 = fig.add_axes([0.56, 0.14, 0.40, 0.68])
    axstyle(ax2)
    modes = [("f3", "3x single"), ("two_pass_3_6", "two-pass\n3x + 6x"), ("ms_2_3", "ds2 + ds3\nmerge")]
    m = [msd(vals("fr_real_e100_s{s}", mode=k)) for k, _ in modes]
    ax2.bar(range(3), [a for a, _ in m], yerr=[b for _, b in m], width=0.55, color=BLUE,
            error_kw={"ecolor": INK2, "capsize": 4, "lw": 1})
    for i, (a, _) in enumerate(m):
        ax2.text(i, a + 0.004, f"{a:.3f}", ha="center", fontsize=12, color=INK)
    ax2.set_xticks(range(3), [l for _, l in modes])
    ax2.set_ylim(0.40, 0.47)
    ax2.set_title("Inference mode, real-only 100 ep", fontsize=13, color=INK2, loc="left")
    foot(fig, "Small cells are the main gap (recall ~0.15-0.30); running the same model at 2x and 3x and merging recovers some of them.")
    save(fig, out, "03_training_length_inference.png")


def f04_renderer(plt, out):
    import tifffile
    import render as v4
    import render_cal as v5
    cal4, cal5 = v4.calibrate("crops_callus_ds3/train"), v5.calibrate("crops_callus_ds3/train")
    fig = slide(plt, "Old vs calibrated synthetic renderer, on the same real mask",
                "v5 copies measured cell appearance, wall profile, blur, noise and illumination from real TRAIN cells only")
    crops = ["crops_callus_ds3/train/callus_3_y6144_x6144", "crops_callus_ds3/train/callus_4_y6144_x6144"]
    labs = ["Real (hand-labelled)", "Old renderer v4", "Calibrated renderer v5"]
    for r, c in enumerate(crops):
        rng = np.random.default_rng([11, r])
        m = tifffile.imread(c + "_img_masks.tif")
        real = tifffile.imread(c + "_img.tif")
        old, _ = v4.render(m, rng, cal4)
        new, _ = v5.render_cal(m, rng, cal5)
        for k, im in enumerate((real, old, new)):
            ax = fig.add_axes([0.06 + k * 0.31, 0.445 - r * 0.395, 0.27, 0.37])
            ax.imshow(composite(im))
            ax.axis("off")
            if r == 0:
                ax.set_title(labs[k], fontsize=14, color=[INK, INK2, ORANGE][k], weight="bold")
    foot(fig, "Composite: DAPI magenta, PolyT green; each channel scaled to its 1st-99.5th percentile as Cellpose sees it. "
              "More pairs: review/figs/side_by_side/.")
    save(fig, out, "04_renderer_side_by_side.png")


def f05_realism(plt, out):
    import pandas as pd
    fig = slide(plt, "Calibrated renderer: much closer to real, still easier",
                "Realism measured on TRAIN only: a fixed reference model, and distribution distance to real cells")
    d = pd.read_csv("realism.csv").drop_duplicates("note", keep="last").set_index("note")
    g = lambda k: float(d.loc[f"realism {k}", "AP@0.5"]) if f"realism {k}" in d.index else np.nan
    items = [("Real train\ncrops", g("real_train"), BLUE), ("Old v4\n(mesh)", g("mesh_plant"), GRAY),
             ("Old v4\n(real masks)", g("pilot_plant"), GRAY), ("New v5\ncalibrated", g("cal_c934"), ORANGE),
             ("New v5\nhard-case", g("cal_hard_c934"), ORANGE)]
    ax = fig.add_axes([0.07, 0.15, 0.40, 0.66])
    axstyle(ax)
    ax.bar(range(5), [v for _, v, _ in items], color=[c for *_, c in items], width=0.6)
    for i, (_, v, _) in enumerate(items):
        ax.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=12, color=INK)
    ax.set_xticks(range(5), [l for l, *_ in items], fontsize=10.5)
    ax.set_ylabel("Stock Cellpose AP@0.5 on its own masks", color=INK2, fontsize=11.5)
    ax.set_title("Lower = harder; real tissue is the target", fontsize=13, color=INK2, loc="left")
    dist = [("Old v4 (mesh)", 3.89, GRAY), ("Old v4 (real masks)", 3.08, GRAY), ("New v5", 0.70, ORANGE), ("New v5 hard", 0.73, ORANGE)]
    ax2 = fig.add_axes([0.58, 0.15, 0.38, 0.66])
    axstyle(ax2)
    ax2.barh(range(4)[::-1], [v for _, v, _ in dist], color=[c for *_, c in dist], height=0.55)
    for i, (l, v, _) in enumerate(dist):
        ax2.text(v + 0.06, 3 - i, f"{v:.2f}", va="center", fontsize=12, color=INK)
    ax2.set_yticks(range(4)[::-1], [l for l, *_ in dist], fontsize=11)
    ax2.grid(axis="x", color=GRID, lw=0.8)
    ax2.grid(axis="y", visible=False)
    ax2.set_xlabel("Distance to real (image statistics; 0 = identical)", color=INK2, fontsize=11.5)
    ax2.set_title("Distribution distance to real TRAIN images", fontsize=13, color=INK2, loc="left")
    foot(fig, "Distance = Wasserstein-1 / IQR of real, mean over 15 per-image features (noise, sharpness, illumination, "
              "wall profile, ...); 150 images per set.")
    save(fig, out, "05_realism.png")


def forest(ax, arms, group, title):
    axstyle(ax, ygrid=False)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.axvline(0, color=INK2, lw=1)
    noise = st.stdev(vals("fr_real_e100_s{s}", group=group))
    ax.axvspan(-2 * noise, 2 * noise, color=GRID, alpha=0.6, lw=0)
    for i, (lab, pat, ctrl, c) in enumerate(arms):
        y = len(arms) - 1 - i
        d = diffs(pat, ctrl, group)
        if not d:
            ax.text(0, y, "pending", va="center", ha="center", fontsize=10, color=MUTED)
            continue
        mk = "o" if c == ORANGE else "D" if c == AQUA else "s"
        ax.scatter(d, [y] * len(d), color=c, alpha=0.35, s=30, marker=mk, lw=0)
        m, s_ = msd(d)
        ax.errorbar([m], [y], xerr=[[s_], [s_]], fmt=mk, color=c, ms=9, capsize=4, lw=2)
        ax.text(0.052, y, f"{m:+.3f} (n {len(d)})", va="center", fontsize=10.5, color=INK2)
    ax.set_yticks(range(len(arms))[::-1], [a[0] for a in arms], fontsize=10.5)
    ax.set_xlim(-0.045, 0.075)
    ax.set_xlabel("Paired Δ AP@0.5 vs real-only (same seed)", color=INK2, fontsize=11)
    ax.set_title(title, fontsize=13, color=INK2, loc="left")


def f06_forest(plt, out):
    A, A2 = "fr_real_e100_s{s}", "fr_real_e200_s{s}"
    arms = [("+10% calibrated synthetic", "sp_cal10_c934_s{s}", A, ORANGE),
            ("+25% calibrated synthetic", "sp_cal25_c934_s{s}", A, ORANGE),
            ("+25% failure-targeted synthetic", "sp_tgt25_c934_s{s}", A, ORANGE),
            ("+25% hard-case synthetic", "sp_hard25_c934_s{s}", A, ORANGE),
            ("+25% old-renderer synthetic", "sp_old25_c934_s{s}", A, ORANGE),
            ("+50% old synthetic (200 ep vs 200 ep)", "fr_mix_e200_s{s}", A2, ORANGE),
            ("synthetic pretrain -> real (vs real 200 ep)", "fr_two_stage_s{s}", A2, ORANGE),
            ("+25% real IM tissue", "tx_im25_s{s}", A, AQUA),
            ("+25% real SAM tissue", "tx_sam25_s{s}", A, AQUA),
            ("+25% real IM + SAM tissue", "tx_imsam25_s{s}", A, AQUA)]
    fig = slide(plt, "No synthetic recipe beats real-only beyond seed noise",
                "Every arm: same 10,000 steps (or 20,000 vs 20,000), same inference (team two-pass); dots = seeds, bar = mean ± sd")
    forest(fig.add_axes([0.25, 0.13, 0.30, 0.70]), arms, G12, "VAL callus 1 + 2 (team protocol)")
    ax2 = fig.add_axes([0.67, 0.13, 0.30, 0.70])
    forest(ax2, arms, G4, "All 4 VAL samples (1, 2, 6, 10)")
    ax2.set_yticklabels([])
    foot(fig, "Gray band = ±2 sd of the real-only control across seeds. Orange = synthetic data; aqua = extra REAL tissue "
              "(a gain there would not show that synthetic generation helps).")
    save(fig, out, "06_all_arms_paired_differences.png")


def eff_panel(ax, group, title):
    axstyle(ax)
    SUB = {"c9": 1, "c3": 1, "c4": 1, "c93": 2, "c94": 2, "c34": 2, "c934": 3}
    rn = lambda sub: "fr_real_e100_s{s}" if sub == "c934" else f"sp_real_{sub}_s{{s}}"
    for key, lab, c, mk, dx in (("real", "Real-only", BLUE, "o", -0.05), ("syn", "Real + 25% calibrated synthetic", ORANGE, "s", 0.05)):
        xs, ys, es = [], [], []
        for k in (1, 2, 3):
            v = []
            for sub, kk in SUB.items():
                if kk != k:
                    continue
                vv = vals(rn(sub) if key == "real" else f"sp_cal25_{sub}_s{{s}}", group)
                if vv:
                    ax.plot(k + dx, st.mean(vv), mk, color=c, alpha=0.3, ms=6, mec="none")
                v += vv
            if v:
                xs.append(k + dx); ys.append(st.mean(v)); es.append(st.stdev(v) if len(v) > 1 else 0)
        ax.errorbar(xs, ys, yerr=es, color=c, marker=mk, ms=9, lw=2.2, capsize=4, label=lab)
        ax.annotate(f"{ys[0]:.3f}", (xs[0], ys[0]), xytext=(-42 if key == "real" else 8, 0), textcoords="offset points",
                    color=INK2, fontsize=10.5, va="center")
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Manually labelled real specimens", color=INK2, fontsize=11.5)
    ax.set_ylabel("AP@0.5", color=INK2, fontsize=11.5)
    ax.set_title(title, fontsize=13, color=INK2, loc="left")


def f07_efficiency(plt, out):
    fig = slide(plt, "Synthetic data does not replace a labelled specimen",
                "Each subset of callus 9 / 3 / 4, with or without 25% synthetic calibrated on ONLY those specimens; 3 seeds each")
    eff_panel(fig.add_axes([0.07, 0.14, 0.40, 0.68]), G12, "VAL callus 1 + 2 (team protocol)")
    ax2 = fig.add_axes([0.57, 0.14, 0.40, 0.68])
    eff_panel(ax2, G4, "All 4 VAL samples (1, 2, 6, 10)")
    ax2.legend(frameon=False, fontsize=11, labelcolor=INK2, loc="lower right")
    foot(fig, "Big markers: mean over subsets x seeds (bar = sd); faint: each subset's seed mean. 10,000 steps per model. "
              "A second labelled specimen adds ~+0.02-0.03; synthetic adds ~0.")
    save(fig, out, "07_annotation_efficiency.png")


def f08_one_specimen(plt, out):
    fig = slide(plt, "One labelled specimen: no reliable gain from synthetic",
                "Real-only vs + 25% synthetic calibrated on that specimen; lines join the same seed")
    for j, (group, title) in enumerate(((G12, "VAL callus 1 + 2 (team protocol)"), (G4, "All 4 VAL samples"))):
        ax = fig.add_axes([0.07 + j * 0.48, 0.14, 0.41, 0.68])
        axstyle(ax)
        for i, (sub, lab) in enumerate((("c3", "callus 3\n(4 crops)"), ("c9", "callus 9\n(7 crops)"), ("c4", "callus 4\n(7 crops)"))):
            for s in SEEDS:
                a, b = ap(f"sp_real_{sub}_s{s}", group), ap(f"sp_cal25_{sub}_s{s}", group)
                if a is None or b is None:
                    continue
                ax.plot([i - 0.15, i + 0.15], [a, b], color=GRAY, lw=1)
                ax.plot(i - 0.15, a, "o", color=BLUE, ms=8)
                ax.plot(i + 0.15, b, "s", color=ORANGE, ms=8)
            d = diffs(f"sp_cal25_{sub}_s{{s}}", f"sp_real_{sub}_s{{s}}", group)
            if d:
                top = max(v for s in SEEDS for v in (ap(f"sp_real_{sub}_s{s}", group), ap(f"sp_cal25_{sub}_s{s}", group))
                          if v is not None)
                m = st.mean(d)
                ax.annotate(f"Δ {'0.000' if abs(m) < 0.0005 else f'{m:+.3f}'}", (i, top), xytext=(0, 14),
                            textcoords="offset points", ha="center", fontsize=12, color=INK, weight="bold")
        ax.margins(y=0.12)
        ax.set_xticks(range(3), ["callus 3\n(4 crops)", "callus 9\n(7 crops)", "callus 4\n(7 crops)"])
        ax.set_ylabel("AP@0.5", color=INK2, fontsize=11.5)
        ax.set_title(title, fontsize=13, color=INK2, loc="left")
        ax.plot([], [], "o", color=BLUE, label="real-only")
        ax.plot([], [], "s", color=ORANGE, label="+ 25% synthetic")
        if j == 1:
            ax.legend(frameon=False, fontsize=11, labelcolor=INK2, loc="lower right")
    foot(fig, "Callus 3's gain on all 4 samples (+0.016, 3/3 seeds) comes from VAL callus 10 (0.375 -> 0.410); on the team's "
              "val (1 + 2) it is 0.000. Callus 4 loses on both.")
    save(fig, out, "08_one_specimen_pairs.png")


def f09_failures(plt, out):
    fig = slide(plt, "Where the model still fails: small cells and faint, elongated walls",
                "Leave-one-specimen-out on TRAIN: a model trained on two train specimens predicts the third (no VAL data used)")
    sizes = ["small\n(< 5k px²)", "medium", "large\n(> 100k px²)"]
    data = {"found": [276, 2095, 193], "missed": [480, 943, 34], "merged": [457, 501, 2], "partial": [17, 43, 3]}
    tot = np.array([1230, 3582, 232], float)
    ax = fig.add_axes([0.11, 0.14, 0.42, 0.68])
    axstyle(ax)
    left = np.zeros(3)
    cols = {"found": BLUE, "missed": "#c3c2b7", "merged": ORANGE, "partial": MUTED}
    for k in ("found", "merged", "missed", "partial"):
        w = np.array(data[k]) / tot
        ax.barh(range(3)[::-1], w, left=left, color=cols[k], height=0.55, label=k, edgecolor=SURF, lw=2)
        for i in range(3):
            if w[i] > 0.08:
                ax.text(left[i] + w[i] / 2, 2 - i, f"{w[i]:.0%}", ha="center", va="center", fontsize=11,
                        color="white" if k in ("found", "merged") else INK)
        left += w
    ax.set_yticks(range(3)[::-1], sizes, fontsize=11.5)
    ax.set_xlim(0, 1)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID)
    ax.set_xlabel("share of ground-truth cells", color=INK2, fontsize=11.5)
    ax.legend(frameon=False, ncol=4, fontsize=11, labelcolor=INK2, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    ax2 = fig.add_axes([0.60, 0.14, 0.36, 0.68])
    ax2.axis("off")
    rows = [("", "not found", "found"), ("area (px², native)", "10.0k", "13.9k"), ("eccentricity", "0.91", "0.86"),
            ("solidity", "0.84", "0.89"), ("PolyT wall step", "-0.004", "+0.004"), ("DAPI wall step", "0.004", "0.013"),
            ("PolyT texture (cv)", "0.10", "0.13")]
    ax2.text(0, 1.02, "Medium cells: median traits", fontsize=14, color=INK, weight="bold", transform=ax2.transAxes)
    for k, (a, b, c) in enumerate(rows):
        y = 0.90 - k * 0.11
        w = "bold" if k == 0 else None
        ax2.text(0.0, y, a, fontsize=12, color=INK2, weight=w, transform=ax2.transAxes)
        ax2.text(0.62, y, b, fontsize=12, color=INK, weight=w, transform=ax2.transAxes, ha="right")
        ax2.text(0.92, y, c, fontsize=12, color=INK, weight=w, transform=ax2.transAxes, ha="right")
    ax2.text(0, 0.05, "Missed cells are smaller, more elongated and less convex,\nwith almost no visible wall: the same picture as on VAL.",
             fontsize=11.5, color=INK2, transform=ax2.transAxes)
    foot(fig, "Matching at IoU 0.5 (Hungarian). merged = the covering prediction also covers another cell; missed = nothing covers >= 50%.")
    save(fig, out, "09_failure_analysis.png")


def ms_pooled(tag, samples=(1, 2), mode="v3_ms_tta_clahe"):
    """Pooled strict-evalkit AP@0.5 of an infer_ms.py variant, or None while samples are missing."""
    import evalkit
    rows = []
    for n in samples:
        f = Path(f"runs_ms/{tag}/rows_callus_{n}.jsonl")
        if not f.exists():
            return None
        rows += [r for r in map(json.loads, open(f)) if r["mode"] == mode]
    return evalkit.pooled(rows)["all_AP50"] if rows else None


TEAM = [  # quoted from the team's strict-evalkit table (VAL callus 1 + 2), 2026-10-25 ~01:30; training data per branch notes
    ("Adit v3 (synthetic pretrain -> real)", "Cellpose-DINO", "5: callus 9, 3, 4, 6, 10", "4 scales + TTA + CLAHE", "0.493", "1"),
    ("combo_harsha3_tta", "team", "see harsha branch", "+ TTA", "0.468", "-"),
    ("team ensemble", "team", "-", "ensemble", "0.466", "-"),
    ("Adit pre-v1 (real only)", "Cellpose-DINO", "5: callus 9, 3, 4, 6, 10", "3 scales + TTA", "0.459", "1"),
    ("Harsha", "team", "see harsha branch", "-", "0.455", "-"),
    ("Pratham (earlier, team-scored)", "Cellpose-SAM", "3: callus 9, 3, 4", "-", "0.448", "1"),
    ("samarth_v2", "team", "see samarth branch", "-", "0.435", "-"),
    ("stock Cellpose-SAM", "Cellpose-SAM", "0", "3x", "0.150", "-"),
]


def f11_team_table(plt, out):
    r200 = msd(vals("fr_real_e200_s{s}", mode="ms_2_3"))
    r100 = msd(vals("fr_real_e100_s{s}", mode="two_pass_3_6"))
    ms200, ms100 = ms_pooled("fr_real_e200_s1"), ms_pooled("fr_real_e100_s2")
    ours = [("OURS real-only 200 ep", "Cellpose-SAM", "3: callus 9, 3, 4", "2x + 3x merge", f"{r200[0]:.3f} ± {r200[1]:.3f}", "3"),
            ("OURS 200 ep + Adit's inference", "Cellpose-SAM", "3: callus 9, 3, 4", "4 scales + TTA + CLAHE",
             f"{ms200:.3f}" if ms200 else "running", "1 ckpt"),
            ("OURS 100 ep (final rule)", "Cellpose-SAM", "3: callus 9, 3, 4", "team two-pass",
             f"{r100[0]:.3f} ± {r100[1]:.3f}", "3"),
            ("OURS 100 ep + Adit's inference", "Cellpose-SAM", "3: callus 9, 3, 4", "4 scales + TTA + CLAHE",
             f"{ms100:.3f}" if ms100 else "running", "1 ckpt")]
    rows = TEAM[:4] + ours[:2] + TEAM[4:5] + ours[2:] + TEAM[5:]
    rows.sort(key=lambda r: -(float(r[4].split()[0]) if r[4][0].isdigit() else 0.0))
    fig = slide(plt, "Team comparison on the common unseen set: VAL callus 1 + 2",
                "Strict team evalkit. Callus 6 and 10 are excluded here: Adit's models trained on them.")
    ax = fig.add_axes([0.04, 0.10, 0.92, 0.76])
    ax.axis("off")
    head = ["Model", "Backbone", "Labelled specimens", "Inference", "AP@0.5", "Seeds"]
    t = ax.table(cellText=[list(r) for r in rows], colLabels=head, loc="upper center", cellLoc="left", colLoc="left",
                 colWidths=[0.28, 0.13, 0.17, 0.20, 0.14, 0.07])
    t.auto_set_font_size(False)
    t.set_fontsize(11.5)
    t.scale(1, 2.05)
    for (r, c), cell in t.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_facecolor(SURF)
        if r == 0:
            cell.set_text_props(weight="bold", color=INK)
        elif rows[r - 1][0].startswith("OURS"):
            cell.set_text_props(color=BLUE, weight="bold" if c in (0, 4) else None)
        else:
            cell.set_text_props(color=INK2)
    foot(fig, "Not like-for-like: Adit's models use a different backbone (DINO), 5 labelled specimens (ours 3) and inference rules\n"
              "tuned on VAL 1 + 2. His synthetic pretraining adds +0.006 (one seed): not a confirmed gain. Team rows quoted from the team table.")
    save(fig, out, "11_team_comparison_val12.png")


def f12_contributions(plt, out):
    fig = slide(plt, "What our work adds, and what the evidence says",
                "Scientific conclusions (strict team evalkit; 3 paired seeds; matched compute; TEST untouched)")
    left = [("Strict, leak-proof evaluation", "frozen split + code guard; team evalkit; TEST never scored; 2 eval kits"),
            ("Controlled experiments", "3 paired seeds, matched step budgets, decision rules fixed before results"),
            ("Measured synthetic realism", "TRAIN-only statistics + fixed reference model; distance to real 3.9 -> 0.7"),
            ("Annotation-efficiency curve", "1 / 2 / 3 labelled specimens, synthetic calibrated per subset"),
            ("Failure analysis", "LOSO on TRAIN: small cells merged/missed; faint, elongated walls"),
            ("Visual evidence", "real vs old vs new renderer on the same masks; VAL prediction overlays")]
    right = ["Fine-tuning Cellpose-SAM on 3 labelled specimens triples stock (0.15 -> 0.458 on VAL 1 + 2).",
             "Synthetic data, even when measurably more realistic, does not improve real-tissue segmentation beyond "
             "seed noise at 10 %, 25 %, hard-case or failure-targeted doses.",
             "Synthetic data does not replace a labelled specimen: one specimen + synthetic stays below two specimens.",
             "Team-wide, the large gains come from labelled data, backbone and inference engineering; synthetic "
             "pretraining adds at most a few thousandths (Adit +0.006, one seed).",
             "Remaining errors are small and faint-walled cells: the next lever is labels or targeted annotation, "
             "not more synthetic volume."]
    fig.text(0.04, 0.83, "Our contributions", fontsize=17, color=BLUE, weight="bold")
    for k, (a, b) in enumerate(left):
        y = 0.76 - k * 0.11
        fig.text(0.04, y, a, fontsize=13.5, color=INK, weight="bold")
        fig.text(0.04, y - 0.035, b, fontsize=11.5, color=INK2)
    import textwrap
    fig.text(0.50, 0.83, "Conclusions", fontsize=17, color=ORANGE, weight="bold")
    y = 0.77
    for b in right:
        txt = textwrap.fill(b, 62)
        fig.text(0.50, y, "•  " + txt.replace("\n", "\n    "), fontsize=12.5, color=INK2, va="top")
        y -= 0.04 * (txt.count("\n") + 1) + 0.04
    save(fig, out, "12_contributions_conclusions.png")


def f10_summary(plt, out):
    r100 = msd(vals("fr_real_e100_s{s}", mode="ms_2_3"))
    r200 = msd(vals("fr_real_e200_s{s}", mode="ms_2_3"))
    d10 = msd(diffs("sp_cal10_c934_s{s}", "fr_real_e100_s{s}"))
    fig = slide(plt, "What we found", "Strict team evalkit, VAL callus 1 + 2 unless noted; TEST never touched")
    pts = [
        ("Fine-tuning works", f"Stock Cellpose-SAM 0.15-0.19  ->  real-only {r200[0]:.3f} ± {r200[1]:.3f} (200 ep, ds2 + ds3), "
                              f"{r100[0]:.3f} at 100 ep, with 3 labelled specimens and a Cellpose-SAM backbone"),
        ("Synthetic realism", "Calibrated renderer cuts the distance to real images 3.9 -> 0.7 and stock-Cellpose AP on fakes "
                              "0.68 -> 0.42 (real tissue: 0.17)"),
        ("Synthetic training", f"No mix beats real-only beyond noise: 10% synthetic {d10[0]:+.3f} ± {d10[1]:.3f} over 3 seeds "
                               "(seed 0 alone looked +0.018); 25%, hard-case, failure-targeted all <= 0"),
        ("Annotation savings", "One specimen + synthetic stays below two real specimens; synthetic cannot replace a labelled "
                               "specimen in our data"),
        ("Extra real tissue", "IM / SAM crops at the same 25% dose: within noise (IM + SAM seeds pending); nodule masks unusable"),
        ("Rigor", "Frozen split + code guard, matched step budgets, 3 paired seeds, rules fixed before results, two eval kits"),
    ]
    for k, (a, b) in enumerate(pts):
        y = 0.80 - k * 0.12
        fig.text(0.05, y, a, fontsize=16, color=BLUE if k == 0 else ORANGE if k in (1, 2, 3) else AQUA if k == 4 else INK,
                 weight="bold", va="top")
        import textwrap
        fig.text(0.27, y, textwrap.fill(b, 95), fontsize=13.5, color=INK2, va="top")
    save(fig, out, "10_summary.png")


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument("--out", default="figs/sprint/presentation")
    a = ap_.parse_args()
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in (f01_task, f02_baseline, f03_length_and_inference, f05_realism, f06_forest, f07_efficiency,
              f08_one_specimen, f09_failures, f10_summary, f11_team_table, f12_contributions, f04_renderer):
        try:
            f(plt, out)
        except Exception as e:      # one broken figure must not stop the rest
            print(f"FAILED {f.__name__}: {e!r}", flush=True)
        plt.close("all")


if __name__ == "__main__":
    main()
