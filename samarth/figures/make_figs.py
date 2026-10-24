"""Presentation figures for PSI26.  Re-run after new results:  .venv/bin/python figures/make_figs.py

All numbers live in NUMBERS below, copied from research/RESULTS.md (E01, E04, E06, E11).
Update that dict when new runs land; nothing else needs to change.
Scores: VAL callus 1+2 pooled, team strict AP@0.5 = TP / (TP + FP + FN), PolyT at 3x.

fig_background.png needs the real DEV sample callus_9 in data/ (12k x 12k TIFFs). The crops it
uses are cached in figures/.cache_background.npz so later runs skip the slow load.
Only DEV samples (9, 3, 4) may be used here, never TEST (5, 7, 8, 11).
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch, Rectangle

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

# ----------------------------------------------------------------------------------------------
# ALL NUMBERS (from research/RESULTS.md). Edit here only.
# ----------------------------------------------------------------------------------------------
NUMBERS = {
    "noise": 0.02,                       # E11: differences under ~0.02 AP are run-to-run noise
    "team_real_only": (0.371, 0.388),    # E04: Adit, real-only, 3 seeds (min, max)
    # E06 + E11: model comparison, AP@0.5 on VAL
    "models": {
        # key: (label, AP@0.5, kind)   kind in {"stock", "synth", "mix", "real"}
        "stock":    ("Stock Cellpose-SAM (no training)",            0.150, "stock"),
        "ft_synth": ("Synthetic only: hand-built painter",          0.168, "synth"),
        "ft_d2":    ("Synthetic only: learned painter",             0.277, "synth"),
        "ft_mix":   ("Synthetic (hand-built) + real",               0.302, "mix"),
        "ft_d2mix": ("Synthetic (learned) + real",                  0.321, "mix"),
        "ft_real":  ("Real only, old recipe",                       0.341, "real"),
        "r3_tiles": ("Real only, recipe v2 (team crops)",           0.401, "real"),
    },
    # E11 job 6, the recipe 2x2: (tiles, optimizer, AP@0.5, cells drawn outside the annotation)
    "recipe": {
        "ft_real":  ("ours", "ours", 0.341, 415),
        "r4_train": ("ours", "team", 0.359, 325),
        "r2_team":  ("team", "team", 0.376, 21),
        "r3_tiles": ("team", "ours", 0.401, 100),
    },
    # E11 lowdata (old recipe): annotation fraction (%) -> AP@0.5
    "lowdata": {
        "fractions": [10, 25, 100],
        "real": [0.336, 0.354, 0.341],     # low10_real, low25_real, ft_real
        "mix":  [0.306, 0.304, 0.302],     # low10_mix, low25_mix, ft_mix
    },
    # E11 ablations (mix mode, old recipe): one hand-built layer switched off
    "ablation_full": 0.302,
    "ablation": {
        "no_nuclei":     ("No nuclei",              0.293),
        "no_wild":       ("No wild randomization",  0.306),
        "no_clutter":    ("No clutter / debris",    0.312),
        "no_rim":        ("No bright cell rims",    0.320),
        "no_brightness": ("No brightness variation", 0.320),
        "no_optics":     ("No blur / optics",       0.327),
    },
    # E06 / E11: recall by cell size for ft_real
    "multiscale": {
        "bins": ["Small", "Medium", "Large"],
        "plain_3x": [0.15, 0.46, 0.71],
        "merge_236": [0.22, 0.53, 0.90],
        "ap_plain": 0.341, "ap_merge": 0.347,
    },
}

# ----------------------------------------------------------------------------------------------
# Style: real = blue family, synthetic = orange family, synthetic+real = violet, stock = grey.
# (Palette checked with the dataviz validator; every bar carries a direct value label.)
# ----------------------------------------------------------------------------------------------
C = {
    "stock": "#898781",
    "synth_light": "#ee8a5c", "synth": "#c44e1c",
    "mix_light": "#9085e9", "mix": "#5a48c8",
    "real_light": "#5598e7", "real": "#1c5cab",
    "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "grid": "#e1e0d9", "axis": "#c3c2b7", "surface": "#fcfcfb",
    "noise": "#d9d7cf", "team": "#1baf7a",
}
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 17, "axes.titlesize": 21, "axes.labelsize": 18,
    "xtick.labelsize": 16, "ytick.labelsize": 17, "legend.fontsize": 15,
    "axes.edgecolor": C["axis"], "axes.linewidth": 1.0,
    "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink"],
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.facecolor": C["surface"], "axes.facecolor": C["surface"],
    "savefig.facecolor": C["surface"], "legend.frameon": False,
})
DPI = 200
SUB = "VAL callus 1 + 2, strict AP@0.5 = TP / (TP + FP + FN)"


def kind_color(kind, strong=True):
    return {"stock": C["stock"], "synth": C["synth"] if strong else C["synth_light"],
            "mix": C["mix"] if strong else C["mix_light"],
            "real": C["real"] if strong else C["real_light"]}[kind]


def title(fig, main, sub=SUB, y=0.975):
    fig.text(0.02, y, main, fontsize=22, fontweight="bold", color=C["ink"], ha="left", va="top")
    if sub:
        fig.text(0.02, y - 0.075, sub, fontsize=15, color=C["ink2"], ha="left", va="top")


def xgrid(ax):
    ax.xaxis.grid(True, color=C["grid"], lw=1)
    ax.set_axisbelow(True)


def save(fig, name):
    p = OUT / name
    fig.savefig(p, dpi=DPI)
    plt.close(fig)
    print("wrote", p.relative_to(ROOT))


# ----------------------------------------------------------------------------------------------
def fig_models():
    m = NUMBERS["models"]
    order = ["stock", "ft_synth", "ft_d2", "ft_mix", "ft_d2mix", "ft_real", "r3_tiles"]
    shade = {"ft_synth": False, "ft_d2": True, "ft_mix": False, "ft_d2mix": True,
             "ft_real": False, "r3_tiles": True, "stock": True}
    nz = NUMBERS["noise"]
    lo, hi = NUMBERS["team_real_only"]
    fig, ax = plt.subplots(figsize=(13, 7.2))
    fig.subplots_adjust(left=0.37, right=0.97, top=0.74, bottom=0.12)
    y = np.arange(len(order))[::-1]
    ax.axvspan(lo, hi, color=C["team"], alpha=0.16, lw=0, zorder=0)
    for yi, k in zip(y, order):
        lab, ap, kind = m[k]
        ax.barh(yi, ap, height=0.62, color=kind_color(kind, shade[k]), zorder=2)
        # run-to-run noise whisker at the bar tip
        ax.plot([ap - nz, ap + nz], [yi, yi], color=C["ink2"], lw=1.6, zorder=3,
                solid_capstyle="butt")
        for xx in (ap - nz, ap + nz):
            ax.plot([xx, xx], [yi - 0.13, yi + 0.13], color=C["ink2"], lw=1.6, zorder=3)
        ax.text(ap + nz + 0.006, yi, f"{ap:.3f}", va="center", ha="left", fontsize=17,
                color=C["ink"], fontweight="bold" if k == "r3_tiles" else "normal")
    ax.set_yticks(y, [m[k][0] for k in order])
    ax.set_xlim(0, 0.46)
    ax.set_ylim(-0.6, len(order) - 0.4)
    ax.set_xlabel("AP@0.5 on real validation images (higher is better)")
    xgrid(ax)
    ax.tick_params(axis="y", length=0)
    ax.text((lo + hi) / 2, len(order) - 0.45, "Team real-only\n(3 seeds)", ha="center", va="bottom",
            fontsize=14, color=C["ink2"])
    handles = [Patch(color=C["stock"], label="Stock"),
               Patch(color=C["synth"], label="Synthetic only"),
               Patch(color=C["mix"], label="Synthetic + real"),
               Patch(color=C["real"], label="Real only"),
               plt.Line2D([], [], color=C["ink2"], lw=1.6, marker="|", markersize=10,
                          label="±0.02 = run-to-run noise")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.015, 0.865), ncol=5,
               fontsize=14, handlelength=1.4, columnspacing=1.4)
    title(fig, "Fine-tuning helps; the learned painter is the best synthetic-only model")
    save(fig, "fig_models.png")


# ----------------------------------------------------------------------------------------------
def fig_recipe():
    r = NUMBERS["recipe"]
    order = ["ft_real", "r4_train", "r2_team", "r3_tiles"]
    labels = {"ft_real": "Our tiles + our optimizer",
              "r4_train": "Our tiles + team optimizer",
              "r2_team": "Team crops + team optimizer",
              "r3_tiles": "Team crops + our optimizer"}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(15, 6.6), sharey=True,
                                 gridspec_kw={"width_ratios": [1, 1], "wspace": 0.08})
    fig.subplots_adjust(left=0.25, right=0.97, top=0.76, bottom=0.22)
    y = np.arange(len(order))[::-1]
    for yi, k in zip(y, order):
        tiles, opt, ap, outside = r[k]
        col = C["real"] if tiles == "team" else C["real_light"]
        a1.barh(yi, ap, height=0.6, color=col, zorder=2)
        a1.text(ap + 0.006, yi, f"{ap:.3f}", va="center", fontsize=17, color=C["ink"],
                fontweight="bold" if k == "r3_tiles" else "normal")
        a2.barh(yi, outside, height=0.6, color=col, zorder=2)
        a2.text(outside + 8, yi, f"{outside}", va="center", fontsize=17, color=C["ink"])
    a1.set_yticks(y, [labels[k] for k in order])
    a1.tick_params(axis="y", length=0)
    a1.set_xlim(0, 0.47)
    a1.set_xlabel("AP@0.5 (higher is better)")
    a1.set_title("Score", loc="left", fontsize=19, color=C["ink"], pad=10)
    a2.set_xlim(0, 490)
    a2.set_xlabel("Cells drawn on empty background (lower is better)")
    a2.set_title("False alarms off the tissue", loc="left", fontsize=19, color=C["ink"], pad=10)
    a2.tick_params(axis="y", length=0)
    for a in (a1, a2):
        xgrid(a)
        a.set_ylim(-0.6, len(order) - 0.4)
    handles = [Patch(color=C["real_light"], label="Tiles almost fully covered by cells (no background)"),
               Patch(color=C["real"], label="Bigger crops that include empty slide / debris")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(0.25, 0.0), ncol=2, fontsize=14,
               handlelength=1.4)
    title(fig, "Showing the model empty background removes most false alarms",
          "Real-only training, same data (DEV 9, 3, 4); " + SUB)
    save(fig, "fig_recipe.png")


# ----------------------------------------------------------------------------------------------
def fig_lowdata():
    d = NUMBERS["lowdata"]
    nz = NUMBERS["noise"]
    x = np.arange(len(d["fractions"]))
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(left=0.11, right=0.80, top=0.79, bottom=0.14)
    full = d["real"][-1]
    ax.axhspan(full - nz, full + nz, color=C["noise"], alpha=0.55, lw=0, zorder=0)
    ax.text(1.5, full - nz + 0.002, "±0.02 noise band around real-only with all annotation",
            fontsize=13, color=C["ink2"], va="bottom", ha="center")
    for key, col, lab in (("real", C["real"], "Real only"), ("mix", C["mix"], "Real + synthetic")):
        ax.plot(x, d[key], color=col, lw=2.5, marker="o", markersize=11, zorder=3,
                markeredgecolor=C["surface"], markeredgewidth=2)
        ax.text(x[-1] + 0.1, d[key][-1], f"{lab}", va="center", fontsize=16, color=C["ink"])
        for xi, v in zip(x, d[key]):
            ax.text(xi, v + (0.007 if key == "real" else -0.007), f"{v:.3f}", ha="center",
                    va="bottom" if key == "real" else "top", fontsize=14, color=C["ink2"])
    ax.set_xticks(x, [f"{f} %" for f in d["fractions"]])
    ax.set_xlim(-0.3, len(x) - 0.7)
    ax.set_ylim(0.26, 0.39)
    ax.set_xlabel("Share of the real annotation used for training")
    ax.set_ylabel("AP@0.5")
    ax.yaxis.grid(True, color=C["grid"], lw=1)
    ax.set_axisbelow(True)
    handles = [plt.Line2D([], [], color=C["real"], lw=2.5, marker="o", markersize=9, label="Real only"),
               plt.Line2D([], [], color=C["mix"], lw=2.5, marker="o", markersize=9,
                          label="Real + synthetic")]
    ax.legend(handles=handles, loc="lower left", fontsize=14)
    title(fig, "10 % of the annotation is about as good as all of it (old recipe)",
          "Adding synthetic tiles did not help at any amount; " + SUB)
    save(fig, "fig_lowdata.png")


# ----------------------------------------------------------------------------------------------
def fig_ablation():
    full = NUMBERS["ablation_full"]
    nz = NUMBERS["noise"]
    ab = NUMBERS["ablation"]
    keys = sorted(ab, key=lambda k: ab[k][1])
    fig, ax = plt.subplots(figsize=(12, 6.8))
    fig.subplots_adjust(left=0.33, right=0.95, top=0.79, bottom=0.14)
    y = np.arange(len(keys))[::-1]
    ax.axvspan(full - nz, full + nz, color=C["noise"], alpha=0.55, lw=0, zorder=0)
    ax.axvline(full, color=C["ink2"], lw=1.6, zorder=1)
    ax.text(full, len(keys) - 0.3, f"All layers on: {full:.3f}", ha="center", va="bottom",
            fontsize=15, color=C["ink"],
            bbox=dict(boxstyle="round,pad=0.25", fc=C["surface"], ec="none"))
    for yi, k in zip(y, keys):
        lab, v = ab[k]
        ax.plot([full, v], [yi, yi], color=C["axis"], lw=2, zorder=2)
        ax.plot(v, yi, "o", color=C["mix"], markersize=13, markeredgecolor=C["surface"],
                markeredgewidth=2, zorder=3)
        ax.text(v + (0.003 if v >= full else -0.003), yi + 0.28, f"{v:.3f}",
                ha="left" if v >= full else "right", va="center", fontsize=14, color=C["ink2"])
    ax.set_yticks(y, [ab[k][0] for k in keys])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(full - 0.045, full + 0.045)
    ax.set_ylim(-0.6, len(keys) + 0.15)
    ax.set_xlabel("AP@0.5 with that one layer switched off")
    xgrid(ax)
    ax.text(full - nz + 0.001, -0.5, "±0.02 noise", fontsize=13, color=C["ink2"], va="bottom")
    title(fig, "No single hand-built layer measurably helps",
          "Removing any one layer never hurts beyond noise. Synthetic (hand-built) + real, old recipe; VAL callus 1 + 2")
    save(fig, "fig_ablation.png")


# ----------------------------------------------------------------------------------------------
def fig_multiscale():
    d = NUMBERS["multiscale"]
    x = np.arange(len(d["bins"]))
    w = 0.36
    fig, ax = plt.subplots(figsize=(11.5, 6.8))
    fig.subplots_adjust(left=0.10, right=0.97, top=0.79, bottom=0.12)
    for off, key, col, lab in ((-w / 2 - 0.01, "plain_3x", C["real_light"], "One scale (3×)"),
                               (w / 2 + 0.01, "merge_236", C["real"], "Merged 2× + 3× + 6×")):
        ax.bar(x + off, d[key], width=w, color=col, zorder=2, label=lab)
        for xi, v in zip(x, d[key]):
            ax.text(xi + off, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=16,
                    color=C["ink"])
    ax.set_xticks(x, [f"{b} cells" for b in d["bins"]])
    ax.tick_params(axis="x", length=0, labelsize=17)
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Recall (share of real cells found)")
    ax.yaxis.grid(True, color=C["grid"], lw=1)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=15)
    title(fig, "Looking at several zoom levels finds more small and large cells",
          f"Real-only model (old recipe). AP@0.5 {d['ap_plain']:.3f} to {d['ap_merge']:.3f} "
          "(small gain: merged outlines are less precise)")
    save(fig, "fig_multiscale.png")


# ----------------------------------------------------------------------------------------------
def background_crops(cache=OUT / ".cache_background_v2.npz", sample=9, f=3):
    """Pick (a) a 256-px tile that passes the old rule and (b) a 512-px team crop that contains
    empty slide, from DEV sample callus_9 at working scale f=3 (same steps as cp.real_tiles).
    Raw (un-normalized) PolyT crops are cached; display contrast is applied in show()."""
    assert sample in (9, 3, 4), "DEV samples only"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    os.environ.setdefault("PSI_DATA", str(ROOT / "data"))
    sys.path.insert(0, str(ROOT))
    from psi import io
    dapi, polyt, mask = io.load_sample("callus", sample)
    del dapi
    P, M = io.down_image(polyt, f), io.down_mask(mask, f)
    del polyt, mask
    H, W = M.shape

    def windows(size, stride, min_fg, min_cells):
        out = []
        for y in range(0, H - size + 1, stride):
            for x in range(0, W - size + 1, stride):
                mm = M[y:y + size, x:x + size]
                fg = (mm > 0).mean()
                nc = len(np.unique(mm)) - 1
                if fg >= min_fg and nc >= min_cells:
                    out.append((fg, nc, y, x))
        return out
    old = windows(256, 192, 0.9, 5)     # old rule: 256 px, stride 192, >= 90 % annotated, >= 5 cells
    team = windows(512, 512, 0.2, 3)    # team rule: 512 px, stride 512, >= 20 % annotated, >= 3 cells
    # team crop: 30-70 % annotated (cells AND empty slide both visible), most cells among those
    mid = [t for t in team if 0.3 <= t[0] <= 0.7] or team
    _, _, ty, tx = max(mid, key=lambda t: t[1])
    # old tile: a typical passing tile (median cell count)
    old.sort(key=lambda t: t[1])
    _, _, oy, ox = old[len(old) // 2]
    k = 8  # overview at 1/8 of working scale
    ov = P[:H // k * k, :W // k * k].reshape(H // k, k, W // k, k).mean((1, 3))
    ovm = (M[::k, ::k] > 0)[:ov.shape[0], :ov.shape[1]]
    out = dict(old_img=P[oy:oy + 256, ox:ox + 256], old_mask=M[oy:oy + 256, ox:ox + 256],
               team_img=P[ty:ty + 512, tx:tx + 512], team_mask=M[ty:ty + 512, tx:tx + 512],
               ov=ov, ovm=ovm, old_yx=np.array([oy, ox]), team_yx=np.array([ty, tx]),
               k=np.array(k), n_old=np.array(len(old)), n_team=np.array(len(team)))
    np.savez_compressed(cache, **out)
    return out


WASH = np.array([0.93, 0.54, 0.36])   # orange wash = not annotated (no cells)
EDGE = np.array([0.25, 0.85, 1.0])    # cyan = annotated cell outline


def show(img, lo=1, hi=99.7, gamma=0.6):
    """Display contrast only: per-image percentile stretch + gamma to lift dim cytoplasm."""
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-9), 0, 1) ** gamma


def overlay(img, mask, edges=True):
    """Grey PolyT image, cyan cell outlines, orange wash on the unannotated area."""
    from skimage.segmentation import find_boundaries
    rgb = np.repeat(show(img)[..., None], 3, -1)
    bg = mask == 0
    rgb[bg] = 0.6 * rgb[bg] + 0.4 * WASH
    if edges:
        rgb[find_boundaries(mask, mode="inner")] = EDGE
    return rgb


def fig_background():
    try:
        d = background_crops()
    except Exception as e:  # missing data or out of memory: skip, keep the other figures
        print("skipped fig_background.png:", e)
        return
    fig = plt.figure(figsize=(16, 7.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1], left=0.02, right=0.98, top=0.78,
                          bottom=0.13, wspace=0.08)
    k = int(d["k"])
    a0 = fig.add_subplot(gs[0])
    a0.imshow(overlay(d["ov"], d["ovm"].astype(int), edges=False), interpolation="lanczos")
    for (yy, xx), s, col in ((d["old_yx"], 256, "#3fd0ff"), (d["team_yx"], 512, "#ffd400")):
        a0.add_patch(Rectangle((xx / k, yy / k), s / k, s / k, fill=False, ec=col, lw=2.5))
    a0.set_title("Whole sample (callus 9, DEV)", fontsize=18, color=C["ink"], loc="left")
    fg_old = (d["old_mask"] > 0).mean()
    fg_team = (d["team_mask"] > 0).mean()
    a1 = fig.add_subplot(gs[1])
    a1.imshow(overlay(d["old_img"], d["old_mask"]), interpolation="nearest")
    a1.set_title("Old rule: 256-px tile", fontsize=18, color=C["ink"], loc="left")
    a1.text(0.0, -0.04, f"{fg_old:.0%} annotated: only cells,\nno empty background",
            transform=a1.transAxes, fontsize=15, color=C["ink2"], va="top")
    a2 = fig.add_subplot(gs[2])
    a2.imshow(overlay(d["team_img"], d["team_mask"]), interpolation="lanczos")
    a2.set_title("Team rule: 512-px crop", fontsize=18, color=C["ink"], loc="left")
    a2.text(0.0, -0.04, f"{fg_team:.0%} annotated: cells plus\nempty slide and debris",
            transform=a2.transAxes, fontsize=15, color=C["ink2"], va="top")
    for a, col in ((a0, None), (a1, "#3fd0ff"), (a2, "#ffd400")):
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(col is not None)
            if col:
                s.set_edgecolor(col); s.set_linewidth(3)
    handles = [Patch(color=EDGE, label="Annotated cell outline"),
               Patch(color=0.6 * 0.35 + 0.4 * WASH, label="Not annotated (no cells)")]
    a0.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, -0.01), fontsize=14,
              handlelength=1.2)
    title(fig, "Why the old tiles caused false alarms: they never showed empty background",
          "PolyT channel at working scale (1/3), contrast stretched for display. The model learns "
          "\"no cell here\" only from crops like the right one.")
    save(fig, "fig_background.png")


if __name__ == "__main__":
    fig_models()
    fig_recipe()
    fig_lowdata()
    fig_ablation()
    fig_multiscale()
    fig_background()
