"""Story charts for the judges (number-only, no real images).

Every number is hard-coded with its source so a reader can check it:
E-numbers are entries in evaluation/EXPERIMENT_LOG.md (the shared scorer's record);
"chronology log" is the run-by-run VAL table in NOTES.md on branch `harsha`, whose
scorer gives stock exactly 0.150 on VAL, the same as the shared ruler.

Run: python figures/make_story_figs.py   (writes figures/story_*.png)
"""
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path(__file__).parent
STOCK, REAL, OURS, OTHER = "#9a9893", "#eb6834", "#2a78d6", "#a9c6ec"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": GRID,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def title(ax, head, sub):
    ax.set_title(head, loc="left", fontsize=18, fontweight="bold", color=INK, pad=34)
    ax.text(0, 1.03, sub, transform=ax.transAxes, fontsize=12, color=INK2, va="bottom")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / f"story_{name}.png", dpi=200)
    plt.close(fig)


def bar_labels(ax, bars, fmt, horizontal=False):
    for b in bars:
        if horizontal:
            v = b.get_width()
            ax.text(v + 0.006, b.get_y() + b.get_height() / 2, fmt(v), va="center", color=INK, fontsize=12)
        else:
            v = b.get_height()
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, fmt(v), ha="center", color=INK, fontsize=11)


# 1. Why stock fails: no single zoom finds every cell size (VAL callus 1+2, recall at IoU 0.5).
# Stock 3x / 6x: chronology log table (ch. 0). Wallflower: E29 (stock -> adit_v3 0.24 / 0.58 / 0.94).
def fig_sizes():
    bins = ["small\n< 5k px²", "medium", "large (giant)\n≥ 100k px²"]
    series = [("stock, zoomed in (3×)", [2, 18, 45], STOCK),
              ("stock, zoomed out (6×)", [1, 11, 64], "#c9c7c1"),
              ("Wallflower (ours)", [24, 58, 94], OURS)]
    fig, ax = plt.subplots(figsize=(10, 5.6))
    w = 0.26
    for i, (lab, vals, c) in enumerate(series):
        bars = ax.bar([x + (i - 1) * w for x in range(3)], vals, w - 0.03, color=c, label=lab)
        bar_labels(ax, bars, lambda v: f"{v:.0f} %")
    ax.set_xticks(range(3), bins)
    ax.set_ylim(0, 105)
    ax.set_ylabel("cells found (%)")
    ax.legend(frameon=False, loc="upper left")
    title(ax, "Why stock Cellpose fails: no single zoom fits every cell",
          "Cell sizes span ~100×. Zooming in finds small cells, zooming out finds big ones. VAL callus 1+2.")
    save(fig, "1_why_stock_fails")


# 2. The weekend in one chart (VAL AP@0.5, chronology log table, ch. 0-5).
def fig_chronology():
    rows = [("stock Cellpose-SAM", 0.150, STOCK),
            ("synthetic only, no real labels", 0.236, OURS),
            ("real labels only (87 crops)", 0.402, REAL),
            ("synthetic + real mixed (best of 8)", 0.380, OTHER),
            ("calibrated synthetic first, then real", 0.438, OURS)]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    ys = range(len(rows))[::-1]
    bars = ax.barh(list(ys), [r[1] for r in rows], 0.62, color=[r[2] for r in rows])
    for b, r in zip(bars, rows):
        x = 0.41 if 0.37 < r[1] < 0.402 else r[1] + 0.006
        ax.text(x, b.get_y() + b.get_height() / 2, f"{r[1]:.3f}", va="center", color=INK, fontsize=12)
    ax.axvline(0.402, color=REAL, lw=1.5, ls="--")
    ax.text(0.41, 3, "bar to beat:\nreal only", color=REAL, fontsize=11, va="center")
    ax.set_yticks(list(ys), [r[0] for r in rows])
    ax.set_xlim(0, 0.52)
    ax.set_xlabel("AP@0.5 on VAL (higher is better)")
    ax.grid(axis="y", visible=False)
    title(ax, "Fake images helped only when they came first",
          "Mixing fake with real never beat real only. Fake first, then real did (+0.038).")
    save(fig, "2_chronology")


# 3. Calibration check: how hard stock Cellpose finds each image set (lower = harder; real is the target).
# Difficulty probe, chronology log 10:18 pm and 4:45 am: naive 0.53-0.71, v1 0.34-0.35, calibrated v3 0.12-0.19, real 0.155-0.164.
def fig_calibration():
    rows = [("naive renders", 0.53, 0.71, OTHER),
            ("first realistic renderer (v1)", 0.34, 0.35, OTHER),
            ("calibrated renderer (v3)", 0.12, 0.19, OURS),
            ("real images", 0.155, 0.164, REAL)]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.axvspan(0.155, 0.164, color=REAL, alpha=0.15, lw=0)
    for y, (lab, lo, hi, c) in zip(range(len(rows))[::-1], rows):
        ax.plot([lo, hi], [y, y], color=c, lw=8, solid_capstyle="round")
        ax.text(hi + 0.015, y, f"{lo:.2f}–{hi:.2f}" if hi - lo > 0.005 else f"{lo:.2f}", va="center", color=INK)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.set_xlim(0, 0.8)
    ax.set_ylim(-0.6, len(rows) - 0.4)
    ax.set_xlabel("stock Cellpose AP on that image set (closer to real = more realistic)")
    ax.grid(axis="y", visible=False)
    title(ax, "Calibrated renders are as hard as real images",
          "Kept only renders whose statistics match real (300 of 2,361). Stock Cellpose agrees.")
    save(fig, "3_calibration")


# 4. Where synthetic pays: scarce labels (VAL). E15/E17 real only; E22 3 % mean of 4 picks; E18 at 100 %.
def fig_labels():
    xs = ["0 %", "3 %", "11 %", "100 %"]
    real = [0.150, 0.284, 0.404, 0.401]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    ax.plot(range(4), real, color=REAL, lw=2, marker="o", ms=9, label="real labels only")
    ax.plot([1, 3], [0.314, 0.401], color=OURS, lw=0, marker="o", ms=11, label="synthetic first, then real")
    ax.annotate("+0.030\n4 of 4 picks", xy=(1, 0.314), xytext=(0.3, 0.36), color=OURS, fontsize=12,
                arrowprops=dict(arrowstyle="-", color=OURS))
    ax.annotate("no gain with all labels", xy=(3, 0.401), xytext=(2.15, 0.33), color=INK2, fontsize=12,
                arrowprops=dict(arrowstyle="-", color=INK2))
    for i, v in enumerate(real):
        ax.text(i, v + 0.015, f"{v:.3f}", ha="center", color=INK, fontsize=11)
    ax.set_xticks(range(4), xs)
    ax.set_xlabel("share of hand-labelled training crops")
    ax.set_ylabel("AP@0.5 on VAL")
    ax.set_ylim(0.1, 0.46)
    ax.legend(frameon=False, loc="lower right")
    title(ax, "Synthetic data pays when labels are scarce",
          "Labelling ~11 % already matches 100 %. Below that, fake-first adds +0.030 every time.")
    save(fig, "4_labels")


# 5. Final TEST, scored once (E31; shared ruler, callus 5, 7, 8, 11). VAL from E27/E23.
def fig_test():
    rows = [("Wallflower (adit_v3), synthetic → real", 0.493, 0.470),
            ("combo_ens_tta, DINO + SAM", 0.466, 0.466),
            ("adit_cpdino, real only", 0.459, 0.455),
            ("combo_harsha3_tta", 0.468, 0.451),
            ("pratham_fr_real, real only", 0.448, 0.449),
            ("combo_harsha3", 0.459, 0.444),
            ("harsha cal → real", 0.455, 0.442),
            ("samarth_v2, real only", 0.435, 0.409),
            ("stock Cellpose-SAM", 0.150, 0.173)]
    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    ys = list(range(len(rows)))[::-1]
    colors = [OURS] + [OTHER] * 7 + [STOCK]
    bars = ax.barh(ys, [r[2] for r in rows], 0.62, color=colors, label="TEST (scored once)")
    ax.scatter([r[1] for r in rows], ys, color=INK, s=28, zorder=3, label="VAL (where it was picked)")
    for b, r in zip(bars, rows):
        ax.text(max(r[1], r[2]) + 0.01, b.get_y() + b.get_height() / 2, f"{r[2]:.3f}", va="center", color=INK, fontsize=12)
    ax.set_yticks(ys, [r[0] for r in rows])
    ax.set_xlim(0, 0.78)
    ax.set_xlabel("AP@0.5 = TP / (TP + FP + FN), whole samples")
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, loc="lower right")
    title(ax, "TEST, scored once: 0.470 = 2.7× stock",
          "Picked and predicted (0.46–0.48) before we looked.")
    save(fig, "5_test")


# 6. What a biologist gets on TEST (E31 recall, E32 area / giant cells / RNA).
def fig_biology():
    cats = ["cells found", "cell area found", "giant-cell area found", "RNA in the right cell"]
    stock, ours = [21, 23, 23, 21], [58, 77, 89, 61]
    fig, ax = plt.subplots(figsize=(10, 5.4))
    w = 0.36
    b1 = ax.bar([x - w / 2 for x in range(4)], stock, w - 0.03, color=STOCK, label="stock Cellpose-SAM")
    b2 = ax.bar([x + w / 2 for x in range(4)], ours, w - 0.03, color=OURS, label="Wallflower (ours)")
    bar_labels(ax, list(b1) + list(b2), lambda v: f"{v:.0f} %")
    ax.set_xticks(range(4), cats)
    ax.set_ylim(0, 100)
    ax.set_ylabel("% on TEST")
    ax.legend(frameon=False, loc="upper left")
    title(ax, "What a biologist gets: 77 % of the tissue vs 23 %",
          "6 % of cells hold 56 % of the area; a zoomed-out pass finds them. TEST callus 5, 7, 8, 11.")
    save(fig, "6_biology")


if __name__ == "__main__":
    for f in (fig_sizes, fig_chronology, fig_calibration, fig_labels, fig_test, fig_biology):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("story_*.png")))
