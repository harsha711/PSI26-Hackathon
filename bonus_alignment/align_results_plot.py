"""Bonus track: slide charts from the evaluation JSON only (no images, so the output is safe to share).

Inputs (copied from hack09 / awsbig): DATA/{sample}_qc_landmarks.json, DATA/{sample}_qc_landmarks2.json,
DATA/perturb_summary.json. Writes OUT/landmark_errors.png and OUT/robustness.png.

Usage: python align_results_plot.py DATA OUT
"""
import sys, os, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

STAGES = [("none", "Raw slices", "#9a9a9a"), ("centre", "Centred only", "#c9a46a"), ("rigid_qc", "Our alignment", "#3fa673")]


def main():
    data, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})

    # ---- landmark error per stage, four groups
    groups = [("align-1", "qc_landmarks", "align-1\nmiddle"), ("align-2", "qc_landmarks", "align-2\nmiddle"),
              ("align-1", "qc_landmarks2", "align-1\nfragmented tips"), ("align-2", "qc_landmarks2", "align-2\nfragmented tips")]
    fig, ax = plt.subplots(figsize=(10, 5.2))
    w = 0.26
    cd = None
    for gi, (s, t, lab) in enumerate(groups):
        m = json.load(open(f"{data}/{s}_{t}.json"))
        cd = m["cell_diameter_um"]
        L = m["landmarks"]["stages"]
        for si, (st, name, col) in enumerate(STAGES):
            v = L[st]["median_um"]
            x = gi + (si - 1) * w
            ax.bar(x, v, w * 0.92, color=col, label=name if gi == 0 else None)
            ax.text(x, v + 3, f"{v:.0f}", ha="center", va="bottom", fontsize=10)
        n = L["rigid_qc"]["n"]
        ax.text(gi, -18, f"n = {n} points", ha="center", fontsize=9, color="#666")
    ax.axhspan(0, cd, color="#3fa673", alpha=0.08)
    ax.text(-0.48, cd + 2, "one cell (~9 um)", fontsize=9, color="#2c7a54", va="bottom", ha="left")
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylabel("distance between matched landmarks (um, median)")
    ax.set_ylim(-25, 210)
    ax.set_title("Blinded landmark test: how far apart are the same structures in neighbouring slices?")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{out}/landmark_errors.png", dpi=160)
    plt.close(fig)

    # ---- robustness (scramble test)
    ps = json.load(open(f"{data}/perturb_summary.json"))
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    rows = [("Recovered to\nwithin 1 cell", "recovered", "n", "recovered_ci"),
            ("Flip detected\n(flipped slices)", "mirror_hit", "n_mirror", "sens_ci"),
            ("No false flip\n(normal slices)", "normal_ok", "n_normal", "spec_ci")]
    for si, (s, col) in enumerate([("align-1", "#3fa673"), ("align-2", "#6aa0d8")]):
        v = ps[s]
        for ri, (lab, k, nk, ci) in enumerate(rows):
            p = v[k] / v[nk]
            y = ri + (si - 0.5) * 0.36
            ax.barh(y, p, 0.32, color=col, label=s if ri == 0 else None)
            lo, hi = v[ci]
            ax.plot([lo, hi], [y, y], color="#333", lw=1.2)
            ax.text(1.04, y, f"{v[k]}/{v[nk]}", va="center", fontsize=10)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1.15)
    ax.set_xlabel("share of scrambled test pairs (95% interval)")
    ax.set_title("Scramble test: real slice pairs moved by known amounts", loc="left")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2)
    fig.tight_layout()
    fig.savefig(f"{out}/robustness.png", dpi=160)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    main()
