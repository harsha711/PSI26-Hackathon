"""Aggregate test-split results into a markdown table and a bar chart (mean +/- per-sample points)."""
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = {
    "A_stock": "A stock Cellpose", "D_real_only": "D real only", "B_synth_only": "B synthetic only",
    "C_synth_plus_real": "C synthetic + real", "E_synth_prior": "E synthetic, uncalibrated",
    "F_naive": "F naive outlines", "G_abl_no_optics": "G no blur/noise", "H_abl_no_nuclei": "H no nuclei",
    "I_abl_no_artifacts": "I no artefacts", "J_abl_no_vacuoles": "J no vacuoles",
    "A_stock_tx": "A stock (+tx)", "K_synth_tx": "K synthetic (+tx)", "L_real_tx": "L real (+tx)",
}

d = pd.read_csv("results/test_results.csv").drop_duplicates(["tag", "sample", "channels"], keep="last")
d["set"] = d["organ"] + " " + d["channels"]
metrics = ["AP@0.5", "F1@0.5", "precision@0.5", "recall@0.5", "AP@0.75"]
tab = d.groupby(["set", "tag"])[metrics].mean().round(3)
tab["n"] = d.groupby(["set", "tag"]).size()
order = [t for t in LABELS if t in d.tag.unique()]

lines = ["# Test-split results (mean over held-out samples)\n"]
for s, sub in tab.groupby(level=0):
    sub = sub.droplevel(0)
    sub = sub.reindex([t for t in order if t in sub.index])
    base = sub.loc["A_stock" if "tx" not in s else "A_stock_tx", "AP@0.5"] if ("A_stock" in sub.index or "A_stock_tx" in sub.index) else np.nan
    sub["dAP vs stock"] = (sub["AP@0.5"] - base).round(3)
    sub.index = [LABELS.get(t, t) for t in sub.index]
    lines += [f"\n## {s}\n", sub.to_markdown(), ""]
Path("results/summary.md").write_text("\n".join(lines))
print("\n".join(lines))

sets = sorted(d["set"].unique())
fig, axes = plt.subplots(1, len(sets), figsize=(5 * len(sets), 5), squeeze=False)
for ax, s in zip(axes[0], sets):
    sub = d[d.set == s]
    tags = [t for t in order if t in sub.tag.unique()]
    for i, t in enumerate(tags):
        v = sub[sub.tag == t]["AP@0.5"].values
        ax.bar(i, v.mean(), color="#9aa5b1" if t.startswith("A_") else "#3b6fb6")
        ax.scatter(np.full(len(v), i), v, color="k", s=12, zorder=3)
    ax.set_xticks(range(len(tags)), [LABELS.get(t, t) for t in tags], rotation=60, ha="right", fontsize=8)
    ax.set_title(s)
    ax.set_ylabel("AP@0.5 (test)")
plt.tight_layout()
plt.savefig("results/test_ap_bars.png", dpi=110)
