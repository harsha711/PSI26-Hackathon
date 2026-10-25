"""Tables for the leaf experiment (leaf_arms.sh): held-out leaf scores (strict evalkit scoring on the fixed eval blocks,
runs_leaf/scores) and the same arms' callus VAL scores (runs_team), mean ± sd over seeds.

python leaf_report.py --out runs_team/leaf_report.md
"""
import argparse
import csv
import json
import statistics as st
from pathlib import Path

import evalkit

ARMS = [  # label, {held-out leaf: [tags]}
    ("baseline: stock cpsam_v2", {1: ["stock_cpsam_v2"], 2: ["stock_cpsam_v2"]}),
    ("callus only (our model, 100 ep)", {k: [f"fr_real_e100_s{s}" for s in range(3)] for k in (1, 2)}),
    ("callus + IM + SAM (75/12.5/12.5, no leaf)", {k: [f"tx_imsam25_s{s}" for s in range(3)] for k in (1, 2)}),
    ("L3 callus + IM + SAM (33% each, no leaf)", {k: [f"lf_imsam_eq_s{s}" for s in range(3)] for k in (1, 2)}),
    ("L1 callus + other leaf (50/50)", {k: [f"lf_cl_leaf{3 - k}_s{s}" for s in range(3)] for k in (1, 2)}),
    ("L2 callus + IM + SAM + other leaf (25% each)", {k: [f"lf_all_leaf{3 - k}_s{s}" for s in range(3)] for k in (1, 2)}),
]


def rows(tag):
    f = Path(f"runs_leaf/scores/{tag}/rows.jsonl")
    return [json.loads(l) for l in open(f)] if f.exists() else None


def pool(rr):
    p = evalkit.pooled(rr)
    tp, fp, fn = (sum(r[f"all_{c}50"] for r in rr) for c in ("tp", "fp", "fn"))
    p.update(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), fp=fp)
    return p


def ms(v, d=3):
    v = [x for x in v if x is not None]
    if not v:
        return "pending"
    return f"{st.mean(v):.{d}f}" + (f" ± {st.stdev(v):.{d}f}" if len(v) > 1 else "") + (f" (n {len(v)})" if len(v) != 3 and len(v) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_team/leaf_report.md")
    a = ap.parse_args()
    S = json.load(open("runs_leaf/stats.json"))
    L = ["# Leaf experiment: can callus + leaf, or everything in one, solve leaf?", "",
         "User-approved use of the leaf test organ (2026-10-25 03:30). Leaf scores: strict team-evalkit scoring on 12 "
         "fixed 6,000 x 6,000 native blocks per leaf (>= 20% labelled, seed 2026), counts pooled over blocks. Arms with "
         "leaf in training are scored only on the OTHER leaf (2-fold). Mean ± sd over 3 seeds unless noted.", "",
         f"Callus TRAIN median cell diameter {S['callus_train']['median_diam_native']:.0f} native px "
         f"({S['callus_train']['median_diam_at_3x']:.0f} px at 3x). "
         + " ".join(f"leaf_{k}: {S[f'leaf_{k}']['n_cells']:,} cells, median diameter {S[f'leaf_{k}']['median_diam_native']:.0f} px "
                    f"(factor {S[f'leaf_{k}']['factor_match_callus_3x']:.1f}), labelled {S[f'leaf_{k}']['labelled_fraction']:.0%}."
                    for k in (1, 2)), ""]
    prov = Path("runs_leaf/provenance.csv")
    if prov.exists():
        L += ["Mask provenance (raster_order ~1.0 = numbered like raw Cellpose output; ~0.5 = drawing order): "
              + "; ".join(f"{r.get('sample')}: " + ", ".join(f"{k} {v}" for k, v in r.items() if k != "sample")
                          for r in csv.DictReader(open(prov))), ""]
    for mode, mlab in (("two_pass_L", "headline: two-pass at the leaf-matched factor (5x + 10x)"),
                       ("two_pass_3_6", "callus protocol: two-pass 3x + 6x")):
        L += [f"## Held-out leaf, {mlab}", "",
              "| Arm | leaf_1 AP@0.5 | leaf_2 AP@0.5 | both leaves AP@0.5 | both AP@0.75 | precision | recall | recall S / M / L |",
              "|---|---|---|---|---|---|---|---|"]
        for lab, tags in ARMS:
            per = {1: [], 2: []}
            both, b75, prec, rec, sml = [], [], [], [], []
            n = max(len(tags[1]), len(tags[2]))
            for i in range(n):
                r1 = rows(tags[1][min(i, len(tags[1]) - 1)])
                r2 = rows(tags[2][min(i, len(tags[2]) - 1)])
                rr = []
                for k, r in ((1, r1), (2, r2)):
                    if r is None:
                        continue
                    sel = [x for x in r if x["leaf"] == k and x["mode"] == mode]
                    if sel:
                        per[k].append(pool(sel)["all_AP50"])
                        rr += sel
                if r1 is not None and r2 is not None and rr:
                    p = pool(rr)
                    both.append(p["all_AP50"]); b75.append(p["all_AP75"]); prec.append(p["precision"]); rec.append(p["recall"])
                    sml.append((p["small_recall50"], p["medium_recall50"], p["large_recall50"]))
                if lab.startswith("baseline"):
                    break
            s = " / ".join(f"{st.mean(x[j] for x in sml):.2f}" for j in range(3)) if sml else ""
            L.append(f"| {lab} | {ms(per[1])} | {ms(per[2])} | **{ms(both)}** | {ms(b75)} | {ms(prec, 2)} | {ms(rec, 2)} | {s} |")
        L.append("")
    L += ["## Factor sweep on leaf (no-training checkpoints; single pass, both leaves pooled)", "",
          "| Checkpoint | " + " | ".join(["f2", "f3", "f4", "f6", "two-pass 3+6", "two-pass 5+10"]) + " |", "|---|" + "---|" * 6]
    for t in ["stock_cpsam_v2", "fr_real_e100_s0", "fr_real_e100_s1", "fr_real_e100_s2", "tx_imsam25_s0", "lf_imsam_eq_s0"]:
        r = rows(t)
        if r:
            L.append(f"| {t} | " + " | ".join(f"{pool([x for x in r if x['mode'] == m])['all_AP50']:.3f}" if any(x['mode'] == m for x in r) else ""
                                              for m in ("f2", "f3", "f4", "f6", "two_pass_3_6", "two_pass_L")) + " |")
    L += ["", "## Cost on callus: same arms on callus VAL (strict team evalkit, team two-pass)", "",
          "| Arm | VAL 1 + 2 AP@0.5 | VAL 1, 2, 6, 10 AP@0.5 |", "|---|---|---|"]
    for lab, tags in ARMS:
        if lab.startswith("baseline"):
            tt = ["stock_cpsam_v2"]
        else:
            tt = sorted(set(tags[1] + tags[2]))
        v12, v4 = [], []
        for t in tt:
            f = Path(f"runs_team/{t}/summary.json")
            if f.exists():
                s = json.load(open(f))
                v12.append(s["team_val_1_2"]["two_pass_3_6"]["all_AP50"]); v4.append(s["val_1_2_6_10"]["two_pass_3_6"]["all_AP50"])
        L.append(f"| {lab} | {ms(v12)} | {ms(v4)} |")
    L.append("\nL1 / L2 callus rows pool both folds (6 models: 2 folds x 3 seeds).")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
