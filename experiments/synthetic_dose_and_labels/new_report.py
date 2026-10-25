"""Tables for the new inference techniques (infer_new.py): strict team evalkit only, pooled over samples, VAL 1 + 2
(comparable with other teams) and VAL 1, 2, 6, 10 (ours only) separately, per checkpoint; baseline = stock cpsam_v2
(team two-pass, runs_team/stock_cpsam_v2), our model = R0, our model + Adit's inference = R1.

python new_report.py --root runs_new --out runs_team/sprint_new_report.md
"""
import argparse
import json
from pathlib import Path

import evalkit

MODES = [("R0_two_pass", "our model (team two-pass)"), ("R1_adit_ms_tta", "our model + Adit's inference (ms + TTA)"),
         ("N1_shift", "N1 shifted-grid flows"), ("N2a_conf_fusion", "N2a confidence fusion, all scales"),
         ("N2b_small_conf", "N2b + confident small 2x cells"), ("N2c_small_all", "N2c + all small 2x cells (probe)"),
         ("N3_split", "N3 cross-scale split of merged cells"), ("N4a_flowfuse", "N4a flow fusion (equal)"),
         ("N4b_flowfuse_w", "N4b flow fusion (cellprob-weighted)"), ("N4c_adit_plus_ff", "N4c Adit + fused-flow cells"),
         ("N5_polyt", "N5 Adit + PolyT-model cells"), ("C1_shift_small", "C1 shifted-grid + confident small"),
         ("N6_R1_1x", "N6 Adit + 1x small cells"), ("N6_N1_1x", "N6 shifted-grid + 1x small cells"),
         ("N6_C1_1x", "N6 C1 + 1x small cells"), ("N6p_R1_1x_all", "N6p Adit + all 1x small cells (probe)")]
GROUPS = [("VAL 1 + 2", [1, 2]), ("VAL 1, 2, 6, 10", [1, 2, 6, 10])]


def pool(rr):
    p = evalkit.pooled(rr)
    tp, fp, fn = (sum(r[f"all_{c}50"] for r in rr) for c in ("tp", "fp", "fn"))
    p.update(precision=tp / max(tp + fp, 1), recall=tp / max(tp + fn, 1), fp=fp,
             sec=sum(r.get("infer_sec") or 0 for r in rr) / len(rr))
    return p


def line(lab, p, d0="", d1=""):
    return (f"| {lab} | **{p['all_AP50']:.3f}** | {p['all_AP75']:.3f} | {p['precision']:.2f} | {p['recall']:.2f} | "
            f"{p['small_recall50']:.2f} / {p['medium_recall50']:.2f} / {p['large_recall50']:.2f} | {p['fp']} | "
            f"{p['sec']:.0f} | {d0} | {d1} |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_new")
    ap.add_argument("--out", default="runs_team/sprint_new_report.md")
    a = ap.parse_args()
    stock = [json.loads(l) for l in open("runs_team/stock_cpsam_v2/rows.jsonl")]
    stock = [r for r in stock if r["mode"] == "two_pass_3_6"]
    L = ["# New inference techniques on our cpsam checkpoints (no retraining)", "",
         "Strict team evalkit only (native resolution, whole samples, counts pooled over samples). One run per "
         "checkpoint: differences of ~0.005 are within run-to-run noise. Settings fixed before the run (infer_new.py).", ""]
    delta = {}
    for tagdir in sorted(Path(a.root).iterdir()):
        rows = [json.loads(l) for f in sorted(tagdir.glob("rows*callus_*.jsonl")) for l in open(f)]
        if not rows:
            continue
        tag, have = tagdir.name, sorted({r["sample"] for r in rows})
        L += [f"## {tag} (VAL samples scored: {have})", ""]
        for glab, ss in GROUPS:
            if not set(ss) <= set(have):
                L += [f"{glab}: pending (samples {sorted(set(ss) - set(have))})", ""]
                continue
            L += [f"### {glab}", "", "| Inference | AP@0.5 | AP@0.75 | precision | recall | recall S / M / L | FP | "
                  "s / sample | Δ vs our model | Δ vs our + Adit |", "|---|---|---|---|---|---|---|---|---|---|"]
            L.append(line("baseline: stock cpsam_v2 (team two-pass)", pool([r for r in stock if r["sample"] in ss])))
            modes = [(m, lab) for m, lab in MODES if {r["sample"] for r in rows if r["mode"] == m} >= set(ss)]
            P = {m: pool([r for r in rows if r["mode"] == m and r["sample"] in ss]) for m, _ in modes}
            for m, lab in modes:
                d0 = P[m]["all_AP50"] - P["R0_two_pass"]["all_AP50"]
                d1 = P[m]["all_AP50"] - P["R1_adit_ms_tta"]["all_AP50"]
                L.append(line(lab, P[m], f"{d0:+.3f}", f"{d1:+.3f}" if m != "R0_two_pass" else ""))
                delta.setdefault(m, {})[(tag, glab)] = d1
            L.append("")
            L += ["Per sample AP@0.5:", "", "| Inference | " + " | ".join(f"callus {n}" for n in ss) + " |",
                  "|---|" + "---|" * len(ss)]
            for m, lab in modes:
                L.append(f"| {lab} | " + " | ".join(f"{r['all_AP50']:.3f}" for n in ss for r in rows
                                                     if r["mode"] == m and r["sample"] == n) + " |")
            L.append("")
    if delta:
        cols = sorted({k for d in delta.values() for k in d})
        L += ["## Ranking: Δ AP@0.5 vs our model + Adit's inference (R1)", "",
              "| Method | " + " | ".join(f"{t.replace('fr_real_', '')} {g}" for t, g in cols) + " | mean | up |",
              "|---|" + "---|" * (len(cols) + 2)]
        rk = []
        for m, lab in MODES[1:]:
            if m not in delta:
                continue
            v = [delta[m].get(c) for c in cols]
            ok = [x for x in v if x is not None]
            rk.append((sum(ok) / max(len(ok), 1), lab, v, sum(x > 0 for x in ok), len(ok)))
        for mean, lab, v, up, k in sorted(rk, key=lambda t: -t[0]):
            L.append(f"| {lab} | " + " | ".join("" if x is None else f"{x:+.3f}" for x in v) + f" | {mean:+.3f} | {up}/{k} |")
        L.append("")
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
