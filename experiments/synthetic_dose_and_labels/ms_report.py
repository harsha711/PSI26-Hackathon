"""Tables for the inference-engineering experiment (infer_ms.py): per checkpoint and variant, pooled strict-evalkit
scores on VAL 1 + 2 (comparable with other teams' models) and, separately, on all 4 VAL samples (ours only).

python ms_report.py --root runs_ms --out runs_team/sprint_ms_report.md
"""
import argparse
import json
from pathlib import Path

import evalkit

MODES = [("v0_two_pass", "existing team two-pass (3x + 6x)"), ("v1_ms", "Adit multiscale (3x/6x/4x/2x merge)"),
         ("v2_ms_tta", "multiscale + TTA"), ("v3_ms_tta_clahe", "multiscale + TTA + CLAHE")]
GROUPS = [("VAL 1 + 2 (comparable with Adit / team)", [1, 2]), ("All 4 VAL (ours only; Adit trained on 6 + 10)", [1, 2, 6, 10])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="runs_ms")
    ap.add_argument("--out", default="runs_team/sprint_ms_report.md")
    a = ap.parse_args()
    L = ["# Inference engineering on our cpsam checkpoints (no retraining)", "",
         "Strict team evalkit (native resolution, whole samples, pooled). An improvement here is inference engineering, "
         "not a synthetic-data gain. Seconds = network + mask building per sample (GPU noted per job log).", ""]
    for tagdir in sorted(Path(a.root).iterdir()):
        rows = [json.loads(l) for f in sorted(tagdir.glob("rows_callus_*.jsonl")) for l in open(f)]
        if not rows:
            continue
        have = sorted({r["sample"] for r in rows})
        L += [f"## {tagdir.name} (VAL samples scored: {have})", ""]
        team = json.load(open(f"runs_team/{tagdir.name}/summary.json")) if Path(f"runs_team/{tagdir.name}/summary.json").exists() else {}
        for glab, ss in GROUPS:
            if not set(ss) <= set(have):
                L += [f"{glab}: pending (samples {sorted(set(ss) - set(have))} not scored yet)", ""]
                continue
            L += [f"### {glab}", "", "| Inference | AP@0.5 | AP@0.75 | precision | recall | recall small / medium / large | "
                  "s per sample | Δ AP@0.5 vs two-pass |", "|---|---|---|---|---|---|---|---|"]
            base = None
            for m, lab in MODES:
                rr = [r for r in rows if r["mode"] == m and r["sample"] in ss]
                p = evalkit.pooled(rr)
                tp = sum(r["all_tp50"] for r in rr); fp = sum(r["all_fp50"] for r in rr); fn = sum(r["all_fn50"] for r in rr)
                base = p["all_AP50"] if base is None else base
                sec = sum(r["infer_sec"] for r in rr) / len(rr)
                L.append(f"| {lab} | **{p['all_AP50']:.3f}** | {p['all_AP75']:.3f} | {tp / max(tp + fp, 1):.2f} | "
                         f"{tp / max(tp + fn, 1):.2f} | {p['small_recall50']:.2f} / {p['medium_recall50']:.2f} / "
                         f"{p['large_recall50']:.2f} | {sec:.0f} | {p['all_AP50'] - base:+.3f} |")
            gk = "team_val_1_2" if ss == [1, 2] else "val_1_2_6_10"
            if team.get(gk):
                L.append(f"\nReproduction check: team_eval.py stored two-pass AP@0.5 = {team[gk]['two_pass_3_6']['all_AP50']:.3f} "
                         f"(ds2 + ds3 = {team[gk]['ms_2_3']['all_AP50']:.3f}).")
            L.append("")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
