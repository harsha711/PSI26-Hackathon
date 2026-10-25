"""Rank model families on VAL by seed-averaged pooled AP (team evalkit summaries, no new inference).

python rank_val.py [--group val_1_2_6_10] [--root runs_team]

A family = one recipe; its members are seeds (or, for the unseeded old recipe, repeat runs that drew the
same patches: not independent, flagged). Per member: pooled AP over the group's samples (summary.json);
per family and mode: mean ± sd over members. Rank = best mode's mean AP@0.5, AP@0.75 as tie-break.
"""
import argparse
import json
import os
import statistics as st

FAMILIES = {   # name: (members, note)
    "old recipe real-only 100 ep, 1024 px (A)": (["pilot_real_only", "mesh_real_only"], "repeat runs, same patches"),
    "  same, mesh_real_only niter 500": (["mesh_real_only_niter500"], "single run"),
    "  same, mesh_real_only niter 1000": (["mesh_real_only_niter1000"], "single run"),
    "cpsam_v2 real-only 30 ep": ([f"ts_real_e30_s{s}" for s in range(3)], ""),
    "cpsam_v2 real-only 60 ep": ([f"ts_real_e60_s{s}" for s in range(3)], ""),
    "cpsam_v2 real-only 100 ep": ([f"ts_real_e100_s{s}" for s in range(3)], ""),
    "cpsam_v2 two-stage": ([f"ts_two_stage_s{s}" for s in range(3)], ""),
    "cpsam real-only 60 ep": ([f"ts1_real_e60_s{s}" for s in range(3)], ""),
    "cpsam two-stage (B family)": ([f"ts1_two_stage_s{s}" for s in range(3)], ""),
    # final.sh / final_h100.sh: 18-crop recipe, init cpsam, seeded
    "FINAL real-only 100 ep": ([f"fr_real_e100_s{s}" for s in range(3)], ""),
    "FINAL real-only 200 ep": ([f"fr_real_e200_s{s}" for s in range(3)], ""),
    "FINAL real-only 300 ep": ([f"fr_real_e300_s{s}" for s in range(3)], ""),
    "FINAL real-only 500 ep (H100)": ([f"fr_real_e500_s{s}" for s in range(2)], ""),
    "FINAL real + mesh synthetic 50%, 200 ep": ([f"fr_mix_e200_s{s}" for s in range(3)], ""),
    "FINAL two-stage: mesh 100 ep -> real 100 ep": ([f"fr_two_stage_s{s}" for s in range(3)], ""),
}
MODES = ("f3", "two_pass_3_6", "ms_2_3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="val_1_2_6_10")
    ap.add_argument("--root", default="runs_team")
    a = ap.parse_args()
    rows = []
    for fam, (members, note) in FAMILIES.items():
        members = [m for m in members if os.path.exists(f"{a.root}/{m}/summary.json")]
        if not members:
            continue
        S = [json.load(open(f"{a.root}/{m}/summary.json"))[a.group] for m in members]
        res = {}
        for mode in MODES:
            v50 = [s[mode]["all_AP50"] for s in S]
            v75 = [s[mode]["all_AP75"] for s in S]
            sd = lambda v: st.stdev(v) if len(v) > 1 else float("nan")
            res[mode] = (st.mean(v50), sd(v50), st.mean(v75), sd(v75), [s[mode]["small_recall50"] for s in S],
                         [s[mode]["large_recall50"] for s in S])
        best = max(MODES, key=lambda m: (round(res[m][0], 4), res[m][2]))
        rows.append((fam, note, len(members), res, best))
    print(f"group {a.group}: AP@0.5 mean ± sd over members (AP@0.75 in brackets)\n")
    print(f"| Family | n | {' | '.join(MODES)} | best mode |")
    print("|---|---|" + "---|" * len(MODES) + "---|")
    for fam, note, n, res, best in sorted(rows, key=lambda r: -r[3][r[4]][0]):
        cells = []
        for m in MODES:
            m50, s50, m75, _, _, _ = res[m]
            sd = "" if s50 != s50 else f" ± {s50:.3f}"
            cells.append(f"{'**' if m == best else ''}{m50:.3f}{sd}{'**' if m == best else ''} ({m75:.3f})")
        print(f"| {fam}{' (' + note + ')' if note else ''} | {n} | {' | '.join(cells)} | {best} |")


if __name__ == "__main__":
    main()
