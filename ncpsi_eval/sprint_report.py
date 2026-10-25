"""Sprint results (synthetic-usefulness sprint, 2026-10-24/25): tables + the annotation-efficiency plot.

python sprint_report.py --out runs_team/sprint_report.md --fig figs/sprint/annotation_efficiency.png

Official = strict team evalkit (team_eval.py summaries, two-pass 3x + 6x and 3x single pass). Diagnostic =
our lenient evaluate.py on the 18 VAL crops at ds3 (preds/crops_callus_ds3/<run>/summary.json).
Seed mean ± sd; paired differences pair seed k of an arm with seed k of its real-only control (same
specimens). Realised synthetic share is recomputed from Cellpose's own per-epoch draw: train_seg seeds
numpy with (epoch + 1000 x seed) and draws nimg_per_epoch images with np.random.choice(p=train_probs); the
real crops come first in the list, so a draw is synthetic iff its uniform number is >= 1 - synth_share.
"""
import argparse
import json
import os
import statistics as st

import numpy as np

SUBSETS = {"c9": ("callus 9", 1), "c3": ("callus 3", 1), "c4": ("callus 4", 1), "c93": ("callus 9 + 3", 2),
           "c94": ("callus 9 + 4", 2), "c34": ("callus 3 + 4", 2), "c934": ("callus 9 + 3 + 4", 3)}
SEEDS = (0, 1, 2)


def real_name(sub, s):
    return f"fr_real_e100_s{s}" if sub == "c934" else f"sp_real_{sub}_s{s}"


ARMS = {   # phase 3 (all 3 specimens): name -> (label, member pattern)
    "A": ("A  100% real (control)", "fr_real_e100_s{s}"),
    "B": ("B  90% real + 10% calibrated v5", "sp_cal10_c934_s{s}"),
    "C": ("C  75% real + 25% calibrated v5", "sp_cal25_c934_s{s}"),
    "D": ("D  75% real + 25% old v4 (renderer ablation)", "sp_old25_c934_s{s}"),
    "H": ("H  75% real + 25% hard-case v5", "sp_hard25_c934_s{s}"),
    "T": ("T  75% real + 25% failure-targeted v5 (LOSO, train only)", "sp_tgt25_c934_s{s}"),
}


GROUP = "val_1_2_6_10"     # --group team_val_1_2 = the team protocol (VAL callus 1 + 2 only)


def glabel():
    return "all 4 VAL samples (callus 1, 2, 6, 10)" if GROUP == "val_1_2_6_10" else "TEAM PROTOCOL: VAL callus 1 + 2 only"


def team(n, group=None, mode="two_pass_3_6"):
    group = group or GROUP
    f = f"runs_team/{n}/summary.json"
    if not os.path.exists(f) and n.startswith("sp_tgt25_"):     # backup copy (same recipe and seed)
        f = f"runs_team/{n.replace('sp_tgt25_', 'sp_tgt25b_')}/summary.json"
    return json.load(open(f))[group][mode] if os.path.exists(f) else None


def lenient(n):
    f = f"preds/crops_callus_ds3/{n}/summary.json"
    return json.load(open(f)) if os.path.exists(f) else None


def per_sample(n, mode="two_pass_3_6"):
    f = f"runs_team/{n}/rows.jsonl"
    if not os.path.exists(f):
        return {}
    return {r["sample"]: r["all_AP50"] for r in map(json.loads, open(f)) if r["mode"] == mode}


def ms(v, d=3):
    v = [x for x in v if x is not None and x == x]
    if not v:
        return "-"
    return f"{st.mean(v):.{d}f}" + (f" ± {st.stdev(v):.{d}f}" if len(v) > 1 else "")


def realised_share(n):
    f = f"models/{n}_trainlog.json"
    if not os.path.exists(f):
        return None, None
    t = json.load(open(f))
    shares = t.get("patch_share", {})
    exp = sum(v for k, v in shares.items() if k.startswith("synth:"))
    if exp == 0:
        return 0.0, t.get("optimizer_steps")
    seed, hits, tot = t.get("seed", 0), 0, 0
    for e in range(t["epochs"]):
        u = np.random.RandomState(e + 1000 * seed if seed else e).random_sample(t["nimg_per_epoch"])
        hits += int((u >= 1 - exp).sum())
        tot += len(u)
    return hits / tot, t.get("optimizer_steps")


def family_rows(members):
    T = [team(m) for m in members]
    T12 = [team(m, "team_val_1_2") for m in members]
    T3 = [team(m, mode="f3") for m in members]
    L = [lenient(m) for m in members]
    ok = [t is not None for t in T]
    T, T12, T3 = [t for t in T if t], [t for t in T12 if t], [t for t in T3 if t]
    Lk = [l for l in L if l]
    return {
        "n": sum(ok),
        "ap50": ms([t["all_AP50"] for t in T]), "ap75": ms([t["all_AP75"] for t in T]),
        "ap50_3x": ms([t["all_AP50"] for t in T3]), "ap50_12": ms([t["all_AP50"] for t in T12]),
        "rec": " / ".join(ms([t[f"{b}_recall50"] for t in T], 2).split(" ±")[0] for b in ("small", "medium", "large")),
        "len50": ms([l["AP@0.5"] for l in Lk]), "len75": ms([l["AP@0.75"] for l in Lk]),
        "lenrec": " / ".join(ms([l.get(f"recall@0.5_{b}") for l in Lk], 2).split(" ±")[0] for b in ("small", "medium", "large")),
        "nlen": len(Lk), "vals": [t["all_AP50"] for t in T],
    }


def paired(arm_members, ctrl_members):
    d = []
    for a, c in zip(arm_members, ctrl_members):
        ta, tc = team(a), team(c)
        if ta and tc:
            d.append(ta["all_AP50"] - tc["all_AP50"])
    if not d:
        return "-"
    return f"{st.mean(d):+.3f}" + (f" ± {st.stdev(d):.3f}" if len(d) > 1 else "") + f" (n {len(d)}, {sum(x > 0 for x in d)} up)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs_team/sprint_report.md")
    ap.add_argument("--fig", default="figs/sprint/annotation_efficiency.png")
    ap.add_argument("--group", default="val_1_2_6_10", choices=["val_1_2_6_10", "team_val_1_2"])
    a = ap.parse_args()
    global GROUP
    GROUP = a.group
    L = ["# Sprint results: does synthetic data add value on real VAL tissue?", "",
         f"Official = strict team evalkit (`team_eval.py`), {glabel()} unless marked; diagnostic = "
         "lenient `evaluate.py` (18 VAL crops at 3x, predictions outside the annotation ignored). Seed mean ± sd. "
         "Every arm: init cpsam, DAPI + PolyT, 100 epochs x 100 patches = 10,000 optimizer steps; synthetic patches "
         "replace real ones. TEST untouched.", ""]

    # ---------------- phase 3
    L += ["## Phase 3: low-dose synthetic on all 3 labelled specimens", "",
          "| Arm | seeds | **AP@0.5 two-pass** (official) | AP@0.75 two-pass | AP@0.5 3x | AP@0.5 VAL 1+2 | "
          "Recall S / M / L | lenient AP@0.5 | lenient AP@0.75 | lenient recall S / M / L | paired Δ vs A | synthetic share planned → realised | steps |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    ctrl = [ARMS["A"][1].format(s=s) for s in SEEDS]
    for k, (lab, pat) in ARMS.items():
        mem = [pat.format(s=s) for s in SEEDS]
        r = family_rows(mem)
        if not r["n"]:
            continue
        sh = [realised_share(m) for m in mem if os.path.exists(f"models/{m}_trainlog.json")]
        plan = {"A": 0, "B": 10, "C": 25, "D": 25, "H": 25, "T": 25}[k]
        real_sh = ms([x[0] * 100 for x in sh if x[0] is not None], 1)
        steps = sh[0][1] if sh else "-"
        L.append(f"| {lab} | {r['n']} | **{r['ap50']}** | {r['ap75']} | {r['ap50_3x']} | {r['ap50_12']} | {r['rec']} | "
                 f"{r['len50']} | {r['len75']} | {r['lenrec']} | {'-' if k == 'A' else paired(mem, ctrl)} | "
                 f"{plan}% → {real_sh}% | {steps} |")

    cm = [ARMS["C"][1].format(s=s) for s in SEEDS]
    L += ["", "Renderer comparisons at the same 25% share, paired by seed (AP@0.5 two-pass): "
          f"v5 calibrated minus old v4 {paired(cm, [ARMS['D'][1].format(s=s) for s in SEEDS])}; "
          f"failure-targeted minus calibrated (identical masks) {paired([ARMS['T'][1].format(s=s) for s in SEEDS], cm)}; "
          f"hard-case minus calibrated {paired([ARMS['H'][1].format(s=s) for s in SEEDS], cm)}."]

    # ---------------- per-seed paired tables for the low-dose arms (is a gain repeatable?)
    for k in ("B", "C", "T"):
        lab, pat = ARMS[k]
        rows_ = []
        for s in SEEDS:
            a_, c_ = team(pat.format(s=s)), team(ARMS["A"][1].format(s=s))
            a75, c75 = team(pat.format(s=s)), team(ARMS["A"][1].format(s=s))
            pa, pc = per_sample(pat.format(s=s)), per_sample(ARMS["A"][1].format(s=s))
            f = lambda t, key="all_AP50": f"{t[key]:.3f}" if t else "pending"
            d = f"{a_['all_AP50'] - c_['all_AP50']:+.3f}" if a_ and c_ else "pending"
            d75 = f"{a_['all_AP75'] - c_['all_AP75']:+.3f}" if a_ and c_ else "pending"
            ps = " / ".join(f"{pa[n] - pc[n]:+.3f}" for n in (1, 2, 6, 10)) if pa and pc else "pending"
            rows_.append((s, f(c_), f(a_), d, f(c_, "all_AP75"), f(a_, "all_AP75"), d75, ps, a_, c_))
        if not any(r[8] for r in rows_):
            continue
        L += ["", f"### Per seed: {lab.strip()} vs A real-only (official two-pass, {glabel()})", "",
              "| Seed | Real-only AP@0.5 | + synthetic AP@0.5 | Difference | Real-only AP@0.75 | + synthetic AP@0.75 | "
              "Difference | Δ per VAL sample (1 / 2 / 6 / 10) |", "|---|---|---|---|---|---|---|---|"]
        for r in rows_:
            L.append("| " + " | ".join(str(x) for x in r[:8]) + " |")
        done = [r for r in rows_ if r[8] and r[9]]
        if done:
            dd = [r[8]["all_AP50"] - r[9]["all_AP50"] for r in done]
            L.append(f"| Mean | {ms([r[9]['all_AP50'] for r in done])} | {ms([r[8]['all_AP50'] for r in done])} | "
                     f"{st.mean(dd):+.3f}{f' ± {st.stdev(dd):.3f}' if len(dd) > 1 else ''} ({sum(x > 0 for x in dd)}/{len(dd)} up) | "
                     f"{ms([r[9]['all_AP75'] for r in done])} | {ms([r[8]['all_AP75'] for r in done])} | | |")

    # ---------------- both kits, all important candidates
    cands = [("real-only 100 ep (final model)", "fr_real_e100_s{s}"), ("two-stage mesh 100 -> real 100", "fr_two_stage_s{s}"),
             ("real + old mesh 50%, 200 ep", "fr_mix_e200_s{s}"), ("real-only 200 ep", "fr_real_e200_s{s}")] + \
            [(lab, pat) for k, (lab, pat) in ARMS.items() if k != "A"]
    L += ["", f"## Both kits side by side (official: {glabel()}; lenient: 18 crops of all 4 VAL samples, diagnostic)", "",
          "| Candidate | seeds | OFFICIAL team evalkit AP@0.5 (two-pass) | OFFICIAL AP@0.75 | OFFICIAL AP@0.5 (3x) | "
          "lenient evaluate.py AP@0.5 (3x crops) | lenient AP@0.75 | lenient seeds |", "|---|---|---|---|---|---|---|---|"]
    for lab, pat in cands:
        r = family_rows([pat.format(s=s) for s in SEEDS])
        if r["n"]:
            L.append(f"| {lab} | {r['n']} | {r['ap50']} | {r['ap75']} | {r['ap50_3x']} | {r['len50']} | {r['len75']} | {r['nlen']} |")

    # ---------------- phase 4
    L += ["", "## Phase 4: annotation efficiency (1, 2, 3 labelled real specimens, ± 25% synthetic calibrated on the SAME specimens)", "",
          "| Labelled specimens | k | real-only AP@0.5 | real + synthetic AP@0.5 | paired Δ | real-only AP@0.75 | + synthetic AP@0.75 | "
          "real-only recall S / M / L | + synthetic recall S / M / L | real-only VAL 1+2 | + synthetic VAL 1+2 | lenient real-only | lenient + synthetic |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    pts = {"real": {}, "syn": {}}
    for sub, (lab, k) in SUBSETS.items():
        mr = [real_name(sub, s) for s in SEEDS]
        msy = [f"sp_cal25_{sub}_s{s}" for s in SEEDS]
        R, S_ = family_rows(mr), family_rows(msy)
        pts["real"][sub], pts["syn"][sub] = R["vals"], S_["vals"]
        L.append(f"| {lab} | {k} | {R['ap50']} (n {R['n']}) | {S_['ap50']} (n {S_['n']}) | {paired(msy, mr)} | {R['ap75']} | "
                 f"{S_['ap75']} | {R['rec']} | {S_['rec']} | {R['ap50_12']} | {S_['ap50_12']} | {R['len50']} | {S_['len50']} |")
    agg = []
    for k in (1, 2, 3):
        subs = [s for s, (_, kk) in SUBSETS.items() if kk == k]
        rv = [v for s in subs for v in pts["real"][s]]
        sv = [v for s in subs for v in pts["syn"][s]]
        agg.append((k, rv, sv))
    L += ["", "Pooled over subsets of the same size (every subset x seed):", "",
          "| k labelled specimens | real-only AP@0.5 | real + synthetic AP@0.5 | difference of means |", "|---|---|---|---|"]
    for k, rv, sv in agg:
        diff = f"{st.mean(sv) - st.mean(rv):+.3f}" if rv and sv else "-"
        L.append(f"| {k} | {ms(rv)} (n {len(rv)}) | {ms(sv)} (n {len(sv)}) | {diff} |")

    # ---------------- extra REAL tissue (callus + 25% IM / SAM / nodule; not synthetic)
    TIS = {"IM": "tx_im25_s{s}", "SAM": "tx_sam25_s{s}", "nodule": "tx_nodule25_s{s}", "IM + SAM": "tx_imsam25_s{s}"}
    ctrl = [ARMS["A"][1].format(s=s) for s in SEEDS]
    rows_t = []
    for lab, pat in TIS.items():
        mem = [pat.format(s=s) for s in SEEDS]
        r = family_rows(mem)
        if r["n"]:
            rows_t.append((lab, mem, r))
    if rows_t:
        L += ["", "## Extra REAL tissue: callus + 25% other-tissue crops (real data, NOT synthetic; same 10,000 steps)", "",
              "| Arm | seeds | AP@0.5 | AP@0.75 | small-cell recall | AP@0.5 VAL 1+2 | lenient AP@0.5 | paired Δ vs callus-only | "
              "Δ per VAL sample (1 / 2 / 6 / 10), seed mean |", "|---|---|---|---|---|---|---|---|---|"]
        for lab, mem, r in rows_t:
            ds = []
            for m, c in zip(mem, ctrl):
                pa, pc = per_sample(m), per_sample(c)
                if pa and pc:
                    ds.append([pa[n] - pc[n] for n in (1, 2, 6, 10)])
            per = " / ".join(f"{np.mean([d[i] for d in ds]):+.3f}" for i in range(4)) if ds else "-"
            small = ms([t["small_recall50"] for t in [team(m) for m in mem] if t], 2)
            L.append(f"| callus + {lab} | {r['n']} | {r['ap50']} | {r['ap75']} | {small} | {r['ap50_12']} | {r['len50']} | "
                     f"{paired(mem, ctrl)} | {per} |")
        L.append(f"| callus only (control A) | 3 | {family_rows(ctrl)['ap50']} | {family_rows(ctrl)['ap75']} | "
                 f"{ms([team(c)['small_recall50'] for c in ctrl], 2)} | {family_rows(ctrl)['ap50_12']} | {family_rows(ctrl)['len50']} | - | - |")

    # ---------------- per sample (two-pass AP@0.5, seed mean)
    L += ["", "## Per VAL sample (official two-pass AP@0.5, seed mean)", "", "| Family | callus 1 | callus 2 | callus 6 | callus 10 |", "|---|---|---|---|---|"]
    fams = [(ARMS[k][0], [ARMS[k][1].format(s=s) for s in SEEDS]) for k in ARMS] + \
           [(f"real-only {SUBSETS[s][0]}", [real_name(s, x) for x in SEEDS]) for s in SUBSETS if s != "c934"] + \
           [(f"+ synthetic {SUBSETS[s][0]}", [f"sp_cal25_{s}_s{x}" for x in SEEDS]) for s in SUBSETS if s != "c934"]
    for lab, mem in fams:
        ps = [per_sample(m) for m in mem]
        ps = [p for p in ps if p]
        if not ps:
            continue
        L.append(f"| {lab} | " + " | ".join(ms([p.get(n) for p in ps]) for n in (1, 2, 6, 10)) + " |")
    L += ["", "Rule (fixed before results): a gain counts only if the seed-mean difference is larger than the run-to-run "
          "noise (~0.003-0.006 sd for these recipes) and holds in the paired comparison; otherwise it is reported as within noise."]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write("\n".join(L) + "\n")
    print("\n".join(L))
    plot(agg, pts, a.fig)


def plot(agg, pts, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, surf = "#0b0b0b", "#52514e", "#fcfcfb"
    col = {"real": "#2a78d6", "syn": "#eb6834"}
    fig, ax = plt.subplots(figsize=(7.2, 4.6), facecolor=surf)
    ax.set_facecolor(surf)
    for key, lab, mk, dx in (("real", "Real-only", "o", -0.06), ("syn", "Real + calibrated synthetic (25%)", "s", 0.06)):
        xs, ys, es = [], [], []
        for k, rv, sv in agg:
            v = rv if key == "real" else sv
            for sub, (_, kk) in SUBSETS.items():   # light dots: each subset's seed mean
                if kk == k and pts[key][sub]:
                    ax.plot(k + dx, st.mean(pts[key][sub]), mk, ms=5, color=col[key], alpha=0.35, mec="none")
            if v:
                xs.append(k + dx); ys.append(st.mean(v)); es.append(st.stdev(v) if len(v) > 1 else 0)
        if xs:
            ax.errorbar(xs, ys, yerr=es, color=col[key], marker=mk, ms=8, lw=2, capsize=3, label=lab)
            ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(8, -3 if key == "real" else 6),
                        textcoords="offset points", color=ink2, fontsize=9)
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("Manually labelled real specimens (callus 9 / 3 / 4)", color=ink2)
    ax.set_ylabel("AP@0.5 on real " + ("VAL (callus 1, 2, 6, 10)" if GROUP == "val_1_2_6_10" else "VAL callus 1 + 2"), color=ink2)
    ax.set_title("Annotation efficiency: strict team evalkit, two-pass inference", color=ink, fontsize=11, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c3c2b7")
    ax.tick_params(colors=ink2)
    ax.grid(axis="y", color="#e6e5e0", lw=0.8)
    ax.legend(frameon=False, fontsize=9, labelcolor=ink2, loc="lower right")
    fig.text(0.01, 0.01, "Big markers: mean over subsets x seeds (bar = sd); faint: each subset's seed mean. "
             "10,000 steps per model.", fontsize=7.5, color=ink2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130, facecolor=surf)
    print(f"-> {path}")


if __name__ == "__main__":
    main()
