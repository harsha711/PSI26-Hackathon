"""Do two models make different errors? Cell-level complementarity on VAL, then two fixed voting rules.

python ensemble_check.py --select --samples 1,2,6,10              # A = best real-only, B = best two-stage
python ensemble_check.py --a pilot_real_only:ms_2_3 --b ts1_two_stage_s2:two_pass_3_6

Uses the predictions team_eval.py saved (runs_team/<tag>/preds/callus_<n>_f<f>.tif; merged modes are
rebuilt with the same rules) and the team evalkit scorer. Models are chosen on VAL 1 + 2 only (best
pooled all_AP50 over the saved modes); callus 6 and 10 are reported as diagnostics.

Per sample, IoU 0.5 and 0.75, native size bins:
  GT cells found by both / only A / only B / neither; each model's false positives split into shared
  (a false positive of the other model overlaps it at IoU >= 0.5) and unique.
  Oracle bound: A's AP if it gained every cell only B finds with no extra false positive,
  (TP_A + onlyB) / (TP_A + FP_A + FN_A).
Decision (fixed before looking): the voting rules are scored only if the oracle bound beats A by
>= 0.02 AP@0.5 on VAL 1 + 2 (twice the run-to-run noise), unless --force-vote.
Voting rules (fixed, not tuned), on the finer of the two grids:
  union      A's cells, plus B's cells lying < 50% inside A's cells
  consensus  A's cells that have a B partner at IoU >= 0.5
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import tifffile

import evalkit
from merge import merge_two_pass
from team_eval import team_two_pass, up

MODES = ("f2", "f3", "f6", "two_pass_3_6", "ms_2_3")
BIN_NAMES = [b[0] for b in evalkit.BINS]


def bins_of(area):
    out = np.empty(len(area), object)
    for name, lo, hi in evalkit.BINS:
        out[(area >= lo) & (area < hi)] = name
    return out


def build(root, tag, mode, n):
    """(label image, factor) for a saved team_eval prediction, merges rebuilt as in team_eval.py."""
    cfg = json.load(open(f"{root}/{tag}/config.json"))
    rd = lambda f: tifffile.imread(f"{root}/{tag}/preds/callus_{n}_f{f}.tif")
    if mode.startswith("f"):
        return rd(int(mode[1:])), int(mode[1:])
    if mode == "two_pass_3_6":
        return team_two_pass(rd(3), 3, rd(6), cfg.get("area_thr", 50000), cfg.get("cover", 0.5)), 3
    if mode == "ms_2_3":
        p2 = rd(2)
        return merge_two_pass(p2, up(rd(3), p2.shape), k=2, cover=0.8), 2
    raise ValueError(mode)


def match(ov, th):
    area_t, area_p = ov.sum(1)[1:], ov.sum(0)[1:]
    inter = ov[1:, 1:]
    it, ip = np.nonzero(inter)
    iou = inter[it, ip] / (area_t[it] + area_p[ip] - inter[it, ip])
    sel = iou >= th
    mt, mp = np.zeros(len(area_t), bool), np.zeros(len(area_p), bool)
    mt[it[sel]] = True
    mp[ip[sel]] = True
    return area_t, area_p, mt, mp


def pair_ov(a, b):
    """Overlap counts of two label images on the same grid, (1 + max a) x (1 + max b)."""
    na, nb = int(a.max()) + 1, int(b.max()) + 1
    return np.bincount((a.astype(np.int64) * nb + b).ravel(), minlength=na * nb).reshape(na, nb)


def pair_iou(ov):
    aa, ab = ov.sum(1)[1:], ov.sum(0)[1:]
    inter = ov[1:, 1:]
    i, j = np.nonzero(inter)
    iou = inter[i, j] / (aa[i] + ab[j] - inter[i, j])
    return i, j, iou


def select(root, kind, on):
    """Best (tag, mode) of a model family by pooled all_AP50 on the samples in `on`."""
    best = (None, None, -1.0)
    for f in sorted(glob.glob(f"{root}/*/summary.json")):
        s = json.load(open(f))
        t = s["tag"]
        if t.startswith(("stock", "ens_")) or "pretrain" in t:
            continue
        if kind == "two_stage" and "two_stage" not in t:
            continue
        if kind == "real_only" and ("two_stage" in t or not ("real_only" in t or "real_e" in t)):
            continue
        rows = [json.loads(line) for line in open(Path(f).with_name("rows.jsonl"))]
        for m in MODES:
            r = [x for x in rows if x["mode"] == m and x["sample"] in on]
            if len({x["sample"] for x in r}) == len(on):
                ap = evalkit.pooled(r)["all_AP50"]
                if ap > best[2]:
                    best = (t, m, ap)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", help="tag:mode (the stronger model)")
    ap.add_argument("--b", help="tag:mode")
    ap.add_argument("--select", action="store_true", help="A = best real-only, B = best two-stage on --select-on")
    ap.add_argument("--select-on", default="1,2")
    ap.add_argument("--samples", default="1,2,6,10")
    ap.add_argument("--root", default="runs_team")
    ap.add_argument("--force-vote", action="store_true")
    ap.add_argument("--split", default=None)
    a = ap.parse_args()

    from guard import LeakageError, Split, find_split
    sp = Split(a.split or find_split("."))
    samples = [int(s) for s in a.samples.split(",")]
    sel_on = [int(s) for s in a.select_on.split(",")]
    if any(sp.split_of(f"callus_{n}") != "val" for n in set(samples) | set(sel_on)):
        raise LeakageError("ensemble_check.py runs on VAL samples only")

    if a.select:
        A, B = select(a.root, "real_only", sel_on), select(a.root, "two_stage", sel_on)
        print(f"selected on VAL {sel_on}: A = {A[0]} {A[1]} ({A[2]:.4f}), B = {B[0]} {B[1]} ({B[2]:.4f})")
        (ta, ma), (tb, mb) = A[:2], B[:2]
    else:
        (ta, ma), (tb, mb) = a.a.split(":"), a.b.split(":")
    out = Path(a.root) / f"ens_{ta}_{ma}__{tb}_{mb}"
    out.mkdir(parents=True, exist_ok=True)

    cells, scored = [], []   # per sample x th x bin counts; evalkit rows per sample x variant
    for n in samples:
        gt = evalkit.gt_native(n)
        pa, fa = build(a.root, ta, ma, n)
        pb, fb = build(a.root, tb, mb, n)
        ova, ovb = evalkit.overlap(gt, pa, fa), evalkit.overlap(gt, pb, fb)
        g = min(fa, fb)   # common (finer) grid for model-vs-model comparisons and voting
        ag = pa if fa == g else up(pa, pb.shape)
        bg = pb if fb == g else up(pb, pa.shape)
        ov_ab = pair_ov(ag, bg)
        i, j, iou_ab = pair_iou(ov_ab)
        for th in evalkit.THS:
            k = int(th * 100)
            area_t, area_pa, mta, mpa = match(ova, th)
            _, area_pb, mtb, mpb = match(ovb, th)
            has_t = area_t > 0
            fpa, fpb = (area_pa > 0) & ~mpa, (area_pb > 0) & ~mpb
            shared = (iou_ab >= 0.5) & fpa[i] & fpb[j]
            fpa_sh, fpb_sh = np.zeros_like(fpa), np.zeros_like(fpb)
            fpa_sh[i[shared]] = True
            fpb_sh[j[shared]] = True
            bt, ba, bb = bins_of(area_t), bins_of(area_pa), bins_of(area_pb)
            for name in ["all"] + BIN_NAMES:
                st = has_t & ((bt == name) if name != "all" else True)
                sa = (ba == name) if name != "all" else np.ones(len(fpa), bool)
                sb = (bb == name) if name != "all" else np.ones(len(fpb), bool)
                cells.append({"sample": n, "th": k, "bin": name, "n_gt": int(st.sum()),
                              "both": int((st & mta & mtb).sum()), "only_a": int((st & mta & ~mtb).sum()),
                              "only_b": int((st & ~mta & mtb).sum()), "neither": int((st & ~mta & ~mtb).sum()),
                              "fp_a": int((fpa & sa).sum()), "fp_a_unique": int((fpa & sa & ~fpa_sh).sum()),
                              "fp_b": int((fpb & sb).sum()), "fp_b_unique": int((fpb & sb & ~fpb_sh).sum())})
        scored.append({"sample": n, "variant": "A", **evalkit.score(ova)})
        scored.append({"sample": n, "variant": "B", **evalkit.score(ovb)})
        cells_n = [c for c in cells if c["sample"] == n and c["bin"] == "all"]
        print(f"callus_{n}: " + " | ".join(f"@{c['th']} both {c['both']} onlyA {c['only_a']} onlyB {c['only_b']} "
                                           f"neither {c['neither']} FP A {c['fp_a']} ({c['fp_a_unique']} unique) "
                                           f"B {c['fp_b']} ({c['fp_b_unique']} unique)" for c in cells_n), flush=True)
        # voting rules (cheap to build; scored below only if the decision rule allows it)
        inside = ov_ab[1:, 1:].sum(0) / np.maximum(ov_ab[:, 1:].sum(0), 1)
        add = (ov_ab[:, 1:].sum(0) > 0) & (inside < 0.5)
        lut = np.zeros(ov_ab.shape[1], np.int64)
        lut[1:][add] = np.arange(1, add.sum() + 1) + int(ag.max())
        union = ag.astype(np.int64)
        blab = lut[bg]
        free = union == 0
        union[free] = blab[free]
        keep = np.zeros(ov_ab.shape[0], bool)
        keep[1 + i[iou_ab >= 0.5]] = True
        consensus = np.where(keep[ag], ag, 0)
        np.savez_compressed(out / f"vote_callus_{n}.npz", union=union.astype(np.uint32),
                            consensus=consensus.astype(np.uint32), grid=g)

    groups = {"val_1_2": [s for s in samples if s in sel_on], "diag_6_10": [s for s in samples if s not in sel_on]}
    report = {"A": f"{ta}:{ma}", "B": f"{tb}:{mb}", "groups": {}}
    for gname, ss in groups.items():
        if not ss:
            continue
        rep = {"cells": {}, "scores": {}}
        for k in (50, 75):
            for name in ["all"] + BIN_NAMES:
                c = [x for x in cells if x["sample"] in ss and x["th"] == k and x["bin"] == name]
                rep["cells"][f"{name}@{k}"] = {key: sum(x[key] for x in c) for key in c[0] if key not in ("sample", "th", "bin")}
        for v in ("A", "B"):
            rep["scores"][v] = evalkit.pooled([r for r in scored if r["variant"] == v and r["sample"] in ss])
        for k in (50, 75):
            c = [x for x in scored if x["variant"] == "A" and x["sample"] in ss]
            tp, fp, fn = (sum(x[f"all_{q}{k}"] for x in c) for q in ("tp", "fp", "fn"))
            only_b = rep["cells"][f"all@{k}"]["only_b"]
            rep["scores"][f"oracle_AP{k}"] = round((tp + only_b) / max(tp + fp + fn, 1), 4)
        report["groups"][gname] = rep
    v12 = report["groups"]["val_1_2"]["scores"]
    gain = v12["oracle_AP50"] - v12["A"]["all_AP50"]
    report["oracle_gain_val_1_2_AP50"] = round(gain, 4)
    report["vote"] = bool(gain >= 0.02 or a.force_vote)
    print(f"\noracle gain on VAL 1+2 (AP@0.5): {gain:+.4f} -> voting rules {'SCORED' if report['vote'] else 'not scored (< 0.02)'}")

    if report["vote"]:
        for n in samples:
            gt = evalkit.gt_native(n)
            z = np.load(out / f"vote_callus_{n}.npz")
            for v in ("union", "consensus"):
                scored.append({"sample": n, "variant": v, **evalkit.score(evalkit.overlap(gt, z[v], int(z["grid"])))})
        for gname, ss in groups.items():
            if ss:
                for v in ("union", "consensus"):
                    report["groups"][gname]["scores"][v] = evalkit.pooled(
                        [r for r in scored if r["variant"] == v and r["sample"] in ss])

    with open(out / "cells.jsonl", "w") as fh:
        for c in cells:
            fh.write(json.dumps(c) + "\n")
    with open(out / "rows.jsonl", "w") as fh:
        for r in scored:
            fh.write(json.dumps(r) + "\n")
    json.dump(report, open(out / "report.json", "w"), indent=1)

    for gname, rep in report["groups"].items():
        print(f"\n== {gname}  A = {ta}:{ma}  B = {tb}:{mb}")
        print(f"{'cells':12s} {'n_gt':>6s} {'both':>6s} {'onlyA':>6s} {'onlyB':>6s} {'neither':>7s} "
              f"{'FP_A':>6s} {'uniqA':>6s} {'FP_B':>6s} {'uniqB':>6s}")
        for key, c in rep["cells"].items():
            print(f"{key:12s} {c['n_gt']:6d} {c['both']:6d} {c['only_a']:6d} {c['only_b']:6d} {c['neither']:7d} "
                  f"{c['fp_a']:6d} {c['fp_a_unique']:6d} {c['fp_b']:6d} {c['fp_b_unique']:6d}")
        s = rep["scores"]
        for v in [v for v in ("A", "B", "union", "consensus") if v in s]:
            print(f"{v:10s} AP50 {s[v]['all_AP50']:.4f}  AP75 {s[v]['all_AP75']:.4f}  "
                  f"recall50 S/M/L {s[v]['small_recall50']:.2f}/{s[v]['medium_recall50']:.2f}/{s[v]['large_recall50']:.2f}")
        print(f"oracle     AP50 {s['oracle_AP50']:.4f}  AP75 {s['oracle_AP75']:.4f}")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
