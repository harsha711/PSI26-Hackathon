"""Bonus track: pool the perturbation (scramble) tests written by align_eval.py --only-perturb into one summary.

Reads OUT/{sample}/eval/metrics_p_{all|none}_{seed}.json. Reports, per sample and pooled:
  recovery: share of scrambles recovered within 1 cell diameter (and median error, um)
  mirror sensitivity: share of mirrored scrambles detected as mirrored ("all" runs)
  mirror specificity: share of unmirrored scrambles NOT called mirrored ("none" runs)
with Wilson 95% intervals. Robustness / capture range only: the reference is our own solution, not ground truth.

Usage: python -I align_perturb_summary.py OUT
"""
import sys, glob, json, math
import numpy as np


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def main():
    out = sys.argv[1]
    rows = {}
    for p in sorted(glob.glob(f"{out}/align-*/eval/metrics_p_*_*.json")):
        d = json.load(open(p))
        mode = p.split("metrics_p_")[1].split("_")[0]
        for r in d.get("perturb", []):
            rows.setdefault(d["sample"], []).append(dict(r, mode=mode))
    summary = {}
    pooled = []
    for s, rs in sorted(rows.items()):
        pooled += rs
        summary[s] = stats(rs)
    summary["pooled"] = stats(pooled)
    for s, v in summary.items():
        print(f"{s:8s} n={v['n']:3d}  recovered<1 cell {v['recovered']}/{v['n']} {v['recovered_ci']}  "
              f"median err {v['median_err_um']} um  | mirror sensitivity {v['mirror_hit']}/{v['n_mirror']} "
              f"{v['sens_ci']}  specificity {v['normal_ok']}/{v['n_normal']} {v['spec_ci']}")
        if v["misses"]:
            print("   mirror misses (pair, ecc-margin, score-margin):", v["misses"][:12])
        if v["false_flips"]:
            print("   false flips:", v["false_flips"][:12])
    json.dump(summary, open(f"{out}/perturb_summary.json", "w"), indent=1)
    print("wrote", f"{out}/perturb_summary.json")


def stats(rs):
    n = len(rs)
    rec = sum(r["within_1cell"] for r in rs)
    m = [r for r in rs if r["mirror_applied"]]
    nm = [r for r in rs if not r["mirror_applied"]]
    hit = sum(r["mirror_detected"] for r in m)
    ok = sum(not r["mirror_detected"] for r in nm)
    return {"n": n, "recovered": rec, "recovered_ci": wilson(rec, n),
            "median_err_um": round(float(np.median([r["err_um"] for r in rs])), 2) if rs else None,
            "n_mirror": len(m), "mirror_hit": hit, "sens_ci": wilson(hit, len(m)),
            "n_normal": len(nm), "normal_ok": ok, "spec_ci": wilson(ok, len(nm)),
            "misses": [(f"{r['a']}-{r['b']}", r.get("ecc_mirror_margin"), r.get("mirror_margin")) for r in m if not r["mirror_detected"]],
            "false_flips": [(f"{r['a']}-{r['b']}", r.get("ecc_mirror_margin"), r.get("mirror_margin")) for r in nm if r["mirror_detected"]]}


if __name__ == "__main__":
    main()
