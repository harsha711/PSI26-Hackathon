"""Is run B really better than run A? Paired comparison on the same crops.

python compare.py preds/cpsam_ch0_d0 preds/finetuned_synth_real --metric AP@0.5

Prints the mean per-sample difference, a bootstrap 95% CI (resampling SAMPLES,
not crops, because crops from one sample are correlated), and the win/loss count.
Rule of thumb for the hackathon: call it an improvement only if the CI excludes 0
or B wins on clearly most samples AND the size-binned view agrees.
"""
import argparse

import numpy as np
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--metric", default="AP@0.5")
    ap.add_argument("--n-boot", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--final", action="store_true")
    x = ap.parse_args()

    A = pd.read_csv(f"{x.a}/metrics_per_crop.csv").set_index("crop")
    B = pd.read_csv(f"{x.b}/metrics_per_crop.csv").set_index("crop")
    common = A.index.intersection(B.index)
    if len(common) < len(A) or len(common) < len(B):
        print(f"warning: comparing only the {len(common)} crops both runs scored")
    A, B = A.loc[common], B.loc[common]
    import json, os
    kinds = {json.load(open(os.path.join(d, "summary.json"))).get("split") for d in (x.a, x.b)}
    if "test" in kinds and not x.final:
        raise SystemExit("these runs were scored on TEST. Choose between models on VAL; "
                         "compare on test only for the final report (--final).")

    metrics = [x.metric] + [m for m in (f"{x.metric}_small", f"{x.metric}_medium", f"{x.metric}_large",
                                        "recall@0.5_large", "AP@0.75") if m in A and m != x.metric]
    print(f"A = {x.a}\nB = {x.b}\n{len(common)} crops, {A['sample'].nunique()} samples\n")
    if A["sample"].nunique() < 4:
        print("WARNING: fewer than 4 samples - the CI below is not meaningful; judge by size bins + eyeballing.\n")
    rng = np.random.default_rng(x.seed)
    print(f"{'metric':24s} {'A':>7s} {'B':>7s} {'B-A':>7s}   95% CI (by sample)    wins/losses/ties")
    for m in metrics:
        d = pd.DataFrame({"sample": A["sample"], "a": A[m], "b": B[m]}).dropna()
        per = d.groupby("sample")[["a", "b"]].mean()
        diff = (per["b"] - per["a"]).to_numpy()
        if len(diff) == 0:
            continue
        boots = rng.choice(diff, (x.n_boot, len(diff)), replace=True).mean(1)
        lo, hi = np.percentile(boots, [2.5, 97.5])
        w, l = int((diff > 1e-9).sum()), int((diff < -1e-9).sum())
        flag = "  <-- B better" if lo > 0 else ("  <-- B worse" if hi < 0 else "")
        print(f"{m:24s} {per['a'].mean():7.3f} {per['b'].mean():7.3f} {diff.mean():+7.3f}   "
              f"[{lo:+.3f}, {hi:+.3f}]      {w}/{l}/{len(diff) - w - l}{flag}")


if __name__ == "__main__":
    main()
