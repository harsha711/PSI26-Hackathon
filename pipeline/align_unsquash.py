"""Bonus track, step 5: sectioning-compression ("un-squash") estimate and correction (Harsha OK ~12:10 am).

Idea: the blade compresses each section along one direction of the slide. Real cell shapes vary with anatomy, which
rotates with the organ from section to section, while compression stays fixed in the slide (image) frame. So the mean
cell-shape tensor, averaged over sections in the image frame, isolates the compression: its short axis is the
compressed direction and sqrt(lambda_max / lambda_min) the factor. Uses only the per-cell second moments from the masks
(cache "cells"), never landmarks or alignment results.

Check (split-half): estimate from odd-indexed sections, apply to even-indexed ones (and vice versa), and report the
image-frame anisotropy of the held-out half before and after.
Output: OUT/{sample}/unsquash.json and stage OUT/{sample}/{stage}_unsquash/transforms.json with M_k = G_k A_k, where
A_k stretches section k by the factor along the compressed direction about its tissue centroid (area grows by the
factor: decompression restores true area).

Usage: python -I align_unsquash.py CACHE OUT SAMPLE [--stage rigid_qc]
"""
import os, sys, re, json, glob, math, argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align_register as R


def section_tensor(cells):
    """Mean of per-cell shape tensors normalized by their trace, in (x, y) image coordinates."""
    C = np.stack([np.stack([cells[:, 5], cells[:, 6]], 1), np.stack([cells[:, 6], cells[:, 4]], 1)], 1)  # xx yx; yx yy
    tr = (cells[:, 4] + cells[:, 5])[:, None, None]
    return (C / tr).mean(0)


def estimate(tensors):
    T = np.mean(tensors, 0)
    w, v = np.linalg.eigh(T)                    # ascending: v[:, 0] = short axis (compressed direction)
    ratio = math.sqrt(w[1] / w[0])
    u = v[:, 0]
    ang = math.degrees(math.atan2(u[1], u[0])) % 180
    return u, ratio, ang


def anisotropy_after(tensors, u, s):
    """Image-frame anisotropy of the mean tensor after stretching by s along u (tensor transforms as A T A^T)."""
    A = np.eye(2) + (s - 1) * np.outer(u, u)
    T = np.mean([A @ t @ A.T / np.trace(A @ t @ A.T) for t in tensors], 0)
    w = np.linalg.eigvalsh(T)
    return math.sqrt(w[1] / w[0])


def consistency(tensors):
    """Circular consistency (0 random, 1 identical) of the per-section long-axis directions in the image frame."""
    a = []
    for t in tensors:
        w, v = np.linalg.eigh(t)
        a.append(math.atan2(v[1, 1], v[0, 1]))
    z = np.exp(2j * np.array(a))
    return float(abs(z.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("sample")
    ap.add_argument("--stage", default="rigid_qc")
    a = ap.parse_args()
    paths = sorted(glob.glob(f"{a.cache}/{a.sample}_*.npz"))
    ks = [int(re.search(r"_(\d+)\.npz$", p)[1]) for p in paths]
    secs = {k: R.load_section(p) for k, p in zip(ks, paths)}
    src = json.load(open(f"{a.out}/{a.sample}/{a.stage}/transforms.json"))
    placed = [s["k"] for s in src["sections"]]
    ks = [k for k in ks if k in placed]
    T = {k: section_tensor(secs[k]["cells"]) for k in ks}
    tens = [T[k] for k in ks]
    u, ratio, ang = estimate(tens)
    res = {"sample": a.sample, "n_sections": len(ks), "compressed_dir_deg_image": round(ang, 1),
           "factor": round(ratio, 4), "image_frame_anisotropy_before": round(anisotropy_after(tens, u, 1.0), 4),
           "image_frame_anisotropy_after": round(anisotropy_after(tens, u, ratio), 4),
           "direction_consistency_image_frame": round(consistency(tens), 3)}
    # split-half validation
    halves = {"odd": [T[k] for i, k in enumerate(ks) if i % 2], "even": [T[k] for i, k in enumerate(ks) if not i % 2]}
    sh = {}
    for fit, test in (("odd", "even"), ("even", "odd")):
        u2, r2, a2 = estimate(halves[fit])
        sh[f"fit_{fit}_test_{test}"] = {"dir_deg": round(a2, 1), "factor": round(r2, 4),
                                        "test_anisotropy_before": round(anisotropy_after(halves[test], u2, 1.0), 4),
                                        "test_anisotropy_after": round(anisotropy_after(halves[test], u2, r2), 4)}
    res["split_half"] = sh
    print(json.dumps(res, indent=1))
    # corrected stage
    out_secs = []
    for s in src["sections"]:
        k = s["k"]
        c = R.tissue_centroid_um(secs[k])
        S = np.eye(3)
        S[:2, :2] = np.eye(2) + (ratio - 1) * np.outer(u, u)
        A = R.trans(*c) @ S @ R.trans(*(-c))
        M = np.vstack([np.array(s["M"]), [0, 0, 1.0]]) @ A
        out_secs.append(dict(s, M=[list(map(float, M[0])), list(map(float, M[1]))]))
    dst = dict(src, stage=a.stage + "_unsquash", sections=out_secs, unsquash=res)
    od = f"{a.out}/{a.sample}/{a.stage}_unsquash"
    os.makedirs(od, exist_ok=True)
    json.dump(dst, open(f"{od}/transforms.json", "w"), indent=1)
    json.dump(res, open(f"{a.out}/{a.sample}/unsquash.json", "w"), indent=1)
    print("wrote", od)


if __name__ == "__main__":
    main()
