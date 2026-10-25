"""Bonus track, step 4: piecewise refinement of multi-piece sections (plan: BONUS_ALIGN_PLAN.md v3; Harsha OK 11:40 pm).

Sections cut through branched tissue can contain separate pieces that drifted apart on the slide, so one rigid
transform per section cannot fit them all (align-1 1-11, 22, 41, 63; align-2 1-6). Starting from the rigid stage, each
piece (connected tissue component at the display level, >= --min-frac of the section's tissue) gets its own small rigid
correction: cv2.findTransformECC (Euclidean) of the section's mask-derived field, restricted to that piece, against the
mean of its aligned neighbours' fields (k-1 and k+1, never the section itself). A correction is kept only if it stays
within bounds (--max-deg, --max-um) and raises the piece's NCC with the neighbour reference by >= --min-gain.
Single-piece sections keep their rigid transform. No cell-wall image is used (held out for evaluation).

Output: OUT/{sample}/piecewise/transforms.json = rigid transforms plus, per section, "pieces": [{"comp", "area_frac",
"centroid_px", "M", "accepted", "cc_before", "cc_after", "deg", "shift_um"}]. "comp" indexes scipy.ndimage.label(tissue)
on the cached display tissue mask (deterministic). Points not on any listed piece use the section's M.

Usage: python -I align_piecewise.py CACHE OUT SAMPLE [--min-frac 0.02 --max-deg 15 --max-um 100 --min-gain 0.01]
"""
import os, sys, re, json, glob, math, argparse
import numpy as np
import cv2
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align_register as R


def pieces(s, min_frac):
    lab, n = ndi.label(s["tissue"])
    if n == 0:
        return lab, []
    area = np.bincount(lab.ravel())[1:]
    tot = area.sum()
    out = [i + 1 for i in range(n) if area[i] / tot >= min_frac]
    return lab, [(c, float(area[c - 1] / tot)) for c in out]


def neighbour_reference(k, ks, secd, gfield, G):
    """Mean of aligned neighbour fields (k-1, k+1 in list order) on section k's display grid, plus coverage."""
    i = ks.index(k)
    s = secd[k]
    P = R.P_disp(s)
    acc = np.zeros(s["tissue"].shape, np.float32)
    cov = np.zeros(s["tissue"].shape, np.float32)
    for j in (i - 1, i + 1):
        if 0 <= j < len(ks):
            kj = ks[j]
            T = np.linalg.inv(G[k]) @ G[kj]                 # kj um -> k um
            acc += R.warp_into(gfield[kj], R.P_disp(secd[kj]), T, P, acc.shape)
            cov += R.warp_into(np.ones(gfield[kj].shape, np.float32), R.P_disp(secd[kj]), T, P, acc.shape,
                               cv2.INTER_NEAREST)
    return np.where(cov > 0, acc / np.maximum(cov, 1), 0).astype(np.float32), cov > 0


def refine_piece(gk, ref, refmask, piece_mask, P, a):
    """ECC of the piece (input) against the neighbour reference (template). Returns correction C (k um -> k um)."""
    m_in = ndi.binary_dilation(piece_mask, iterations=6).astype(np.uint8)
    # restrict the template to the region near the piece so other pieces do not pull the fit
    near = ndi.binary_dilation(piece_mask, iterations=int(a.max_um / P[0, 0]) + 6) & refmask
    tmpl = np.where(near, ref, 0).astype(np.float32)
    inp = np.where(m_in > 0, gk, 0).astype(np.float32)
    before = R.ncc(tmpl, inp, piece_mask & near)
    W = np.eye(2, 3, dtype=np.float32)
    try:
        cc, W = cv2.findTransformECC(tmpl, inp, W, cv2.MOTION_EUCLIDEAN,
                                     (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 200, 1e-6), m_in, 5)
    except cv2.error:
        return None, before, None, 0.0, 0.0
    W3 = np.vstack([W.astype(np.float64), [0, 0, 1]])
    C = P @ np.linalg.inv(W3) @ np.linalg.inv(P)
    deg = abs(math.degrees(math.atan2(W3[1, 0], W3[0, 0])))
    # shift measured at the piece centroid
    ys, xs = np.nonzero(piece_mask)
    c = P @ np.array([xs.mean(), ys.mean(), 1.0])
    shift = float(np.hypot(*(C @ c - c)[:2]))
    moved = R.warp_into(gk, P, C, P, gk.shape)
    mmask = R.warp_into(piece_mask.astype(np.uint8), P, C, P, gk.shape, cv2.INTER_NEAREST) > 0
    after = R.ncc(tmpl, moved, mmask & near)
    return C, before, after, deg, shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("sample")
    ap.add_argument("--stage", default="rigid")
    ap.add_argument("--min-frac", type=float, default=0.02)
    ap.add_argument("--max-deg", type=float, default=15.0)
    ap.add_argument("--max-um", type=float, default=100.0)
    ap.add_argument("--min-gain", type=float, default=0.01)
    a = ap.parse_args()
    paths = sorted(glob.glob(f"{a.cache}/{a.sample}_*.npz"))
    ks = [int(re.search(r"_(\d+)\.npz$", p)[1]) for p in paths]
    secd = {k: R.load_section(p) for k, p in zip(ks, paths)}
    src = json.load(open(f"{a.out}/{a.sample}/{a.stage}/transforms.json"))
    G = {s["k"]: np.vstack([np.array(s["M"]), [0, 0, 1.0]]) for s in src["sections"]}
    gfield = {k: R.disp_field(secd[k]) for k in ks}
    n_acc = n_tot = 0
    for entry in src["sections"]:
        k = entry["k"]
        s = secd[k]
        lab, pcs = pieces(s, a.min_frac)
        if len(pcs) < 2:
            continue
        ref, refmask = neighbour_reference(k, ks, secd, gfield, G)
        P = R.P_disp(s)
        out = []
        for comp, frac in pcs:
            pm = lab == comp
            C, before, after, deg, shift = refine_piece(gfield[k], ref, refmask, pm, P, a)
            ok = (C is not None and after is not None and deg <= a.max_deg and shift <= a.max_um
                  and after - before >= a.min_gain)
            ys, xs = np.nonzero(pm)
            M = G[k] @ C if ok else G[k]
            out.append({"comp": int(comp), "area_frac": round(frac, 4), "centroid_px": [float(xs.mean()), float(ys.mean())],
                        "M": [list(map(float, M[0])), list(map(float, M[1]))], "accepted": bool(ok),
                        "cc_before": None if before is None else round(before, 4),
                        "cc_after": None if after is None else round(after, 4),
                        "deg": round(deg, 2), "shift_um": round(shift, 1)})
            n_tot += 1
            n_acc += ok
            print(f"{a.sample} s{k:3d} piece {comp:3d} ({frac:.3f}) ncc {before:+.3f} -> "
                  f"{after if after is None else round(after, 3)}  rot {deg:5.1f} deg  shift {shift:6.1f} um  "
                  f"{'ACCEPT' if ok else 'keep rigid'}", flush=True)
        entry["pieces"] = out
    src["stage"] = "piecewise"
    src["piecewise_params"] = {"from": a.stage, "min_frac": a.min_frac, "max_deg": a.max_deg, "max_um": a.max_um,
                               "min_gain": a.min_gain}
    od = f"{a.out}/{a.sample}/piecewise"
    os.makedirs(od, exist_ok=True)
    json.dump(src, open(f"{od}/transforms.json.tmp", "w"), indent=1)
    os.replace(f"{od}/transforms.json.tmp", f"{od}/transforms.json")
    print(f"{a.sample}: {n_acc}/{n_tot} piece corrections accepted -> {od}/transforms.json", flush=True)


if __name__ == "__main__":
    main()
