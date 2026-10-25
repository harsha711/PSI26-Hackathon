"""Bonus track, step 2: rigid serial-section registration (plan: BONUS_ALIGN_PLAN.md, v3).

Pipeline per sample (sections in index order; gaps such as align-1 31/33 are simply skipped):
  1. Pairwise, for neighbours at list distance 1 and 2: coarse pose search on mask-derived fields (~6.8 um/px):
     every 2 degrees x {no mirror, mirror}; for each, the shift is found by FFT cross-correlation of the tissue masks;
     each candidate is scored on tissue Dice, signed-distance NCC, cell-size-field NCC and cell-density NCC.
     The best candidate per parity is refined with cv2.findTransformECC (Euclidean) at the display level (~1.7 um/px)
     on a smoothed field built from the masks (tissue signed distance + cell-size map), never on the cell-wall image.
  2. Mirror parity: a separate, discrete decision before the continuous solve. Default: no mirror. A section is
     flipped only if the mirror candidate wins by more than --mirror-margin against BOTH neighbours and the skip pair
     around it prefers no relative mirror.
  3. Pose graph: global rigid pose per section (reference = middle section) by robust weighted least squares over
     all pair measurements (point residuals, so no angle wrapping).
Outputs (OUT/{sample}/): pairs.json (every pair: candidates, scores, margins, overlap, refined transforms),
  rigid_chain/transforms.json (consecutive chaining only) and rigid/transforms.json (pose graph).
Transform convention: M maps a point of a section, in um (x = column * um_disp, y = row * um_disp of its display
image), to global um. Pair transform T_ij (3x3) maps section j um -> section i um.

Usage: python -I align_register.py CACHE OUT SAMPLE [--workers 2] | --fake-test SAMPLE K
"""
import os, re, json, glob, time, argparse, math
import numpy as np
import cv2
from scipy import ndimage as ndi
from scipy.optimize import least_squares

ANG_STEP = 2.0


# ---------------------------------------------------------------- loading and coordinates
def load_section(path):
    z = np.load(path)
    s = {k: z[k] for k in ("disp", "tissue", "labels_d", "f_tissue", "f_sdt", "f_size", "f_dens", "valid", "cells")}
    s["meta"] = json.loads(str(z["meta"]))
    return s


def P_disp(s):
    """pixel (col, row) at display level -> section um."""
    u = s["meta"]["um_disp"]
    return np.array([[u, 0, 0], [0, u, 0], [0, 0, 1.0]])


def P_field(s):
    u, F = s["meta"]["um_disp"], s["meta"]["field_factor"]
    o = (F - 1) / 2 * u          # field pixel c covers display pixels F*c .. F*c+F-1
    return np.array([[F * u, 0, o], [0, F * u, o], [0, 0, 1.0]])


def rigid(theta_deg, tx=0.0, ty=0.0, mirror=False):
    t = math.radians(theta_deg)
    c, s_ = math.cos(t), math.sin(t)
    R = np.array([[c, -s_, tx], [s_, c, ty], [0, 0, 1.0]])
    if mirror:
        R = R @ np.diag([1.0, -1.0, 1.0])
    return R


def trans(tx, ty):
    return np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1.0]])


def warp_into(img, src_P, T, dst_P, dst_shape, interp=cv2.INTER_LINEAR, border=0):
    """Resample img (pixel->um given by src_P) through T (src um -> dst um) onto a grid with pixel->um dst_P."""
    Minv = np.linalg.inv(src_P) @ np.linalg.inv(T) @ dst_P        # dst pixel -> src pixel
    return cv2.warpAffine(img, Minv[:2], (dst_shape[1], dst_shape[0]), flags=interp | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=border)


def tissue_centroid_um(s):
    ys, xs = np.nonzero(s["f_tissue"] > 0.5)
    p = P_field(s) @ np.array([xs.mean(), ys.mean(), 1.0])
    return p[:2]


def tissue_radius_um(s):
    ys, xs = np.nonzero(s["f_tissue"] > 0.5)
    P = P_field(s)
    pts = np.stack([xs * P[0, 0] + P[0, 2], ys * P[1, 1] + P[1, 2]], 1)
    c = pts.mean(0)
    return float(np.sqrt(((pts - c) ** 2).sum(1)).max())


# ---------------------------------------------------------------- scoring
def ncc(a, b, m):
    if m.sum() < 20:
        return 0.0
    a, b = a[m], b[m]
    a = a - a.mean()
    b = b - b.mean()
    d = math.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else 0.0


def score_fields(A, B):
    """A, B: dicts of field arrays on the same grid (t, sdt, size, dens, valid)."""
    v = A["valid"] & B["valid"]
    ta, tb = (A["t"] > 0.5) & v, (B["t"] > 0.5) & v
    inter, na, nb = (ta & tb).sum(), ta.sum(), tb.sum()
    dice = 2 * inter / max(na + nb, 1)
    union = (ta | tb)
    s_sdt = ncc(A["sdt"], B["sdt"], ndi.binary_dilation(union, iterations=3) & v)
    both = ta & tb
    s_size = ncc(A["size"], B["size"], both)
    s_dens = ncc(A["dens"], B["dens"], both)
    total = 0.4 * dice + 0.2 * s_sdt + 0.25 * s_size + 0.15 * s_dens
    overlap = inter / max(min(na, nb), 1)
    return total, {"dice": round(float(dice), 4), "sdt": round(s_sdt, 4), "size": round(s_size, 4),
                   "dens": round(s_dens, 4), "overlap": round(float(overlap), 4)}


# ---------------------------------------------------------------- coarse search
def pair_canvas(sA, sB):
    """Square grid in A's um space, centred on A's tissue centroid, at field resolution."""
    u = P_field(sA)[0, 0]
    L = 2.3 * max(tissue_radius_um(sA), tissue_radius_um(sB))
    n = int(math.ceil(L / u)) | 1
    cA = tissue_centroid_um(sA)
    x0 = cA - (n - 1) / 2 * u
    P = np.array([[u, 0, x0[0]], [0, u, x0[1]], [0, 0, 1.0]])
    return P, (n, n)


def fields_on(s, T, P, shape):
    Pf = P_field(s)
    w = lambda a, i=cv2.INTER_LINEAR: warp_into(a.astype(np.float32), Pf, T, P, shape, i)
    return {"t": w(s["f_tissue"]), "sdt": w(s["f_sdt"]), "size": w(s["f_size"]), "dens": w(s["f_dens"]),
            "valid": w(s["valid"].astype(np.uint8), cv2.INTER_NEAREST).astype(bool)}


def coarse_search(sA, sB, max_shift_frac=0.3):
    P, shape = pair_canvas(sA, sB)
    u = P[0, 0]
    A = fields_on(sA, np.eye(3), P, shape)
    A["valid"] &= True
    cA, cB = tissue_centroid_um(sA), tissue_centroid_um(sB)
    a2 = np.where(A["valid"], 2 * (A["t"] > 0.5) - 1.0, 0)
    FA = np.fft.rfft2(a2)
    lim = int(max_shift_frac * shape[0])
    cands = []
    for mirror in (False, True):
        for th in np.arange(0, 360, ANG_STEP):
            T = trans(*cA) @ rigid(th, mirror=mirror) @ trans(*(-cB))
            B = fields_on(sB, T, P, shape)
            b2 = np.where(B["valid"], 2 * (B["t"] > 0.5) - 1.0, 0)
            cc = np.fft.irfft2(FA * np.conj(np.fft.rfft2(b2)), s=shape)
            cc = np.fft.fftshift(cc)
            c0 = shape[0] // 2
            win = cc[c0 - lim:c0 + lim + 1, c0 - lim:c0 + lim + 1]
            iy, ix = np.unravel_index(np.argmax(win), win.shape)
            dy, dx = iy - lim, ix - lim               # B must move by (dx, dy) pixels to match A
            T2 = trans(dx * u, dy * u) @ T
            B2 = fields_on(sB, T2, P, shape)
            sc, parts = score_fields(A, B2)
            cands.append({"theta": float(th), "mirror": mirror, "score": round(float(sc), 4), "parts": parts,
                          "T": T2})
    return cands


def best_by_parity(cands):
    out = {}
    for m in (False, True):
        c = [x for x in cands if x["mirror"] == m]
        c.sort(key=lambda x: -x["score"])
        best = c[0]
        # rotation margin: best minus best candidate more than 20 degrees away (same parity)
        far = [x for x in c if min(abs(x["theta"] - best["theta"]), 360 - abs(x["theta"] - best["theta"])) > 20]
        out[m] = dict(best, margin_rot=round(best["score"] - far[0]["score"], 4) if far else None,
                      runner_up_theta=far[0]["theta"] if far else None)
    return out


# ---------------------------------------------------------------- display-level refinement (ECC)
def disp_field(s, sigma=2.0):
    """Mask-derived image for refinement: tissue signed distance (tanh) + standardized cell-size map."""
    t = s["tissue"]
    sdt = ndi.distance_transform_edt(t) - ndi.distance_transform_edt(~t)
    a = np.tanh(sdt / 12.0).astype(np.float32)
    cells = s["cells"]
    lut = np.zeros(int(cells[:, 0].max()) + 2, np.float32)
    lut[cells[:, 0].astype(int)] = np.log(np.maximum(cells[:, 1], 1))
    lab = s["labels_d"]
    sz = lut[np.clip(lab, 0, len(lut) - 1)]
    has = (lab > 0).astype(np.float32)
    num = cv2.GaussianBlur(sz * has, (0, 0), 4)
    den = cv2.GaussianBlur(has, (0, 0), 4)
    z = np.where(den > 0.2, num / np.maximum(den, 1e-6), 0)
    if t.any():
        med, sd = np.median(z[t]), np.std(z[t]) + 1e-6
        z = np.where(t, np.clip((z - med) / sd, -2.5, 2.5) / 2.5, 0)
    g = 0.5 * a + 0.5 * z.astype(np.float32)
    return cv2.GaussianBlur(g, (0, 0), sigma)


def ecc_refine(sA, sB, T, gA=None, gB=None, iters=150):
    gA = disp_field(sA) if gA is None else gA
    gB = disp_field(sB) if gB is None else gB
    PA, PB = P_disp(sA), P_disp(sB)
    shape = gA.shape
    Bw = warp_into(gB, PB, T, PA, shape)
    vB = warp_into(np.ones(gB.shape, np.uint8), PB, T, PA, shape, cv2.INTER_NEAREST)
    mask = (vB > 0).astype(np.uint8)
    W = np.eye(2, 3, dtype=np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, iters, 1e-6)
    try:
        cc, W = cv2.findTransformECC(gA, Bw, W, cv2.MOTION_EUCLIDEAN, crit, mask, 5)
    except cv2.error:
        return T, None
    W3 = np.vstack([W.astype(np.float64), [0, 0, 1]])      # A pixel -> Bw pixel
    # Bw pixel x corresponds to A um (PA x); the point of B shown there is T^-1 PA x.
    # Refined: A pixel x matches B point T^-1 PA W x  => new T' = PA W^-1 PA^-1 T
    Tn = PA @ np.linalg.inv(W3) @ np.linalg.inv(PA) @ T
    return Tn, float(cc)


# ---------------------------------------------------------------- pairs
def ecc_margin(r):
    """Mirror evidence from the display-level refinement: ECC(mirror) - ECC(normal); failed ECC counts as -1."""
    a = r["normal"]["ecc_cc"] if r["normal"]["ecc_cc"] is not None else -1.0
    b = r["mirror"]["ecc_cc"] if r["mirror"]["ecc_cc"] is not None else -1.0
    return round(b - a, 4)


# Set from perturbation tests only (align_eval --perturb), never from landmarks. "both": the mirror must win on the
# display-level ECC AND on the coarse field score. ECC alone false-flipped irregular sections (align-1 3, 41).
MIRROR_RULE = {"key": "both", "margin": 0.0}


def mirror_evidence(r):
    if MIRROR_RULE["key"] == "ecc":
        return ecc_margin(r)
    if MIRROR_RULE["key"] == "score":
        return r["mirror_margin"]
    return min(ecc_margin(r), r["mirror_margin"])


def register_pair(sA, sB, gA=None, gB=None):
    t0 = time.time()
    cands = coarse_search(sA, sB)
    bp = best_by_parity(cands)
    res = {}
    for m in (False, True):
        b = bp[m]
        Tr, cc = ecc_refine(sA, sB, b["T"], gA, gB)
        res["mirror" if m else "normal"] = {
            "theta_coarse": b["theta"], "score": b["score"], "parts": b["parts"], "margin_rot": b["margin_rot"],
            "runner_up_theta": b["runner_up_theta"], "ecc_cc": cc, "T": Tr.tolist(), "T_coarse": b["T"].tolist(),
            "theta_refined": round(math.degrees(math.atan2(Tr[1, 0], Tr[0, 0])) % 360, 3)}
    top = sorted(cands, key=lambda x: -x["score"])[:8]
    res["top"] = [{"theta": c["theta"], "mirror": c["mirror"], "score": c["score"]} for c in top]
    res["mirror_margin"] = round(bp[True]["score"] - bp[False]["score"], 4)
    res["ecc_mirror_margin"] = ecc_margin(res)
    res["seconds"] = round(time.time() - t0, 1)
    return res


# ---------------------------------------------------------------- parity + pose graph
def decide_parity(ks, pairs, margin):
    """pairs[(i, j)] with i<j list positions. Returns per-position mirror flag (relative to section 0) and notes."""
    n = len(ks)
    rel = np.zeros(n, bool)          # rel[j]: section j mirrored relative to j-1
    notes = {}
    for j in range(1, n):
        d1 = mirror_evidence(pairs[(j - 1, j)])
        d2 = mirror_evidence(pairs[(j, j + 1)]) if (j, j + 1) in pairs else None
        skip = mirror_evidence(pairs[(j - 1, j + 1)]) if (j - 1, j + 1) in pairs else None
        if d1 > margin:
            notes[ks[j]] = f"mirror evidence ({MIRROR_RULE['key']}) vs previous {d1:+.3f}"
            if d2 is not None and d2 > margin and (skip is None or skip < 0):
                rel[j] = True        # j alone is flipped relative to both neighbours
                notes[ks[j]] += " -> FLIPPED (confirmed by next and skip pair)"
    # rel marks single flipped sections; a flipped section's successor is flipped back relative to it
    par = np.zeros(n, bool)
    for j in range(n):
        par[j] = rel[j]
    return par, notes


def chain_poses(n, ref, Tpair, par):
    """Global G_j by chaining consecutive pairs outward from ref. Tpair[(i,j)] maps j -> i."""
    G = [None] * n
    G[ref] = np.eye(3)
    for j in range(ref + 1, n):
        G[j] = G[j - 1] @ Tpair[(j - 1, j)]
    for j in range(ref - 1, -1, -1):
        G[j] = G[j + 1] @ np.linalg.inv(Tpair[(j, j + 1)])
    return G


def pose_params(G):
    # G = [R S | t]; with parity known, theta from the first column
    return math.atan2(G[1, 0], G[0, 0]), G[0, 2], G[1, 2]


def solve_pose_graph(n, ref, Tpair, wpair, par, pts):
    G0 = chain_poses(n, ref, Tpair, par)
    S = [np.diag([1.0, -1.0, 1.0]) if par[j] != par[ref] else np.eye(3) for j in range(n)]
    free = [j for j in range(n) if j != ref]
    x0 = []
    for j in free:
        GS = G0[j] @ np.linalg.inv(S[j])           # rotation part
        x0 += list(pose_params(GS))

    def build(x):
        G = [None] * n
        G[ref] = np.eye(3)
        for q, j in enumerate(free):
            th, tx, ty = x[3 * q:3 * q + 3]
            c, s_ = math.cos(th), math.sin(th)
            G[j] = np.array([[c, -s_, tx], [s_, c, ty], [0, 0, 1.0]]) @ S[j]
        return G

    keys = list(Tpair)

    def resid(x):
        G = build(x)
        r = []
        for (i, j) in keys:
            p = pts[j]                                   # (3, m) homogeneous points of section j
            r.append((wpair[(i, j)] * (G[i] @ Tpair[(i, j)] @ p - G[j] @ p)[:2]).ravel())
        return np.concatenate(r)

    sol = least_squares(resid, np.array(x0), loss="soft_l1", f_scale=20.0, max_nfev=200)
    return build(sol.x), G0, sol


def section_points(s, r=150.0):
    c = tissue_centroid_um(s)
    P = [c, c + [r, 0], c + [-r, 0], c + [0, r], c + [0, -r]]
    return np.array([[p[0], p[1], 1.0] for p in P]).T


def solve_sample(ks, secs, pairs_res, mirror_margin):
    n = len(ks)
    ref = n // 2
    pairs = {(i, j): pairs_res[(i, j)] for (i, j) in pairs_res}
    par, notes = decide_parity(ks, pairs, mirror_margin)
    Tpair, wpair = {}, {}
    for (i, j), r in pairs.items():
        rel_m = bool(par[i] != par[j])
        e = r["mirror" if rel_m else "normal"]
        Tpair[(i, j)] = np.array(e["T"])
        w = max(e["score"], 0.05) * (1.0 if j - i == 1 else 0.7)
        if e["ecc_cc"] is None:
            w *= 0.5
        wpair[(i, j)] = w
    pts = [section_points(s) for s in secs]
    G, Gchain, sol = solve_pose_graph(n, ref, Tpair, wpair, par, pts)
    # per-pair residual after the solve (um, mean over the 5 points)
    resid = {}
    for (i, j) in Tpair:
        d = (G[i] @ Tpair[(i, j)] @ pts[j] - G[j] @ pts[j])[:2]
        resid[f"{ks[i]}-{ks[j]}"] = round(float(np.sqrt((d ** 2).sum(0)).mean()), 2)
    return G, Gchain, par, notes, resid, sol


def write_transforms(path, sample, stage, ks, G, par, notes, extra=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    secs = []
    for j, k in enumerate(ks):
        secs.append({"k": int(k), "M": [list(map(float, G[j][0])), list(map(float, G[j][1]))],
                     "mirror": bool(np.linalg.det(G[j][:2, :2]) < 0), "flag": notes.get(k, "")})
    d = {"sample": sample, "stage": stage, "sections": secs}
    if extra:
        d.update(extra)
    tmp = path + ".tmp"
    json.dump(d, open(tmp, "w"), indent=1)
    os.replace(tmp, path)


# ---------------------------------------------------------------- driver
def qc_exclude(paths, ratio=2.0):
    """Input QC: a section whose cell count exceeds `ratio` x the median of its neighbours (k-2..k+2) is flagged as a
    defective image (align-1 s41 holds several copies of the organ; seen by eye 11:45 pm)."""
    ks = [int(re.search(r"_(\d+)\.npz$", p)[1]) for p in paths]
    n = [json.loads(str(np.load(p)["meta"]))["n_cells"] for p in paths]
    bad = {}
    for i, k in enumerate(ks):
        nb = [n[j] for j in range(max(0, i - 2), min(len(ks), i + 3)) if j != i]
        if nb and n[i] > ratio * np.median(nb):
            bad[k] = f"QC: {n[i]} cells > {ratio} x neighbour median {int(np.median(nb))}"
    return bad


def run_sample(cache, out, sample, mirror_margin, max_gap=2, qc=False, suffix=""):
    paths = sorted(glob.glob(f"{cache}/{sample}_*.npz"))
    excluded = qc_exclude(paths) if qc else {}
    if excluded:
        print(f"{sample}: excluded by input QC: {excluded}", flush=True)
    paths = [p for p in paths if int(re.search(r"_(\d+)\.npz$", p)[1]) not in excluded]
    ks = [int(re.search(r"_(\d+)\.npz$", p)[1]) for p in paths]
    secs = [load_section(p) for p in paths]
    gs = [disp_field(s) for s in secs]
    odir = f"{out}/{sample}"
    os.makedirs(odir, exist_ok=True)
    pairs_path = f"{odir}/pairs.json"
    done = {}
    if os.path.exists(pairs_path):
        for key, v in json.load(open(pairs_path)).items():
            a, b = map(int, key.split("-"))
            if a in ks and b in ks and ks.index(b) - ks.index(a) <= max_gap:
                done[(ks.index(a), ks.index(b))] = v
    allpairs = dict(json.load(open(pairs_path))) if os.path.exists(pairs_path) else {}
    n = len(ks)
    for gap in range(1, max_gap + 1):
        for i in range(n - gap):
            j = i + gap
            if (i, j) in done:
                continue
            r = register_pair(secs[i], secs[j], gs[i], gs[j])
            done[(i, j)] = r
            nm = r["normal"]
            print(f"{sample} {ks[i]:3d}<-{ks[j]:3d} theta {nm['theta_refined']:7.2f} score {nm['score']:.3f} "
                  f"dice {nm['parts']['dice']:.3f} size {nm['parts']['size']:+.3f} ecc {nm['ecc_cc']} "
                  f"rot-margin {nm['margin_rot']} mirror-margin {r['mirror_margin']:+.3f} {r['seconds']} s", flush=True)
            allpairs[f"{ks[i]}-{ks[j]}"] = r
            tmp = pairs_path + ".tmp"
            json.dump(allpairs, open(tmp, "w"))
            os.replace(tmp, pairs_path)
    G, Gchain, par, notes, resid, sol = solve_sample(ks, secs, done, mirror_margin)
    write_transforms(f"{odir}/rigid{suffix}/transforms.json", sample, "rigid" + suffix, ks, G, par, notes,
                     {"pair_residual_um": resid, "solver_cost": float(sol.cost), "mirror_rule": dict(MIRROR_RULE),
                      "excluded": excluded})
    write_transforms(f"{odir}/rigid_chain{suffix}/transforms.json", sample, "rigid_chain" + suffix, ks, Gchain, par,
                     notes, {"excluded": excluded})
    print(f"{sample}: flipped sections {[k for k, p in zip(ks, par) if p]}; median pair residual "
          f"{np.median(list(resid.values())):.2f} um; worst {sorted(resid.items(), key=lambda x: -x[1])[:5]}", flush=True)


# ---------------------------------------------------------------- fake-stack test
def warp_section(s, M):
    """New section = s moved by M (s um -> new um), on a canvas large enough to hold it. Returns new dict."""
    Pd = P_disp(s)
    h, w = s["disp"].shape
    corners = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1.0]]).T
    c = M @ Pd @ corners
    lo = c[:2].min(1)
    M2 = trans(-lo[0], -lo[1]) @ M
    u = s["meta"]["um_disp"]
    F = s["meta"]["field_factor"]
    nw, nh = int(math.ceil((c[0].max() - lo[0]) / u)) + 2, int(math.ceil((c[1].max() - lo[1]) / u)) + 2
    nw, nh = (nw // F + 1) * F, (nh // F + 1) * F
    t = dict(s)
    t["meta"] = dict(s["meta"])
    Pd2 = Pd
    t["disp"] = warp_into(s["disp"], Pd, M2, Pd2, (nh, nw))
    t["tissue"] = warp_into(s["tissue"].astype(np.uint8), Pd, M2, Pd2, (nh, nw), cv2.INTER_NEAREST).astype(bool)
    t["labels_d"] = warp_into(s["labels_d"].astype(np.float32), Pd, M2, Pd2, (nh, nw), cv2.INTER_NEAREST).astype(np.int32)
    Pf = P_field(s)
    fs = (nh // F, nw // F)
    for k in ("f_tissue", "f_sdt", "f_size", "f_dens"):
        t[k] = warp_into(s[k].astype(np.float32), Pf, M2, Pf, fs)
    t["f_sdt"] = np.where(warp_into(np.ones(s["f_sdt"].shape, np.uint8), Pf, M2, Pf, fs, cv2.INTER_NEAREST) > 0,
                          t["f_sdt"], -30).astype(np.float32)
    t["valid"] = warp_into(s["valid"].astype(np.uint8), Pf, M2, Pf, fs, cv2.INTER_NEAREST).astype(bool)
    return t, M2


def fake_test(cache, sample, k, n=6, seed=0, mirror_at=3):
    rng = np.random.default_rng(seed)
    base = load_section(f"{cache}/{sample}_{k:03d}.npz")
    secs, Ms = [], []
    for j in range(n):
        M = rigid(rng.uniform(0, 360), rng.uniform(-400, 400), rng.uniform(-400, 400), mirror=(j == mirror_at))
        sj, M2 = warp_section(base, M)
        secs.append(sj)
        Ms.append(M2)                    # base um -> fake j um
    ks = list(range(1, n + 1))
    gs = [disp_field(s) for s in secs]
    pairs = {}
    for gap in (1, 2):
        for i in range(n - gap):
            pairs[(i, i + gap)] = register_pair(secs[i], secs[i + gap], gs[i], gs[i + gap])
    G, Gchain, par, notes, resid, sol = solve_sample(ks, secs, pairs, mirror_margin=0.05)
    # truth: fake j -> fake i is Ms[i] Ms[j]^-1 ; check G_i^-1 G_j against it on tissue points
    errs, pair_errs = [], []
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            p = section_points(secs[j], 300.0)
            d = (np.linalg.inv(G[i]) @ G[j] @ p - Ms[i] @ np.linalg.inv(Ms[j]) @ p)[:2]
            errs.append(np.sqrt((d ** 2).sum(0)).max())
    for (i, j), r in pairs.items():
        rel_m = bool(par[i] != par[j])
        T = np.array(r["mirror" if rel_m else "normal"]["T"])
        p = section_points(secs[j], 300.0)
        d = (T @ p - Ms[i] @ np.linalg.inv(Ms[j]) @ p)[:2]
        pair_errs.append(round(float(np.sqrt((d ** 2).sum(0)).max()), 2))
    truth_par = [j == mirror_at for j in range(n)]
    print("fake test:", sample, k, "pair max errors um", pair_errs)
    print("  parity found", list(map(bool, par)), "truth", truth_par, "notes", notes)
    print(f"  global max error {max(errs):.2f} um, median {np.median(errs):.2f} um (cell ~9 um)")
    ok = max(errs) < 10 and list(map(bool, par)) == truth_par
    print("FAKE TEST", "PASS" if ok else "FAIL", flush=True)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out", nargs="?")
    ap.add_argument("sample", nargs="?")
    ap.add_argument("--mirror-margin", type=float, default=None, help="threshold on the mirror evidence")
    ap.add_argument("--mirror-key", choices=["both", "ecc", "score"], default="both")
    ap.add_argument("--qc", action="store_true", help="exclude sections failing the input QC (cell-count rule)")
    ap.add_argument("--suffix", default="", help="stage-name suffix for the outputs (e.g. _qc)")
    ap.add_argument("--fake-test", nargs=2, metavar=("SAMPLE", "K"))
    a = ap.parse_args()
    MIRROR_RULE["key"] = a.mirror_key
    if a.mirror_margin is not None:
        MIRROR_RULE["margin"] = a.mirror_margin
    if a.fake_test:
        ok = fake_test(a.cache, a.fake_test[0], int(a.fake_test[1]))
        raise SystemExit(0 if ok else 1)
    run_sample(a.cache, a.out, a.sample, MIRROR_RULE["margin"], qc=a.qc, suffix=a.suffix)


if __name__ == "__main__":
    main()
