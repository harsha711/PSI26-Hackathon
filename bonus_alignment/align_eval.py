"""Bonus track, step 3: evaluation of serial-section alignment (plan: BONUS_ALIGN_PLAN.md, v3).

Stages compared: none (raw canvases, identity), centre (tissue centroids moved to the origin), and every stage
directory under OUT/{sample}/ that holds a transforms.json (e.g. rigid_chain, rigid).

Evidence, labelled as in the plan:
  landmarks   MAIN accuracy evidence: distance between clicked corresponding structures after each stage (um and cell
              diameters), plus the "oracle" floor = residual of the best rigid fit to the clicks themselves (no rigid
              method can beat it: it holds click noise plus true shape change), plus the click-noise floor from the
              repeated pairs (difference of the two rigid fits).
  neighbours  per consecutive pair: tissue Dice (OPTIMIZED, reported for completeness), overlap, and cell-wall NCC at
              2-4 cell scale inside eroded common tissue (SUPPORTING only: masks were segmented from these images).
  cycle       raw pair estimates: T(i,i+1) T(i+1,i+2) vs T(i,i+2), um on tissue points (PRECISION, not accuracy).
  perturb     real neighbour pairs, moving section perturbed by a known rotation/shift (some mirrored), re-registered;
              error vs the unperturbed solution (ROBUSTNESS / capture range, not accuracy).
  physical    per section: median cell area (um^2) and cell-shape anisotropy; transform determinant per stage.

Usage: python -I align_eval.py CACHE OUT SAMPLE [--landmarks DIR] [--perturb N]
"""
import os, re, sys, json, glob, math, argparse, time
import numpy as np
import cv2
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import align_register as R


def load_stage(path):
    d = json.load(open(path))
    return {s["k"]: np.vstack([np.array(s["M"]), [0, 0, 1.0]]) for s in d["sections"]}


def load_pieces(path):
    """Accepted per-piece transforms of a piecewise stage: {k: {comp: M}} (empty for other stages)."""
    d = json.load(open(path))
    out = {}
    for s in d["sections"]:
        acc = {p["comp"]: np.vstack([np.array(p["M"]), [0, 0, 1.0]]) for p in s.get("pieces", []) if p["accepted"]}
        if acc:
            out[s["k"]] = acc
    return out


_LAB = {}


def comp_labels(k, s):
    if k not in _LAB:
        lab, _ = ndi.label(s["tissue"])
        _LAB[k] = lab
    return _LAB[k]


def point_M(k, s, G, pcs, xy_px):
    """Transform for a display-pixel point of section k: its piece's M if that piece was corrected, else G[k]."""
    if not pcs or k not in pcs:
        return G[k]
    lab = comp_labels(k, s)
    x, y = int(round(xy_px[0])), int(round(xy_px[1]))
    h, w = lab.shape
    r = 6
    win = lab[max(0, y - r):min(h, y + r + 1), max(0, x - r):min(w, x + r + 1)]
    c = lab[min(max(y, 0), h - 1), min(max(x, 0), w - 1)]
    if c == 0 and (win > 0).any():
        vals, cnt = np.unique(win[win > 0], return_counts=True)
        c = vals[np.argmax(cnt)]
    return pcs[k].get(int(c), G[k])


def render_global(k, s, G, pcs, img, Pg, shape, interp=cv2.INTER_LINEAR):
    """Warp a display-level array of section k into a global grid (pixel->um Pg), piece by piece if needed."""
    P = R.P_disp(s)
    if not pcs or k not in pcs:
        return R.warp_into(img, P, G[k], Pg, shape, interp)
    lab = comp_labels(k, s)
    moved = np.isin(lab, list(pcs[k].keys()))
    out = R.warp_into(np.where(moved, 0, img).astype(img.dtype), P, G[k], Pg, shape, interp)
    for c, M in pcs[k].items():
        part = R.warp_into(np.where(lab == c, img, 0).astype(img.dtype), P, M, Pg, shape, interp)
        out = np.where(part > 0, part, out)
    return out


def baseline(kind, ks, secs):
    out = {}
    for k, s in zip(ks, secs):
        if kind == "none":
            out[k] = np.eye(3)
        else:
            c = R.tissue_centroid_um(s)
            out[k] = R.trans(-c[0], -c[1])
    return out


def cell_diam_um(secs):
    a = np.median([s["meta"]["median_cell_area_um2"] for s in secs])
    return 2 * math.sqrt(a / math.pi)


# ---------------------------------------------------------------- landmarks
def load_clicks(lm_dir, sample):
    tp, cp = f"{lm_dir}/tasks.json", f"{lm_dir}/clicks.json"
    if not (os.path.exists(tp) and os.path.exists(cp)):
        return []
    tasks = {t["id"]: t for t in json.load(open(tp))}
    clicks = json.load(open(cp))
    out = []
    for key, v in clicks.items():
        if not key.startswith("task"):
            continue
        t = tasks[v["task"]["id"]]
        if t["sample"] != sample:
            continue
        pts = [(p["left"], p["right"]) for p in v["points"] if p.get("right")]
        nomatch = sum(1 for p in v["points"] if p.get("nomatch"))
        if pts:
            ka, kb = int(t["left"].split("_")[1]), int(t["right"].split("_")[1])
            out.append({"id": t["id"], "repeat_of": t["repeat_of"], "a": ka, "b": kb,
                        "pa": np.array([q[0] for q in pts]) - 0.5, "pb": np.array([q[1] for q in pts]) - 0.5,
                        "nomatch": nomatch})
    return out


def fit_rigid(P, Q, allow_mirror=True):
    """Least-squares rigid (optionally improper) transform mapping Q -> P (both (n,2))."""
    mp, mq = P.mean(0), Q.mean(0)
    H = (Q - mq).T @ (P - mp)
    U, S, Vt = np.linalg.svd(H)
    Rm = Vt.T @ U.T
    if not allow_mirror and np.linalg.det(Rm) < 0:
        Vt[-1] *= -1
        Rm = Vt.T @ U.T
    t = mp - Rm @ mq
    T = np.eye(3)
    T[:2, :2], T[:2, 2] = Rm, t
    return T


def landmark_eval(clicks, stages, secd, cd, stage_pcs=None):
    stage_pcs = stage_pcs or {}
    res = {"n_pairs": len(clicks), "n_points": int(sum(len(c["pa"]) for c in clicks)),
           "n_nomatch": int(sum(c["nomatch"] for c in clicks)), "stages": {}, "per_pair": []}
    errs = {st: [] for st in stages}
    oracle = []
    for c in clicks:
        sa, sb = secd[c["a"]], secd[c["b"]]
        A = (R.P_disp(sa) @ np.c_[c["pa"], np.ones(len(c["pa"]))].T)
        B = (R.P_disp(sb) @ np.c_[c["pb"], np.ones(len(c["pb"]))].T)
        row = {"id": c["id"], "a": c["a"], "b": c["b"], "n": len(c["pa"]), "repeat_of": c["repeat_of"]}
        for st, G in stages.items():
            pcs = stage_pcs.get(st)
            Ga = np.stack([point_M(c["a"], sa, G, pcs, q) for q in c["pa"]])
            Gb = np.stack([point_M(c["b"], sb, G, pcs, q) for q in c["pb"]])
            d = (np.einsum("nij,jn->in", Ga, A) - np.einsum("nij,jn->in", Gb, B))[:2]
            e = np.sqrt((d ** 2).sum(0))
            if c["repeat_of"] is None:
                errs[st] += list(e)
            row[st] = round(float(np.median(e)), 2)
            row[st + "_pts"] = [round(float(x), 1) for x in e]
        if len(c["pa"]) >= 3:
            T = fit_rigid(A[:2].T, B[:2].T)
            e = np.sqrt((((T @ B) - A)[:2] ** 2).sum(0))
            if c["repeat_of"] is None:
                oracle += list(e)
            row["oracle_rigid"] = round(float(np.median(e)), 2)
            row["T_fit"] = T
        res["per_pair"].append(row)
    # oracle_rigid = least-squares rigid fit to the clicks of each pair: a valid lower bound on RMS for ANY rigid
    # alignment (not on the median, which it does not minimize; with a few off-by-one-lobe clicks its median is worse)
    for st, e in list(errs.items()) + [("oracle_rigid", oracle)]:
        if e:
            e = np.array(e)
            res["stages"][st] = {"median_um": round(float(np.median(e)), 2), "rms_um": round(float(np.sqrt((e ** 2).mean())), 2),
                                 "p90_um": round(float(np.percentile(e, 90)), 2),
                                 "median_cells": round(float(np.median(e) / cd), 2),
                                 "within_2cells": round(float((e < 2 * cd).mean()), 3),
                                 "within_5cells": round(float((e < 5 * cd).mean()), 3), "n": int(len(e))}
    # click-noise floor: two rigid fits of the same pair, compared on that pair's tissue points
    noise = []
    for r in res["per_pair"]:
        if r["repeat_of"] is not None and "T_fit" in r:
            r0 = [q for q in res["per_pair"] if q["id"] == r["repeat_of"] and "T_fit" in q]
            if r0:
                p = R.section_points(secd[r["b"]], 300.0)
                d = (r["T_fit"] @ p - r0[0]["T_fit"] @ p)[:2]
                noise.append(float(np.sqrt((d ** 2).sum(0)).mean()))
    res["click_noise_um"] = [round(x, 2) for x in noise]
    for r in res["per_pair"]:
        r.pop("T_fit", None)
    return res


# ---------------------------------------------------------------- neighbours
def neighbour_eval_global(ks, secd, G, pcs, cd, only=None):
    """Same metrics as neighbour_eval, but both sections rendered piece-by-piece into a shared global grid."""
    out = []
    for a, b in zip(ks, ks[1:]):
        if only is not None and a not in only and b not in only:
            continue
        sa, sb = secd[a], secd[b]
        u = R.P_disp(sa)[0, 0]
        pts = []
        for k, s_ in ((a, sa), (b, sb)):
            h, w = s_["tissue"].shape
            Pk = R.P_disp(s_)
            c = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1.0]]).T
            for M in [G[k]] + list((pcs or {}).get(k, {}).values()):
                pts.append((M @ Pk @ c)[:2])
        pts = np.concatenate(pts, 1)
        lo, hi = pts.min(1) - 50, pts.max(1) + 50
        shape = (int((hi[1] - lo[1]) / u) + 1, int((hi[0] - lo[0]) / u) + 1)
        Pg = np.array([[u, 0, lo[0]], [0, u, lo[1]], [0, 0, 1.0]])
        ta = render_global(a, sa, G, pcs, sa["tissue"].astype(np.uint8), Pg, shape, cv2.INTER_NEAREST) > 0
        tb = render_global(b, sb, G, pcs, sb["tissue"].astype(np.uint8), Pg, shape, cv2.INTER_NEAREST) > 0
        inter, na, nb = (ta & tb).sum(), ta.sum(), tb.sum()
        r = {"a": a, "b": b, "dice": round(float(2 * inter / max(na + nb, 1)), 4),
             "overlap": round(float(inter / max(min(na, nb), 1)), 4)}
        ia = render_global(a, sa, G, pcs, sa["disp"].astype(np.float32), Pg, shape)
        ib = render_global(b, sb, G, pcs, sb["disp"].astype(np.float32), Pg, shape)
        core = ndi.binary_erosion(ta & tb, iterations=max(1, int(round(2 * cd / u))))
        for name, cells in (("ncc_wall_1cell", 1), ("ncc_wall_3cell", 3)):
            sig = cells * cd / u
            r[name] = (round(R.ncc(cv2.GaussianBlur(ia, (0, 0), sig), cv2.GaussianBlur(ib, (0, 0), sig), core), 4)
                       if core.sum() > 50 else None)
        out.append(r)
    return out


def neighbour_eval(ks, secd, G, cd, max_pairs=None):
    out = []
    for a, b in zip(ks, ks[1:]):
        sa, sb = secd[a], secd[b]
        T = np.linalg.inv(G[a]) @ G[b]                # b um -> a um
        PA, PB = R.P_disp(sa), R.P_disp(sb)
        shp = sa["disp"].shape
        tb = R.warp_into(sb["tissue"].astype(np.uint8), PB, T, PA, shp, cv2.INTER_NEAREST) > 0
        ta = sa["tissue"]
        inter, na, nb = (ta & tb).sum(), ta.sum(), sb["tissue"].sum()
        dice = 2 * inter / max(na + nb, 1)
        ov = inter / max(min(na, nb), 1)
        ia = sa["disp"].astype(np.float32)
        ib = R.warp_into(sb["disp"].astype(np.float32), PB, T, PA, shp)
        core = ndi.binary_erosion(ta & tb, iterations=max(1, int(round(2 * cd / PA[0, 0]))))
        r = {"a": a, "b": b, "dice": round(float(dice), 4), "overlap": round(float(ov), 4)}
        for name, cells in (("ncc_wall_1cell", 1), ("ncc_wall_3cell", 3)):
            sig = cells * cd / PA[0, 0]
            ga, gb = cv2.GaussianBlur(ia, (0, 0), sig), cv2.GaussianBlur(ib, (0, 0), sig)
            r[name] = round(R.ncc(ga, gb, core), 4) if core.sum() > 50 else None
        out.append(r)
    return out


# ---------------------------------------------------------------- cycle
def cycle_eval(ks, secd, pairs):
    out = []
    for i in range(len(ks) - 2):
        a, b, c = ks[i], ks[i + 1], ks[i + 2]
        kab, kbc, kac = f"{a}-{b}", f"{b}-{c}", f"{a}-{c}"
        if not all(k in pairs for k in (kab, kbc, kac)):
            continue
        Tab, Tbc, Tac = (np.array(pairs[k]["normal"]["T"]) for k in (kab, kbc, kac))
        p = R.section_points(secd[c], 300.0)
        d = (Tab @ Tbc @ p - Tac @ p)[:2]
        out.append({"a": a, "b": b, "c": c, "err_um": round(float(np.sqrt((d ** 2).sum(0)).mean()), 2)})
    return out


# ---------------------------------------------------------------- perturbation recovery
def perturb_eval(ks, secd, pairs, n, cd, seed=1, mirror_all=False):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(ks) - 1, size=min(n, len(ks) - 1), replace=False)
    out = []
    for q, i in enumerate(sorted(idx)):
        a, b = ks[i], ks[i + 1]
        T = np.array(pairs[f"{a}-{b}"]["normal"]["T"])     # b um -> a um (our solution)
        mirror = True if mirror_all == "all" else (False if mirror_all == "none" else bool(q % 4 == 3))
        M = R.rigid(rng.uniform(0, 360), rng.uniform(-300, 300), rng.uniform(-300, 300), mirror=mirror)
        sb2, M2 = R.warp_section(secd[b], M)                 # b um -> b' um
        r = R.register_pair(secd[a], sb2)
        ev = R.mirror_evidence(r)
        par = "mirror" if ev > R.MIRROR_RULE["margin"] else "normal"
        T2 = np.array(r[par]["T"])                           # b' um -> a um, should equal T M2^-1
        p = R.section_points(secd[b], 300.0)
        d = (T2 @ M2 @ p - T @ p)[:2]
        e = float(np.sqrt((d ** 2).sum(0)).mean())
        out.append({"a": a, "b": b, "mirror_applied": mirror, "mirror_detected": par == "mirror",
                    "mirror_margin": r["mirror_margin"], "ecc_mirror_margin": R.ecc_margin(r),
                    "ecc_normal": r["normal"]["ecc_cc"], "ecc_mirror": r["mirror"]["ecc_cc"],
                    "err_um": round(e, 2), "within_1cell": e < cd})
        print(f"  perturb {a}-{b} mirror {mirror}/{par == 'mirror'} score-margin {r['mirror_margin']:+.3f} "
              f"ecc-margin {R.ecc_margin(r):+.3f} err {e:.2f} um",
              flush=True)
    return out


# ---------------------------------------------------------------- physical
def physical(ks, secd, stages):
    out = []
    for k in ks:
        c = secd[k]["cells"]
        cov = np.stack([np.stack([c[:, 4], c[:, 6]], 1), np.stack([c[:, 6], c[:, 5]], 1)], 1)   # yy yx; yx xx
        ev = np.linalg.eigvalsh(cov)
        anis = np.sqrt(np.maximum(ev[:, 1], 1e-9) / np.maximum(ev[:, 0], 1e-9))
        # mean normalized tensor -> dominant elongation direction in section coords
        tr = (c[:, 4] + c[:, 5])[:, None, None]
        mt = (cov / tr).mean(0)
        w, v = np.linalg.eigh(mt)
        ang = math.degrees(math.atan2(v[0, 1], v[1, 1])) % 180     # (y, x) eigenvector of the larger eigenvalue
        row = {"k": k, "median_cell_area_um2": round(float(np.median(c[:, 1])), 1),
               "median_anisotropy": round(float(np.median(anis)), 3),
               "mean_tensor_ratio": round(float(math.sqrt(w[1] / w[0])), 3), "elong_dir_deg": round(ang, 1)}
        for st, G in stages.items():
            row[f"det_{st}"] = round(float(np.linalg.det(G[k][:2, :2])), 4)
        out.append(row)
    return out


def summarize(vals):
    v = np.array([x for x in vals if x is not None], float)
    if not len(v):
        return None
    return {"median": round(float(np.median(v)), 4), "mean": round(float(v.mean()), 4),
            "p10": round(float(np.percentile(v, 10)), 4), "min": round(float(v.min()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cache")
    ap.add_argument("out")
    ap.add_argument("sample")
    ap.add_argument("--landmarks", default=None)
    ap.add_argument("--perturb", type=int, default=0)
    ap.add_argument("--perturb-mirror", choices=["mixed", "all", "none"], default="mixed")
    ap.add_argument("--perturb-seed", type=int, default=1)
    ap.add_argument("--tag", default="", help="suffix for metrics file (e.g. _mirror)")
    ap.add_argument("--only-perturb", action="store_true", help="skip neighbour/cycle/physical/landmark metrics")
    ap.add_argument("--stages", default="", help="comma list of stages to score (default: all)")
    ap.add_argument("--piece-pairs", action="store_true",
                    help="also report held-out metrics on pairs touching piecewise-corrected sections, all stages")
    a = ap.parse_args()
    paths = sorted(glob.glob(f"{a.cache}/{a.sample}_*.npz"))
    ks = [int(re.search(r"_(\d+)\.npz$", p)[1]) for p in paths]
    secs = [R.load_section(p) for p in paths]
    secd = dict(zip(ks, secs))
    cd = cell_diam_um(secs)
    stages = {"none": baseline("none", ks, secs), "centre": baseline("centre", ks, secs)}
    for p in sorted(glob.glob(f"{a.out}/{a.sample}/*/transforms.json")):
        st = os.path.basename(os.path.dirname(p))
        if st not in stages:
            stages[st] = load_stage(p)
    if a.stages:
        keep = set(a.stages.split(","))
        stages = {k: v for k, v in stages.items() if k in keep}
    res = {"sample": a.sample, "cell_diameter_um": round(cd, 2), "stages": list(stages), "time": time.strftime("%H:%M")}
    # all stages are scored on the same sections: drop any section a stage does not place (e.g. QC-excluded s41)
    common = set(ks)
    for G in stages.values():
        common &= set(G)
    dropped = sorted(set(ks) - common)
    if dropped:
        print(f"{a.sample}: scoring all stages without sections {dropped} (not placed by every stage)", flush=True)
        ks = [k for k in ks if k in common]
    res["sections_dropped"] = dropped
    stage_pcs = {}
    for p in sorted(glob.glob(f"{a.out}/{a.sample}/*/transforms.json")):
        st = os.path.basename(os.path.dirname(p))
        pc = load_pieces(p)
        if pc and st in stages:
            stage_pcs[st] = pc
    pairs = json.load(open(f"{a.out}/{a.sample}/pairs.json"))
    res["neighbours"] = {}
    for st, G in ({} if a.only_perturb else stages).items():
        nb = neighbour_eval(ks, secd, G, cd)
        res["neighbours"][st] = {"summary": {m: summarize([r[m] for r in nb]) for m in
                                             ("dice", "overlap", "ncc_wall_1cell", "ncc_wall_3cell")}, "pairs": nb}
        s = res["neighbours"][st]["summary"]
        print(f"{a.sample} {st:12s} dice {s['dice']['median']:.3f} (p10 {s['dice']['p10']:.3f})  "
              f"wallNCC@3cells {s['ncc_wall_3cell']['median'] if s['ncc_wall_3cell'] else None}  "
              f"@1cell {s['ncc_wall_1cell']['median'] if s['ncc_wall_1cell'] else None}", flush=True)
    if a.piece_pairs and stage_pcs:
        touched = set().union(*[set(v) for v in stage_pcs.values()])
        res["piece_pairs"] = {}
        for st, G in stages.items():
            nb = neighbour_eval_global(ks, secd, G, stage_pcs.get(st), cd, only=touched)
            sm = {m: summarize([r[m] for r in nb]) for m in ("dice", "ncc_wall_1cell", "ncc_wall_3cell")}
            res["piece_pairs"][st] = {"summary": sm, "pairs": nb}
            print(f"{a.sample} piece-pairs {st:11s} n={len(nb)} dice {sm['dice']['median']:.3f}  "
                  f"wallNCC@3cells {sm['ncc_wall_3cell']['median'] if sm['ncc_wall_3cell'] else None} "
                  f"(mean {sm['ncc_wall_3cell']['mean'] if sm['ncc_wall_3cell'] else None})  "
                  f"@1cell {sm['ncc_wall_1cell']['median'] if sm['ncc_wall_1cell'] else None}", flush=True)
    res["cycle"] = [] if a.only_perturb else cycle_eval(ks, secd, pairs)
    ce = [r["err_um"] for r in res["cycle"]]
    if ce:
        print(f"cycle (raw pairs, precision): median {np.median(ce):.2f} um, max {max(ce):.2f} um", flush=True)
    res["physical"] = [] if a.only_perturb else physical(ks, secd, stages)
    if a.landmarks:
        clicks = [c for c in load_clicks(a.landmarks, a.sample) if c["a"] in ks and c["b"] in ks]
        if clicks:
            res["landmarks"] = landmark_eval(clicks, stages, secd, cd, stage_pcs)
            for st, v in res["landmarks"]["stages"].items():
                print(f"landmarks {st:12s} median {v['median_um']:6.1f} um = {v['median_cells']:5.2f} cells  rms {v['rms_um']:6.1f}  "
                      f"within 2 cells {v['within_2cells']:.2f}  within 5 cells {v['within_5cells']:.2f} (n={v['n']})", flush=True)
            print("click-noise floor (um):", res["landmarks"]["click_noise_um"], flush=True)
    if a.perturb:
        res["perturb"] = perturb_eval(ks, secd, pairs, a.perturb, cd, a.perturb_seed, a.perturb_mirror)
        e = [r["err_um"] for r in res["perturb"]]
        print(f"perturbation recovery: median {np.median(e):.2f} um; within 1 cell "
              f"{sum(r['within_1cell'] for r in res['perturb'])}/{len(e)}; mirror right "
              f"{sum(r['mirror_applied'] == r['mirror_detected'] for r in res['perturb'])}/{len(e)}", flush=True)
    od = f"{a.out}/{a.sample}/eval"
    os.makedirs(od, exist_ok=True)
    fn = f"{od}/metrics{a.tag}.json"
    json.dump(res, open(fn + ".tmp", "w"), indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    os.replace(fn + ".tmp", fn)
    print("wrote", fn, flush=True)


if __name__ == "__main__":
    main()
