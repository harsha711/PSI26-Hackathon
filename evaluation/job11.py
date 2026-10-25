"""Hazel job 11: how robust are the final candidates on data unlike VAL? The final model will be scored on an unseen
dataset, and every number so far comes from two callus images. No training; every card in final_candidates/ is run.
Two menus (PSI_EXP), one submit each, can run side by side:

  leaf   a tissue no candidate trained on: leaf 1 and leaf 2 (DAPI + PolyT). K windows of WIN × WIN native px per sample,
         chosen before any prediction by annotation coverage (highest first, non-overlapping, coverage ≥ 0.5).
         Logs the leaf cell size and how many true leaf cells touch no neighbour (our isolation filter assumes 0 %).
  zoom   a microscope with another pixel size: the central CROP × CROP of VAL callus 1 and 2, rescaled ×0.67 and ×1.5
         (image: area / linear interpolation; mask: nearest), so every cell is a third smaller or half again bigger.

Pre-registered (RESULTS E24, written 2026-10-24 ~20:20, before any job 11 result):
  top tier  = the card with the best VAL AP (job 9 verify scores) and every card whose strict ΔF1 CI against it includes 0
  robustness = mean of: leaf AP (ignore-rule: leaf annotation completeness is unknown, so predictions off the annotation
               are not counted), zoom ×0.67 strict AP, zoom ×1.5 strict AP (callus annotation is ~complete)
  final pick = the top-tier card with the highest robustness. Cards outside the top tier cannot win on robustness.
Each run prints the summary with whatever parts exist; the run that finishes second has the full table. Resumable:
windows and scores are reused on re-submit. TEST samples (callus 5, 7, 8, 11) are never read.
"""
import glob
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import tifffile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import DATA, OUT, QUICK, log, split_lists, strict_delta_ci  # noqa: E402
from job9 import FINAL, discover, plan  # noqa: E402
from psi import card as cards  # noqa: E402

EXP = os.environ.get("PSI_EXP", "leaf")
WIN = 1500 if QUICK else 6000
K = 2 if QUICK else 3
CROP = 3000 if QUICK else 8000
ZOOMS = (0.67, 1.5)
GRID = 20 if QUICK else 40
ROOT = OUT / "ood"


# ---------------------------------------------------------------- inputs
def read(path):
    """Uncompressed TIFFs are memory-mapped; compressed ones are decoded whole (logged)."""
    try:
        return tifffile.memmap(path, mode="r")
    except Exception:
        t = time.time()
        a = tifffile.imread(path)
        log(f"   decoded {Path(path).name} {a.shape} {a.dtype} in {time.time() - t:.0f}s (not memory-mappable)")
        return a


def leaf_samples():
    """{sample id: (polyt, dapi, mask) paths}. QUICK: callus_9 stands in for leaf (the Mac has no leaf data)."""
    if QUICK:
        b = DATA / "callus"
        log("QUICK: callus_9 stands in for leaf (no leaf data on the Mac)")
        return {"9": (b / "images/callus_9_polyt.tif", b / "images/callus_9_dapi.tif", b / "masks/callus_9_masks.tif")}
    files = sorted(glob.glob(str(DATA / "leaf" / "**" / "*.tif*"), recursive=True))
    log("leaf files: " + ", ".join(f"{Path(f).relative_to(DATA)} ({os.path.getsize(f) / 1e9:.1f} GB)" for f in files))
    out = {}
    for n in ("1", "2"):
        pick = lambda key: next((f for f in files if f"leaf_{n}" in Path(f).name.lower() and key in Path(f).name.lower()), None)
        p, d, m = pick("polyt"), pick("dapi"), pick("mask")
        if p and d and m:
            out[n] = (Path(p), Path(d), Path(m))
        else:
            log(f"!! leaf_{n}: missing polyt/dapi/mask among the files above → skipped")
    return out


def choose_windows(mask):
    """K non-overlapping WIN-px windows with the highest annotation coverage (≥ 0.5), from a coarse grid."""
    small = np.asarray(mask[::GRID, ::GRID]) > 0
    w = WIN // GRID
    H, W = small.shape
    cand = []
    for y in range(0, H - w + 1, max(w // 2, 1)):
        for x in range(0, W - w + 1, max(w // 2, 1)):
            cand.append((float(small[y:y + w, x:x + w].mean()), y * GRID, x * GRID))
    cand.sort(reverse=True)
    picked = []
    for c, y, x in cand:
        if len(picked) == K:
            break
        if c < 0.5 and picked:
            break
        if all(abs(y - py) >= WIN or abs(x - px) >= WIN for _, py, px in picked):
            picked.append((c, y, x))
    return picked


def save_window(d, name, p, dpi, m):
    d.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(d / f"{name}_polyt.tif", np.ascontiguousarray(p))
    tifffile.imwrite(d / f"{name}_dapi.tif", np.ascontiguousarray(dpi))
    tifffile.imwrite(d / f"{name}_masks.tif", np.ascontiguousarray(m).astype(np.uint32))


def describe_truth(m, tag):
    """Cell size and the share of true cells that touch no other cell (what our isolation filter would delete)."""
    from psi import cp, io
    labs, area = np.unique(m[m > 0], return_counts=True)
    eqd = np.sqrt(4 * area / np.pi)
    small = io.down_mask(m.astype(np.int32), 3)
    iso = len(cp.isolated_labels(small, 2))
    n = len(np.unique(small)) - 1
    log(f"   {tag}: {len(labs)} cells, eq. diameter p10/50/90 {np.round(np.percentile(eqd, [10, 50, 90]), 0).tolist()} "
        f"native px (callus median ≈ 115); isolated at gap 2 (3×): {iso} of {n} ({iso / max(n, 1):.1%})")


def make_leaf():
    d = ROOT / "leaf" / "windows"
    done = sorted(d.glob("*_masks.tif"))
    if done:
        log(f"leaf windows exist ({len(done)}): {[f.name[:-10] for f in done]}")
        return [f.name[:-10] for f in done]
    names = []
    for n, (pp, dp, mp) in leaf_samples().items():
        t = time.time()
        m = read(mp)
        wins = choose_windows(m)
        log(f"leaf_{n}: mask {m.shape}; windows (coverage, y, x): {[(round(c, 2), y, x) for c, y, x in wins]} "
            f"({time.time() - t:.0f}s)")
        P, D = read(pp), read(dp)
        for k, (c, y, x) in enumerate(wins):
            name = f"leaf{n}_w{k}"
            mm = np.asarray(m[y:y + WIN, x:x + WIN])
            save_window(d, name, np.asarray(P[y:y + WIN, x:x + WIN]), np.asarray(D[y:y + WIN, x:x + WIN]), mm)
            describe_truth(mm, name)
            names.append(name)
        del m, P, D
    return names


def make_zoom():
    import cv2
    from psi import io
    d = ROOT / "zoom" / "windows"
    _, val, _ = split_lists()
    names = [f"callus{n}_z{z}" for n in val for z in ZOOMS]
    if all((d / f"{nm}_masks.tif").exists() for nm in names):
        log(f"zoom windows exist: {names}")
        return names
    for n in val:
        dd, pp, m = io.load_sample("callus", n)
        H, W = m.shape
        y0, x0 = (H - CROP) // 2, (W - CROP) // 2
        dd, pp, m = (a[y0:y0 + CROP, x0:x0 + CROP] for a in (dd, pp, m))
        for z in ZOOMS:
            S = int(round(CROP * z))
            interp = cv2.INTER_AREA if z < 1 else cv2.INTER_LINEAR
            rs = lambda a: np.clip(cv2.resize(a.astype(np.float32), (S, S), interpolation=interp), 0, 65535).astype(np.uint16)
            idx = np.minimum((np.arange(S) / z).astype(int), CROP - 1)
            mz = m[idx][:, idx]
            nm = f"callus{n}_z{z}"
            save_window(d, nm, rs(pp), rs(dd), mz)
            describe_truth(mz, nm)
        del dd, pp, m
    return names


# ---------------------------------------------------------------- run + score
def score(menu, card_name, win, m, pred, secs):
    from psi import evaluate as ev
    sd = ROOT / menu / "scores"
    sd.mkdir(parents=True, exist_ok=True)
    edges = json.loads((OUT / "split_callus.json").read_text())["size_edges_fullres"]
    sc, cells = ev.score_arrays(m, pred, edges)
    sc.update(card=card_name, window=win, seconds=round(secs, 1))
    np.save(sd / f"{card_name}__{win}_blocks_strict.npy", ev.block_counts(cells, strict=True))
    (sd / f"{card_name}__{win}.json").write_text(json.dumps(sc))
    s = sc["iou0.5"]
    log(f"   {card_name:<28} {win:<16} strict AP {s['AP_strict']:.3f}  ignore-rule AP {s['AP']:.3f}  P {s['P']:.2f} "
        f"R {s['R']:.2f}  outside {s['ignored']}  ({secs:.0f}s)")


def run(menu, wins):
    from psi import cp
    todo, bad = discover()
    for b in bad:
        log(f"INVALID CARD (skipped): {b}")
    log(f"{len(todo)} card(s): {sorted(todo)}; {len(wins)} window(s): {wins}")
    d, sd = ROOT / menu / "windows", ROOT / menu / "scores"
    nets = {}
    for win in wins:
        need = [nm for nm in sorted(todo) if not (sd / f"{nm}__{win}.json").exists()]
        if not need:
            continue
        pp, dp, mp = (d / f"{win}_{k}.tif" for k in ("polyt", "dapi", "masks"))
        m = tifffile.imread(mp).astype(np.int32)
        p = d_arr = None
        cache = {}
        for nm in need:
            card, model = todo[nm]
            use, why = plan(card)
            if why:
                log(f"   SKIP {nm}: {why}")
                continue
            t = time.time()
            try:
                if card["inference"] == "script":
                    pred, _ = cards.run_script(card, pp, dp, ROOT / menu / "tmp" / f"{nm}__{win}.tif", log=log)
                else:
                    if p is None:
                        p, d_arr = tifffile.imread(pp), tifffile.imread(dp)
                    if model not in nets:
                        nets[model] = cp.model(path=None if model == "cpsam_v2" else model, gpu=True)
                    pred, _ = cards.Runner(card, model, net=nets[model], cache=cache, log=log).run(p, d_arr, use)
                if pred.shape != m.shape:
                    raise cards.CardError(f"prediction {pred.shape} ≠ window {m.shape}")
                score(menu, nm, win, m, pred.astype(np.int32), time.time() - t)
            except Exception:
                log(f"   CARD FAILED {nm} on {win}: {traceback.format_exc().strip().splitlines()[-1]}")
        del m, p, d_arr, cache


# ---------------------------------------------------------------- summary
def pooled_menu(menu, card_name, key):
    files = sorted((ROOT / menu / "scores").glob(f"{card_name}__*.json"))
    if menu == "zoom":
        return {z: _pool([f for f in files if f.stem.endswith(f"_z{z}")], key) for z in ZOOMS}
    return _pool(files, key)


def _pool(files, key):
    if not files:
        return None
    rs = [json.loads(f.read_text())["iou0.5"] for f in files]
    tp, fn = sum(r["TP"] for r in rs), sum(r["FN"] for r in rs)
    fp = sum(r["FP_all" if key == "strict" else "FP"] for r in rs)
    return tp / max(tp + fp + fn, 1)


def summary():
    from job1 import pooled
    todo, _ = discover()
    _, val, _ = split_lists()
    vap = {}
    for nm in todo:
        fs = [OUT / "scores" / f"final_{nm}__callus_{n}.json" for n in val]
        if all(f.exists() for f in fs):
            vap[nm] = pooled({n: json.loads(f.read_text()) for n, f in zip(val, fs)}, "AP_strict")
    log(f"================ JOB 11 SUMMARY ({EXP}; robustness of the final candidates) ================")
    if not vap:
        log("no job 9 VAL scores found; run job 9 verify first")
        return
    best = max(vap, key=vap.get)
    tier = {best}
    for nm in vap:
        if nm != best:
            ci = strict_delta_ci(f"final_{best}", f"final_{nm}", val)
            if ci is not None and ci[0] <= 0 <= ci[1]:
                tier.add(nm)
    log(f"best VAL card: {best} ({vap[best]:.3f}); top tier (strict CI vs it includes 0): {sorted(tier)}")
    log(f"{'card':<28}{'VAL':>7}{'leaf ign':>10}{'leaf str':>10}{'zoom.67':>9}{'zoom1.5':>9}{'robust':>8}  tier")
    rob = {}
    for nm in sorted(vap, key=lambda x: -vap[x]):
        li, ls = pooled_menu("leaf", nm, "ignore"), pooled_menu("leaf", nm, "strict")
        zs = pooled_menu("zoom", nm, "strict")
        parts = [li, zs[ZOOMS[0]], zs[ZOOMS[1]]]
        r = float(np.mean(parts)) if all(v is not None for v in parts) else None
        if r is not None and nm in tier:
            rob[nm] = r
        f = lambda v: f"{v:.3f}" if v is not None else "  -  "
        log(f"{nm:<28}{vap[nm]:>7.3f}{f(li):>10}{f(ls):>10}{f(parts[1]):>9}{f(parts[2]):>9}{f(r):>8}  "
            + ("TOP" if nm in tier else ""))
    if len(rob) == len(tier):
        pick = max(rob, key=rob.get)
        log(f"RULE final pick (top tier, highest robustness): {pick} (robustness {rob[pick]:.3f}, VAL {vap[pick]:.3f})")
    else:
        log(f"RULE final pick: waiting for both menus (robustness known for {sorted(rob)} of tier {sorted(tier)})")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    t = time.time()
    log(f"job 11 menu {EXP}; cards in {FINAL}")
    try:
        wins = make_leaf() if EXP == "leaf" else make_zoom()
        run(EXP, wins)
    except Exception:
        log(f"JOB 11 {EXP} FAILED:\n{traceback.format_exc()}")
    summary()
    log(f"JOB11_DONE ({EXP}, {(time.time() - t) / 60:.0f} min)")
