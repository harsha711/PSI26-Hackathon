"""Hazel job 12: what do the outlines actually look like? No training and no Cellpose: it reads the VAL predictions job 9
verify already saved (final_preds/val/<card>__callus_<n>.npz, 3× label maps) and turns them into pictures and per-cell
numbers for the slides and the Cell Studio website.

Every expert cell and every predicted cell gets one class (whole image, same matching as the scorer: IoU, unique ≥ 0.5):
  good     matched, IoU ≥ 0.75                       loose    matched, 0.5 ≤ IoU < 0.75 (right cell, sloppy edge)
  merged   expert cell not matched; a prediction covers > 30 % of it and > 30 % of another expert cell (a prediction
           covering ≥ 2 expert cells is drawn orange even when it matches one of them)
  split    expert cell not matched; ≥ 2 predictions each lie > 50 % inside it
  missed   any other unmatched expert cell
  extra_bg predicted cell, unmatched, mostly (≥ 50 %) on empty slide   extra_tissue  unmatched, on tissue, no merge/split
Outputs → $PSI_OUT/v3/overlays/ (download this folder; ~10-20 MB):
  manifest.json            classes + colours, every card's whole-VAL stats, windows, gallery tiles
  val/<window>/            polyt.png, dapi.png, expert.png, <card>.png (transparent class-coloured outlines), window.json
  gallery/<card>/          zoomed tiles, picked AT RANDOM (seed 26) per class, not hand-picked
  figs/                    fig_overlays_<window>.png, fig_outline_quality[_test].png, fig_gallery_<card>[_test].png
  gallery_test/, test/     the same for TEST once it is closed. Resumable: each finished sample is cached in <split>/_cache/
Windows are chosen from the expert mask only, before any prediction is read: the callus 1 window the website already
shows, plus per VAL sample the two densest 2400-px windows and the one closest to 50 % tissue (a tissue edge, where
cells drawn on empty slide show up). After the TEST run is closed (final_test_done.json), the same is done for TEST.
Check in the log: "recomputed strict AP" per card should sit within ~0.01 of job 9's number (the 3× maps are blockier).
"""
import json
import os
import sys
import time
import traceback
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from job1 import DATA, OUT, QUICK, log, pooled, split_lists  # noqa: E402

from psi import evaluate as ev, io  # noqa: E402

PREDS = OUT / "final_preds"
DST = OUT / "overlays"
F = io.F
WIN = 2400                                     # native px (800 px at 3×, the website's window size)
WEB = {"1": (3000, 4200)}                      # = web/scripts/export_assets.py Y0, X0 (callus 1)
GRID = 40
SEED = 26
N_TILE = 6                                     # gallery tiles per class per card
FEATURE = [c for c in os.environ.get("PSI_FEATURE", "").split(",") if c]   # slide cards; default: stock + best 3
TEST_CARDS = [c for c in os.environ.get("PSI_J12_TEST_CARDS", "stock,adit_v3,combo_ens_tta,adit_cpdino_real5_3scale").split(",") if c]
BIN_NAMES = ("small", "medium", "large")       # ev.TEAM_AREA_BINS: native px² < 5k / 5k-100k / > 100k
CLASSES = [  # name, overlay colour (bright, on the image with a dark halo), chart colour (light surface), meaning
    ("good", "#34D399", "#059669", "right cell, tight outline (overlap ≥ 75 %)"),
    ("loose", "#60A5FA", "#2563EB", "right cell, sloppy outline (overlap 50-75 %)"),
    ("merged", "#FB923C", "#EA580C", "two or more cells drawn as one"),
    ("split", "#FB923C", "#EA580C", "one cell cut into pieces"),
    ("missed", "#FFD23F", "#CA8A04", "expert cell the model did not find (filled)"),
    ("extra_bg", "#F472B6", "#DB2777", "cell drawn on empty slide"),
    ("extra_tissue", "#F472B6", "#DB2777", "cell drawn on tissue that matches no expert cell"),
]
CI = {c[0]: i for i, c in enumerate(CLASSES)}
TRUE_CLASSES = ("good", "loose", "merged", "split", "missed")
PRED_CLASSES = ("good", "loose", "merged", "split", "extra_bg", "extra_tissue")
EXPERT = (0xFF, 0xD2, 0x3F)                    # server/imaging.py EXPERT


def rgb(h):
    return tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))


# ---------------------------------------------------------------- classify
def classify(true, pred):
    """Whole-image per-cell classes. Both maps full resolution; slivers < 300 px dropped as in the scorer."""
    true, pred = ev._drop_small(true), ev._drop_small(pred)
    T = ev.overlap_table(true, pred)
    t_area, p_area = T[1:, :].sum(1), T[:, 1:].sum(0)
    inter = T[1:, 1:].astype(np.float64)
    iou = inter / np.maximum(t_area[:, None] + p_area[None, :] - inter, 1)
    nt, npd = len(t_area), len(p_area)
    t_best = iou.argmax(1) if npd else np.zeros(nt, int)
    t_iou = iou[np.arange(nt), t_best] if npd else np.zeros(nt)
    frac_t = inter / np.maximum(t_area[:, None], 1)          # share of expert cell i covered by prediction j
    frac_p = inter / np.maximum(p_area[None, :], 1)          # share of prediction j inside expert cell i
    merger = (frac_t > 0.3).sum(0) >= 2
    t_cls = np.full(nt, CI["missed"])
    t_cls[t_iou >= 0.5] = CI["loose"]
    t_cls[t_iou >= 0.75] = CI["good"]
    un = t_iou < 0.5
    cov = frac_t.argmax(1) if npd else np.zeros(nt, int)
    is_merged = un & merger[cov] & (frac_t[np.arange(nt), cov] > 0.3) if npd else np.zeros(nt, bool)
    is_split = un & ~is_merged & ((frac_p > 0.5).sum(1) >= 2)
    t_cls[is_merged], t_cls[is_split] = CI["merged"], CI["split"]
    p_cls = np.full(npd, CI["extra_tissue"])
    matched = t_iou >= 0.5
    p_cls[t_best[matched]] = t_cls[matched]
    p_un = np.ones(npd, bool); p_un[t_best[matched]] = False
    p_cls[merger] = CI["merged"]                  # covers ≥ 2 expert cells: a merge even if it matched one of them
    home = frac_p.argmax(0) if nt else np.zeros(npd, int)
    p_cls[p_un & ~merger & (frac_p[home, np.arange(npd)] > 0.5) & is_split[home]] = CI["split"]
    on_fg = (p_area - T[0, 1:]) / np.maximum(p_area, 1)
    p_cls[p_un & (on_fg < 0.5)] = CI["extra_bg"]
    ratio = np.where(matched, p_area[t_best] / np.maximum(t_area, 1), np.nan)
    t_inter = inter[np.arange(nt), t_best] if npd else np.zeros(nt)   # pixels the matching prediction shares with it
    return dict(true=true, pred=pred, T=T, t_cls=t_cls, p_cls=p_cls, t_iou=t_iou, ratio=ratio,
                t_bin=np.digitize(t_area, ev.TEAM_AREA_BINS), t_area=t_area, t_inter=t_inter)


def rna_same_cell(c, tx, ty):
    """Share of RNA molecules inside an expert cell that the model puts in the matching cell (each predicted cell →
    the expert cell it overlaps most), and the share it puts in any cell. Same rule as server/imaging.same_cell_share."""
    yi = ty.astype(int).clip(0, c["true"].shape[0] - 1)
    xi = tx.astype(int).clip(0, c["true"].shape[1] - 1)
    exp_lab, lab = c["true"][yi, xi], c["pred"][yi, xi]
    ov = c["T"][1:, 1:]
    best = ov.argmax(0) + 1 if ov.size else np.zeros(ov.shape[1], int)
    if ov.size:
        best[ov.max(0) == 0] = 0                     # a predicted cell touching no expert cell maps to none
    lut = np.concatenate([[0], best])
    inside = exp_lab > 0
    same = float((lut[lab[inside]] == exp_lab[inside]).mean()) if inside.any() else 0.0
    return same, float((lab[inside] > 0).mean()) if inside.any() else 0.0


def counts(c):
    """Whole-image counts, poolable over samples."""
    t_cls, p_cls, b = c["t_cls"], c["p_cls"], c["t_bin"]
    out = dict(true={k: int((t_cls == CI[k]).sum()) for k in TRUE_CLASSES},
               pred={k: int((p_cls == CI[k]).sum()) for k in PRED_CLASSES},
               by_bin={BIN_NAMES[i]: {k: int(((t_cls == CI[k]) & (b == i)).sum()) for k in TRUE_CLASSES}
                       for i in range(3)})
    m = c["t_iou"] >= 0.5
    out["matched_iou"] = c["t_iou"][m].round(3).tolist()
    out["matched_ratio"] = c["ratio"][m].round(3).tolist()
    # cell area (native px²): all expert cells, expert cells found (IoU ≥ 0.5), and the part of those the matching
    # prediction actually covers; per size bin too, so pooled shares stay exact
    a, ai = c["t_area"].astype(np.float64), c["t_inter"]
    out["area"] = {b: dict(total=float(a[c["t_bin"] == i].sum()), found=float(a[m & (c["t_bin"] == i)].sum()),
                           covered=float(ai[m & (c["t_bin"] == i)].sum())) for i, b in enumerate(BIN_NAMES)}
    return out


def pool(parts):
    """Sum per-sample counts → whole-VAL stats with plain-language shares."""
    tot = dict(true={k: 0 for k in TRUE_CLASSES}, pred={k: 0 for k in PRED_CLASSES},
               by_bin={b: {k: 0 for k in TRUE_CLASSES} for b in BIN_NAMES})
    ious, ratios, rna = [], [], []
    for p in parts:
        for k in TRUE_CLASSES:
            tot["true"][k] += p["true"][k]
            for b in BIN_NAMES:
                tot["by_bin"][b][k] += p["by_bin"][b][k]
        for k in PRED_CLASSES:
            tot["pred"][k] += p["pred"][k]
        ious += p["matched_iou"]; ratios += p["matched_ratio"]
        rna.append((p["rna_n"], p["rna_same"], p["rna_any"]))
    nt, npd = sum(tot["true"].values()), sum(tot["pred"].values())
    tp = tot["true"]["good"] + tot["true"]["loose"]
    tp75 = tot["true"]["good"]
    share = lambda d: {k: round(v / max(sum(d.values()), 1), 4) for k, v in d.items()}
    n_rna = sum(r[0] for r in rna)
    ious, ratios = np.array(ious), np.array(ratios)
    area = {b: {k: sum(p["area"][b][k] for p in parts) for k in ("total", "found", "covered")} for b in BIN_NAMES}
    a_tot = sum(area[b]["total"] for b in BIN_NAMES)
    return dict(
        area_share={b: round(area[b]["total"] / max(a_tot, 1), 4) for b in BIN_NAMES},
        area_found=round(sum(area[b]["found"] for b in BIN_NAMES) / max(a_tot, 1), 4),
        area_covered=round(sum(area[b]["covered"] for b in BIN_NAMES) / max(a_tot, 1), 4),
        area_found_by_bin={b: round(area[b]["found"] / max(area[b]["total"], 1), 4) for b in BIN_NAMES},
        n_true=nt, n_pred=npd, true=tot["true"], pred=tot["pred"], by_bin=tot["by_bin"],
        true_share=share(tot["true"]), pred_share=share(tot["pred"]),
        bin_share={b: share(tot["by_bin"][b]) for b in BIN_NAMES},
        ap50_strict=round(tp / max(npd + nt - tp, 1), 4), ap75_strict=round(tp75 / max(npd + nt - tp75, 1), 4),
        precision=round(tp / max(npd, 1), 4), recall=round(tp / max(nt, 1), 4),
        found_cells_tight=round(tp75 / max(tp, 1), 4),
        matched_iou_median=round(float(np.median(ious)), 3) if len(ious) else None,
        matched_area_ratio_median=round(float(np.median(ratios)), 3) if len(ratios) else None,
        matched_smaller_than_expert=round(float((ratios < 1).mean()), 4) if len(ratios) else None,
        iou_hist=np.histogram(ious, bins=np.linspace(0.5, 1, 11))[0].tolist() if len(ious) else [],
        rna_same_cell=round(sum(r[0] * r[1] for r in rna) / max(n_rna, 1), 4),
        rna_in_any_cell=round(sum(r[0] * r[2] for r in rna) / max(n_rna, 1), 4))


# ---------------------------------------------------------------- windows (expert mask only)
def choose_windows(n, mask):
    small = np.asarray(mask[::GRID, ::GRID]) > 0
    w, (H, W) = WIN // GRID, small.shape
    cand = [(float(small[y:y + w, x:x + w].mean()), y * GRID, x * GRID)
            for y in range(0, H - w + 1, w // 2) for x in range(0, W - w + 1, w // 2)]
    picked = [("web", 1.0, *WEB[n])] if n in WEB else []
    if picked:
        y, x = WEB[n]
        picked[0] = ("web", float((mask[y:y + WIN:GRID, x:x + WIN:GRID] > 0).mean()), y, x)
    free = lambda y, x: all(abs(y - py) >= WIN or abs(x - px) >= WIN for _, _, py, px in picked)
    for c, y, x in sorted(cand, reverse=True):
        if sum(p[0] == "dense" for p in picked) == 2:
            break
        if free(y, x):
            picked.append(("dense", c, y, x))
    edge = sorted((abs(c - 0.5), c, y, x) for c, y, x in cand if free(y, x))
    if edge:
        picked.append(("edge", edge[0][1], edge[0][2], edge[0][3]))
    return [dict(id=f"callus{n}_{kind}{i}", sample=int(n), kind=kind, coverage=round(c, 3), y=int(y), x=int(x),
                 size=WIN) for i, (kind, c, y, x) in enumerate(picked)]


# ---------------------------------------------------------------- drawing
def stretch(a, pq=None):
    """Display stretch, same parameters as server/imaging.norm (1-98.5 percentile, gamma 0.55)."""
    p, q = pq if pq is not None else np.percentile(a, [1, 98.5])
    return (np.clip((a - p) / (q - p + 1e-9), 0, 1) ** 0.55 * 255).astype(np.uint8)


def boundaries(lab):
    b = np.zeros(lab.shape, bool)
    b[:-1] |= lab[:-1] != lab[1:]; b[1:] |= lab[1:] != lab[:-1]
    b[:, :-1] |= lab[:, :-1] != lab[:, 1:]; b[:, 1:] |= lab[:, 1:] != lab[:, :-1]
    return b & (lab > 0)


def thick(b, width):
    import cv2
    return cv2.dilate(b.astype(np.uint8), np.ones((width, width), np.uint8)).astype(bool) if width > 1 else b


def outline_rgba(lab, colour_of, width=2, fill=None):
    """Transparent RGBA: each cell's outline in its class colour over a 1 px dark halo; `fill` = {label: rgba}."""
    import cv2
    out = np.zeros(lab.shape + (4,), np.uint8)
    if fill:
        for l, c in fill.items():
            out[lab == l] = c
    b = boundaries(lab)
    lut = np.zeros((int(lab.max()) + 1, 3), np.uint8)
    for l, c in colour_of.items():
        lut[l] = c
    wide = thick(b, width)
    near = cv2.dilate(lab.astype(np.float32), np.ones((width, width), np.uint8)).astype(np.int64)
    halo = thick(wide, 3) & ~wide
    out[halo] = (8, 12, 10, 170)
    out[wide] = np.concatenate([lut[np.where(b, lab, near)[wide]], np.full((wide.sum(), 1), 255, np.uint8)], 1)
    return out


def class_overlay(tl, pl, c):
    """Prediction outlines coloured by class + missed expert cells filled and outlined in the expert colour."""
    pc = {l: rgb(CLASSES[k][1]) for l, k in enumerate(c["p_cls"], 1) if l <= pl.max()}
    pc = {l: v for l, v in pc.items() if l in set(np.unique(pl))}
    missed = [l for l in np.unique(tl) if l > 0 and c["t_cls"][l - 1] == CI["missed"]]
    miss_lab = np.where(np.isin(tl, missed), tl, 0)
    under = outline_rgba(miss_lab, {l: EXPERT for l in missed}, width=1, fill={l: (*EXPERT, 60) for l in missed})
    over = outline_rgba(pl, pc)
    a = over[..., 3:4] > 0
    return np.where(a, over, under)


def write_png(path, img):
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if img.ndim == 3:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGRA if img.shape[2] == 4 else cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(path), img)


def centroids(lab, n):
    ys, xs = np.nonzero(lab)
    l = lab[ys, xs]
    c = np.maximum(np.bincount(l, minlength=n + 1), 1)
    return np.bincount(l, ys, n + 1) / c, np.bincount(l, xs, n + 1) / c


# ---------------------------------------------------------------- per sample
def do_sample(split, n, cards_here, featured, stats, gallery):
    """One sample: overlays + per-card counts + gallery tiles. Saved to <split>/_cache/callus_<n>.json when done, so a
    job cut off by its time limit resumes at the next sample (same cards and featured list → the cache is reused)."""
    cache = DST / split / "_cache" / f"callus_{n}.json"
    if cache.exists():
        z = json.loads(cache.read_text())
        if z["cards"] == sorted(cards_here) and z["featured"] == sorted(featured):
            for nm, cnt in z["stats"].items():
                stats.setdefault(nm, []).append(cnt)
            for nm, g in z["gallery"].items():
                for k, lst in g.items():
                    gallery.setdefault(nm, {}).setdefault(k, []).extend(lst)
            log(f"{split} callus_{n}: done in an earlier run, reused")
            return z["wins"]
    rng = np.random.default_rng(SEED + int(n))      # per sample, so a resumed run draws the same tiles
    mine, before = {}, {}
    t0 = time.time()
    dapi, polyt, mask = io.load_sample("callus", n)
    log(f"{split} callus_{n}: {mask.shape}, loaded in {time.time() - t0:.0f}s")
    wins = choose_windows(str(n), mask)
    P3, D3 = io.down_image(polyt.astype(np.float32), F), io.down_image(dapi.astype(np.float32), F)
    sub = P3[::4, ::4]
    pq = np.percentile(sub, [1, 98.5])
    tpath = DATA / "callus" / "data" / f"callus_{n}_transcripts_merscope_filtered.txt"
    tx, ty = io.read_transcripts(tpath) if tpath.exists() else (np.zeros(0), np.zeros(0))
    log(f"   {len(tx):,} transcripts; windows: {[(w['id'], w['coverage']) for w in wins]}")
    wdir = {w["id"]: DST / split / w["id"] for w in wins}
    for w in wins:
        s3 = (slice(w["y"] // F, (w["y"] + WIN) // F), slice(w["x"] // F, (w["x"] + WIN) // F))
        write_png(wdir[w["id"]] / "polyt.png", stretch(P3[s3]))
        write_png(wdir[w["id"]] / "dapi.png", stretch(D3[s3]))
        w.update(scale=F, display_px=WIN // F, um_per_px=round(0.108 * F, 3), cards={})
    expert_done = False
    for nm in cards_here:
        t = time.time()
        try:
            z = np.load(PREDS / split / f"{nm}__callus_{n}.npz")
            pred = ev.upsample_nearest(z["mask"].astype(np.int32), mask.shape)
            c = classify(mask, pred)
            del pred
            cnt = counts(c)
            cnt["rna_n"] = int(len(tx))
            cnt["rna_same"], cnt["rna_any"] = rna_same_cell(c, tx, ty) if len(tx) else (0.0, 0.0)
            stats.setdefault(nm, []).append(cnt)
            mine[nm] = cnt
            tl, pl = io.down_mask(c["true"], F), io.down_mask(c["pred"], F)
            for w in wins:
                s3 = (slice(w["y"] // F, (w["y"] + WIN) // F), slice(w["x"] // F, (w["x"] + WIN) // F))
                a, b = tl[s3], pl[s3]
                if not expert_done:
                    write_png(wdir[w["id"]] / "expert.png",
                              outline_rgba(a, {l: EXPERT for l in np.unique(a) if l > 0}))
                write_png(wdir[w["id"]] / f"{nm}.png", class_overlay(a, b, c))
                w["cards"][nm] = dict(
                    true={k: int(sum(c["t_cls"][l - 1] == CI[k] for l in np.unique(a) if l > 0)) for k in TRUE_CLASSES},
                    pred={k: int(sum(c["p_cls"][l - 1] == CI[k] for l in np.unique(b) if l > 0)) for k in PRED_CLASSES})
            expert_done = True
            if nm in featured:
                gallery.setdefault(nm, {})
                before[nm] = {k: len(v) for k, v in gallery[nm].items()}
                tile_cells(nm, n, c, tl, pl, P3, pq, gallery[nm], rng)
            s = cnt["true"]
            log(f"   {nm:<30} good {s['good']:>4} loose {s['loose']:>4} merged {s['merged']:>3} split {s['split']:>3} "
                f"missed {s['missed']:>4} | extra bg {cnt['pred']['extra_bg']:>3} tissue {cnt['pred']['extra_tissue']:>3}"
                f" | RNA same cell {cnt['rna_same']:.1%} ({time.time() - t:.0f}s)")
            del c, tl, pl
        except Exception:
            log(f"   FAILED {nm} on callus_{n}: {traceback.format_exc().strip().splitlines()[-1]}")
    for w in wins:
        (wdir[w["id"]] / "window.json").write_text(json.dumps(w, indent=1))
    added = {nm: {k: v[before[nm].get(k, 0):] for k, v in gallery[nm].items()} for nm in before}
    if sorted(mine) == sorted(cards_here):              # cache only a complete sample (no card failed)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(dict(cards=sorted(cards_here), featured=sorted(featured), stats=mine,
                                         gallery=added, wins=wins)))
    return wins


def blend(img, lay, k=1.0):
    m = lay[..., 3:4] / 255.0 * k
    return (img * (1 - m) + lay[..., :3] * m).astype(np.uint8)


def tile_cells(nm, n, c, tl, pl, P3, pq, out, rng):
    """Random cells per class → zoomed tiles: PolyT, every outline faint (expert yellow, model by class), and the
    subject drawn bold: the expert cell (filled if missed) plus the predictions touching it, or the prediction plus
    the expert cells under it."""
    import cv2
    yt, xt = centroids(tl, len(c["t_cls"]))
    yp, xp = centroids(pl, len(c["p_cls"]))
    pick = {"good": ("t", CI["good"]), "loose": ("t", CI["loose"]), "merged": ("t", CI["merged"]),
            "split": ("t", CI["split"]), "missed": ("t", CI["missed"]), "extra_bg": ("p", CI["extra_bg"]),
            "extra_tissue": ("p", CI["extra_tissue"])}
    pcol = lambda q: rgb(CLASSES[c["p_cls"][q - 1]][1])
    for name, (side, k) in pick.items():
        cls, cy, cx = (c["t_cls"], yt, xt) if side == "t" else (c["p_cls"], yp, xp)
        lab = tl if side == "t" else pl
        area3s = np.bincount(lab.ravel(), minlength=len(cls) + 1)
        ids = np.flatnonzero(cls == k) + 1
        ids = ids[area3s[ids] > 0]                   # visible at 3×
        have = out.setdefault(name, [])
        for l in rng.permutation(ids)[:max(N_TILE - len(have), 0)]:
            h = int(max(40, 1.3 * np.sqrt(area3s[l])))
            y0, x0 = int(max(cy[l] - h, 0)), int(max(cx[l] - h, 0))
            s = (slice(y0, y0 + 2 * h), slice(x0, x0 + 2 * h))
            a, b = tl[s], pl[s]
            subj = (a if side == "t" else b) == l
            other = b if side == "t" else a
            q, cnt = np.unique(other[subj], return_counts=True)
            near = set(q[(q > 0) & (cnt > 0.1 * subj.sum())].tolist())
            ta = {l} if side == "t" else near
            pa = near if side == "t" else {l}
            img = np.repeat(stretch(P3[s], pq)[..., None], 3, 2)
            img = blend(img, outline_rgba(a, {u: EXPERT for u in np.unique(a) if u > 0}, width=1), 0.4)
            img = blend(img, outline_rgba(b, {u: pcol(u) for u in np.unique(b) if u > 0}, width=1), 0.4)
            fill = {l: (*EXPERT, 70)} if name == "missed" else None
            img = blend(img, outline_rgba(np.where(np.isin(a, list(ta)), a, 0), {u: EXPERT for u in ta}, width=2,
                                          fill=fill))
            img = blend(img, outline_rgba(np.where(np.isin(b, list(pa)), b, 0), {u: pcol(u) for u in pa}, width=2))
            img = cv2.resize(img, (192, 192), interpolation=cv2.INTER_NEAREST)
            f = f"{name}_{len(have)}.png"
            write_png(DST / GAL / nm / f, img)
            have.append(dict(file=f"{GAL}/{nm}/{f}", sample=int(n), y=int(cy[l] * F), x=int(cx[l] * F),
                             area_native=int(area3s[l] * F ** 2)))


# ---------------------------------------------------------------- figures (slides)
def figures(split, wins, featured, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fd = DST / "figs"
    fd.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "text.color": "#0b0b0b",
                         "figure.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb"})
    legend = [Patch(color=CLASSES[CI[k]][1], label=lbl) for k, lbl in (
        ("good", "tight outline"), ("loose", "loose outline"), ("merged", "merged / split"),
        ("extra_bg", "extra cell"), ("missed", "missed (filled)"))]
    for w in wins:
        d = DST / split / w["id"]
        cols = ["polyt", "expert"] + [c for c in featured if c in w["cards"]]
        fig, ax = plt.subplots(1, len(cols), figsize=(3.2 * len(cols), 3.6))
        base = plt.imread(d / "polyt.png")
        for a, col in zip(np.atleast_1d(ax), cols):
            a.imshow(base, cmap="gray", vmin=0, vmax=1)
            if col != "polyt":
                a.imshow(plt.imread(d / f"{col}.png"))
            title = {"polyt": "PolyT image", "expert": "expert outlines"}.get(col, col)
            if col in w["cards"]:
                t = w["cards"][col]["true"]
                found = t["good"] + t["loose"]
                title += f"\nfound {found}/{sum(t.values())}, tight {t['good']}"
            a.set_title(title, fontsize=9); a.axis("off")
        fig.legend(handles=legend, loc="lower center", ncol=5, frameon=False, fontsize=8)
        fig.suptitle(f"{w['id']} ({w['kind']} window, {w['size'] * 0.108:.0f} µm wide; outlines coloured by result)",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0.07, 1, 0.95))
        fig.savefig(fd / f"fig_overlays_{w['id']}.png", dpi=150); plt.close(fig)
    # outline quality: what happens to the expert's cells, per size bin
    show = [c for c in featured if c in summary]
    rows = [(c, b) for c in show for b in BIN_NAMES + ("all",)]
    fig, ax = plt.subplots(figsize=(8.5, 0.34 * len(rows) + 1.4))
    keys = ("good", "loose", "merged", "missed")      # merged segment = merged + split (same colour)
    for i, (c, b) in enumerate(rows):
        sh = dict(summary[c]["true_share"] if b == "all" else summary[c]["bin_share"][b])
        sh["merged"] += sh.pop("split")
        n = summary[c]["n_true"] if b == "all" else sum(summary[c]["by_bin"][b].values())
        left = 0.0
        for k in keys:
            v = sh[k]
            ax.barh(i, v, left=left, height=0.72, color=CLASSES[CI[k]][2], edgecolor="#fcfcfb", linewidth=1.5)
            if v >= 0.08:
                ax.text(left + v / 2, i, f"{v:.0%}", ha="center", va="center", fontsize=7.5,
                        color="#0b0b0b" if k == "missed" else "white")
            left += v
        ax.text(1.01, i, f"n={n}", va="center", fontsize=7.5, color="#55554f")
    ax.set_yticks(range(len(rows)), [f"{c} · {b}" for c, b in rows], fontsize=8)
    ax.invert_yaxis(); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0%}")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"What happens to each expert-drawn cell ({split.upper()} callus "
                 f"{' + '.join(str(w) for w in sorted({w['sample'] for w in wins}))}, whole images)", fontsize=10, loc="left")
    names = dict(good="found, tight outline", loose="found, loose outline", merged="merged / split", missed="missed")
    ax.legend(handles=[Patch(color=CLASSES[CI[k]][2], label=names[k]) for k in keys], ncol=4, frameon=False,
              loc="upper left", bbox_to_anchor=(0, -0.04), fontsize=8)
    fig.tight_layout(); fig.savefig(fd / f"fig_outline_quality{SFX}.png", dpi=150); plt.close(fig)


def gallery_figs(gallery):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for nm, g in gallery.items():
        names = [k for k in ("good", "loose", "merged", "split", "missed", "extra_bg", "extra_tissue") if g.get(k)]
        if not names:
            continue
        fig, ax = plt.subplots(len(names), N_TILE, figsize=(1.6 * N_TILE, 1.75 * len(names)), squeeze=False)
        for r, k in enumerate(names):
            for j in range(N_TILE):
                a = ax[r, j]; a.axis("off")
                if j < len(g[k]):
                    a.imshow(plt.imread(DST / g[k][j]["file"]))
            ax[r, 0].set_title(f"{k}: {CLASSES[CI[k]][3]}", fontsize=8, loc="left")
        fig.suptitle(f"{nm}: random examples per class (seed {SEED}); yellow = expert outline", fontsize=10)
        fig.tight_layout(); fig.savefig(DST / "figs" / f"fig_gallery_{nm}{SFX}.png", dpi=130); plt.close(fig)


# ---------------------------------------------------------------- main
def official(nm, samples, prefix):
    fs = [OUT / "scores" / f"{prefix}{nm}__callus_{n}.json" for n in samples]
    if all(f.exists() for f in fs):
        return round(pooled({n: json.loads(f.read_text()) for n, f in zip(samples, fs)}, "AP_strict"), 4)
    return None


GAL, SFX = "gallery", ""                       # per split: VAL keeps the original names, TEST gets its own


def run_split(split, samples):
    global GAL, SFX
    GAL, SFX = ("gallery", "") if split == "val" else (f"gallery_{split}", f"_{split}")
    files = sorted((PREDS / split).glob("*__callus_*.npz"))
    names = sorted({f.name.split("__callus_")[0] for f in files})
    if split != "val" and TEST_CARDS:                 # TEST pictures: only the cards shown on slides (fits 45 min)
        names = [nm for nm in names if nm in TEST_CARDS]
    if not names:
        log(f"no predictions in {PREDS / split}; run job 9 {'verify' if split == 'val' else 'test'} first")
        return None
    off = {nm: official(nm, samples, "final_" if split == "val" else f"{split}_") for nm in names}
    ranked = sorted((n for n in names if off[n] is not None and n != "stock"), key=lambda n: -off[n])
    featured = FEATURE or [c for c in ["stock"] + ranked[:3] if c in names]     # before + the top 3
    log(f"{split}: {len(names)} card(s) {names}; featured on slides: {featured}")
    stats, gallery, wins = {}, {}, []
    for n in samples:
        here = [nm for nm in names if (PREDS / split / f"{nm}__callus_{n}.npz").exists()]
        wins += do_sample(split, n, here, featured, stats, gallery)
    summary = {nm: dict(pool(parts), official_ap50_strict=off[nm], samples=len(parts)) for nm, parts in stats.items()}
    log(f"================ JOB 12 SUMMARY ({split}, whole images, every expert cell classified) ================")
    log(f"{'card':<30}{'AP job9':>8}{'AP here':>8}{'AP@.75':>7}{'tight':>7}{'loose':>7}{'mrg+spl':>8}{'missed':>7}"
        f"{'extra':>6}{'IoU med':>8}{'size ×':>7}{'RNA ok':>7}{'area found':>11}{'area right':>11}")
    for nm in sorted(summary, key=lambda k: -summary[k]["ap50_strict"]):
        s = summary[nm]; t = s["true_share"]
        o = f"{s['official_ap50_strict']:.3f}" if s["official_ap50_strict"] is not None else "  -  "
        log(f"{nm:<30}{o:>8}{s['ap50_strict']:>8.3f}{s['ap75_strict']:>7.3f}{t['good']:>7.0%}{t['loose']:>7.0%}"
            f"{t['merged'] + t['split']:>8.0%}{t['missed']:>7.0%}"
            f"{(s['pred']['extra_bg'] + s['pred']['extra_tissue']) / max(s['n_pred'], 1):>6.0%}"
            f"{s['matched_iou_median'] or 0:>8.2f}{s['matched_area_ratio_median'] or 0:>7.2f}{s['rna_same_cell']:>7.0%}"
            f"{s['area_found']:>11.0%}{s['area_covered']:>11.0%}")
    log("columns: tight/loose/mrg+spl/missed = share of expert cells; extra = share of predicted cells matching no "
        "expert cell; size × = median predicted/expert area of found cells (< 1 = outlines drawn too small); "
        "RNA ok = share of RNA molecules put in the right cell; area found = share of expert cell area in cells the "
        "model found (IoU ≥ 0.5); area right = share of expert cell area the matching outline actually covers")
    any_s = next(iter(summary.values()), None)
    if any_s:
        log("   expert cell area by size small/medium/large = "
            + " / ".join(f"{any_s['area_share'][b]:.0%}" for b in BIN_NAMES))
    for nm in featured:
        if nm in summary:
            s = summary[nm]
            log(f"   {nm}: found by size small/medium/large = " + " / ".join(
                f"{(s['bin_share'][b]['good'] + s['bin_share'][b]['loose']):.0%}" for b in BIN_NAMES)
                + f"; of the cells it finds, {s['found_cells_tight']:.0%} have a tight outline; area found by size "
                + " / ".join(f"{s['area_found_by_bin'][b]:.0%}" for b in BIN_NAMES))
    try:
        figures(split, wins, featured, summary)
        gallery_figs(gallery)
    except Exception:
        log(f"figures FAILED: {traceback.format_exc()}")
    return dict(cards=summary, windows=wins, featured=featured, gallery=gallery)


def main():
    DST.mkdir(parents=True, exist_ok=True)
    _, val, _ = split_lists()
    man = dict(made=time.strftime("%Y-%m-%d %H:%M"), job="hazel/job12.py", seed=SEED,
               metric="strict: every unmatched prediction counts; IoU ≥ 0.5 = found, ≥ 0.75 = tight",
               classes=[dict(name=c[0], overlay=c[1], chart=c[2], meaning=c[3]) for c in CLASSES],
               expert_colour="#FFD23F", note="overlays are 3× display maps; whole-image classes come from the 3× "
                                            "predictions upsampled to full size, so AP can differ from job 9 by ~0.01")
    man["val"] = run_split("val", val)
    from psi import splits
    if (OUT / "final_test_done.json").exists() and (PREDS / "test").exists() and not QUICK:
        log("TEST is closed (final_test_done.json): drawing TEST overlays too")
        man["test"] = run_split("test", splits.TEST)
    (DST / "manifest.json").write_text(json.dumps(man, indent=1))
    mb = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file()) / 1e6
    log(f"wrote {DST} ({mb:.1f} MB). Download the whole 'overlays' folder (Files → select → Download).")


if __name__ == "__main__":
    t = time.time()
    try:
        main()
    except Exception:
        log(f"JOB 12 FAILED:\n{traceback.format_exc()}")
    log(f"JOB12_DONE ({(time.time() - t) / 60:.0f} min)")
