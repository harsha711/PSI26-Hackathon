"""Do transcripts explain PolyT? Per-cell transcript density vs PolyT/DAPI brightness, and
where transcripts sit inside cells (radial profile), on callus TRAIN samples."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from evaluate import DATA, SPLITS, load_image, load_mask, normalize
from stats import N_BINS, cell_depth, radial_profile

out = {}
for organ in ["callus"]:
    f = SPLITS[organ]["factor"]
    for s in SPLITS[organ]["train"]:
        m = load_mask(organ, s, f)
        tx = pd.read_csv(DATA / organ / "data" / f"{s}_transcripts_merscope_filtered.txt", sep="\t", usecols=["x", "y"])
        yi = np.clip((tx.y.values / f).astype(int), 0, m.shape[0] - 1)
        xi = np.clip((tx.x.values / f).astype(int), 0, m.shape[1] - 1)
        lab = m[yi, xi]
        ids = np.arange(1, m.max() + 1)
        area = np.bincount(m.ravel(), minlength=len(ids) + 1)[1:]
        counts = np.bincount(lab, minlength=len(ids) + 1)[1:]
        ok = area > 50
        dens = counts[ok] / area[ok]
        res = {"n_transcripts": int(len(tx)), "frac_in_cells": float((lab > 0).mean())}
        for ch in ["polyt", "dapi"]:
            img = normalize(load_image(organ, s, ch, f))
            mean = ndi.mean(img, m, ids)[ok]
            res[f"spearman_density_vs_{ch}"] = float(spearmanr(dens, mean)[0])
        _, rel = cell_depth(m)
        tx_img = np.zeros(m.shape, np.float32)
        np.add.at(tx_img, (yi, xi), 1)
        res["transcript_radial"] = radial_profile(tx_img, m, rel).round(3).tolist()
        res["polyt_radial"] = radial_profile(normalize(load_image(organ, s, "polyt", f)), m, rel).round(3).tolist()
        out[s] = res
        print(s, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in res.items()}, flush=True)
json.dump(out, open("results/transcripts_analysis.json", "w"), indent=1)
