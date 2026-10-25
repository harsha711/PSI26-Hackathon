"""Bring Hazel job 12's model overlays into the site (Segment → Compare models, Results → outcome chart, gallery).

    ../.venv/bin/python web/scripts/import_overlays.py "/path/to/overlays"

Input: the folder job 12 writes (manifest.json, val/<window>/{polyt,dapi,expert,<card>}.png, gallery/<card>/*.png).
Output: web/public/data/compare/ — compare.json, <window>/{polyt,dapi}.jpg + {expert,<card>}.png, gallery/<card>/*.png.
The overlay PNGs are copied as-is: outline colour = what happened to the cell (tight, loose, merged/split, missed,
extra), not which model drew it.
"""
import json
import shutil
import sys
from pathlib import Path

import imageio.v3 as iio
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "web" / "public" / "data" / "compare"
SKIP = ("ladder_",)                                   # the recipe-ladder steps stay on Hazel

NAMES = {
    "stock": ("Stock Cellpose", "cellpose"),
    "samarth_v2": ("Samarth v2", "samarth"),
    "adit_v3": ("Adit v3", "adit"),
    "adit_cpdino_real5_3scale": ("Adit v1 (DINO, 3 scales)", "adit"),
    "combo_harsha3": ("Harsha combo", "harsha"),
    "combo_harsha3_tta": ("Harsha combo + flips", "harsha"),
    "combo_ens_tta": ("Team ensemble + flips", "team"),
    "pratham_fr_real_e100_s2": ("Pratham", "pratham"),
    "team4_cal_then_real_both_s0": ("Team 4 (PolyT + DAPI)", "harsha"),
}


def main(src: Path):
    man = json.loads((src / "manifest.json").read_text())
    val = man["val"]
    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True)
    windows = []
    for w in val["windows"]:
        wid = w["id"]
        wd = src / "val" / wid
        (OUT / wid).mkdir()
        for k in ("polyt", "dapi"):
            a = iio.imread(wd / f"{k}.png")
            a = a[..., :3].max(-1) if a.ndim == 3 else a
            iio.imwrite(OUT / wid / f"{k}.jpg", a.astype(np.uint8), quality=88)
        cards = [p.stem for p in sorted(wd.glob("*.png")) if p.stem not in ("polyt", "dapi", "expert")
                 and not p.stem.startswith(SKIP)]
        for c in ["expert", *cards]:
            shutil.copy(wd / f"{c}.png", OUT / wid / f"{c}.png")
        n_true = {c: sum(v["true"].values()) for c, v in w["cards"].items()}
        windows.append(dict(id=wid, sample=w["sample"], kind=w["kind"], um_per_px=w["um_per_px"],
                            width_um=round(w["display_px"] * w["um_per_px"], 1),
                            expert_cells=next(iter(n_true.values()), None),
                            cards={c: w["cards"][c] for c in cards if c in w["cards"]}))
    gallery = {}
    for c, kinds in val["gallery"].items():
        (OUT / "gallery" / c).mkdir(parents=True)
        gallery[c] = {}
        for kind, items in kinds.items():
            gallery[c][kind] = []
            for it in items:
                shutil.copy(src / it["file"], OUT / "gallery" / c / Path(it["file"]).name)
                gallery[c][kind].append({**it, "file": f"gallery/{c}/{Path(it['file']).name}"})
    allcards = sorted({c for w in windows for c in w["cards"]})
    out = dict(made=man["made"], job=man["job"], metric=man["metric"], note=man["note"], classes=man["classes"],
               featured=val["featured"], windows=windows, gallery=gallery,
               names={c: dict(label=NAMES.get(c, (c, ""))[0], owner=NAMES.get(c, ("", c.split("_")[0]))[1]) for c in allcards},
               whole={c: val["cards"][c] for c in allcards if c in val["cards"]})
    (OUT / "compare.json").write_text(json.dumps(out, separators=(",", ":")))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e6
    print(f"{len(windows)} windows × {len(allcards)} models, {sum(len(v) for g in gallery.values() for v in g.values())} "
          f"gallery crops → {OUT} ({size:.1f} MB)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
