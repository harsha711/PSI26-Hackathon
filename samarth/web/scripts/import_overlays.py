"""Copy job 12's downloaded `overlays/` folder into the site (web/public/data/overlays/) and print what's in it.

    .venv/bin/python web/scripts/import_overlays.py ~/Downloads/overlays

Data contract (all paths relative to /data/overlays/):
  manifest.json
    classes[]          {name, overlay (hex on images), chart (hex on light charts), meaning}; expert colour = expert_colour
    val.featured[]     card names for the main comparison (stock, samarth_v2, best two team cards)
    val.cards{name}    whole-VAL stats: ap50_strict, ap75_strict, precision, recall, found_cells_tight,
                       true_share{good,loose,merged,split,missed}, bin_share{small,medium,large}{...},
                       pred_share{good,loose,merged,split,extra_bg,extra_tissue}, matched_iou_median,
                       matched_area_ratio_median (< 1 = outlines too small), iou_hist (10 bins 0.5-1.0),
                       rna_same_cell, rna_in_any_cell, official_ap50_strict (job 9)
    val.windows[]      {id, sample, kind web|dense|edge, y, x, size (native px), display_px, um_per_px, cards{name:
                       {true{...}, pred{...}}}} → images in val/<id>/
    val.gallery{card}{class}[]  {file, sample, y, x, area_native}: random examples (seed 26), 192 px tiles
    test               same shape as val, only after the TEST run is closed
  val/<id>/polyt.png, dapi.png   3× display images (same stretch as the site's recorded images)
  val/<id>/expert.png            transparent expert outlines
  val/<id>/<card>.png            transparent outlines coloured by class; missed expert cells filled yellow
  figs/*.png                     ready-made slide figures
Window `callus1_web0` is the exact crop the Segment view already shows (callus 1, y 3000, x 4200, 2400 px), so
`val/callus1_web0/<card>.png` lays straight over /data/segment/polyt.png.
"""
import json
import shutil
import sys
from pathlib import Path

DST = Path(__file__).resolve().parents[1] / "public" / "data" / "overlays"


def main(src):
    src = Path(src).expanduser()
    if (src / "overlays" / "manifest.json").exists():
        src = src / "overlays"
    man = src / "manifest.json"
    if not man.exists():
        sys.exit(f"No manifest.json in {src}. Point this at the downloaded 'overlays' folder from job 12.")
    m = json.loads(man.read_text())
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(src, DST)
    mb = sum(f.stat().st_size for f in DST.rglob("*") if f.is_file()) / 1e6
    print(f"copied {src} → {DST} ({mb:.1f} MB), made {m['made']}")
    for split in ("val", "test"):
        part = m.get(split)
        if not part:
            continue
        print(f"\n{split}: windows {[w['id'] for w in part['windows']]}; featured {part['featured']}")
        for nm, s in sorted(part["cards"].items(), key=lambda kv: -kv[1]["ap50_strict"]):
            t = s["true_share"]
            print(f"  {nm:<30} AP {s['ap50_strict']:.3f} (job 9 {s['official_ap50_strict']})  found "
                  f"{t['good'] + t['loose']:.0%} (tight {t['good']:.0%})  missed {t['missed']:.0%}  "
                  f"merged/split {t['merged'] + t['split']:.0%}  RNA right cell {s['rna_same_cell']:.0%}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__.split("\n\n")[1])
    main(sys.argv[1])
