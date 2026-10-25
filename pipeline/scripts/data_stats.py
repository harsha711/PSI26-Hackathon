"""Per-sample stats for every real image/mask pair: size, annotated coverage, cell count, diameter."""
import glob, json, re, sys
from pathlib import Path
import numpy as np, tifffile
from skimage.measure import regionprops

DATA = Path(sys.argv[1] if len(sys.argv) > 1 else "/ephemeral/hackathon-data")
rows = []
for mpath in sorted(DATA.glob("*/masks/*_masks.tif")):
    organ, stem = mpath.parent.parent.name, mpath.name.replace("_masks.tif", "")
    if organ.startswith("_"):
        continue
    imgs = sorted(p.name.replace(stem + "_", "").replace(".tif", "") for p in (DATA / organ / "images").glob(stem + "_*.tif"))
    with tifffile.TiffFile(mpath) as t:
        m = t.asarray()
    if m.ndim > 2:
        rows.append(dict(sample=stem, organ=organ, shape=list(m.shape), channels=imgs, note="3D mask, skipped"))
        continue
    props = regionprops(m.astype(np.int32))
    areas = np.array([p.area for p in props])
    diam = 2 * np.sqrt(areas / np.pi)
    ys, xs = np.nonzero(m)
    bbox = [int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())]
    bbox_area = (bbox[1] - bbox[0]) * (bbox[3] - bbox[2])
    rows.append(dict(sample=stem, organ=organ, shape=list(m.shape), channels=imgs, n_cells=len(props),
                     coverage_in_bbox=round(float((m > 0).sum() / bbox_area), 3), bbox=bbox,
                     diam_p10=round(float(np.percentile(diam, 10)), 1), diam_median=round(float(np.median(diam)), 1),
                     diam_p90=round(float(np.percentile(diam, 90)), 1)))
    r = rows[-1]
    print(f"{stem:14s} {str(r['shape']):16s} cells={r['n_cells']:6d} cov={r['coverage_in_bbox']:.2f} "
          f"diam p10/med/p90={r['diam_p10']}/{r['diam_median']}/{r['diam_p90']} ch={imgs}", flush=True)
json.dump(rows, open("data_stats.json", "w"), indent=1)
