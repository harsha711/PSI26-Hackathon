"""Record Segment's built-in runs (the site replays them when the server is off).

    PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_segment.py [--model adit_v3_mac,stock]

Runs each model on a built-in real window (default: server DEFAULT_SAMPLE) through the same code as POST /api/segment (server/app.py), so a recorded run
and a live run are identical. Writes web/public/data/segment/run_<model>.json (the API response) and the downloads
web/public/data/segment/export/<model>/{mask.tif, cells.geojson, cell_by_gene.csv}, plus runs.json (the list).
"""
import argparse
import base64
import io
import json
import sys
import time
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from server import app as api, cells  # noqa: E402

OUT = ROOT / "web" / "public" / "data" / "segment"
LABEL = {"stock": "Stock Cellpose", "adit_v3_mac": "Wallflower", "adit_v3": "Wallflower"}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="adit_v3_mac,stock")
    ap.add_argument("--sample", default=api.DEFAULT_SAMPLE, help="a server SAMPLE name")
    args = ap.parse_args()
    runs = []
    for m in args.model.split(","):
        t = time.time()
        res = api.segment(model=m, sample=args.sample, polyt=None, dapi=None, mask=None, transcripts=None)
        L, um, tx = api.RUNS[res["run_id"]]
        ex = OUT / "export" / m
        ex.mkdir(parents=True, exist_ok=True)
        buf = io.BytesIO()
        tifffile.imwrite(buf, L.astype(np.uint32), compression="zlib")
        (ex / "mask.tif").write_bytes(buf.getvalue())
        (ex / "cells.geojson").write_text(cells.geojson(L, um))
        if "cell_by_gene.csv" in res["exports"]:
            (ex / "cell_by_gene.csv").write_text(cells.cell_by_gene(L, um, tx))
        res.update(source="recorded", label=LABEL.get(m, m), recorded=time.strftime("%a %b %d, %H:%M"),
                   export_base=f"/data/segment/export/{m}/")
        (OUT / f"run_{m}.json").write_text(json.dumps(res, separators=(",", ":")))
        (OUT / f"outlines_{m}.png").write_bytes(base64.b64decode(res["outlines"].split(",", 1)[1]))   # for Story
        runs.append(dict(model=m, label=LABEL.get(m, m), cells=res["cells"], seconds=res["seconds"], file=f"run_{m}.json"))
        print(f"{m}: {res['cells']} cells in {time.time() - t:.0f} s, score {res['check'].get('score', {}).get('ap_strict')}")
    (OUT / "runs.json").write_text(json.dumps(dict(sample=f"Callus {api.SAMPLE[args.sample]['n']} · {api.SAMPLE[args.sample]['window'][2] * 0.108:.0f} µm window", id=args.sample, runs=runs), indent=1))
