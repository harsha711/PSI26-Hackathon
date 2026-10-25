"""Record the Section view's built-in runs (the site replays them when the server is off).

    PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_section.py [--model NAME] [--skip-cellpose]

Writes web/public/data/section/<id>.json in exactly the format POST /api/section returns, plus index.json:
  demo          a model (default stock Cellpose; --model = any card the server lists) on a 2,048 px callus 1 crop
                (data/demo/callus1_{polyt,dapi,masks}_2048.tif, a validation sample), scored against the expert
                outlines
  harsha-*      Harsha's 8 calibrated synthetic training pairs (web/public/data/harsha/): their known labels,
                no model involved
"""
import argparse
import json
import sys
import time
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from psi import io as pio  # noqa: E402
from server import imaging as im, section as sec  # noqa: E402

OUT = ROOT / "web" / "public" / "data" / "section"
HARSHA = ROOT / "web" / "public" / "data" / "harsha"
DEMO = ROOT / "data" / "demo"


def write(sid, res, index, title, sub, thumb):
    (OUT / f"{sid}.json").write_text(json.dumps(res, separators=(",", ":")))
    index.append(dict(id=sid, title=title, sub=sub, thumb=thumb, cells=res["cells_n"]))
    print(f"{sid}: {res['cells_n']} cells, {(OUT / f'{sid}.json').stat().st_size / 1e6:.1f} MB")


LABEL = {"stock": "Stock Cellpose-SAM", "adit_v3_mac": "Adit v3", "adit_v3": "Adit v3"}


def demo(index, model, sid="demo"):
    P, D, M = (tifffile.imread(DEMO / f"callus1_{k}_2048.tif") for k in ("polyt", "dapi", "masks"))
    f = pio.F
    from server.models import Registry
    reg = Registry()
    card, runner = reg.runner(model)
    t = time.time()
    L, secs = sec.run_model(card, runner, P, D, f)
    Pw, Dw, Mw = (a[:L.shape[0], :L.shape[1]] for a in (sec.to_work(P, f), sec.to_work(D, f), pio.down_mask(M.astype(np.int32), f)))
    res = sec.build(Pw, Dw, L, im.UM_PER_PX_NATIVE * f, im.STOCK if model == "stock" else im.OURS, Mw)
    how = next(r["describe"] for r in reg.public() if r["id"] == model)
    name = LABEL.get(model, model)
    res.update(source="recorded", title="Callus 1 · 2,048 px crop", model=model, device=cp_device(), scale=f,
               seconds=round(secs, 1), labels_from=f"{name} · {how}", recorded=time.strftime("%a %b %d, %H:%M"))
    iio.imwrite(OUT / "demo_thumb.jpg", im.gray(pio.down_image(P, 16)), quality=85)
    write(sid, res, index, f"Callus 1 crop · {name}", f"Real · {name} · {round(time.time() - t)} s on {cp_device()}",
          "/data/section/demo_thumb.jpg")


def cp_device():
    import torch
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def harsha(index):
    for s in json.loads((HARSHA / "samples.json").read_text())["samples"]:
        a = s["assets"]
        P, D = (iio.imread(HARSHA / a[k])[..., :3].max(-1).astype(np.float32) for k in ("polyt", "dapi"))
        L = iio.imread(HARSHA / a["mask"]).astype(np.int32)
        um = (s.get("plane") or {}).get("pixelSize", im.UM_PER_PX_NATIVE * pio.F)
        res = sec.build(P, D, L, um, im.EXPERT)
        route = "3D mesh section" if s["kind"] == "mesh" else "procedural 2D tissue"
        res.update(source="harsha", title=f"{s['title']} · synthetic", model=None, scale=1,
                   labels_from=f"Known labels: Harsha's calibrated synthetic pair ({route}, renderer {s['renderer']})")
        sid = "harsha-" + s["id"].replace("synth_cal_", "").replace("_", "-")
        write(sid, res, index, s["title"], f"Synthetic · {route} · {s['cellCount']} cells", "/data/harsha/" + a["polyt"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="stock", help="card name(s) for the demo runs, comma-separated (final_candidates/<name>/ or "
                    "$PSI_CARDS); the first is saved as 'demo', the others as 'demo-<name>'")
    ap.add_argument("--skip-cellpose", action="store_true", help="keep the recorded demo run, redo Harsha's samples")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    index = []
    if args.skip_cellpose:
        old = json.loads((OUT / "index.json").read_text())
        index += [e for e in old if e["id"] == "demo" or e["id"].startswith("demo-")]
    else:
        for i, m in enumerate(args.model.split(",")):
            demo(index, m, "demo" if i == 0 else f"demo-{m}")
    harsha(index)
    kept = [e for e in (json.loads((OUT / "index.json").read_text()) if (OUT / "index.json").exists() else [])
            if e["id"].startswith("run-")]                  # runs recorded from the site stay listed, first
    (OUT / "index.json").write_text(json.dumps(kept + index, indent=1))
