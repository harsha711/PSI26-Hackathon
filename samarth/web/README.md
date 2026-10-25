# Wallflower (web): finding plant cells whose walls don't show

React front end (`web/`) + FastAPI back end (`server/`). Fonts (Fraunces, Instrument Sans, JetBrains Mono) are bundled
from npm, so the site needs no internet on the projector machine. The site works on its own from recorded data; when the
server runs, the badge turns green ("Live · laptop GPU") and three things become live: slicing the mesh at any
position, switching paint layers, and outlining your own PolyT TIFF (+ DAPI, + expert mask to score it).

```bash
# 1. server (from the repo root; one Cellpose job at a time on the Mac GPU)
PYTHONPATH=$PWD .venv/bin/uvicorn server.app:app --port 8000
# 2. site (dev, proxies /api to :8000)
cd web && npm install && npm run dev        # http://localhost:5173
# one port instead: cd web && npm run build, then open http://localhost:8000 (the server serves web/dist)
# regenerate the recorded data (callus 1 crop + stock Cellpose, root mesh, 30 cuts), ~1 min:
PYTHONPATH=$PWD .venv/bin/python web/scripts/export_assets.py
# record the Section view's runs (demo = stock Cellpose on a 2,048 px callus 1 crop in data/demo/, + Harsha's 8
# synthetic pairs); --skip-cellpose keeps the recorded demo and only redoes Harsha's:
PYTHONPATH=$PWD .venv/bin/python web/scripts/record_section.py
```

**Adding a teammate's model (e.g. the final one):** copy their card folder (`card.json` + the model file, relative
path in `model`; for a script card also its `predict.py`) into `final_candidates/<name>/`, or point `PSI_CARDS` at the
folder that holds it, and restart the server. It shows up in the model lists. The Section view runs every card with
its full recipe (single, merge, two-pass, ds2ds3, or the owner's own script on the full-resolution image); Segment
doesn't run script cards yet.

**Recording the stage run:** run the image live in Section, then *Keep this run → Save*. It's written to
`web/public/data/section/` (and `web/dist/` if built), goes first in the list and replays with the server off. Or from
the command line, for the callus 1 demo crop: `record_section.py --model <card name>`.

**API** (`server/app.py`): `GET /api/health` · `POST /api/slice` `{offset_um, normal, layers}` · `POST /api/segment`
(form: `model`, `sample=callus_1` or `polyt` [+ `dapi`, `mask`] TIFFs ≤ 2,048 px a side) · `POST /api/section` (form:
`image` = PolyT TIFF, 2-channel PolyT + DAPI TIFF, or PNG / JPEG / WebP, [+ `dapi`, `mask`], `model`, `scale` 0 = auto)
→ labels, outlines, PolyT / DAPI repainted from the labels, per-cell contours for the 3D view (`server/section.py`). Errors come back as one
sentence saying what's wrong and how to fix it. Shared image code lives in `server/imaging.py`, so recorded and
live images look the same.

Keys: `1–5` views · `← →` steps · `↑ ↓` move the cut · `Space` flips the compare slider · `[` `]` hide side panels ·
`H` hide all UI · `D` design controls.
**Section view** (`src/views/Section.tsx`): one section in 3D and 2D, linked by cell ID (after Harsha's explainer).
Upload an image or pick a recorded run; the dock steps through Your image → Outlines → Labels → Generated stains, and
both panes show the same picture. `?run=harsha-tissue-00027&cell=2#/section/2` opens one run with one cell selected.

A link can carry a look: `?palette=abyss&layout=rail` (also `forest`, `graphite`, `float`). `?notour` skips the tour.

## Demo day
```bash
./demo.sh            # from samarth/: builds the site, serves site + live API on http://localhost:8000
```
- **Instant, no model needed:**
  - Segment → *Compare models*: any two team models on 7 real held-out windows (Hazel job 12, imported with `web/scripts/import_overlays.py <overlays folder>`).
  - Section → recorded runs *Callus 1 crop · Adit v3* (266 cells) and *· Stock Cellpose-SAM* (50 cells), saved with `web/scripts/record_section.py --model adit_v3_mac,stock`.
  - Results → *Every expert cell*.
- **Live: Adit v3 on the Mac GPU, about 2½–3 min for a 2,048 px crop.** It needs the card folder `final_candidates/adit_v3_mac/`:
  - Adit's frozen `predict.py`, changed only to choose the Apple GPU. Its output is pixel-identical to the original run on the CPU (callus 1 crop: 266 cells, strict 0.479 against the expert), which takes 334 s.
  - `model.pt`, a link to the downloaded weights.
  - `card.json`, with `pythonpath` set to the downloaded `_deps`.

  Stock Cellpose takes 10–40 s.
- **What runs Adit's script:** Segment and Section both run cards that bring their own script. Segment's "Where to annotate" ranking needs the network's confidence map, so it's skipped for them.

## What's real and what's pending
- **Real:**
  - the callus 1 window (PolyT, DAPI, expert outlines, 110,331 transcripts);
  - stock Cellpose outlines and confidence, computed locally;
  - the root mesh and the 30 cuts, from `psi/geometry.py` and `psi/render.py`;
  - every number in `src/data/results.json`, each tagged with its RESULTS.md entry.
- **Pending:**
  - "our model" outlines. No fine-tuned model is on this laptop yet, so the recorded view shows the expert outlines in its place and says so. Once a card is in `final_candidates/`, pick it in Segment and run it live.
  - the "% RNA in the same cell as the expert" number for our model.
  - TEST numbers.
  - team names.

## Critique checklist (one per question we test)
1. **Do biologists see what they want?** Segment → Compare: is stock vs expert obvious within 5 s? Is "cells drawn correctly out of 100" understood without the tooltip?
2. **Does it fit their workflow?** Segment → Where to annotate: would a biologist outline the numbered crops? The ranking currently uses *stock* Cellpose's confidence and only weakly tracks real errors (ρ = −0.19 on this window). Recompute it with our model before showing it as advice.
3. **Can non-tech people navigate it?** Run the tour cold with one person. Count where they hesitate.
4. **Are comparisons clear?** Amber = stock, green = ours, yellow = expert on every screen. Results tiles open with the full explanation.

Design questions for the team: palette (`D` panel, try all three on the projector), floating vs docked panels, glass
blur and tint, the liquid refraction toggle (Chrome only), and the plain vs glass cutting plane.
