# Cell Studio (web)

React front end (`web/`) + FastAPI back end (`server/`). The site works on its own from recorded data; when the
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
```

**Adding a teammate's model:** copy their card folder (`card.json` + the model file, relative path in `model`) into
`final_candidates/<name>/` and restart the server. It shows up in Segment's model list. Script-mode cards are listed
but can't run live yet.

**API** (`server/app.py`): `GET /api/health` · `POST /api/slice` `{offset_um, normal, layers}` · `POST /api/segment`
(form: `model`, `sample=callus_1` or `polyt` [+ `dapi`, `mask`] TIFFs ≤ 2,048 px a side). Errors come back as one
sentence saying what's wrong and how to fix it. Shared image code lives in `server/imaging.py`, so recorded and
live images look the same.

Keys: `1–4` views · `← →` steps · `↑ ↓` move the cut · `Space` flips the compare slider · `[` `]` hide side panels ·
`H` hide all UI · `D` design controls.
A link can carry a look: `?palette=abyss&layout=rail` (also `forest`, `graphite`, `float`). `?notour` skips the tour.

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
