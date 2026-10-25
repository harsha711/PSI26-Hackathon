# Wallflower (web): finding plant cells whose walls don't show

React front end (`web/`) + FastAPI back end (`server/`). Fonts are bundled from npm, so the site needs no internet on
the projector machine. Every screen works from saved runs with the server off; with the server on (badge: "Live ·
laptop GPU") you can run your own images, meshes and masks.

```bash
./demo.sh            # from samarth/: builds the site, serves site + live API on http://localhost:8000
# development: server, then site (proxies /api to :8000, or to API_PORT)
PYTHONPATH=$PWD ../.venv/bin/uvicorn server.app:app --port 8000
cd web && npm install && npm run dev        # http://localhost:5173
```

## Three jobs, three audiences
The layout follows what these tools are actually used for (research notes in the redesign plan):
- Biologists mostly need cells they can trust, plus export.
- Synthetic image generation is a tool for people who build models.
- Judges need the evidence.

| View | Who | Steps |
|---|---|---|
| **Segment** | biologist | **Image** (callus 1 or your PolyT TIFF, + DAPI, expert mask, transcript table) → **Outlines** (slider: model vs expert or stock) → **Check** (cell count and size histogram vs expert, unusually large cells, RNA in a cell / in the same cell as the expert, score) → **Export** (label TIFF, GeoJSON in µm, cell × gene CSV) |
| **Generate** | model builder | **Source** (root mesh in 3D, or your `.ply`, or your 2D mask) → **Paint** (4 switch groups) → **Real vs fake** (the expert's callus 1 outlines painted by our generator, next to the real image of the same cells, with brightness histograms; or your own real image + mask) → **Download** (N image/mask pairs, Cellpose training layout) |
| **Compare** | judges | Any two of 9 team models on 7 real held-out windows, outlines coloured by result (Hazel job 12) |
| **Results**, **Story** | judges | Bento of findings; presenter mode |

Why things were cut:
- **The Section view's 3D:** it was 2D outlines pushed up to a made-up depth, not real anatomy.
- **"Generated stains":** it repainted the model's own guesses.
- **"Where to annotate":** its ranking barely tracked real errors (ρ = −0.19).

The 3D mesh stays only in Generate, where it really is the source of the cells.

## Saved runs (what plays with the server off)
```bash
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_segment.py      # Adit v3 + stock on callus 1, ~5 min (adds downloads)
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_generate.py     # real vs fake (4 unpicked draws) + sample zip, ~20 s
../.venv/bin/python web/scripts/import_overlays.py "<job 12 overlays folder>"   # Compare
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/export_assets.py       # callus 1 images, root mesh, 30 cuts
```
Recorded and live runs go through the same functions:
- `server/cells.py`: the check and the exports;
- `server/generate.py`: painting and the training pairs.

**Models:** copy a teammate's card folder (`card.json` + weights, + `predict.py` for script cards) into
`final_candidates/<name>/`, or point `PSI_CARDS` at the folder that holds it, then restart the server.
- **Adit v3 on the Mac GPU:** `final_candidates/adit_v3_mac/` holds Adit's frozen `predict.py`, changed only to pick the Apple GPU. Its output is pixel-identical to the CPU run (callus 1 crop: 266 cells, strict 0.479). It takes about 2½ min for a 2,048 px crop and about 5 min for the 2,400 px callus 1 window.
- **Stock Cellpose:** 10–20 s.

## API (`server/app.py`)
- **Info and control:**
  - `GET /api/health`
  - `POST /api/cancel` stops a running model script.
- **Segment:**
  - `POST /api/segment`
    - Form fields: `model`, plus either `sample=callus_1` or `polyt` with optional `dapi`, `mask` and `transcripts`. Transcripts are a CSV with gene, x, y in image pixels.
    - Returns: outlines and `check`.
  - `GET /api/export/{run_id}/{mask.tif|cells.geojson|cell_by_gene.csv}`
- **Generate:**
  - `POST /api/slice` `{mesh, offset_um, normal, layers, seed}`
  - `POST /api/mesh`: upload a labelled `.ply`.
  - `POST /api/paint`: `mask` (+ `real`), `layers`, `seed`.
  - `POST /api/generate`: `n` (≤ 100) with either `mesh_id` or `mask` → zip.

Errors come back as one sentence saying what's wrong and how to fix it.

Keys: `1–5` views · `← →` steps · `↑ ↓` move the cut · `Space` flips the slider · `[` `]` hide side panels · `H` hide all
UI · `D` design controls. `?notour` skips the tour; `?palette=abyss&layout=rail` shares a look.

## What's real
- **Real images:** the callus 1 window (PolyT, DAPI, expert outlines, 110,331 transcripts).
- **Real model runs:** Adit v3 and stock Cellpose on it, run on this laptop.
- **Real 3D tissue:** the root mesh (1,847 cells).
- **Real comparison:** the 9-model comparison on callus 1 and 2.
- **Generated:**
  - every image in Generate's Paint and Download steps;
  - the right side of Real vs fake.
- **Hand-curated:** the numbers in `src/data/results.json`, each tagged with its RESULTS.md entry.
- **Still open:**
  - TEST numbers;
  - team names (Story);
  - the learned painter (pix2pix; 0.277 vs 0.168 for the hand-built one). Its weights are on Hazel, so Generate uses the hand-built painter.

## Critique checklist (one per question we test)
1. **Do biologists see what they want?** Segment → Outlines: is "our model vs expert" obvious within 5 s?
2. **Does it fit their workflow?** Segment → Check and Export:
   - Are these the checks they'd make before trusting a segmentation?
   - Do the files open in their tools (Fiji, QuPath, Scanpy)?
3. **Can non-tech people navigate it?** Run the tour cold with one person and count where they hesitate.
4. **Are comparisons clear?**
   - Amber = stock, green = ours, yellow = expert. In Compare, colour = result (green right, yellow missed, pink extra).
   - Results tiles open with the full explanation.
