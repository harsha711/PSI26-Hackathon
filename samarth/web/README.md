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
| **Generate** | model builder | **Source** (the callus mesh in 3D, or your `.ply`, or your 2D mask) → **Paint** (4 switch groups) → **Real vs fake** (the expert's callus 1 outlines painted by our generator, next to the real image of the same cells, with brightness histograms; or your own real image + mask) → **Download** (N image/mask pairs, Cellpose training layout) |
| **Compare** | judges | Any two team models on 7 held-out (VAL) windows (9 models) and 12 final-test windows (4 models), outlines coloured by result (Hazel job 12) |
| **Results**, **Story** | judges | Bento of findings; presenter mode |

Why things were cut:
- **The Section view's 3D:** it was 2D outlines pushed up to a made-up depth, not real anatomy.
- **"Generated stains":** it repainted the model's own guesses.
- **"Where to annotate":** its ranking barely tracked real errors (ρ = −0.19).

The 3D mesh stays only in Generate, where it really is the source of the cells.

## Saved runs (what plays with the server off)
```bash
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_segment.py      # Wallflower + stock on callus 1, ~5 min (adds downloads)
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/record_generate.py     # real vs fake (4 unpicked draws) + sample zip, ~20 s
../.venv/bin/python web/scripts/import_overlays.py "<job 12 overlays folder>"   # Compare
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/callus_mesh.py ~/Downloads/callus.ply   # organizers' callus mesh → data/3d/callus.npz (~1.5 min)
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/export_assets.py       # callus 1 images, callus 3D model, 30 cuts (--skip-segment: mesh only)
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/export_assets.py --skip-segment --skip-mesh --axes x,y,top   # 30 cuts per extra direction, ~3 min
PYTHONPATH=$PWD ../.venv/bin/python web/scripts/tissue3d_assets.py     # geometry for the 3D view (data/tissue3d/, ~10 s)
```
Recorded and live runs go through the same functions:
- `server/cells.py`: the check and the exports;
- `server/generate.py`: painting and the training pairs.

**Models:** copy a teammate's card folder (`card.json` + weights, + `predict.py` for script cards) into
`final_candidates/<name>/`, or point `PSI_CARDS` at the folder that holds it, then restart the server.
- **Wallflower (Adit's v3 model, card `adit_v3`) on the Mac GPU:** `final_candidates/adit_v3_mac/` holds Adit's frozen `predict.py`, changed only to pick the Apple GPU. Its output is pixel-identical to the CPU run (callus 1 crop: 266 cells, strict 0.479). It takes about 2½ min for a 2,048 px crop and about 5 min for the 2,400 px callus 1 window.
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
- **Real images:** a callus 2 window in Segment (PolyT, DAPI, expert outlines, 45,500 transcripts).
- **Real model runs:** Wallflower and stock Cellpose on it (recorded; the Wallflower run took 383 s on a cluster GPU).
- **Real 3D tissue:** the organizers' callus mesh (`callus.ply`: MorphoGraphX surfaces of cells segmented from a 700 × 1024² confocal stack).
  - Its coordinates are voxels. Matching the median cut cell to callus 1's expert cells (112 µm²) gives 0.40 µm per voxel, the team's estimate of the stack's voxel size (the TIFF stores none).
  - Dropped: label 525 (the segmented background), label 2056 (≈ 122 µm, wraps other cells in cuts; training's cuts drop it too) and 144 cells cut off by the scan's edge, leaving 1,902 cells.
  - Each cell's surface is simplified (24 M → 3.1 M triangles). Cuts match the full mesh: same cells, 99 % outline overlap.
  - Colour = cell size (viridis, light = small). Cells grow with depth: median 12 µm at the surface, 15 / 18 µm deeper, 25 µm in the core. The 2D cut maps use the same colours, with dark walls.
  - **3D view** (`src/lib/wallLight.ts` + `src/views/TissueView.tsx`, geometry from `scripts/tissue3d_assets.py`): every cell as its own smoothed shell, cut open along Tilted, X, Y or Top. The cut face is computed from the mesh (the exact cross-section of every cell, in the same colours as the 2D map beside it, which shows that direction's recorded or live cut). Light lines where two cells meet (cell-id pass), ambient occlusion (three.js GTAO). Colour by size, elongation, depth or neighbours; hover a cell for its numbers, click to pick it out. `?still&axis=x` skips the slice-in animation (screenshots).
- **Real comparison:** all 8 team models + stock on 7 VAL windows (callus 1, 2) and 12 sealed-test windows (callus 5, 7, 8, 11).
- **Generated:**
  - every image in Generate's Paint and Download steps;
  - the right side of Real vs fake.
- **Hand-curated:** the numbers in `src/data/results.json`, each tagged with its RESULTS.md entry.
- **Still open:**
  - the learned painter (pix2pix; 0.277 vs 0.168 for the hand-built one). Its weights are on Hazel, so Generate uses the hand-built painter.

## Critique checklist (one per question we test)
1. **Do biologists see what they want?** Segment → Outlines: is "our model vs expert" obvious within 5 s?
2. **Does it fit their workflow?** Segment → Check and Export:
   - Are these the checks they'd make before trusting a segmentation?
   - Do the files open in their tools (Fiji, QuPath, Scanpy)?
3. **Can non-tech people navigate it?** Run the tour cold with one person and count where they hesitate.
4. **Are comparisons clear?**
   - Orange = stock, green = Wallflower, yellow = expert. In Compare, colour = result (green right, yellow missed, pink extra).
   - Results tiles open with the full explanation.
