# Run the Wallflower demo on your laptop

Branch `samarth-redesign`, folder `samarth/`. **Unpublished NC State data: don't share the files outside the team.**

## A. Saved demo only (5 min, no Python)
Every screen works from saved runs:
- **Segment:** Wallflower vs stock vs the expert on a callus 2 window.
- **Generate:** the 3D callus with 30 saved cuts, real vs fake.
- **Compare:** every team model on the VAL and final-test windows.
- **Results and Story.**

```bash
git clone git@github.com:samarthdshah/PSI26-Hackathon.git && cd PSI26-Hackathon
git checkout samarth-redesign && cd samarth/web
npm install && npm run dev          # → http://localhost:5173  (Node 20+)
```
The badge top right says **Recorded run**. That's expected.

## B. Live demo (outline new images, cut the 3D callus anywhere, generate training pairs)
1. **Get the two zips** and unzip both **inside `samarth/`**:
   - `wallflower-data.zip` (43 MB): from the GitHub release **demo-2026-10-25** (Releases on the repo page). It holds `data/3d/callus.npz` (the callus mesh) and `data/demo/` (callus 1 crops: upload `callus1_polyt_2048.tif` on Segment → Image to run it live). "Run callus 2 live" needs the full images in `data/callus/`.
   - `wallflower-model.zip` (1.1 GB): from Samarth's Google Drive link (too big to pass around on GitHub). It holds `final_candidates/adit_v3_mac/`, which is **Wallflower**: Adit's v3 weights, his `predict.py` set to use the Mac GPU, and its helper code in `_deps/`.
   - Without the model zip, live Segment still offers Stock Cellpose, and Generate works fully.
2. **Set up Python 3.12** (once, ~5 min):
   ```bash
   cd samarth
   python3.12 -m venv .venv && .venv/bin/pip install -r requirements-demo.txt
   ```
3. **Run it:**
   ```bash
   ./demo.sh                          # builds the site, serves site + API → http://localhost:8000
   ```
   The badge turns **Live · laptop GPU**.

What to expect, and how long it takes on an Apple-silicon Mac:

| Action | Time |
|---|---|
| Wallflower on the callus 2 window | about 5 min. Show the saved run instead and say so; **Cancel** stops a live run. |
| Wallflower on a 2,048 px crop | about 2½ min |
| Stock Cellpose | 10–20 s |
| A live 3D cut | about 1 s, plus 2 s to paint |

**To outline your own image,** drop a PolyT .tif on Segment → Image (optional extras: DAPI, expert mask, transcripts .csv). The three files in `data/demo/` work as a test.

## Talking points per screen
- **Segment → Outlines:** pick any two of Wallflower, Stock Cellpose and Expert. Wallflower scores 0.478 on this window and stock 0.092 (about 48 vs 9 correct cells per 100).
- **Generate → Source:** the organizers' 3D callus. Colour = cell size: small cells at the surface, large ones inside. The cut face is the same section the 2D map shows. That section becomes the training image.
- **Compare:** VAL windows were used to pick models; final-test windows were opened once. Final test: Wallflower 0.470, stock 0.173.

## If something breaks
- **Port 8000 busy:** `lsof -ti tcp:8000 | xargs kill`
- **Wallflower missing from the model list:** check that `final_candidates/adit_v3_mac/model.pt` exists, then restart.
- **No GPU:** it runs on CPU, at about 6 min for a 2,048 px crop.
- **Anything else:** stop the server. Every screen still works from the saved runs.
