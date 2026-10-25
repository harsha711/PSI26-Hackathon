# Wallflower (formerly Cell Studio): handoff (Sat Oct 24, evening)

Samarth → Adit. Presentations are **Sun Oct 25, 1–2 pm**. On stage we show a pre-run demo. The site itself is for
biologists to try. In the team repo (`samarth` branch) everything lives under `samarth/`, so run the
commands from there (`cd samarth`). Run commands and the API are in [`README.md`](README.md). This file covers where things stand and
what's next.

## Where it stands
- **Front end (`web/`):** Vite + React 19 + TS. It is done enough to critique.
  - Four views: Segment, Make data, Results, Story. Each fits one screen with no scrolling. The bottom dock steps through each view.
  - Glass panels float over a full-bleed image or 3D canvas.
  - `tsc` is clean and `npm run build` passes.
- **Back end (`server/`):** FastAPI. It works and was tested live on the Mac GPU (MPS).
  - `/api/slice` cuts the root mesh anywhere and repaints in about 0.3 s.
  - `/api/segment` outlines an uploaded PolyT TIFF (≤ 2048 px a side) or callus 1 in 8–15 s. With an expert mask it also scores the crop.
  - Each error comes back as one plain sentence.
- **Without the server:** the site falls back to the recorded files in `web/public/data/` (committed) and shows a "Recorded run" badge. So the site runs even on a machine with no `data/` folder.
- **Nothing is wired to a fine-tuned model yet.** The "ours" side shows the expert outlines and is labelled "pending".

## Setup on a new machine
```bash
# Python (repo .venv already has cellpose/torch; these were added for the server + export):
uv pip install --python .venv/bin/python fastapi uvicorn python-multipart fast-simplification
cd web && npm install
```
The live server also needs these local files, which are gitignored:
- `data/callus/` (images, masks, transcripts) for "Run on callus 1";
- `data/3d/tutorial.npz` for live slicing.

The recorded mode needs neither.

## Next steps, most valuable first
1. **Put your model in.** Copy your card folder (`card.json` + the weights, with the path relative in `model`) to
   `final_candidates/<name>/` and restart the server. It then shows in Segment's model list.
   - This fills in our outlines, our "% RNA in the same cell" number and a better annotation advisor.
   - Script-mode cards (Cellpose-DINO) are listed but return "can't run live yet" (`server/app.py`, `runner is None`). Either add a code path for them, or export a plain Cellpose card for the demo.
2. **Re-record with our model.** In `web/scripts/export_assets.py`, add an "ours" pass next to stock and write `ours.png` plus the numbers into `segment.json`. Then swap Segment's recorded "pending" side to use it.
3. **Compare stock vs ours directly.** The slider currently shows one model against the expert.
4. **Placeholders to fill:**
   - team names in `src/views/Story.tsx` (Team beat);
   - TEST numbers, once unsealed, in `src/data/results.json`. Every number there carries its RESULTS.md ID; keep it that way.
5. **Stage backup:** record a screen video of the Story walkthrough in case the projector machine misbehaves.
6. **Hallway test with 1–2 biologists:** use the critique checklist in README.md, one task per judging question.

## Things to know
- **The advisor is weak with stock Cellpose.** The "where to annotate" ranking uses the model's confidence, and with stock it barely tracks real errors (ρ = −0.19 on the callus 1 window). The UI says so. Recompute it with our model before calling it advice.
- **The RNA metric** is "same cell as the expert", not "inside a cell". The filtered transcripts are already 99.4% in-cell.
- **Data colours are fixed everywhere:** stock amber, ours green, expert yellow, DAPI blue, PolyT magenta. The chrome stays monochrome. Palette, layout and glass are in the `D` panel. Forest is the default palette.
- **Shared drawing code:** `server/imaging.py` draws outlines and cell colours for both the export script and the live server. Change it in one place.
- **GPU use:** the server runs one Cellpose job at a time (`GPU` lock in `server/models.py`).
- **Not committed with this:** `hazel/package.sh`, `hazel/job12.*` and `research/RESULTS.md` have separate in-progress changes and were left out of this commit.
