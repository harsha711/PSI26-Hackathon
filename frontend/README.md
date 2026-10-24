# From tissue to signal

A static Three.js explainer for Team 4's PSI 2026 synthetic microscopy workflow. The Site is private by default and serves `dist/`.

## What the explorer shows

- Steps 1–4 use one **fully synthetic 3D volume** made of 190 contacting, slightly irregular hexagonal prism cells. Six plane positions cut that same volume. The contours and 16-bit integer raster labels are computed from the prism corners in the browser. Clicking a 3D cell switches to its layer and highlights the **same cell ID** in the 2D mask. The geometry is an explanatory construction, not the raw MorphoGraphX mesh used for the training dataset.
- The PolyT-like and DAPI-like channels in step 4 are an **illustrative browser rendering** from the exact cut mask. They are not the calibrated microscopy images used for model training or scoring.
- Step 5 switches to one of eight paired PolyT/DAPI crops and cell masks from the **calibrated synthetic dataset** used to pretrain the seed-0 model (four mesh-section and four procedural examples). The mesh samples are linked through their synthetic manifest to saved section metadata.
- For the 3D route, the step-5 saved pair uses a **different mask** from the interactive cut in step 4. The step-4 browser rendering was not used in model training. The frontend marks this handoff explicitly.
- Choosing one of the four mesh-section pairs in the gallery shows the **real MorphoGraphX callus cells** behind that crop (18–77 cells), cut at the recorded section plane, with the saved training mask on the cut face. Clicking a 3D cell or a mask region selects it on both sides; a curved cell cut twice highlights both regions. `pipeline/export_mesh_cells.py` (run on the VM) exported these cells. Re-cutting the full-resolution cells at the recorded plane reproduces the saved mask on 99.99–100% of cell pixels. The browser meshes are simplified (re-cut agreement 94–98%). They live in `dist/assets/mesh/`, which is derived from organizer data: it is git-ignored and goes to the private Site only.
- The procedural 2D tab shows saved calibrated synthetic examples. This route has no 3D stage (cells are grown directly in 2D), so its left panel shows the same saved mask flat instead of a 3D view; clicking a cell on either side selects it on both.
- For the saved training pairs, the browser displays 8-bit, tone-mapped versions of the synthetic 16-bit TIFFs. The original training TIFFs and model input are unchanged.
- The real-image validation panel shows recorded metrics only. It embeds no real callus images or masks and never accesses TEST.

## Asset provenance

`scripts/prepare-assets.sh` exports synthetic examples from `$PSI_LOCALWORK/data/synth_cal_{sections,tissue}/` and `scripts/export-metadata.mjs` joins the accepted-pair manifests with `vm_copy/section_masks/manifest.json`. ImageMagick `convert` and Node are required for export. The exported crops are under `dist/assets/`.

The data path represented is: 300 calibrated mesh-section pairs + 300 calibrated procedural-tissue pairs → 30 epochs synthetic pretraining → 30 epochs on 87 real DEV crops from samples 9, 3, 4 → validation on real samples 1, 2 at 3× and 6× → fixed mask merge. The best seed scored strict pooled AP@0.5 = 0.4498 and AP@0.75 = 0.2191. Across five paired seeds, the two-pass mean was about 0.420 versus 0.402 for real-only.

The five-seed comparison matches the real fine-tuning stage, not total optimization steps. It should not be presented as proof that synthetic pretraining is more compute-efficient than extra real-only training.

This remains a workflow prototype. It does not yet include a whole 3D plant, part selection, a continuous zoom from organ to cells, live re-sectioning of the original mesh at new planes, or live model inference. The separate matched-total-step study reported by the team favored real-only by about 0.01–0.02 AP; the five-seed gain here is suggestive, not conclusive. The 0.450 score is selected on VAL 1+2 and is not a final TEST result.

## Local preview

Run `node scripts/check-linked-volume.mjs` from `frontend/` to verify that every 3D cell appears in its cut and that the six raster masks have no overlapping IDs. From `dist/`, run `python3 -m http.server 8008` and open `http://localhost:8008/`. Add `?stage=4` to start at the microscopy stage or `?stage=6` for validation. Browsers need WebGL 2 for the 3D view; the 2D explainer remains accessible without it.
