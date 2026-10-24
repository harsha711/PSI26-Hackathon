---
name: cellpose-finetune
description: Playbook for running and fine-tuning Cellpose in PSI26. Covers the Cellpose-SAM (v4) vs cyto3 (v3) choice, training data format, the working-scale trick, CPU vs GPU recipes, the multi-scale baseline, hyperparameters and common gotchas. Load when writing or running segmentation, training or inference code, or when deciding what compute budget training needs.
---

# Cellpose fine-tuning playbook

**Read AGENTS.md §4–6 first.** Evaluation rules live in the `eval-protocol` playbook. Follow them for every number we report.

In plain words: Cellpose is a pretrained network that predicts, for each pixel, "am I inside a cell, and which way is the cell's centre?" Then it groups pixels into cells. Fine-tuning means showing it our own image/mask pairs, so its sense of "what a cell looks like" shifts toward plant tissue without forgetting everything else.

## 1. Which Cellpose
- The starter notebook uses **Cellpose 4** (`models.CellposeModel(gpu=True)`, no model name), which means **Cellpose-SAM (`cpsam`)**: a big vision transformer that's very accurate but heavy. `models.Cellpose` no longer exists in v4.
- **Check on the VM first:** `python -c "import cellpose, torch; print(cellpose.version, torch.__version__, torch.cuda.is_available())"`, and `nvidia-smi`.
- **No GPU?** Time one forward pass on a 256×256 tile, then one training epoch on ~20 tiles. If an epoch takes more than a few minutes, switch the *fine-tuning experiments* to **Cellpose 3 `cyto3`** (a smaller U-Net; `pip install "cellpose<4"` in a **separate venv**). Report stock Cellpose-SAM as an extra baseline row, so we're honest about which model is which.
- Don't mix the two models within one comparison table row.

## 2. Working scale (the biggest free win)
- Cellpose-SAM was trained on cells 7.5–120 px across, averaging ~30 (Cellpose docs, settings page). Real median ≈ 114 px.
- **Downsample** real images and masks by `f ≈ 3.3` (see the synth-generator playbook) and run with `diameter=None`. Or run at full resolution with `diameter≈114`, which makes Cellpose resize internally; that's equivalent but slower.
- Try `f ∈ {2, 3.3, 5, 8}` on the **val** region and pick the best. That's the **tuned baseline** row.
- **Multi-scale baseline:** run at two or three scales, upsample the masks back, and merge. Where masks overlap, keep the one whose size at its own scale was within 15–120 px; otherwise keep the larger one. This is cheap and strong, and it's an honest bar for "training helped".
- The planning-doc suggestions to try on val: `flow_threshold` 0.7–1.0 (accepts more irregular shapes; default 0.4), `cellprob_threshold` −2 to 0 (accepts dimmer cells; default 0), min size 15. Per the docs: raise `flow_threshold` / lower `cellprob_threshold` if too few cells are found; do the opposite if there are too many junk cells.

## 3. Training data format
- Files: `<name>_img.tif` + `<name>_img_masks.tif` in `train/` and `test/` folders. Load with `io.load_train_test_data(train_dir, test_dir, image_filter="_img", mask_filter="_masks")` (as in `starter/cellpose_baseline.py`).
- Masks: integer labels, 0 = background. IDs don't need to match across images.
- Tiles: 256–512 px at the working scale. **Each must have ≥ 5 cells**, or `min_train_masks` silently drops it.
- Images: single channel HxW, or HxWxC with `channel_axis=-1`. Cellpose normalizes internally (1–99 percentile) by default. Keep our own preprocessing identical for real and synthetic.
- **The real manual mask has unlabeled cells (0 = unannotated).** If you train on real tiles, use only tiles that are fully annotated, or the model learns that unlabeled cells are background.

## 4. Training recipe (start here, then tune on val)
```python
from cellpose import models, train
model = models.CellposeModel(gpu=USE_GPU)               # cpsam in v4
model_path, train_losses, test_losses = train.train_seg(
    model.net,
    train_data=X_train, train_labels=Y_train,
    test_data=X_val,   test_labels=Y_val,
    learning_rate=1e-5, weight_decay=0.1,                # notebook defaults
    n_epochs=100, model_name="psi_<run_id>",
)
model = models.CellposeModel(gpu=USE_GPU, pretrained_model=model_path)
```
- Small data → few epochs. Watch the val loss **and** val AP; pick the epoch by val AP, not by loss.
- Data mixes to compare: real-train only; synthetic only; synthetic + real-train (try real weighted 1:1 by oversampling, since there's much less of it).
- Fix seeds and log everything (git commit, generator config hash, `f`, epochs, lr) into `research/RESULTS.md`.
- Expect **catastrophic forgetting** if you train long on narrow data: the model gets worse at what it used to do well. More randomized synthetic data and a low lr help.

## 5. Inference on the big image
- At working scale, the 12k² image becomes about 3.6k². Cellpose tiles it internally (`bsize`, `tile_overlap`). Cut the image into chunks yourself only if you run out of RAM. Then stitch by keeping cells whose centroid falls in a chunk's interior.
- Save predicted masks as `.tif` so evaluation can be rerun without recomputing.

## Learned
<!-- /research appends verified, build-changing facts here, each with a source. -->
- **Run length is `n_epochs × nimg_per_epoch` tile-steps, not "epochs over the dataset".** The default 100 epochs × 600 tiles ≈ 7–8 h on a T4 (an estimate), so don't use the defaults. Plan **~6,000 steps per run**: `batch_size=1, lr=1e-5, weight_decay=0.1, n_epochs=30, nimg_per_epoch=200`, no `test_data` (as in the official notebook), `save_each=True, save_every=5`, an explicit `save_path`. Pick the checkpoint by val AP. Memory ≈ 6–9 GB at batch 1 (the paper: fits 8–12 GB GPUs), so check `nvidia-smi` first because the T4 is shared. Sources: [train.py](https://raw.githubusercontent.com/MouseLand/cellpose/main/cellpose/train.py), [Cellpose-SAM paper](https://www.biorxiv.org/content/10.1101/2025.04.28.651001v1.full). → [note](../../../research/notes/2026-10-23-2100-scout-cpsam-finetune-t4.md)
- **`CellposeModel` defaults to `use_bfloat16=True`, and a T4 has no native bf16.** Time 20 steps with `use_bfloat16=True` vs `False` before any real run. `train_seg` does **not** resize (`rescale=False`; `bsize` must be 256 for cpsam), normalizes **each crop** (1–99 percentile), drops tiles with fewer than 5 masks, and uses AdamW on all parameters (no freezing, no GradScaler). Verify on the VM with `inspect.getsource(train.train_seg)`. Source: [models.py](https://raw.githubusercontent.com/MouseLand/cellpose/main/cellpose/models.py), [train docs](https://cellpose.readthedocs.io/en/latest/train.html).
- **There's no `channels` argument in v4;** it uses the first 3 channels, so pass DAPI+PolyT as HxWx2 with `channel_axis=-1`. **Always start each run from fresh `cpsam_v2`**, never from an earlier fine-tune. `load_files=True` holds all tiles in RAM (~1.3 GB per 1,000 two-channel tiles), and the VM often has only ~3 GB free. Cheap ablations: freeze encoder blocks 0–11 (`requires_grad=False`), or use `cyto3` in a separate venv (~20–50× cheaper per step). Source: [settings docs](https://cellpose.readthedocs.io/en/latest/settings.html).
