# Model weights

Weights are ~1.2 GB each, above GitHub's 100 MB file limit, so they are kept on the team VM, not in git.

## Current best (Sat Oct 24, 3:40 pm EDT)
| | |
|---|---|
| file (team VM, readable by all users) | `/tmp/psi26_models/cpdino_real5_e100_val0453.pt` |
| sha256 | `2021461434a3a9d6f0957cdaa51e2f56aae5ed644381da40fcaeb36c1705a8c3` |
| base checkpoint | Cellpose-DINO `cpdino` (ViT-L), Cellpose 4.2.1.1; needs Python >= 3.11 + `dinov3` |
| training | real crops only: callus 9, 3, 4 (dev) + 6, 10 (train_extra), 3x scale, 512 px crops, 100 epochs x 100 images, lr 1e-5, wd 0.1, batch 1, seed 0, fp32 (`training_runs/scripts/train_arms_v3.py`, arm `i_dino_real5_e100` in `training_runs/scripts/arms_dino.txt`) |
| validation (callus 1+2, team `evalkit`) | single pass 3x: AP@0.5 **0.431**, AP@0.75 0.218. With the 3-scale merge below: AP@0.5 **0.453**, AP@0.75 0.225 |
| test (callus 5, 7, 8, 11) | not scored yet (sealed until the team freeze) |

**Inference recipe (3-scale merge, frozen on validation):** run the model on PolyT downscaled 3x, 6x and 2x
(`diameter=None`); keep the 3x cells; replace 3x cells lying mostly inside 6x cells of >= 50,000 native px^2 with those
6x cells; then add every 2x cell that lies >= 80% on pixels with no cell. Code: `training_runs/scripts/merge_23.py`
(`--giant-thr 50000 --cover 0.8`) or `training_runs/scripts/final_select.py`.

```python
from cellpose import models
model = models.CellposeModel(gpu=True, pretrained_model="/tmp/psi26_models/cpdino_real5_e100_val0453.pt", use_bfloat16=False)
masks = model.eval(polyt_3x, diameter=None)[0]   # then the same at 6x and 2x, merged as above
```
Note: `/tmp` on the VM is cleared on reboot; a copy also stays on the Brev H100 (`~/psi_work/runs/i_dino_real5_e100/`).

## Final candidate: adit_v3 (Sat Oct 24, 7:55 pm EDT) — use this one
Cellpose-DINO pretrained on 1,200 GAN-refined synthetic sections (50 epochs), then the same real fine-tune as adit;
adit_v2 inference pipeline. VAL 1+2 strict evalkit: AP@0.5 0.487, AP@0.75 0.235 (callus_1 0.515, callus_2 0.458),
reproduced end to end by its `predict.py`. Weights sha256 `cf73145cd0b2...`.
Same pipeline, real-only weights (adit_v2): 0.481. Synthetic pretraining adds +0.006 pooled (single pass 3x: +0.010).
- folder on the team VM: `/tmp/psi26_models/final_candidates/adit_v3/` (model.pt, card.txt, predict.py, README.txt)
- single file for upload: `/tmp/psi26_models/adit_v3.zip` (1.2 GB)
- card, predict.py, README in git: `final_model/`

## Shareable all-organs model: adit_v4 (Sun Oct 25, 8:40 am EDT)
Cellpose-DINO warmed up on 600 synthetic pairs + 308 real crops of leaf, im, sam, nodule and root (30 epochs), then
real callus (40 epochs); adit_v2 inference pipeline. A little below adit_v3 (single pass 3x 0.436 vs 0.441; quick
pipeline 0.474 vs 0.478); its warm-up alone reaches 0.295 on callus with no callus labels. Full pipeline, verified end to end:
AP@0.5 0.470, AP@0.75 0.232 (adit_v3: 0.487 / 0.235). Weights sha256 `49bf67409819...`. adit_v3 stays the final candidate.
- folder on the team VM: `/tmp/psi26_models/final_candidates/adit_v4/`; single file: `/tmp/psi26_models/adit_v4.zip`
- card, predict.py, README in git: `final_candidate_v4/`; details: `ORGANS.md`

## Previous candidate: adit_v2 (Sat Oct 24, 7:00 pm EDT)
Same weights as adit_v1; better inference: plain + CLAHE input averaged, an extra 4x pass on free pixels, and 2x cells
limited to >= 4,000 px^2. VAL 1+2 strict evalkit: AP@0.5 0.481, AP@0.75 0.240 (callus_1 0.497, callus_2 0.464),
reproduced end to end by its `predict.py`. Error analysis and every rejected idea: `training_runs/final/v2_analysis/`.
Boundary-weighted loss models (b1 from cpdino, b3 fine-tuned from adit's weights) were worse: single 3x 0.412 / 0.416
vs 0.431; with the adit_v2 pipeline alone or averaged with the adit weights <= 0.474.
- folder on the team VM: `/tmp/psi26_models/final_candidates/adit_v2/` (model.pt, card.txt, predict.py, README.txt)
- single file for upload: `/tmp/psi26_models/adit_v2.zip` (1.2 GB)
- card, predict.py, README in git: `final_candidate_v2/`

## Previous candidate: adit_v1 (Sat Oct 24, 5:50 pm EDT)
Cellpose-DINO, real5, 3-scale merge + test-time augmentation. VAL 1+2 strict evalkit: AP@0.5 0.464, AP@0.75 0.233
(reproduced end to end by its `predict.py`). Same weights as above (sha256 `2021461434a3a9d6...`).
- folder on the team VM: `/tmp/psi26_models/final_candidates/adit_v1/` (model.pt, card.txt, predict.py, README.txt)
- single file for upload: `/tmp/psi26_models/adit_v1.zip` (1.2 GB)
- card, predict.py, README in git: `final_candidate/`
