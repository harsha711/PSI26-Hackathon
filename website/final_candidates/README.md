# Final candidates: one folder per setup we might report on TEST

This folder holds the setups the team wants scored on the sealed TEST samples (callus 5, 7, 8, 11). Each setup is a
small text file, a **card**, that says exactly how to segment an image: which model, which channels, what size to
shrink the image to, how to combine passes, and which clean-up to apply. Nothing about a setup lives anywhere else,
so what we verify on VAL is exactly what gets scored on TEST.

On Hazel this folder is `/gpfs_common/share01/nwiai/psi_hackathon/final_candidates/`.

## How it works

1. **Add your card**: make a folder named after your setup (letters, digits, `_` or `-`) and put a `card.json`
   inside. If your model is a file, copy it into the same folder and write its file name in `model`.
2. **Verify on VAL** (`job9_verify.sbatch`): every card is run on VAL callus 1 and 2 with the same scorer. If the
   number it gets is more than 0.01 away from the `val_ap_expected` you wrote, it prints **DOES NOT REPRODUCE**,
   which usually means a setting on the card differs from what you actually ran. Fix the card and verify again.
3. **Freeze**: once the team agrees, nobody edits a card. Editing a card changes its fingerprint, and the TEST run
   refuses any card that changed after its VAL check.
4. **TEST, once** (`job9_test.sbatch`, only after the freeze): every card is scored on the four TEST samples. Who
   ran it and when is written to `test_access.log` before any TEST image is opened, and a second run is refused.

## The card, field by field

```json
{
 "name": "samarth_v2",
 "owner": "samarth",
 "model": "/gpfs_common/share01/nwiai/psi_hackathon/runs/psi_samarth/v3/models/models/r3_tiles",
 "channels": "polyt",
 "inference": "merge",
 "scales": [2, 3, 6],
 "cellprob_threshold": 1.0,
 "flow_threshold": 0.4,
 "isolation_gap": 2,
 "val_ap_expected": 0.435,
 "notes": "recipe v2, 2x3x6 merge, inference settings tuned on SPARE 6,10"
}
```

| Field | What it means | Allowed values |
|---|---|---|
| `name` | Short id; must equal the folder name | letters, digits, `_`, `-` |
| `owner` | Who to ask about it | any text |
| `model` | The trained Cellpose model file. A relative path is read from this card's folder. Use `"cpsam_v2"` (or `"cpsam"`) for stock Cellpose-SAM | a path, `cpsam_v2`, `cpsam` |
| `channels` | Which stains the model looks at | `"polyt"` or `"both"` (PolyT + DAPI) |
| `channel_order` | **Only with `"both"`**: the order your model was trained with | `"polyt_dapi"` or `"dapi_polyt"` |
| `inference` | How the image is shrunk and passes are combined (below) | `"single"`, `"merge"`, `"twopass"`, `"ds2ds3"`, `"script"` |
| `scale` | **Only with `single`**: shrink factor (3 = one third of the width) | whole number 1-16 |
| `scales` | **Only with `merge`**: two or more shrink factors | e.g. `[2, 3, 6]` |
| `area_threshold` | **Only with `twopass`**: a cell from the 6× pass is kept if its area is at least this many full-size pixels² | e.g. `50000` |
| `cellprob_threshold` | How sure Cellpose must be that a pixel is inside a cell. Higher means fewer, more confident cells. Cellpose's default is 0 | -6 to 6 |
| `flow_threshold` | How strictly a cell's shape must agree with the predicted flows. Cellpose's default is 0.4 | 0 to 10 |
| `isolation_gap` | Clean-up: delete a predicted cell that has no other cell within this many pixels (measured at 3× shrink, so 2 = 6 full-size px). Real callus cells always touch a neighbour. `null` = off | `null` or 0-50 |
| `val_ap_expected` | The VAL number you got (strict AP@0.5 = TP / (TP + every unmatched prediction + FN), pooled over callus 1 and 2). `null` = you don't know yet | 0-1 or `null` |
| `notes` | Anything a reader should know (how the model was trained, which run) | any text |

Any other field, a missing field, or a value outside these lists makes the card **invalid**. Job 9 says why and
refuses to use it. That's deliberate: a typo should never fall back silently to a default.

### The five inference modes

Cellpose is most comfortable when cells are about 30 px across, and our cells range from tiny to huge. So we shrink
the image, and sometimes we run it at several sizes and combine the results:

- **`single`**: one pass at `scale`.
- **`merge`** (Samarth's): one pass per entry in `scales`. Each cell is taken from whichever pass saw it at the
  size Cellpose likes best, so small cells come from fine passes and big ones from coarse passes.
- **`twopass`** (Harsha's, replicated from `pipeline/merge_passes.py`): a 3× pass, plus the big cells from a 6×
  pass whose area is at least `area_threshold`. A 3× cell lying more than half inside such a big cell is dropped.
- **`ds2ds3`** (Pratham's, replicated from `ncpsi_eval/merge.py`, with his VAL choice k = 2 and cover = 0.8): a 2×
  pass and a 3× pass. A 3× cell that holds two or more 2× cells covering at least 80 % of it is treated as several
  cells wrongly glued together, so the 2× cells are kept instead.

- **`script`** (any pipeline that doesn't fit the above, e.g. a different backbone such as Cellpose-DINO, or a custom
  merge): job 9 runs **your own predictor** on each image, exactly as you ran it:
  `python <script> --polyt callus_N_polyt.tif [--dapi callus_N_dapi.tif] --out mask.tif` (the `--dapi` flag is passed only
  with `"channels": "both"`). It must write a full-resolution label TIFF (0 = background). The script runs from the card
  folder. Fields: `"script": "predict.py"`, `"pythonpath": ["../_deps"]` (extra import folders, relative to the card
  folder; `[]` if none). `cellprob_threshold`, `flow_threshold`, `isolation_gap` and `channel_order` are **not** used
  (they live inside your script) and must be left out. **Compute nodes have no internet**: anything your script imports
  that isn't in the standard env (e.g. `dinov3`) must be pre-installed into a folder on `pythonpath`, and nothing may be
  downloaded at run time (weights included).

  ```json
  {"name": "adit_cpdino_real5_3scale", "owner": "adit", "model": "model.pt", "channels": "polyt",
   "inference": "script", "script": "predict.py", "pythonpath": ["../_deps"], "val_ap_expected": 0.453,
   "notes": "Cellpose-DINO ViT-L, real crops 9,3,4,6,10; 3-scale merge inside predict.py"}
  ```

The teammates' rules were copied and checked against their original functions (identical output on test masks).
One thing still differs: job 9 runs every pass on the **whole** 12k image, while some of the teammates' numbers
were measured on crops. If your card does not reproduce, that is the first place to look.

## Running a card on any image

```bash
python segment.py --card final_candidates/samarth_v2/card.json --polyt sample_polyt.tif --dapi sample_dapi.tif \
    --out sample_mask.tif --png sample_preview.png
```

This writes a label image: 0 means background, and each cell gets its own number.
