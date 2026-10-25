# Split v2 (code/ncpsi_v2 on Hazel)

v1 (`code/ncpsi_eval/split.json`, frozen 2026-10-24 00:10) is kept unchanged. No scores were ever
computed on it (only a code smoke test), so starting v2 is not a re-split after seeing results.

v2 keeps v1's structure (guard-enforced, 4 val samples, leaf as an unseen test organ, other organs
in train) and adopts the team split from the `harsha` branch (`pipeline/splits.json`) for callus:

| | samples | from |
|---|---|---|
| train | callus 9, 3, 4 (+ im, nodule, sam, root) | team DEV set, so team models trained on 9/3/4 stay valid |
| val | callus 1, 2, 6, 10 | team val (1, 2) + team spares (6, 10): 4 samples for compare.py |
| test | callus 5, 7, 8, 11 + leaf | team random test draw (seed 2026, untouched) + unseen organ |

Consequences
- Team runs that trained on callus 6/10 (`real_only_polyt_5smp`) are not valid on v2 val.
- Synthetic sets whose renderer was calibrated or range-checked on callus 6/10 must list them in
  `calibration_samples`; the guard then rejects them for v2. Ask before reusing team synthetic data.
- Mask provenance: all callus masks number cells in drawing order (team mask_qc.py, confirmed by a
  row-by-row check), consistent with hand-drawn masks, so all val/test callus masks are used as GT.
