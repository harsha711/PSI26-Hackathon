# Small cells: why they are missed, and what we tried

Small cells (< 5,000 native px^2) are 10% of the callus validation cells (234 of 2,321), and adit_v3 finds only about
20% of them (recall@0.5). Most are swallowed into a neighbour's mask (62%); the rest have no prediction at all (27%).

## Every scale of the model misses them (adit_v3, raw passes, validation 1 + 2)
| raw pass alone | small cells matched (IoU >= 0.5) |
|---|---|
| 1x (full resolution, tiled) | 28% |
| 2x | 20% |
| 3x | 18% |
| 4x | 11% |
| full adit_v3 merge | 19% |

## Rules tried on top of the adit_v3 merge (quick mode: plain input, no TTA; baseline AP@0.5 0.478)
| rule | cells changed | AP@0.5 |
|---|---|---|
| carve a small 2x cell out of the merged cell around it | 3-9 | 0.476 |
| replace a merged cell by the 2x cells inside it | 4-11 | 0.474-0.477 |
| add small 1x cells on free pixels | 71-160 | 0.456-0.467 |
| carve small 1x cells out of merged cells | 3-31 | 0.471-0.477 |

None helps. At 1x the model breaks large cells into small pieces that look like small cells (adding 160 of them gains
about 7 real small cells and about 150 false ones). Even fixing every small cell would add at most about +0.07 AP.
**Conclusion:** a model limitation. The next step would be size-aware training, not post-processing.

Code: `training_runs/scripts/small_cells.py`, `small_cells_1x.py`, `flows_1x.py` (tiled 1x inference on a 16 GB VM),
`small_cells_chain.sh`, `small_cells_1x.sh`. Logs: `training_runs/final/small_cells/`.
