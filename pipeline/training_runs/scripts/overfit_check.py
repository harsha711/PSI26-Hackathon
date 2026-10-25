import sys, numpy as np
sys.path.insert(0, "scripts")
import evalkit
from cellpose import models
M = {"adit_v3 (synthetic->real)": "runs/i_dino_pt_refined_v1_real5_e100/models/i_dino_pt_refined_v1_real5_e100",
     "real only (adit_v1/v2 weights)": "runs/i_dino_real5_e100/models/i_dino_real5_e100"}
for name, path in M.items():
    net = models.CellposeModel(gpu=True, pretrained_model=path, use_bfloat16=False)
    for split, samples in (("TRAIN", (9, 3, 4, 6, 10)), ("VAL", (1, 2))):
        rows = []
        for n in samples:
            x = evalkit.load_image(n, "polyt", 3)
            m = net.eval(x, diameter=None)[0]
            r = evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), m.astype(np.uint32), 3))
            rows.append(r)
            ap = r["all_AP50"]
            print(f"{name:32s} {split:5s} callus_{n}: AP50={ap:.3f}", flush=True)
        s = evalkit.pooled(rows)
        a50, a75 = s["all_AP50"], s["all_AP75"]
        print(f"{name:32s} {split:5s} POOLED AP50={a50:.3f} AP75={a75:.3f}", flush=True)
