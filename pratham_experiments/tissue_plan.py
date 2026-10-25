"""Per-organ crop plan from tissue_audit.py's output: downsample factor and crop size for make_crops.py.

python tissue_plan.py runs_tissue/audit.json im     ->  prints "<downsample> <native crop size>"
Downsample = median over the organ's usable samples of the factor that brings the median cell to the callus
3x scale; crop = 1024 px at that scale if the organ has >= 6 such crops at >= 20% coverage, else 512 px.
"""
import json
import sys

import numpy as np

rows = [r for r in json.load(open(sys.argv[1])) if r["organ"] == sys.argv[2] and r.get("usable") == "yes"]
if not rows:
    print("0 0")
    sys.exit()
f = int(np.median([r["downsample_to_callus_scale"] for r in rows]))
size = 1024 if sum(r.get("crops_1024px_cov0.2", 0) for r in rows) >= 6 else 512
print(f, size * f)
