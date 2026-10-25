"""Add validation predictions at extra scales for a finished arm (same naming as train_arms), e.g. 2x for merging."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evalkit  # noqa: E402
from cellpose import models  # noqa: E402
arm, channels, factors = sys.argv[1], sys.argv[2], [int(f) for f in sys.argv[3].split(",")]
model = models.CellposeModel(gpu=True, pretrained_model=f"runs/{arm}/models/{arm}", use_bfloat16=False)
evalkit.run_eval(model, [1, 2], channels, factors, f"runs/{arm}", tag=arm)
