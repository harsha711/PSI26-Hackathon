#!/bin/bash
# ds2 + ds3 merged inference (k 2, cover 0.8, the VAL-chosen setting) for the mesh-run models. VAL only.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export TMPDIR=$P/tmp
PY=$P/envs/psi/bin/python
H=$(cat $P/runs/hold/CURRENT)
gpu() { srun --jobid="$H" --overlap bash $P/jobs/in_hold.sh "$@"; }
for N in mesh_real_only mesh_plant50 mesh_naive50; do
  M=$($PY -c "import json; print(json.load(open('models/${N}_trainlog.json'))['model_path'])")
  gpu python run_cellpose.py --crops crops_callus_ds2/val --out preds/crops_callus_ds2 --model "$M" --channels 0,1 --diameter 0 --name $N >/dev/null 2>&1
  $PY multiscale.py --fine preds/crops_callus_ds2/$N --coarse preds/crops_callus_ds3/$N --out preds/crops_callus_ds3/ms_${N} --k 2 --cover 0.8 >/dev/null
  $PY evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/ms_${N} --note "multiscale mesh" >/dev/null
done
$PY - <<'PY'
import pandas as pd
d = pd.read_csv("results.csv")
d = d[(d["split"] == "val") & d["gt_dir"].str.contains("ds3")].drop_duplicates("run", keep="last")
d = d[d["run"].isin(["mesh_real_only", "mesh_plant50", "mesh_naive50", "ms_mesh_real_only", "ms_mesh_plant50",
                     "ms_mesh_naive50", "ms_ds2_ds3_k2_c0.8", "pilot_real_only"])]
cols = ["run", "AP@0.5", "AP@0.75", "AP@0.5_sample_mean", "recall@0.5_small", "recall@0.5_medium", "recall@0.5_large", "n_merges", "n_splits"]
print(d[cols].sort_values("AP@0.5", ascending=False).round(3).to_string(index=False))
PY
for pair in "ms_mesh_real_only ms_mesh_plant50" "ms_mesh_real_only ms_mesh_naive50" "ms_mesh_naive50 ms_mesh_plant50"; do
  set -- $pair; echo "== compare $1 vs $2"; $PY compare.py preds/crops_callus_ds3/$1 preds/crops_callus_ds3/$2 | tail -n 7
done
echo MS_MESH_DONE
