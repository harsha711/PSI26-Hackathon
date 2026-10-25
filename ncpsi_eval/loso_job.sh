#!/bin/bash
# LOSO predictions on TRAIN specimens (via hazel_job.sh): each 2-specimen real-only model (seed 0) predicts the
# third train specimen's crops. Diameter 0 = no rescale, as in training.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl
ck() { $PY -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }
for spec in c93:c4 c94:c3 c34:c9; do
  m=${spec%%:*} t=${spec##*:}
  $PY run_cellpose.py --crops crops_sub/$t --out preds_loso --model "$(ck sp_real_${m}_s0)" --channels 0,1 --diameter 0 \
    --name ${m}_on_${t} || echo "FAIL $m on $t"
done
