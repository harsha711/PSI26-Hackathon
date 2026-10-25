#!/bin/bash
# Fixed reference model (stock cpsam_v2, DAPI + PolyT, no rescale) on one image folder, scored against the
# folder's own masks with the lenient evaluate.py (realism.csv). Run via hazel_job.sh (sets $PY).
#   bash realism_job.sh TAG FOLDER [evaluate.py args, e.g. --area-scale 9 for synthetic sets]
set -uo pipefail
t=$1 c=$2; shift 2
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl
$PY run_cellpose.py --crops $c --out preds_realism --model cpsam_v2 --channels 0,1 --diameter 0 --name stock_$t \
  && $PY evaluate.py --gt $c --pred preds_realism/stock_$t --log realism.csv --note "realism $t" "$@"
