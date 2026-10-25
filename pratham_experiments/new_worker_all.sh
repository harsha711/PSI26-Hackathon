#!/bin/bash
# Remaining infer_new.py tasks, then the infer_f1.py follow-up (1x small cells).
cd /gpfs_common/share01/nwiai/psi_hackathon/code/ncpsi_v2
bash new_worker2.sh runs_new/queue infer_new.py rows_
bash new_worker2.sh runs_new/queue_f1 infer_f1.py rows_f1_
