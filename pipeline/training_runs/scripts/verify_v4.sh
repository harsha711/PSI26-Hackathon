#!/usr/bin/env bash
# End-to-end check of adit_v4: predict.py on raw validation PolyT TIFFs (callus 1, 2), scored with evalkit.
cd ~/psi_work
for n in 1 2; do
  nice -n 5 $HOME/venvs/dino/bin/python -I adit_v4_check/predict.py --polyt /srv/hackathon-data/callus/images/callus_${n}_polyt.tif \
      --out adit_v4_check/callus_${n}_pred.tif --models /tmp/psi26_models/final_candidates/adit_v4/model.pt 2>&1 | grep -v -i warn
done
$HOME/venvs/dino/bin/python -I - <<'PY'
import sys, tifffile
sys.path.insert(0, 'scripts')
import evalkit
rows = []
for n in (1, 2):
    r = evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), tifffile.imread(f'adit_v4_check/callus_{n}_pred.tif'), 1))
    rows.append(r); print(f'callus_{n}: AP50={r["all_AP50"]:.3f} AP75={r["all_AP75"]:.3f}')
s = evalkit.pooled(rows)
print(f'POOLED adit_v4: AP50={s["all_AP50"]:.3f} AP75={s["all_AP75"]:.3f} recall S/M/L={s["small_recall50"]:.2f}/{s["medium_recall50"]:.2f}/{s["large_recall50"]:.2f}')
PY
echo "=== $(date +%F_%T) VERIFY DONE"
