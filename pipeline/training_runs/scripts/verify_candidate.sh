#!/usr/bin/env bash
# Run final_candidate/predict.py on raw VALIDATION TIFFs and score with the team evalkit (reproduction check for card.txt).
cd ~/psi_work/final_candidate; tag=$1; shift
for n in 1 2; do
  nice -n 5 /ephemeral/miniforge/envs/plant311/bin/python -I predict.py --polyt /srv/hackathon-data/callus/images/callus_${n}_polyt.tif --out /ephemeral/psi_work/verify_${tag}_callus_${n}.tif "$@" | tail -1
done
cd ~/psi_work && ~/venvs/psi/bin/python -I -c "
import sys; sys.path.insert(0, \"scripts\"); import evalkit, tifffile
rows=[evalkit.score(evalkit.overlap(evalkit.mask_memmap(n), tifffile.imread(f\"/ephemeral/psi_work/verify_$tag\" + f\"_callus_{n}.tif\"), 1)) for n in (1, 2)]
s=evalkit.pooled(rows); print(\"VERIFY $tag: VAL 1+2 strict evalkit AP50=%.3f AP75=%.3f recall S/M/L=%.2f/%.2f/%.2f\" % (s[\"all_AP50\"], s[\"all_AP75\"], s[\"small_recall50\"], s[\"medium_recall50\"], s[\"large_recall50\"]))
"
