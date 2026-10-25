#!/bin/bash
# Extra REAL tissue experiment (user, 2026-10-24 ~23:00): does adding IM / SAM / nodule crops to callus training help?
# Design fixed before results:
#  - control = fr_real_e100_s0-2 (callus 9/3/4 real-only, 10,000 steps); every arm the same recipe and steps,
#    with 25% of patches drawn from the extra tissue (train.py --aux, --aux-share 0.25; callus 75%), i.e. the same
#    dose as the 25% synthetic arms, so extra-real vs synthetic is compared at equal callus exposure.
#  - channel harmonisation into the [DAPI, PolyT] slots: IM [dapi, cellwall]; SAM [cellwall, cellwall];
#    nodule [dapi_cellwall, dapi_cellwall] (one combined stain). Recorded in crops_tissue/<organ>/harmonisation.txt.
#  - scale: each organ downsampled so its median cell matches callus at 3x (tissue_audit.py / tissue_plan.py);
#    crops >= 20% labelled. Root (3D stacks) and leaf (TEST organ) are not used. Extra-tissue masks are training
#    material only; validation stays callus 1, 2, 6, 10 (hand-drawn), strict team evalkit.
#  - seed 0 first; an arm with paired Δ >= +0.005 vs fr_real_e100_s0 gets seeds 1-2.
CAPS=${CAPS:-"l40s:6 h200:2 rtx_6000_pro:3 a10:2"}
source "$(dirname "$0")/sprint_lib.sh"
D=$P/data/hackathon-data
until [ -s runs_tissue/audit.json ]; do sleep 60; done
log "audit ready"
declare -A ST=([im]="dapi,cellwall" [sam]="cellwall,cellwall" [nodule]="dapi_cellwall,dapi_cellwall")
OK=""
for o in im sam nodule; do
  read f size <<< "$($PYL tissue_plan.py runs_tissue/audit.json $o)"
  if [ "$f" = 0 ]; then log "$o: no usable samples, skipped"; continue; fi
  out=crops_tissue/$o
  if [ ! -s $out/manifest.csv ]; then
    cpu crop-$o "$PYL -u make_crops.py --root $D --split split.json --out $out --organs $o --stains ${ST[$o]} \
      --size $size --downsample $f --min-coverage 0.2 --max-per-sample 12" || { log "FAIL crops $o"; continue; }
  fi
  echo "stains in [DAPI, PolyT] slots: ${ST[$o]}; downsample $f; native crop $size px; min coverage 0.2" > $out/harmonisation.txt
  n=$(ls $out/train 2>/dev/null | grep -c _img.tif)
  log "$o: $n crops (downsample $f, native $size px, stains ${ST[$o]})"
  [ "$n" -gt 0 ] && OK="$OK $o"
done
cpu sheets-tissue "for o in $OK; do $PYL synth_sheets.py --set tissue_\$o=crops_tissue/\$o/train --out figs/sprint/tissue --n 24; done; \
  $PYL synth_sheets.py --compare callus=crops_callus_ds3/train $(for o in $OK; do echo -n "$o=crops_tissue/$o/train "; done) \
  --out figs/sprint/tissue --n 4" &
ALL=crops_callus_ds3/train
for o in $OK; do arm tx_${o}25_s0 --train $ALL --aux crops_tissue/$o/train --aux-share 0.25 --seed 0; done
case " $OK " in *" im "*" sam "*) arm tx_imsam25_s0 --train $ALL --aux crops_tissue/im/train crops_tissue/sam/train --aux-share 0.25 --seed 0 ;; esac
wait
log "seed 0 done; promising arms (paired Δ >= +0.005 vs fr_real_e100_s0) get seeds 1-2"
for n in $(for o in $OK imsam; do echo tx_${o}25; done); do
  d=$($PYL -c "
import json, os
a, c = f'runs_team/${n}_s0/summary.json', 'runs_team/fr_real_e100_s0/summary.json'
print(round(json.load(open(a))['val_1_2_6_10']['two_pass_3_6']['all_AP50'] - json.load(open(c))['val_1_2_6_10']['two_pass_3_6']['all_AP50'], 4) if os.path.exists(a) else 'na')")
  log "$n s0 paired Δ $d"
  if [ "$d" != na ] && $PYL -c "import sys; sys.exit(0 if $d >= 0.005 else 1)"; then
    o=${n#tx_}; o=${o%25}
    aux="crops_tissue/$o/train"; [ $o = imsam ] && aux="crops_tissue/im/train crops_tissue/sam/train"
    for s in 1 2; do arm ${n}_s$s --train $ALL --aux $aux --aux-share 0.25 --seed $s; done
  fi
done
wait
log "tissue done"
