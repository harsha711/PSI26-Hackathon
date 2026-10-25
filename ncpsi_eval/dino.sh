#!/bin/bash
# cpdino + cpsam (v1) arms, team evalkit, VAL only. Runs next to best.sh (L40S jobs, 4 CPUs each; RTX 6000 Pro nodes were CPU-full).
#  A  stock sweep: cpdino bsize 384/512/768 and cpdino-vitb 384 at ds1/ds2/ds3; cpsam_v2 at ds1
#  B  rule (fixed before results): fine-tune cpdino only if its best stock setting beats stock cpsam_v2's
#     best by > 0.01 AP@0.5 (pooled VAL 1,2,6,10). Then cpdino real-only 60 ep x 3 seeds at its best
#     bsize / scale, compared with cpsam_v2 and cpsam real-only (60 ep x 3 seeds, ds3 team crops)
#  C  cpsam (v1) arms: real-only 60 ep x 3 seeds; mesh pretrain 30 ep -> real 30 ep x 3 seeds
#  D  niter 500 / 1000 at inference for the best fine-tuned model; large-cell recall
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$D/callus PSI_EVAL_CACHE=$V/cache_evalkit
PY=$P/envs/psi/bin/python
log() { echo "$(date '+%F %T') $*"; }
gpuj() { local n=$1; shift; sbatch --wait --job-name=$n -p gpu_partners --qos=short_gpu --gres=gpu:l40s:1 \
          --time=01:55:00 --cpus-per-task=4 --mem=96G --output=$P/runs/ncpsi_v2/${n}_%j.out hazel_job.sh "$@"; }
cpu() { local n=$1; shift; sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=$n -c 4 --mem=32G \
          --time=01:00:00 --output=$P/runs/ncpsi_v2/${n}_%j.out --wrap="$*"; }
ck() { $PY -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }
VAL="--samples 1,2,6,10 --out runs_team"

# ---------------- A: stock sweep
log "A: stock sweep (cpdino bsize 384/512/768, cpdino-vitb 384 at ds1/ds2/ds3; cpsam_v2 at ds1)"
for b in 384 512 768; do
  gpuj te-stock_cpdino_b$b python team_eval.py --model cpdino --bsize $b --channels dapi+polyt --factors 1,2,3 \
    --tag stock_cpdino_b$b $VAL > /dev/null &
done
gpuj te-stock_cpdinob_b384 python team_eval.py --model cpdino-vitb --bsize 384 --channels dapi+polyt --factors 1,2,3 \
  --tag stock_cpdinob_b384 $VAL > /dev/null &
gpuj te-stock_cpsam_v2_f1 python team_eval.py --model cpsam_v2 --channels dapi+polyt --factors 1 \
  --tag stock_cpsam_v2_f1 $VAL > /dev/null &

# ---------------- C: cpsam (v1) arms; needs best.sh's team crops + mesh pretraining set
log "C: waiting for team crops + mesh pretraining set from best.sh"
until [ -s crops_team_ds3/manifest.csv ] && [ -s synth/mesh_pre_ds3/synth_manifest.json ]; do sleep 60; done
T="--val crops_team_ds3/val --channels 0,1 --nimg-per-epoch 100 --save-dir models"
log "C: cpsam (v1) real-only 60 ep x 3 seeds + mesh pretrain 30 ep"
for s in 0 1 2; do gpuj tr-v1_real_e60_s$s python train.py --train crops_team_ds3/train $T --init cpsam --epochs 60 --seed $s \
  --name ts1_real_e60_s$s & done
gpuj tr-v1_pretrain python train.py --train synth/mesh_pre_ds3 $T --init cpsam --epochs 30 --seed 0 --name ts1_pretrain_mesh
PRE1=$(ck ts1_pretrain_mesh) || { log "FAIL cpsam pretrain"; }
for s in 0 1 2; do gpuj tr-v1_two_stage_s$s python train.py --train crops_team_ds3/train $T --init "$PRE1" --epochs 30 --seed $s \
  --name ts1_two_stage_s$s & done
wait   # A and C done

log "C: scoring cpsam (v1) models"
for N in ts1_pretrain_mesh ts1_real_e60_s0 ts1_real_e60_s1 ts1_real_e60_s2 ts1_two_stage_s0 ts1_two_stage_s1 ts1_two_stage_s2; do
  M=$(ck $N) || continue
  gpuj te-$N python team_eval.py --model "$M" --channels dapi+polyt --factors 2,3,6 --tag $N $VAL > /dev/null &
done

# ---------------- B: decision + cpdino fine-tune
DEC=$($PY - <<'PY'
import json, glob
def best(prefixes):
    out = (None, -1, None)
    for f in glob.glob("runs_team/*/summary.json"):
        s = json.load(open(f))
        if not any(s["tag"].startswith(p) for p in prefixes):
            continue
        for mode, v in s.get("val_1_2_6_10", {}).items():
            if v["all_AP50"] > out[1]:
                out = (s["tag"], v["all_AP50"], mode)
    return out
d, c = best(["stock_cpdino"]), best(["stock_cpsam_v2"])
go = d[1] > c[1] + 0.01
print(json.dumps({"cpdino_best": d, "cpsam_v2_best": c, "finetune_cpdino": go}))
PY
)
log "B: decision $DEC"
echo "$DEC" > runs_team/cpdino_decision.json
if echo "$DEC" | grep -q '"finetune_cpdino": true'; then
  read TAG MODE <<< $($PY -c "import json; d=json.load(open('runs_team/cpdino_decision.json')); print(d['cpdino_best'][0], d['cpdino_best'][2])")
  B=${TAG##*_b}; MODEL=$([[ $TAG == stock_cpdinob* ]] && echo cpdino-vitb || echo cpdino)
  F=$(echo $MODE | grep -o -E '^f[0-9]' | tr -d f); F=${F:-2}       # merge modes -> fine-tune at ds2
  CROP=$(( B > 512 ? B : 512 ))
  log "B: fine-tune $MODEL bsize $B at ds$F, crops $CROP px"
  cpu psi-crops-dino "$PY -u make_crops.py --root $D --split split.json --organs callus --stains dapi,polyt \
      --size $((CROP * F)) --downsample $F --min-coverage 0.2 --max-per-sample 999 --out crops_team_ds${F}_$CROP"
  TD="--val crops_team_ds${F}_$CROP/val --channels 0,1 --nimg-per-epoch 100 --save-dir models --bsize $B"
  for s in 0 1 2; do gpuj tr-dino_real_e60_s$s python train.py --train crops_team_ds${F}_$CROP/train $TD --init $MODEL \
    --epochs 60 --seed $s --name tsd_real_e60_s$s & done
  wait
  for s in 0 1 2; do
    M=$(ck tsd_real_e60_s$s) || continue
    gpuj te-tsd_real_e60_s$s python team_eval.py --model "$M" --bsize $B --channels dapi+polyt --factors 1,2,3 \
      --tag tsd_real_e60_s$s $VAL > /dev/null &
  done
fi
wait

# ---------------- D: niter for the best fine-tuned model (after best.sh is done)
log "D: waiting for best.sh"
until grep -q "best done" $P/runs/ncpsi_v2/best.log 2>/dev/null; do sleep 60; done
read BT BM BB <<< $($PY - <<'PY'
import json, glob
best = ("", -1, "", "")
for f in glob.glob("runs_team/*/summary.json"):
    s = json.load(open(f))
    if s["tag"].startswith("stock") or "pretrain" in s["tag"]:
        continue
    for mode, v in s.get("val_1_2_6_10", {}).items():
        if v["all_AP50"] > best[1]:
            c = json.load(open(f.replace("summary.json", "config.json")))
            best = (s["tag"], v["all_AP50"], c["model"], str(c.get("bsize") or 0))
print(best[0], best[2], best[3])
PY
)
log "D: best fine-tuned model $BT ($BM); niter 500 and 1000"
BS=$([ "$BB" != 0 ] && echo "--bsize $BB")
for it in 500 1000; do
  gpuj te-${BT}_niter$it python team_eval.py --model "$BM" $BS --niter $it --channels dapi+polyt --factors 2,3,6 \
    --tag ${BT}_niter$it $VAL > /dev/null &
done
wait
log "dino done"
