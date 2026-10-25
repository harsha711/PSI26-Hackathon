#!/bin/bash
# "Best of both": team recipe + team evalkit, plus our guard, mesh synthetic and ds2+ds3 merge. VAL only.
#   Step 1  rescore our existing models + stock with the team evalkit (whole samples, strict) on the held GPU
#   Step 2  team crops (512 px at 3x, >= 20% annotated); mesh pretraining set (600 images)
#           real-only 60 epochs x 3 seeds | mesh pretrain 30 epochs -> real 30 epochs x 3 seeds (same 6,000 steps)
#           + real-only 30 epochs seed 0 (the team's real-only budget, reference)
#   Step 3  team evalkit for every new model; ds2+ds3 and team two-pass merges included
# Run in tmux on the login node. Never touches TEST (team_eval.py refuses it without --final).
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$D/callus PSI_EVAL_CACHE=$V/cache_evalkit
PY=$P/envs/psi/bin/python
log() { echo "$(date '+%F %T') $*"; }
cpu() { local n=$1; shift; sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=$n -c 8 --mem=48G \
          --time=01:30:00 --output=$P/runs/ncpsi_v2/${n}_%j.out --wrap="$*"; }
gpuj() { local n=$1; shift; sbatch --wait --job-name=$n -p gpu_partners --qos=short_gpu --gres=gpu:l40s:1 --time=01:55:00 \
          --cpus-per-task=8 --mem=64G --output=$P/runs/ncpsi_v2/${n}_%j.out hazel_job.sh "$@"; }
held() { local h; h=$(cat $P/runs/hold/SHORT 2>/dev/null); [ -n "$h" ] && [ "$(squeue -h -j $h -o %T)" = RUNNING ] && echo $h; }
VAL=1,2,6,10
TE="--samples $VAL --factors 2,3,6 --out runs_team"
ck() { $PY -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }

# ---------------- step 2 prep (CPU), in the background
log "prep: team crops + mesh pretraining set (CPU jobs)"
( cpu psi-teamcrops "$PY -u make_crops.py --root $D --split split.json --organs callus --stains dapi,polyt --size 1536 \
      --downsample 3 --min-coverage 0.2 --max-per-sample 999 --out crops_team_ds3" ) &
PREP1=$!
IM=$(ls $D/im/3d/im_tip_*.ply | tr '\n' ' '); SAM="$D/sam/3d/sam_1.ply $D/sam/3d/sam_2.ply"; ROOT=$D/root/3d/root.ply
NAMES=$(for m in $IM $SAM $ROOT; do basename $m; done | tr '\n' ' ')
( cpu psi-presynth "rm -rf slices/mesh_pre_ds3 synth/mesh_pre_ds3 && \
      $PY -u mesh_slice.py --meshes $IM --scale-from crops_callus_ds3/train --n-per-mesh 24 --workers 8 --seed 31 --out slices/mesh_pre_ds3/im && \
      $PY -u mesh_slice.py --meshes $SAM $ROOT --scale-from crops_callus_ds3/train --n-per-mesh 60 --workers 3 --seed 32 --out slices/mesh_pre_ds3/other && \
      mkdir -p slices/mesh_pre_ds3/all && cd slices/mesh_pre_ds3/all && for f in ../im/*_img_masks.tif ../other/*_img_masks.tif; do ln -sf \$f .; done && cd $V && \
      $PY -u render.py --masks slices/mesh_pre_ds3/all --calibrate crops_callus_ds3/train --mesh-sources $NAMES --n 600 --workers 8 --seed 41 --out synth/mesh_pre_ds3 && \
      $PY plot_synth.py synth/mesh_pre_ds3 figs/mesh_pre_preview.png --n 6" ) &
PREP2=$!

# ---------------- step 1: rescore existing models on the held L40S (sequential)
H=$(held)
log "step 1: team evalkit rescoring on held GPU ${H:-none (falling back to sbatch)}"
run_te() {   # tag model channels
  if [ -n "$H" ] && [ "$(squeue -h -j $H -o %T)" = RUNNING ]; then
    srun --jobid=$H --overlap bash $P/jobs/in_hold.sh python team_eval.py --model "$2" --channels $3 --tag $1 $TE \
      > $P/runs/ncpsi_v2/te_$1.log 2>&1
  else
    gpuj te-$1 python team_eval.py --model "$2" --channels $3 --tag $1 $TE > /dev/null
  fi
  tail -n 1 $P/runs/ncpsi_v2/te_$1.log 2>/dev/null
}
run_te stock_cpsam_v2 cpsam_v2 dapi+polyt
run_te stock_cpsam_v2_polyt cpsam_v2 polyt
run_te real_only_polyt_ds3 "$(ck real_only_polyt_ds3)" polyt
for N in pilot_real_only mesh_real_only mesh_plant50 mesh_naive50 pilot_synth_only; do run_te $N "$(ck $N)" dapi+polyt; done

# ---------------- step 2: training (parallel L40S jobs)
wait $PREP1 $PREP2
log "team crops: $(ls crops_team_ds3/train/*_img.tif | wc -l) train / $(ls crops_team_ds3/val/*_img.tif | wc -l) val; \
pretraining set: $(ls synth/mesh_pre_ds3/*_img.tif | wc -l) images"
T="--val crops_team_ds3/val --channels 0,1 --nimg-per-epoch 100 --init cpsam_v2 --save-dir models"
log "step 2a: mesh pretrain (30 ep) + real-only 60 ep x 3 seeds + real-only 30 ep, in parallel"
gpuj tr-ts_pretrain python train.py --train synth/mesh_pre_ds3 $T --epochs 30 --seed 0 --name ts_pretrain_mesh &
for s in 0 1 2; do gpuj tr-real_e60_s$s python train.py --train crops_team_ds3/train $T --epochs 60 --seed $s --name ts_real_e60_s$s & done
gpuj tr-real_e30_s0 python train.py --train crops_team_ds3/train $T --epochs 30 --seed 0 --name ts_real_e30_s0 &
wait
PRE=$(ck ts_pretrain_mesh) || { log "FAIL pretrain"; exit 1; }
log "step 2b: real fine-tune from the mesh-pretrained model, 30 ep x 3 seeds"
T2="--val crops_team_ds3/val --channels 0,1 --nimg-per-epoch 100 --init $PRE --save-dir models"
for s in 0 1 2; do gpuj tr-two_stage_s$s python train.py --train crops_team_ds3/train $T2 --epochs 30 --seed $s --name ts_two_stage_s$s & done
wait

# ---------------- step 3: score every new model (parallel L40S jobs)
log "step 3: team evalkit for the new models"
for N in ts_pretrain_mesh ts_real_e30_s0 ts_real_e60_s0 ts_real_e60_s1 ts_real_e60_s2 ts_two_stage_s0 ts_two_stage_s1 ts_two_stage_s2; do
  M=$(ck $N) || { log "FAIL no model $N"; continue; }
  gpuj te-$N python team_eval.py --model "$M" --channels dapi+polyt --tag $N $TE > /dev/null &
done
wait
log "results"
$PY - <<'PY'
import json, glob, statistics as st
rows = []
for f in sorted(glob.glob("runs_team/*/summary.json")):
    s = json.load(open(f))
    for g in ("team_val_1_2", "val_1_2_6_10"):
        for mode, v in s.get(g, {}).items():
            rows.append((s["tag"], g, mode, v["all_AP50"], v["all_AP75"], v["small_recall50"], v["medium_recall50"], v["large_recall50"]))
print(f"{'tag':26s} {'group':13s} {'mode':13s} AP50   AP75   rec S/M/L")
for r in rows:
    print(f"{r[0]:26s} {r[1]:13s} {r[2]:13s} {r[3]:.3f}  {r[4]:.3f}  {r[5]:.2f}/{r[6]:.2f}/{r[7]:.2f}")
print("\nseed means (AP50, mean +- sd over 3 seeds)")
for fam in ("ts_real_e60_s", "ts_two_stage_s"):
    for g in ("team_val_1_2", "val_1_2_6_10"):
        for mode in ("f3", "two_pass_3_6", "ms_2_3"):
            v = [r[3] for r in rows if r[0].startswith(fam) and r[1] == g and r[2] == mode]
            if len(v) >= 2:
                print(f"  {fam:16s} {g:13s} {mode:13s} {st.mean(v):.3f} +- {st.stdev(v):.3f}  ({', '.join(f'{x:.3f}' for x in v)})")
PY
log "best done"
