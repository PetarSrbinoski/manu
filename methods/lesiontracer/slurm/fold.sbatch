#!/bin/bash
# LesionTracer (autoPET3_Trainer_MANU*, from scratch) on the MANU patient folds, as a self-resubmitting LANE.
#
# A lane is one run (RUN) over a list of folds (FOLDS, ":"-separated), trained one after another on one GPU.
# A job works through the folds in order, starting with the first one without FOLD_COMPLETE.json, and goes
# straight on to the next fold inside the same allocation when one finishes. Every stage is idempotent and
# training checkpoints every 10 epochs (prepare -> fingerprint -> plans -> preprocess -> train/resume ->
# inner validation -> held-out prediction), so whatever was running at the 24 h limit is continued by the
# next job from its last checkpoint.
#
# The lane resubmits itself only near the END of a job (USR1, 10 min before the time limit), so it holds ONE
# queue slot: the openlab QOS allows 5 submitted jobs per user (MaxSubmitPU=5).
# It stops, writing $WORK/LANE_STOPPED, if a job fails, if a fold needs more than MAX_ALLOCS_PER_FOLD
# allocations, after MAX_LANE_JOBS jobs, or if resubmission fails. Remove LANE_STOPPED to restart the lane.
#
#   cd ~/manu && mkdir -p logs
#   # without preprocessing
#   sbatch -J lt-raw --export=ALL,RUN=lt-e500es-raw-v1,FOLDS=0:1:2:3:4,TRAINER=autoPET3_Trainer_MANU_e500es,\
#   CKPTS=checkpoint_best.pth:checkpoint_final.pth methods/lesiontracer/slurm/fold.sbatch
#   # with preprocessing (liver-referenced SUV; the first job builds that dataset if it does not exist)
#   sbatch -J lt-livernorm --export=ALL,RUN=lt-e500es-livernorm-v1,FOLDS=0:1:2:3:4,TRAINER=autoPET3_Trainer_MANU_e500es,\
#   CKPTS=checkpoint_best.pth:checkpoint_final.pth,DATA=$HOME/data/autopet-v2-lymphoma-livernorm,BUILD_LIVERNORM=1 \
#     methods/lesiontracer/slurm/fold.sbatch
#
# Settings (--export): RUN, FOLDS (or FOLD for a single fold), TRAINER (default autoPET3_Trainer_MANU = 1,000
# epochs), CKPTS (held-out checkpoints, ":"-separated, first = primary), DATA (model input), EVAL_DATA (original
# data for scoring), BUILD_LIVERNORM, COMPILE (torch.compile, default f), REPO, SPLITS, RUNS, SIF, VENV, LT_REPO,
# MAX_LANE_JOBS (default 20), MAX_ALLOCS_PER_FOLD (default 4).
#SBATCH --job-name=manu-lt
#SBATCH --account=openlab-korisnici
#SBATCH --partition=openlab-queue
#SBATCH --nodelist=gpgpu01
#SBATCH --gres=gpu:standard:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
: "${RUN:?set RUN, e.g. lt-e500es-raw-v1}"
FOLDS="${FOLDS:-${FOLD:?set FOLDS=0:1:2:3:4 or FOLD=k}}"
REPO="${REPO:-$HOME/manu}"
DATA="${DATA:-$HOME/data/autopet-v2-lymphoma}"
# Scoring always reads the original data (reference masks, SUV for SUVmax/TMTV). With a derived model input
# (DATA=...-livernorm) keep EVAL_DATA on the original; run.py manifest refuses a derived root.
EVAL_DATA="${EVAL_DATA:-$HOME/data/autopet-v2-lymphoma}"
SPLITS="${SPLITS:-$HOME/data/splits.json}"
RUNS="${RUNS:-$HOME/runs}"
# Default runtime (no image build rights on this cluster): the pulled python:3.11-bookworm image plus a
# virtual environment in $HOME made by methods/lesiontracer/slurm/setup_env.sh.
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV-$HOME/envs/lesiontracer}"
LT_REPO="${LT_REPO:-$HOME/envs/autopet-3-submission}"
# torch.compile changes speed only; it has not been tried on this cluster, so it is off unless asked for.
COMPILE="${COMPILE:-f}"
MAX_LANE_JOBS="${MAX_LANE_JOBS:-20}"
MAX_ALLOCS_PER_FOLD="${MAX_ALLOCS_PER_FOLD:-4}"
LANE_JOB_NO="${LANE_JOB_NO:-1}"
WORK="$RUNS/lesiontracer/$RUN"
mkdir -p "$WORK"
cd "${SLURM_SUBMIT_DIR:-$REPO}"
log() { echo "[lane $RUN job ${SLURM_JOB_ID:-?} #$LANE_JOB_NO] $* ($(date -Is))"; }
stop_lane() { log "LANE STOPPED: $1"; printf '%s\n' "$(date -Is) job ${SLURM_JOB_ID:-?}: $1" >> "$WORK/LANE_STOPPED"; }
complete() { [ -f "$WORK/heldout_f$1/FOLD_COMPLETE.json" ]; }
next_fold() { local f; for f in ${FOLDS//:/ }; do complete "$f" || { echo "$f"; return; }; done; }

if [ -f "$WORK/LANE_STOPPED" ]; then
  log "refusing to run: $WORK/LANE_STOPPED exists (fix the cause, then delete it)"; cat "$WORK/LANE_STOPPED"; exit 1
fi
if [ -z "$(next_fold)" ]; then log "lane complete: all folds $FOLDS done"; exit 0; fi
if [ "$LANE_JOB_NO" -gt "$MAX_LANE_JOBS" ]; then stop_lane "more than MAX_LANE_JOBS=$MAX_LANE_JOBS jobs"; exit 1; fi
log "start on $(hostname) | lane folds $FOLDS | next fold $(next_fold)"

# Resubmission: the same script, same settings; the next job finds its fold by itself.
RESUBMITTED=0
resubmit() {  # $1: dependency ("afterany:<id>" or "")
  [ "$RESUBMITTED" = 1 ] && return 0
  local dep=() try id
  [ -n "$1" ] && dep=(--dependency="$1")
  for try in 1 2 3; do
    if id=$(env -u FOLD -u SLURM_ARRAY_TASK_ID sbatch --parsable -J "${SLURM_JOB_NAME:-manu-lt}" "${dep[@]}" \
          --export=ALL,LANE_JOB_NO=$((LANE_JOB_NO + 1)) "$REPO/methods/lesiontracer/slurm/fold.sbatch"); then
      RESUBMITTED=1; log "resubmitted lane as job $id ${1:+($1)}"; return 0
    fi
    log "resubmission attempt $try failed (queue limit is 5 submitted jobs per user)"; sleep "${RESUBMIT_RETRY_SLEEP:-60}"
  done
  stop_lane "resubmission failed 3 times"; return 1
}
CHILD=""
WARNED=0
on_usr1() {  # 10 min before the time limit: queue the continuation now, then let this job end
  WARNED=1
  log "time limit approaching"
  resubmit "afterany:${SLURM_JOB_ID}" || true
}
trap on_usr1 USR1
trap 'kill ${SMI:-} 2>/dev/null || true' EXIT

if [ "${BUILD_LIVERNORM:-0}" = 1 ]; then
  exec 9> "$DATA.lock"   # one builder at a time, even if several jobs start together
  flock 9
  if [ ! -f "$DATA/DERIVED_DATASET.json" ]; then
    log "build-livernorm"
    if ! OUT="$DATA" DATA="$EVAL_DATA" WORKERS=8 bash "$REPO/methods/lesiontracer/slurm/livernorm.sbatch"; then
      stop_lane "liver-normalized dataset build failed"; exit 1
    fi
  fi
  flock -u 9
  [ -f "$DATA/DERIVED_DATASET.json" ] || { stop_lane "no complete derived dataset at $DATA"; exit 1; }
fi
# Hardware facts are logged inside the real job (no separate diagnostic job).
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 300 > "$WORK/gpu_${SLURM_JOB_ID:-x}.csv" &
SMI=$!

# One fold in the container, in the background so the USR1 trap can fire while it works.
run_fold() {
singularity exec --nv \
  --bind "$REPO:/manu,$DATA:/data:ro,$EVAL_DATA:/data_eval:ro,$SPLITS:/splits.json:ro,$WORK:/work" \
  --env FOLD="$FOLD",TRAINER="${TRAINER:-autoPET3_Trainer_MANU}",CKPTS="${CKPTS:-checkpoint_final.pth}",nnUNet_n_proc_DA="${NPROC_DA:-12}",nnUNet_compile="$COMPILE",VENV="$VENV",LESIONTRACER_REPO="$LT_REPO" \
  "$SIF" bash -s <<'INNER' &
set -euo pipefail
if [ -n "$VENV" ]; then source "$VENV/bin/activate"; fi
export nnUNet_raw=/work/raw nnUNet_preprocessed=/work/preprocessed nnUNet_results=/work/results
export PYTHONPATH=/manu
cd /manu
L=$((500 + FOLD)); O=$((510 + FOLD)); HO=/work/heldout_f$FOLD
RUN=(python -m methods.lesiontracer.run)
LD=$(printf 'Dataset%03d_MANULymphomaF%d' "$L" "$FOLD")
OD=$(printf 'Dataset%03d_MANULymphomaOrgansF%d' "$O" "$FOLD")
MODEL=/work/results/$LD/${TRAINER}__nnUNetResEncUNetLPlansMultiTalent__3d_fullres/fold_0
stage() { echo "== $1 $(date -Is)"; }

[ -f "/work/raw/$LD/manu_fold.json" ] || { stage prepare
  "${RUN[@]}" prepare --fold "$FOLD" --splits /splits.json --data-root /data --heldout-dir "$HO"; }
[ -f "/work/preprocessed/$LD/dataset_fingerprint.json" ] || { stage fingerprint
  nnUNetv2_extract_fingerprint -d "$L" -np 12; }
[ -f "/work/preprocessed/$LD/nnUNetResEncUNetLPlansMultiTalent.json" ] || { stage plans
  "${RUN[@]}" plans --fold "$FOLD"; }
if [ ! -f "/work/preprocessed/$LD/.organs_merged" ]; then
  stage preprocess
  nnUNetv2_preprocess -d "$L" -plans_name nnUNetResEncUNetLPlansMultiTalent -c 3d_fullres -np 12
  nnUNetv2_preprocess -d "$O" -plans_name nnUNetResEncUNetLPlansMultiTalent -c 3d_fullres -np 12
  nnUNetv2_merge_lesion_and_organ_dataset -l "$L" -o "$O"
  touch "/work/preprocessed/$LD/.organs_merged"
  rm -rf "/work/preprocessed/${OD:?}"   # only its _seg arrays were needed; they are now merged
fi
[ -f "/work/preprocessed/$LD/splits_final.json" ] || { stage splits; "${RUN[@]}" splits --fold "$FOLD"; }

if [ ! -f "$MODEL/checkpoint_final.pth" ]; then
  stage train   # ends with nnU-Net's inner-validation prediction (fold_0/validation)
  if [ -f "$MODEL/checkpoint_latest.pth" ]; then "${RUN[@]}" train --fold "$FOLD" --trainer "$TRAINER" --resume
  else "${RUN[@]}" train --fold "$FOLD" --trainer "$TRAINER"; fi
elif [ ! -f "$MODEL/validation/summary.json" ]; then
  stage inner-validation   # a previous allocation ended during it
  "${RUN[@]}" train --fold "$FOLD" --trainer "$TRAINER" --validation-only
fi
# The first checkpoint in CKPTS is the primary one (evaluation_inputs.json); the others get
# evaluation_inputs_<checkpoint>.json. Nothing is selected on held-out data.
PRIMARY=1
for CK in ${CKPTS//:/ }; do   # list separated by ":" (no spaces through singularity --env)
  STEM=${CK%.pth}
  if [ "$PRIMARY" = 1 ]; then MAN="$HO/evaluation_inputs.json"; else MAN="$HO/evaluation_inputs_$STEM.json"; fi
  if [ ! -f "$HO/predictions_$STEM/provenance.json" ]; then
    stage "predict-held-out $STEM"
    rm -rf "${HO:?}/predictions_$STEM"
    "${RUN[@]}" predict --fold "$FOLD" --heldout-dir "$HO" --trainer "$TRAINER" --checkpoint "$CK"
  fi
  [ -f "$MAN" ] || "${RUN[@]}" manifest --fold "$FOLD" --heldout-dir "$HO" --data-root /data_eval \
      --prediction-dir "$HO/predictions_$STEM" --output "$MAN"
  PRIMARY=0
done
# Completion marker, written only after every stage above: the lane moves to the next fold on it.
python - "$HO/FOLD_COMPLETE.json" <<PY
import json, sys, time
json.dump({'fold': $FOLD, 'trainer': '$TRAINER', 'checkpoints': '$CKPTS'.split(':'),
           'finished': time.strftime('%Y-%m-%dT%H:%M:%S%z')}, open(sys.argv[1], 'w'), indent=2)
PY
# Unpacked arrays (~0.6 GB per examination, ~72 GB per fold) are only needed for training; the
# compressed .npz copies stay. The merged organ arrays (*_seg_org.npy) exist only unpacked and are kept.
if [ "${KEEP_UNPACKED:-0}" != 1 ]; then
  find "/work/preprocessed/$LD/nnUNetPlans_3d_fullres" -name '*.npy' ! -name '*_seg_org.npy' -delete
fi
stage done
INNER
CHILD=$!
}

# Folds one after another inside this allocation, until all are done or the time limit approaches.
while FOLD="$(next_fold)"; [ -n "$FOLD" ]; do
  if [ "$WARNED" = 1 ]; then
    if [ "$RESUBMITTED" = 1 ]; then log "not starting fold $FOLD in this job: time limit near, continuation queued"; exit 0
    else log "not starting fold $FOLD: time limit near and the continuation could not be queued"; exit 1; fi
  fi
  echo "${SLURM_JOB_ID:-?}" >> "$WORK/allocations_f$FOLD.txt"
  ALLOCS=$(wc -l < "$WORK/allocations_f$FOLD.txt")
  if [ "$ALLOCS" -gt "$MAX_ALLOCS_PER_FOLD" ]; then
    stop_lane "fold $FOLD needed more than MAX_ALLOCS_PER_FOLD=$MAX_ALLOCS_PER_FOLD allocations"; exit 1
  fi
  log "fold $FOLD (allocation $ALLOCS for this fold)"
  run_fold
  # A trapped USR1 interrupts `wait`, so wait again until the container has really exited.
  while :; do
    RC=0; wait "$CHILD" || RC=$?
    kill -0 "$CHILD" 2>/dev/null || break
  done
  if [ "$RC" -ne 0 ]; then
    if [ "$WARNED" = 1 ]; then log "fold $FOLD stopped by the time limit (exit $RC); resumable from its last checkpoint"
    else stop_lane "fold $FOLD failed with exit code $RC (see logs/${SLURM_JOB_NAME:-manu-lt}_${SLURM_JOB_ID:-?}.err)"; fi
    exit "$RC"
  fi
  complete "$FOLD" || { stop_lane "fold $FOLD ended without FOLD_COMPLETE.json"; exit 1; }
  log "fold $FOLD complete"
done
log "lane complete: all folds $FOLDS done"
