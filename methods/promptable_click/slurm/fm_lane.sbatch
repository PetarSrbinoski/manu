#!/bin/bash
# One click-prompted model (SAM 3 or MedSAM2) over the WITH- and WITHOUT-preprocessing arms, as a single
# self-resubmitting LANE that holds ONE queue slot (the openlab QOS allows 5 submitted jobs per user).
#
# An "arm" is one scientific setting with its own run directory:
#   raw   : model input = original SUV           (PET window 0-5 / 0-20)
#   liver : model input = liver-normalized SUV   (PET window 0-2.5 / 0-10)
# Both arms SCORE against the original SUV (EVAL_DATA); run.py refuses a derived scoring root.
#
# The job runs the arms in ARMS order; each arm resumes from its own --output (run.py reruns idempotently),
# so whatever was training at the 24 h limit is continued by the next job. The lane resubmits itself ONCE,
# ~10 min before the limit (USR1), then exits. It stops (writes LANE_STOPPED) on any arm failure or after
# MAX_LANE_JOBS jobs. Remove LANE_STOPPED to restart.
#
#   cd ~/manu && mkdir -p logs
#   # MedSAM2, fold 0, both arms, zero-shot + fine-tune (the liver dataset must exist; lane 4705 builds it):
#   sbatch -J MANU-fm-medsam2 --export=ALL,MODEL=medsam2,FOLD=0,RUN=fm-medsam2-f0-v1,EXTRA="--zero-shot" \
#     methods/promptable_click/slurm/fm_lane.sbatch
#   # zero-shot only (cheap, run first):  EXTRA="--zero-shot --skip-finetune"
#   # pipeline check:                     EXTRA="--quick --zero-shot"
#
# Settings (--export): MODEL (sam3|medsam2), FOLD, RUN (lane dir name), ARMS (default "raw:liver"),
# EXTRA (passed to run.py), STEPS, LR, REPO, DATA_RAW, DATA_LIVER, EVAL_DATA, SPLITS, RUNS, SIF, VENV,
# HF_CACHE, MAX_LANE_JOBS (20).
#SBATCH --job-name=MANU-fm
#SBATCH --account=openlab-korisnici
#SBATCH --partition=openlab-queue
#SBATCH --nodelist=gpgpu01
#SBATCH --gres=gpu:standard:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
: "${MODEL:?set MODEL=sam3 or medsam2}"
: "${RUN:?set RUN, e.g. fm-medsam2-f0-v1}"
FOLD="${FOLD:-0}"
ARMS="${ARMS:-raw:liver}"
EXTRA="${EXTRA:-}"
REPO="${REPO:-$HOME/manu}"
DATA_RAW="${DATA_RAW:-$HOME/data/autopet-v2-lymphoma}"
DATA_LIVER="${DATA_LIVER:-$HOME/data/autopet-v2-lymphoma-livernorm}"
EVAL_DATA="${EVAL_DATA:-$HOME/data/autopet-v2-lymphoma}"   # always the ORIGINAL data, for scoring
SPLITS="${SPLITS:-$HOME/data/splits.json}"
RUNS="${RUNS:-$HOME/runs}"
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV-$HOME/envs/fm}"
HF_CACHE="${HF_CACHE:-$HOME/hf}"
MEDSAM2_REPO="${MEDSAM2_REPO:-$HOME/envs/MedSAM2}"   # setup_medsam2.sh; weights are read offline from HF_CACHE
STEPS="${STEPS:-0}"
LR="${LR:-1e-4}"
MAX_LANE_JOBS="${MAX_LANE_JOBS:-20}"
LANE_JOB_NO="${LANE_JOB_NO:-1}"
STUDY=promptable-fm-lymphoma
WORK="$RUNS/promptable_click/$STUDY/$RUN"
mkdir -p "$WORK" "$HF_CACHE"
cd "${SLURM_SUBMIT_DIR:-$REPO}"
log() { echo "[fm-lane $RUN job ${SLURM_JOB_ID:-?} #$LANE_JOB_NO] $* ($(date -Is))"; }
stop_lane() { log "LANE STOPPED: $1"; printf '%s\n' "$(date -Is) job ${SLURM_JOB_ID:-?}: $1" >> "$WORK/LANE_STOPPED"; }

# An arm is done when its run directory holds COMPLETE (written by run.py at the end).
arm_dir() { echo "$WORK/$MODEL-f$FOLD-$1"; }
complete() { [ -f "$(arm_dir "$1")/COMPLETE" ]; }
next_arm() { local a; for a in ${ARMS//:/ }; do complete "$a" || { echo "$a"; return; }; done; }

if [ -f "$WORK/LANE_STOPPED" ]; then
  log "refusing to run: $WORK/LANE_STOPPED exists (fix the cause, then delete it)"; cat "$WORK/LANE_STOPPED"; exit 1
fi
if [ -z "$(next_arm)" ]; then log "lane complete: arms $ARMS done"; exit 0; fi
if [ "$LANE_JOB_NO" -gt "$MAX_LANE_JOBS" ]; then stop_lane "more than MAX_LANE_JOBS=$MAX_LANE_JOBS jobs"; exit 1; fi
log "start on $(hostname) | model $MODEL fold $FOLD | arms $ARMS | next $(next_arm)"

RESUBMITTED=0
resubmit() {  # $1: dependency ("afterany:<id>" or "")
  [ "$RESUBMITTED" = 1 ] && return 0
  local dep=() try id
  [ -n "$1" ] && dep=(--dependency="$1")
  for try in 1 2 3; do
    if id=$(sbatch --parsable -J "${SLURM_JOB_NAME:-MANU-fm}" "${dep[@]}" \
          --export=ALL,LANE_JOB_NO=$((LANE_JOB_NO + 1)) "$REPO/methods/promptable_click/slurm/fm_lane.sbatch"); then
      RESUBMITTED=1; log "resubmitted lane as job $id ${1:+($1)}"; return 0
    fi
    log "resubmission attempt $try failed (queue limit is 5 submitted jobs per user)"; sleep "${RESUBMIT_RETRY_SLEEP:-60}"
  done
  stop_lane "resubmission failed 3 times"; return 1
}
CHILD=""
WARNED=0
on_usr1() {  # ~10 min before the time limit: queue the continuation, signal the child, let this job end
  WARNED=1
  log "time limit approaching"
  resubmit "afterany:${SLURM_JOB_ID}" || true
  [ -n "$CHILD" ] && kill -INT "$CHILD" 2>/dev/null || true
}
trap on_usr1 USR1
trap 'kill ${SMI:-} 2>/dev/null || true' EXIT

if [ -f "$HOME/.hf_token" ]; then export SINGULARITYENV_HF_TOKEN="$(cat "$HOME/.hf_token")"; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 300 > "$WORK/gpu_${SLURM_JOB_ID:-x}.csv" &
SMI=$!

# One arm in the container, in the background so the USR1 trap can fire while it works.
# raw  -> model input = original SUV, PET window 'suv';  liver -> liver-normalized input, window 'liver'.
# Both score against /data_eval (the original SUV); run.py refuses a derived scoring root.
run_arm() {  # $1: arm name (raw|liver)
  local arm="$1" data win out binds cmd
  if [ "$arm" = liver ]; then data="$DATA_LIVER"; win=liver; else data="$DATA_RAW"; win=suv; fi
  out="/runs/promptable_click/$STUDY/$RUN/$MODEL-f$FOLD-$arm"
  binds="$REPO:/manu,$data:/data:ro,$EVAL_DATA:/data_eval:ro,$SPLITS:/splits.json:ro,$RUNS:/runs,$HF_CACHE:/hf"
  cmd="cd /manu && python -m methods.promptable_click.run --model $MODEL --fold $FOLD"
  cmd="$cmd --data-root /data --eval-data-root /data_eval --pet-window $win --splits /splits.json"
  cmd="$cmd --output $out --steps $STEPS --lr $LR $EXTRA"
  # Node-local scratch for the slice cache when the cluster provides one.
  if [ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ]; then binds="$binds,$TMPDIR:/scratch"; cmd="$cmd --cache /scratch/cache"; fi
  singularity exec --nv --bind "$binds" --env HF_HOME=/hf,HF_HUB_OFFLINE=1,MEDSAM2_REPO="$MEDSAM2_REPO" \
    "$SIF" bash -lc "${VENV:+source \"$VENV/bin/activate\" && }$cmd" &
  CHILD=$!
}

# Arms one after another inside this allocation, until all are done or the time limit approaches.
while arm="$(next_arm)"; [ -n "$arm" ]; do
  if [ "$WARNED" = 1 ]; then
    if [ "$RESUBMITTED" = 1 ]; then log "not starting arm $arm: time limit near, continuation queued"; exit 0
    else log "not starting arm $arm: time limit near and the continuation could not be queued"; exit 1; fi
  fi
  log "arm $arm"
  run_arm "$arm"
  wait "$CHILD" && rc=0 || rc=$?     # a trapped USR1 interrupts wait; run.py resumes from its checkpoints
  CHILD=""
  if [ "$rc" -ne 0 ]; then
    if [ "$WARNED" = 1 ]; then log "arm $arm stopped at the time limit (rc $rc); the continuation resumes it"; exit 0
    else stop_lane "arm $arm failed (rc $rc)"; exit 1; fi
  fi
  complete "$arm" || { stop_lane "arm $arm ended without a COMPLETE marker"; exit 1; }
  log "arm $arm done"
done
log "lane complete: arms $ARMS for $MODEL fold $FOLD"
