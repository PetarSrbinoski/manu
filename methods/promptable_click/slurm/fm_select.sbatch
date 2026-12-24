#!/bin/bash
# PREPROCESSING SELECTION for one click-prompted model: screen the candidate PET preprocessings
# zero-shot on the fold's INNER-VALIDATION patients (never held-out), as one self-resubmitting LANE
# (one queue slot). The winner per model is then locked and used for the real held-out runs (fm_lane.sbatch).
#
# Each candidate is (dataset, PET window):
#   suv   -> DATA_RAW,   --pet-window suv     (raw baseline)
#   p99   -> DATA_RAW,   --pet-window p99     (per-exam adaptive)
#   liver -> DATA_LIVER, --pet-window liver   (liver-normalized input; needs the derived dataset)
# All score against the ORIGINAL SUV (EVAL_DATA); selection reads each candidate's comparison.csv / summary.
#
#   cd ~/manu && mkdir -p logs
#   sbatch -J MANU-fm-select-medsam2 --export=ALL,MODEL=medsam2,FOLD=0,RUN=select-medsam2-f0 \
#     methods/promptable_click/slurm/fm_select.sbatch
#
# Settings: MODEL (sam3|medsam2), FOLD, RUN, CANDS (default "suv:p99:liver"), REPO, DATA_RAW, DATA_LIVER,
# EVAL_DATA, SPLITS, RUNS, SIF, VENV, HF_CACHE, MAX_LANE_JOBS (20). EXTRA is fixed to a clean zero-shot
# validation screen and should not be overridden.
#SBATCH --job-name=MANU-fm-select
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
: "${RUN:?set RUN, e.g. select-medsam2-f0}"
FOLD="${FOLD:-0}"
CANDS="${CANDS:-suv:p99:liver}"
REPO="${REPO:-$HOME/manu}"
DATA_RAW="${DATA_RAW:-$HOME/data/autopet-v2-lymphoma}"
DATA_LIVER="${DATA_LIVER:-$HOME/data/autopet-v2-lymphoma-livernorm}"
EVAL_DATA="${EVAL_DATA:-$HOME/data/autopet-v2-lymphoma}"
SPLITS="${SPLITS:-$HOME/data/splits.json}"
RUNS="${RUNS:-$HOME/runs}"
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV-$HOME/envs/fm}"
HF_CACHE="${HF_CACHE:-$HOME/hf}"
MEDSAM2_REPO="${MEDSAM2_REPO:-$HOME/envs/MedSAM2}"   # setup_medsam2.sh; weights are read offline from HF_CACHE
MAX_LANE_JOBS="${MAX_LANE_JOBS:-20}"
LANE_JOB_NO="${LANE_JOB_NO:-1}"
STUDY=promptable-fm-lymphoma
WORK="$RUNS/promptable_click/$STUDY/$RUN"
mkdir -p "$WORK" "$HF_CACHE"
cd "${SLURM_SUBMIT_DIR:-$REPO}"
log() { echo "[fm-select $RUN job ${SLURM_JOB_ID:-?} #$LANE_JOB_NO] $* ($(date -Is))"; }
stop_lane() { log "LANE STOPPED: $1"; printf '%s\n' "$(date -Is) job ${SLURM_JOB_ID:-?}: $1" >> "$WORK/LANE_STOPPED"; }

cand_dir() { echo "$WORK/$MODEL-f$FOLD-val-$1"; }
complete() { [ -f "$(cand_dir "$1")/COMPLETE" ]; }
next_cand() { local c; for c in ${CANDS//:/ }; do complete "$c" || { echo "$c"; return; }; done; }

if [ -f "$WORK/LANE_STOPPED" ]; then
  log "refusing to run: $WORK/LANE_STOPPED exists"; cat "$WORK/LANE_STOPPED"; exit 1
fi
if [ -z "$(next_cand)" ]; then log "selection complete: $CANDS screened (see $WORK/SELECTION.md)"; exit 0; fi
if [ "$LANE_JOB_NO" -gt "$MAX_LANE_JOBS" ]; then stop_lane "more than MAX_LANE_JOBS=$MAX_LANE_JOBS jobs"; exit 1; fi
log "start on $(hostname) | select $MODEL fold $FOLD | candidates $CANDS | next $(next_cand)"

RESUBMITTED=0
resubmit() {
  [ "$RESUBMITTED" = 1 ] && return 0
  local dep=() try id
  [ -n "$1" ] && dep=(--dependency="$1")
  for try in 1 2 3; do
    if id=$(sbatch --parsable -J "${SLURM_JOB_NAME:-MANU-fm-select}" "${dep[@]}" \
          --export=ALL,LANE_JOB_NO=$((LANE_JOB_NO + 1)) "$REPO/methods/promptable_click/slurm/fm_select.sbatch"); then
      RESUBMITTED=1; log "resubmitted as job $id ${1:+($1)}"; return 0
    fi
    log "resubmission attempt $try failed (queue limit is 5 submitted jobs per user)"; sleep "${RESUBMIT_RETRY_SLEEP:-60}"
  done
  stop_lane "resubmission failed 3 times"; return 1
}
CHILD=""
WARNED=0
on_usr1() { WARNED=1; log "time limit approaching"; resubmit "afterany:${SLURM_JOB_ID}" || true; [ -n "$CHILD" ] && kill -INT "$CHILD" 2>/dev/null || true; }
trap on_usr1 USR1
trap 'kill ${SMI:-} 2>/dev/null || true' EXIT

if [ -f "$HOME/.hf_token" ]; then export SINGULARITYENV_HF_TOKEN="$(cat "$HOME/.hf_token")"; fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv -l 300 > "$WORK/gpu_${SLURM_JOB_ID:-x}.csv" &
SMI=$!

run_cand() {  # $1: candidate (suv|p99|liver). Zero-shot, scored on INNER VALIDATION, against original SUV.
  local cand="$1" data win out binds cmd
  case "$cand" in
    liver) data="$DATA_LIVER"; win=liver ;;
    p99)   data="$DATA_RAW";   win=p99 ;;
    suv)   data="$DATA_RAW";   win=suv ;;
    *) stop_lane "unknown candidate $cand"; return 1 ;;
  esac
  out="/runs/promptable_click/$STUDY/$RUN/$MODEL-f$FOLD-val-$cand"
  binds="$REPO:/manu,$data:/data:ro,$EVAL_DATA:/data_eval:ro,$SPLITS:/splits.json:ro,$RUNS:/runs,$HF_CACHE:/hf"
  cmd="cd /manu && python -m methods.promptable_click.run --model $MODEL --fold $FOLD"
  cmd="$cmd --data-root /data --eval-data-root /data_eval --pet-window $win --splits /splits.json"
  cmd="$cmd --eval-role validation --zero-shot --skip-finetune --output $out"
  if [ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ]; then binds="$binds,$TMPDIR:/scratch"; cmd="$cmd --cache /scratch/cache"; fi
  singularity exec --nv --bind "$binds" --env HF_HOME=/hf,HF_HUB_OFFLINE=1,MEDSAM2_REPO="$MEDSAM2_REPO" \
    "$SIF" bash -lc "${VENV:+source \"$VENV/bin/activate\" && }$cmd" &
  CHILD=$!
}

while cand="$(next_cand)"; [ -n "$cand" ]; do
  if [ "$WARNED" = 1 ]; then
    if [ "$RESUBMITTED" = 1 ]; then log "not starting $cand: time limit near, continuation queued"; exit 0
    else log "not starting $cand: time limit near, continuation not queued"; exit 1; fi
  fi
  log "candidate $cand"
  run_cand "$cand"
  wait "$CHILD" && rc=0 || rc=$?
  CHILD=""
  if [ "$rc" -ne 0 ]; then
    if [ "$WARNED" = 1 ]; then log "$cand stopped at the time limit (rc $rc); the continuation resumes it"; exit 0
    else stop_lane "candidate $cand failed (rc $rc)"; exit 1; fi
  fi
  complete "$cand" || { stop_lane "candidate $cand ended without COMPLETE"; exit 1; }
  log "candidate $cand done"
done

# All candidates screened: collect the validation metric per candidate into SELECTION.md (the winner is
# chosen by eye from this table and locked into the study README before any held-out run).
log "writing $WORK/SELECTION.md"
{
  echo "# Preprocessing selection — $MODEL fold $FOLD (inner validation, zero-shot)"
  echo
  echo "| candidate | run dir | comparison.csv |"
  echo "|---|---|---|"
  for c in ${CANDS//:/ }; do
    d="$(cand_dir "$c")"
    echo "| $c | \`$d\` | $( [ -f "$d/comparison.csv" ] && echo present || echo MISSING ) |"
  done
  echo
  echo "Read each comparison.csv (mean Dice, per-lesion Dice by size bin) and lock the winner in"
  echo "experiments/promptable-fm-lymphoma/README.md before the held-out runs."
} > "$WORK/SELECTION.md"
log "selection complete: $CANDS"
