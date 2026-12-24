#!/bin/bash
# Judge pilot for ONE fold and ONE LesionTracer arm, on that fold's inner-validation examinations:
#   probabilities -> candidates -> simple judges -> [MedGemma zero-shot, one run per PET mode] -> report
# It holds one queue slot and does not resubmit itself. Finished stages and examinations are skipped, so if it
# is interrupted, submit the same command again. It only reads the LesionTracer run directory.
#
# Needs a finished LesionTracer fold (FOLD_COMPLETE.json).
#
#   cd ~/manu && mkdir -p logs
#   # Part 1: no new installs or licences
#   sbatch -J MANU-judge --export=ALL,FOLD=0,ARM=raw methods/medgemma_filter/slurm/pilot.sbatch
#   # Part 2: add MedGemma (needs ~/envs/fm, the accepted licence and downloaded weights); reuses part 1
#   sbatch -J MANU-judge --export=ALL,FOLD=0,ARM=raw,MEDGEMMA=1 methods/medgemma_filter/slurm/pilot.sbatch
#
# Settings: FOLD, ARM (raw|liver = which LesionTracer), MEDGEMMA (0|1), PET_MODES (default suv:liver:p99),
# T_LOW (0.1), CHECKPOINT, OUT, REPO, SPLITS, RUNS, EVAL_DATA, LT_RUN, SIF, VENV_LT, VENV_FM, LT_REPO, HF_CACHE, REVISION.
#SBATCH --job-name=MANU-judge
#SBATCH --account=openlab-korisnici
#SBATCH --partition=openlab-queue
#SBATCH --nodelist=gpgpu01
#SBATCH --gres=gpu:standard:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
FOLD="${FOLD:?set FOLD=0..4}"
ARM="${ARM:-raw}"
MEDGEMMA="${MEDGEMMA:-0}"
PET_MODES="${PET_MODES:-suv:liver:p99}"
T_LOW="${T_LOW:-0.1}"
CHECKPOINT="${CHECKPOINT:-checkpoint_best.pth}"
REPO="${REPO:-$HOME/manu}"
RUNS="${RUNS:-$HOME/runs}"
SPLITS="${SPLITS:-$HOME/data/splits.json}"
EVAL_DATA="${EVAL_DATA:-$HOME/data/autopet-v2-lymphoma}"    # original SUV: features and scoring
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV_LT="${VENV_LT:-$HOME/envs/lesiontracer}"
VENV_FM="${VENV_FM:-$HOME/envs/fm}"
LT_REPO="${LT_REPO:-$HOME/envs/autopet-3-submission}"
HF_CACHE="${HF_CACHE:-$HOME/hf}"
REVISION="${REVISION:-91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b}"   # pinned MedGemma version, as in setup_env.sh
case "$ARM" in
  raw)   LT_RUN="${LT_RUN:-$RUNS/lesiontracer/lt-e500es-raw-v1}";       INPUT="$EVAL_DATA" ;;
  liver) LT_RUN="${LT_RUN:-$RUNS/lesiontracer/lt-e500es-livernorm-v1}"; INPUT="$EVAL_DATA-livernorm" ;;
  *) echo "ARM must be raw or liver"; exit 2 ;;
esac
OUT="${OUT:-$RUNS/medgemma_filter/judge-f$FOLD-$ARM-v1}"
[ -f "$LT_RUN/heldout_f$FOLD/FOLD_COMPLETE.json" ] || { echo "LesionTracer fold $FOLD ($ARM) is not finished"; exit 1; }
if [ "$MEDGEMMA" = 1 ] && [ ! -d "$VENV_FM" ]; then echo "no environment $VENV_FM"; exit 1; fi
mkdir -p "$OUT" "$HF_CACHE"
cd "$REPO"
stage() { echo "== $* ($(date -Is))"; }

run() {  # $1: environment, rest: arguments of run.py
  local venv="$1"; shift
  singularity exec --nv \
    --bind "$REPO:/manu:ro,$INPUT:/data:ro,$EVAL_DATA:/data_eval:ro,$SPLITS:/splits.json:ro,$LT_RUN:/lt:ro,$OUT:/out,$HF_CACHE:/hf" \
    --env VENV="$venv",LESIONTRACER_REPO="$LT_REPO",HF_HOME=/hf,HF_HUB_OFFLINE=1,PYTHONPATH=/manu,PYTHONDONTWRITEBYTECODE=1,nnUNet_compile=f \
    "$SIF" bash -c 'source "$VENV/bin/activate" && cd /manu && exec python -m methods.medgemma_filter.run "$@"' _ "$@"
}
CASES=(--fold "$FOLD" --role validation --splits /splits.json)

nvidia-smi --query-gpu=name,memory.total --format=csv || true
stage probabilities
run "$VENV_LT" probabilities "${CASES[@]}" --data-root /data --lesiontracer-run /lt --checkpoint "$CHECKPOINT" \
  --output /out/probabilities
stage candidates
run "$VENV_LT" candidates "${CASES[@]}" --data-root /data_eval --probabilities /out/probabilities --t-low "$T_LOW" \
  --output /out/candidates
stage simple judges
run "$VENV_LT" baselines --candidates /out/candidates --output /out/baselines
SCORES=(/out/baselines)
if [ "$MEDGEMMA" = 1 ]; then
  for mode in ${PET_MODES//:/ }; do
    if [ ! -f "$OUT/medgemma-$mode/COMPLETE" ]; then
      stage "medgemma $mode"
      run "$VENV_FM" medgemma --candidates /out/candidates --probabilities /out/probabilities --data-root /data_eval \
        --revision "$REVISION" --pet-mode "$mode" --output "/out/medgemma-$mode"
    fi
    SCORES+=("/out/medgemma-$mode")
  done
fi
stage report
run "$VENV_LT" evaluate --candidates /out/candidates --scores "${SCORES[@]}" --output "/out/report-${SLURM_JOB_ID:-local}"
stage done
