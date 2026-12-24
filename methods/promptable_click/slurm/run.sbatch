#!/bin/bash
# One fold of SAM 3 or MedSAM2: fine-tune + evaluate. Resubmitting the same RUN_ID resumes.
#
#   cd ~/manu && mkdir -p logs
#   sbatch --export=ALL,MODEL=medsam2,FOLD=0,RUN_ID=medsam2-f0-quick,EXTRA="--quick" methods/promptable_click/slurm/run.sbatch
#   sbatch --export=ALL,MODEL=sam3,FOLD=0,RUN_ID=sam3-f0-s8000,EXTRA="--zero-shot" methods/promptable_click/slurm/run.sbatch
#
# Paths (override with --export): REPO (this checkout), DATA (autopet-v2-lymphoma), SPLITS (optional),
# UNET_PRED_ROOT (optional, contains fold_<F>/predictions), RUNS, HF_CACHE, SIF.
# SAM 3 is gated on Hugging Face: keep the token in ~/.hf_token (chmod 600), never in this file.
#SBATCH --job-name=manu-fm
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --nodelist=gpgpu02
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
: "${MODEL:?set MODEL=sam3 or medsam2}"
: "${RUN_ID:?set RUN_ID, e.g. sam3-f0-s8000}"
FOLD="${FOLD:-0}"
EXTRA="${EXTRA:-}"
REPO="${REPO:-$HOME/manu}"
DATA="${DATA:-$HOME/data/autopet-v2-lymphoma}"
RUNS="${RUNS:-$HOME/runs}"
HF_CACHE="${HF_CACHE:-$HOME/hf-cache}"
SIF="${SIF:-$HOME/manu/manu_fm.sif}"
STUDY=promptable-fm-lymphoma
mkdir -p "$RUNS" "$HF_CACHE"

BINDS="$REPO:/manu,$DATA:/data:ro,$RUNS:/runs,$HF_CACHE:/hf"
ARGS=(--model "$MODEL" --fold "$FOLD" --data-root /data --output "/runs/promptable_click/$STUDY/$RUN_ID")
if [ -n "${SPLITS:-}" ]; then BINDS="$BINDS,$SPLITS:/splits.json:ro"; ARGS+=(--splits /splits.json); fi
if [ -n "${UNET_PRED_ROOT:-}" ]; then BINDS="$BINDS,$UNET_PRED_ROOT:/unet:ro"; ARGS+=(--unet-pred "/unet/fold_$FOLD/predictions"); fi
# Node-local scratch for the slice cache when the cluster provides one.
if [ -n "${TMPDIR:-}" ] && [ -d "$TMPDIR" ]; then BINDS="$BINDS,$TMPDIR:/scratch"; ARGS+=(--cache /scratch/cache); fi
if [ -f "$HOME/.hf_token" ]; then export SINGULARITYENV_HF_TOKEN="$(cat "$HOME/.hf_token")"; fi

echo "job $SLURM_JOB_ID on $(hostname) | $MODEL fold $FOLD -> $RUN_ID | extra: $EXTRA"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv || true
# --nv exposes the GPU inside the container (the cluster's example script omits it).
# shellcheck disable=SC2086
singularity exec --nv --bind "$BINDS" "$SIF" \
  bash -c 'cd /manu && exec python -m methods.promptable_click.run "$@"' _ "${ARGS[@]}" $EXTRA
