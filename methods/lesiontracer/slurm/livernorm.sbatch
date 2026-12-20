#!/bin/bash
# Build the liver-referenced SUV dataset (model input of the "with preprocessing" arm). CPU only, no GPU.
# Writes a NEW directory and refuses an existing one; the original dataset is bind-mounted read-only.
#
#   cd ~/manu && mkdir -p logs
#   sbatch methods/lesiontracer/slurm/livernorm.sbatch
# fold.sbatch with BUILD_LIVERNORM=1 runs this script itself (plain bash, inside its own allocation) when
# $DATA does not exist yet, so the "with" arm needs no separate queue wait (the CPU partition is down).
# The build goes to $OUT.partial-<job>, renamed to $OUT only when complete: an interrupted build never
# leaves a half-written $OUT behind.
#
# Paths (override with --export): REPO, DATA (original), OUT (new), SIF, VENV, LT_REPO (organ labels).
#SBATCH --job-name=manu-livernorm
#SBATCH --account=openlab-korisnici
#SBATCH --partition=openlab-queue
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail
REPO="${REPO:-$HOME/manu}"
DATA="${DATA:-$HOME/data/autopet-v2-lymphoma}"
OUT="${OUT:-$HOME/data/autopet-v2-lymphoma-livernorm}"
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV-$HOME/envs/lesiontracer}"
LT_REPO="${LT_REPO:-$HOME/envs/autopet-3-submission}"
[ -e "$OUT" ] && { echo "refusing to reuse $OUT"; exit 1; }
mkdir -p "$(dirname "$OUT")"
TMP="$OUT.partial-${SLURM_JOB_ID:-$$}"
[ -e "$TMP" ] && { echo "refusing to reuse $TMP"; exit 1; }
echo "job ${SLURM_JOB_ID:-local} on $(hostname) | $DATA -> $OUT | $(date -Is)"

# $HOME (venv, organ labels) is mounted by Singularity by default, as in fold.sbatch.
# ~3 GB per worker (one float64 volume plus masks); 8 workers stay well under --mem.
singularity exec \
  --bind "$REPO:/manu,$DATA:/data:ro,$(dirname "$OUT"):/out" \
  --env VENV="$VENV",LESIONTRACER_REPO="$LT_REPO",OUTNAME="$(basename "$TMP")",WORKERS="${WORKERS:-8}" \
  "$SIF" bash -s <<'INNER'
set -euo pipefail
if [ -n "$VENV" ]; then source "$VENV/bin/activate"; fi
export PYTHONPATH=/manu
cd /manu
python -m methods.lesiontracer.livernorm --data-root /data --output "/out/$OUTNAME" --workers "$WORKERS"
INNER
mv -T "$TMP" "$OUT"   # -T: fails instead of nesting if $OUT appeared meanwhile
echo "done $(date -Is)"
