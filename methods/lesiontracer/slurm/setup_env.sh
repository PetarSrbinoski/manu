#!/bin/bash
# One-time environment for LesionTracer on a cluster without image build rights.
# Uses a pulled python:3.11 image and installs the versions of hpc/lesiontracer.def into $VENV.
#   singularity pull ~/containers/python311.sif docker://python:3.11-bookworm
#   bash methods/lesiontracer/slurm/setup_env.sh
set -euo pipefail
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV:-$HOME/envs/lesiontracer}"
LT_REPO="${LT_REPO:-$HOME/envs/autopet-3-submission}"
COMMIT=257afc3b197f8648ab5ba5e1755adabf45a3028a
[ -e "$VENV" ] && { echo "refusing to reuse $VENV"; exit 1; }
mkdir -p "$(dirname "$VENV")"
[ -d "$LT_REPO" ] || git clone https://github.com/MIC-DKFZ/autopet-3-submission.git "$LT_REPO"
git -C "$LT_REPO" checkout -q "$COMMIT"
singularity exec "$SIF" bash -s "$VENV" "$LT_REPO" <<'INNER'
set -euo pipefail
VENV=$1; LT_REPO=$2
python -m venv "$VENV"; source "$VENV/bin/activate"
pip install --no-cache-dir -q "torch==2.11.0" --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -q acvl_utils==0.2.6 dynamic_network_architectures==0.3.1 batchgenerators==0.25.5 \
    batchgeneratorsv2==0.3.6 numpy==2.4.6 scipy==1.17.1 scikit-image==0.26.0 simpleitk==2.5.6 \
    nibabel==5.4.2 blosc2==4.14.1 connected-components-3d
pip install --no-cache-dir -q -e "$LT_REPO"
python -c "import torch, nnunetv2; from nnunetv2.training.nnUNetTrainer.autoPET3_Trainer import autoPET3_Trainer; print('torch', torch.__version__, 'nnunetv2', nnunetv2.__path__[0])"
pip freeze > "$VENV/freeze.txt"
INNER
