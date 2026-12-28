#!/bin/bash
# One-time environment for the MedGemma localization probe on a cluster without image build rights.
# Uses a pulled python:3.11 image and installs the probe's dependencies into $VENV.
#   singularity pull ~/containers/python311.sif docker://python:3.11-bookworm   # already on the cluster
#   bash methods/medgemma_localization/slurm/setup_env.sh
set -euo pipefail
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV:-$HOME/envs/medgemma}"
[ -f "$SIF" ] || { echo "missing image $SIF; pull python:3.11-bookworm first"; exit 1; }
[ -e "$VENV" ] && { echo "refusing to reuse $VENV"; exit 1; }
mkdir -p "$(dirname "$VENV")"
singularity exec "$SIF" bash -s "$VENV" <<'INNER'
set -euo pipefail
VENV=$1
python -m venv "$VENV"; source "$VENV/bin/activate"
pip install --no-cache-dir -q "torch==2.11.0" "torchvision==0.26.0" --index-url https://download.pytorch.org/whl/cu128
pip install --no-cache-dir -q "transformers>=5.15.0" accelerate bitsandbytes \
    nibabel==5.4.2 numpy==2.4.6 pillow "huggingface_hub[cli]"
python -c "import torch, transformers, nibabel, numpy, PIL; print('torch', torch.__version__, 'transformers', transformers.__version__)"
pip freeze > "$VENV/freeze.txt"
INNER
