#!/bin/bash
# One-time setup for the MedGemma judge, on the login node (no GPU, no queue): the ~/envs/fm environment and the
# pinned MedGemma weights in ~/hf. Needs ~/.hf_token (chmod 600) from an account that accepted the model's terms.
# Safe to run again: a finished environment is kept and a broken download continues.
#   bash methods/medgemma_filter/slurm/setup_env.sh
set -euo pipefail
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV:-$HOME/envs/fm}"
HF_CACHE="${HF_CACHE:-$HOME/hf}"
export MODEL="${MODEL:-google/medgemma-1.5-4b-it}"
export REVISION="${REVISION:-91850547d9f0b2fdd21aa7c5f4f3d1a8a52c243b}"
[ -s "$HOME/.hf_token" ] || { echo "no token in ~/.hf_token"; exit 1; }
if [ -e "$VENV" ] && [ ! -f "$VENV/freeze.txt" ]; then echo "unfinished environment at $VENV; look at it first"; exit 1; fi
mkdir -p "$(dirname "$VENV")" "$HF_CACHE"
singularity exec "$SIF" bash -s "$VENV" "$HF_CACHE" <<'INNER'
set -euo pipefail
VENV=$1; export HF_HOME=$2
if [ ! -f "$VENV/freeze.txt" ]; then
  echo "== environment $(date -Is)"
  python -m venv "$VENV"; source "$VENV/bin/activate"
  pip install --no-cache-dir -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install --no-cache-dir -q "transformers>=5.0" accelerate pillow nibabel==5.4.2 numpy==2.4.6 scipy==1.17.1 pandas \
      connected-components-3d==4.1.1
  python -c "import torch, transformers, accelerate, cc3d, nibabel, pandas, PIL; print('torch', torch.__version__, 'transformers', transformers.__version__)"
  pip freeze > "$VENV/freeze.txt"
fi
source "$VENV/bin/activate"
echo "== weights $(date -Is)"
python - <<'PY'      # the token is read from the file, so it never appears in a command line or log
import os
from pathlib import Path
from huggingface_hub import snapshot_download
print(snapshot_download(os.environ['MODEL'], revision=os.environ['REVISION'], max_workers=4,
                        token=(Path.home() / '.hf_token').read_text().strip()))
PY
echo "SETUP_OK $(date -Is)"
INNER
