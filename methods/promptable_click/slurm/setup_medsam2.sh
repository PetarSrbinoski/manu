#!/bin/bash
# One-time MedSAM2 setup on the login node (no GPU, no queue): pinned code in ~/envs/MedSAM2, its extra packages in
# the existing ~/envs/fm, and the public weights in ~/hf. Packages already in ~/envs/fm keep their exact versions,
# because the MedGemma judge uses the same environment. Safe to run again.
#   bash methods/promptable_click/slurm/setup_medsam2.sh
set -euo pipefail
SIF="${SIF:-$HOME/containers/python311.sif}"
VENV="${VENV:-$HOME/envs/fm}"
HF_CACHE="${HF_CACHE:-$HOME/hf}"
MEDSAM2_REPO="${MEDSAM2_REPO:-$HOME/envs/MedSAM2}"
COMMIT=332f30d420f1d1b08e2a79b3ae6a602458808383      # as in backends.py
[ -f "$VENV/freeze.txt" ] || { echo "no finished environment at $VENV (methods/medgemma_filter/slurm/setup_env.sh)"; exit 1; }
[ -d "$MEDSAM2_REPO/.git" ] || git clone -q https://github.com/bowang-lab/MedSAM2.git "$MEDSAM2_REPO"
[ "$(git -C "$MEDSAM2_REPO" rev-parse HEAD)" = "$COMMIT" ] || git -C "$MEDSAM2_REPO" checkout -q "$COMMIT"
singularity exec "$SIF" bash -s "$VENV" "$HF_CACHE" "$MEDSAM2_REPO" <<'INNER'
set -euo pipefail
VENV=$1; export HF_HOME=$2 MEDSAM2_REPO=$3
source "$VENV/bin/activate"
pip install --no-cache-dir -q -c "$VENV/freeze.txt" --extra-index-url https://download.pytorch.org/whl/cu128 \
    "hydra-core>=1.3.2" "iopath>=0.1.10" "tqdm>=4.66.5" "SimpleITK>=2.4.0"
pip freeze > "$VENV/freeze-medsam2.txt"
if grep -vxFf "$VENV/freeze-medsam2.txt" "$VENV/freeze.txt"; then echo "existing packages changed (above)"; exit 1; fi
python - <<'PY'
import os, sys
sys.path.insert(0, os.environ['MEDSAM2_REPO'])
from huggingface_hub import hf_hub_download
print(hf_hub_download('wanglab/MedSAM2', 'MedSAM2_latest.pt'))
from sam2.build_sam import build_sam2, build_sam2_video_predictor_npz
from sam2.sam2_image_predictor import SAM2ImagePredictor
print('MedSAM2 import ok')
PY
echo "MEDSAM2_SETUP_OK $(date -Is)"
INNER
