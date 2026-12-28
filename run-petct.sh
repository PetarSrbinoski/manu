#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    echo "Usage: bash $0 DATA_ROOT PATIENT/EXAM WORK_DIR" >&2
    exit 2
fi

data="$(realpath -e -- "$1")"
exam="$2"
work="$(realpath -m -- "$3")"
env_dir="$(realpath -m -- "${MANU_ENV_DIR:-$HOME/venvs/manu-petct}")"
cache="$(realpath -m -- "${MANU_MODEL_CACHE:-$HOME/model-cache/manu-petct}")"
cd "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! "$exam" =~ ^[^/\\]+/[^/\\]+$ || "/$exam/" == */../* || "/$exam/" == */./* ]]; then
    echo "Expected a patient/exam identifier: $exam" >&2
    exit 2
fi
if [[ ! -f "$data/$exam/SUV.nii.gz" || ! -f "$data/$exam/CTres.nii.gz" ]]; then
    echo "Expected SUV.nii.gz and CTres.nii.gz under $data/$exam" >&2
    exit 2
fi
if [[ "$work/" == "$data/"* || "$data/" == "$work/"* ]]; then
    echo "Keep the work directory separate from the data root" >&2
    exit 2
fi

lock=methods/medgemma_sam3/requirements.lock
if [[ ! -x "$env_dir/bin/python" ]] || ! cmp -s "$lock" "$env_dir/manu-petct.lock"; then
    bash methods/medgemma_sam3/setup.sh "$env_dir"
    cp -- "$lock" "$env_dir/manu-petct.lock"
fi

python="$env_dir/bin/python"
run=("$python" -m methods.medgemma_sam3.run)
"$python" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else "CUDA is unavailable; check the GPU driver and PyTorch wheel")'

for model in medgemma sam3; do
    if ! "${run[@]}" download --local-only --model "$model" --cache-dir "$cache" >/dev/null 2>&1; then
        if ! "$python" -c 'from huggingface_hub import get_token; raise SystemExit(not get_token())'; then
            echo "Sign in with a Hugging Face token that can read both gated models."
            "$env_dir/bin/hf" auth login
        fi
        "${run[@]}" download --model "$model" --cache-dir "$cache"
    fi
done

export HF_HUB_OFFLINE=1
for model in medgemma sam3; do
    "${run[@]}" smoke --model "$model" --cache-dir "$cache"
done

args=(--data-root "$data" --work-dir "$work" --cache-dir "$cache" --case "$exam")
"${run[@]}" localize "${args[@]}"
"${run[@]}" segment "${args[@]}"
echo "Mask: $work/segment/$exam/SEG_pred.nii.gz"
