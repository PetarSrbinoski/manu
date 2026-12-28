#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo "Usage: bash $0 /path/to/new-venv" >&2
    exit 2
fi

requirements="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/requirements.lock"
python3.12 -c 'import platform, sys; sys.exit(0 if sys.platform == "linux" and platform.machine() in ("x86_64", "aarch64") else "Use Linux x86_64 or aarch64 with Python 3.12")'
python3.12 -m venv "$1"
"$1/bin/python" -m pip install --only-binary=:all: -r "$requirements"
"$1/bin/python" -m pip check
"$1/bin/python" -c 'import accelerate, cc3d, nibabel, scipy, torchvision; from transformers import AutoModelForMultimodalLM, AutoProcessor, Sam3TrackerModel, Sam3TrackerProcessor; print("Model and analysis imports OK")'
