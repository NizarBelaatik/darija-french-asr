#!/usr/bin/env bash
# Creates the Python environments used by the pipeline.
#   bash setup_env.sh           .venv only (Whisper, evaluation, statistics)
#   bash setup_env.sh --qwen    .venv and .venv-qwen (Qwen3-ASR and MoulSot)
# Use another interpreter with:  PYTHON=/path/to/python3.10 bash setup_env.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3.10}"

command -v ffmpeg >/dev/null || echo "Warning: ffmpeg not found (needed to convert some recordings)"

make_env() {   # folder, requirements file
  [ -x "$ROOT/$1/bin/python" ] || "$PYTHON" -m venv "$ROOT/$1"
  "$ROOT/$1/bin/python" -m pip install --upgrade pip
  "$ROOT/$1/bin/python" -m pip install -r "$ROOT/$2"
  "$ROOT/$1/bin/python" -c "import torch; print('$1: torch', torch.__version__, '| CUDA', torch.cuda.is_available())"
}

make_env .venv requirements.txt
if [ "${1:-}" = "--qwen" ]; then make_env .venv-qwen requirements-qwen.txt; fi
