#!/usr/bin/env bash
set -euo pipefail
ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
cd "$ROOT_DIR"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
PYTHON_BIN="${FEYMAN_PYTHON:-${FEYMAN_ENGINE_APP:-}/env/bin/python}"
if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Set FEYMAN_PYTHON to Feyman Engine's Python environment." >&2
  exit 2
fi
exec "$PYTHON_BIN" server.py
