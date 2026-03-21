#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT_DIR/.venv_sglang_srv}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel uv
python -m pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130
uv pip install --prerelease=allow "sglang" openai pillow

echo "Created SGLang env at $ENV_DIR"
