#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ENV_DIR="${ENV_DIR:-$ROOT_DIR/.venv_trtllm}"

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

python3 -m venv "$ENV_DIR"
source "$ENV_DIR/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install --pre torch torchvision --index-url https://download.pytorch.org/whl/nightly/cu130
python -m pip install tensorrt_llm openai pillow
python -m pip install --upgrade --force-reinstall torch==2.9.1 torchvision --index-url https://download.pytorch.org/whl/cu130

echo "Created TensorRT-LLM env at $ENV_DIR"
