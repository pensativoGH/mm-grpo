#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/runtime_common.sh"

MODEL_SELECTOR="${1:-thinking}"
MODEL_PATH="$(resolve_model_path "$MODEL_SELECTOR")"
MODEL_ID="$(resolve_model_id "$MODEL_SELECTOR")"
PORT="${PORT:-8020}"
HOST="${HOST:-127.0.0.1}"
MEM_FRACTION_STATIC="${MEM_FRACTION_STATIC:-0.20}"
CONTEXT_LENGTH="${CONTEXT_LENGTH:-8192}"
ENV_DIR="${ENV_DIR:-$ROOT_DIR/.venv_sglang_srv}"
PID_FILE="${PID_FILE:-$(pid_file_for sglang "$MODEL_SELECTOR")}"
LOG_FILE="${LOG_FILE:-$(log_file_for sglang "$MODEL_SELECTOR")}"
LIMIT_MM_DATA_PER_REQUEST="${LIMIT_MM_DATA_PER_REQUEST:-{\"image\":8}}"
if [[ -z "${REASONING_PARSER:-}" ]]; then
  if [[ "$MODEL_SELECTOR" == "thinking" || "$MODEL_ID" == *"Thinking" ]]; then
    REASONING_PARSER="qwen3-thinking"
  else
    REASONING_PARSER="qwen3"
  fi
fi
ATTN_BACKEND="${ATTN_BACKEND:-flashinfer}"

require_local_model_if_path "$MODEL_PATH"
warn_if_gpu_busy

if [[ ! -x "$ENV_DIR/bin/python" ]]; then
  echo "SGLang env is missing: $ENV_DIR" >&2
  echo "Run scripts/inference/create_sglang_env.sh first." >&2
  exit 1
fi

if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" || true)"
  if [[ -n "${OLD_PID:-}" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    echo "SGLang already running with PID $OLD_PID"
    echo "log: $LOG_FILE"
    exit 0
  fi
fi

source "$ENV_DIR/bin/activate"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
export SGLANG_USE_CUDA_IPC_TRANSPORT="${SGLANG_USE_CUDA_IPC_TRANSPORT:-1}"
export SGLANG_VLM_CACHE_SIZE_MB="${SGLANG_VLM_CACHE_SIZE_MB:-0}"
NV_CU13_LIB_DIR="$ENV_DIR/lib/python3.12/site-packages/nvidia/cu13/lib"
if [[ -d "$NV_CU13_LIB_DIR" ]]; then
  if [[ -f "$NV_CU13_LIB_DIR/libnvrtc.so.13" && ! -e "$NV_CU13_LIB_DIR/libnvrtc.so.12" ]]; then
    ln -sf "$NV_CU13_LIB_DIR/libnvrtc.so.13" "$NV_CU13_LIB_DIR/libnvrtc.so.12"
  fi
  export LD_LIBRARY_PATH="$NV_CU13_LIB_DIR:${LD_LIBRARY_PATH:-}"
fi

nohup python -m sglang.launch_server \
  --model-path "$MODEL_PATH" \
  --served-model-name "$MODEL_ID" \
  --host "$HOST" \
  --port "$PORT" \
  --trust-remote-code \
  --enable-multimodal \
  --context-length "$CONTEXT_LENGTH" \
  --mem-fraction-static "$MEM_FRACTION_STATIC" \
  --attention-backend "$ATTN_BACKEND" \
  --reasoning-parser "$REASONING_PARSER" \
  --limit-mm-data-per-request "$LIMIT_MM_DATA_PER_REQUEST" \
  >"$LOG_FILE" 2>&1 &

echo "$!" > "$PID_FILE"
sleep 2

if kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "Started SGLang for $MODEL_ID on $HOST:$PORT"
  echo "pid: $PID_FILE"
  echo "log: $LOG_FILE"
else
  echo "SGLang failed to start. Check $LOG_FILE" >&2
  exit 1
fi
