#!/usr/bin/env bash
set -euo pipefail

INFERENCE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$INFERENCE_DIR/../.." && pwd)"
RUN_DIR="${RUN_DIR:-$ROOT_DIR/runs/inference}"
mkdir -p "$RUN_DIR"

HF_CACHE_ROOT="${HF_HOME:-$HOME/.cache/huggingface}"
HF_HUB_ROOT="${HF_HUB_CACHE:-$HF_CACHE_ROOT/hub}"

DEFAULT_INSTRUCT_ID="Qwen/Qwen3-VL-8B-Instruct"
DEFAULT_THINKING_ID="Qwen/Qwen3-VL-8B-Thinking"

DEFAULT_INSTRUCT_SNAPSHOT="$HF_HUB_ROOT/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b"
DEFAULT_THINKING_SNAPSHOT="$HF_HUB_ROOT/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b"

resolve_model_id() {
  local selector="${1:-thinking}"
  case "$selector" in
    thinking)
      printf '%s\n' "$DEFAULT_THINKING_ID"
      ;;
    instruct)
      printf '%s\n' "$DEFAULT_INSTRUCT_ID"
      ;;
    Qwen/*)
      printf '%s\n' "$selector"
      ;;
    *)
      printf '%s\n' "$selector"
      ;;
  esac
}

resolve_model_path() {
  local selector="${1:-thinking}"
  case "$selector" in
    thinking)
      printf '%s\n' "$DEFAULT_THINKING_SNAPSHOT"
      ;;
    instruct)
      printf '%s\n' "$DEFAULT_INSTRUCT_SNAPSHOT"
      ;;
    /*)
      printf '%s\n' "$selector"
      ;;
    Qwen/*)
      printf '%s\n' "$selector"
      ;;
    *)
      printf '%s\n' "$selector"
      ;;
  esac
}

require_local_model_if_path() {
  local model_path="$1"
  if [[ "$model_path" == /* ]] && [[ ! -d "$model_path" ]]; then
    echo "Missing local model directory: $model_path" >&2
    exit 1
  fi
}

pid_file_for() {
  local runtime="$1"
  local selector="$2"
  printf '%s/%s_%s.pid\n' "$RUN_DIR" "$runtime" "$selector"
}

log_file_for() {
  local runtime="$1"
  local selector="$2"
  printf '%s/%s_%s.log\n' "$RUN_DIR" "$runtime" "$selector"
}

warn_if_gpu_busy() {
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  local used
  local total
  used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  total="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 || true)"
  if [[ -n "${used:-}" && -n "${total:-}" && "$used" =~ ^[0-9]+$ && "$total" =~ ^[0-9]+$ ]]; then
    local pct=$(( used * 100 / total ))
    if (( pct >= 70 )); then
      echo "GPU memory is already ${pct}% allocated (${used} MiB / ${total} MiB)." >&2
      echo "The current machine is under load; use smaller memory fractions or stop the active job first." >&2
    fi
  fi
}
