#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/runtime_common.sh"

MODEL_SELECTOR="${1:-thinking}"
PID_FILE="${PID_FILE:-$(pid_file_for vllm "$MODEL_SELECTOR")}"

if [[ ! -f "$PID_FILE" ]]; then
  echo "No vLLM pid file found for $MODEL_SELECTOR"
  exit 0
fi

PID="$(cat "$PID_FILE" || true)"
if [[ -n "${PID:-}" ]] && kill -0 "$PID" 2>/dev/null; then
  kill "$PID"
  echo "Stopped vLLM PID $PID"
fi
rm -f "$PID_FILE"

