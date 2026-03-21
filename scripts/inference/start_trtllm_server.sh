#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/runtime_common.sh"

MODEL_SELECTOR="${1:-thinking}"
MODEL_ID="$(resolve_model_id "$MODEL_SELECTOR")"
ENV_DIR="${ENV_DIR:-$ROOT_DIR/.venv_trtllm}"

if [[ -x "$ENV_DIR/bin/python" ]]; then
  PY_LIBDIR="$("$ENV_DIR/bin/python" - <<'PY'
import sysconfig
print(sysconfig.get_config_var("LIBDIR") or "")
PY
)"
  if [[ -n "${PY_LIBDIR:-}" ]]; then
    export LD_LIBRARY_PATH="$PY_LIBDIR:${LD_LIBRARY_PATH:-}"
  fi
fi
export LD_LIBRARY_PATH="$ENV_DIR/lib:/usr/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"

if ! find /usr/lib /usr/lib/aarch64-linux-gnu -maxdepth 4 \( -name 'libmpi.so' -o -name 'libmpi.so.12' -o -name 'libmpi.so.40' \) | grep -q .; then
  echo "TensorRT-LLM also needs an MPI runtime on this machine, but no libmpi.so was found." >&2
  echo "Install OpenMPI or run TensorRT-LLM inside an NVIDIA container that already includes the MPI runtime." >&2
fi

case "$MODEL_ID" in
  Qwen/Qwen3-VL-8B-*)
    echo "TensorRT-LLM does not currently document Qwen3-VL support on DGX Spark / GB10." >&2
    echo "Current TensorRT-LLM docs validate DGX Spark for text Qwen3 and for Phi-4 multimodal, but not Qwen3-VL." >&2
    echo "Use vLLM or SGLang for Qwen3-VL-8B-Instruct and Qwen3-VL-8B-Thinking on this machine." >&2
    exit 2
    ;;
esac

echo "No TensorRT-LLM launch path has been defined for model selector: $MODEL_SELECTOR" >&2
exit 2
