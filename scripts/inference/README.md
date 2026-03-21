# Inference runtimes

This folder provides repo-local wrappers for three separate runtime environments on this machine:

- `vLLM`: uses the existing sibling env at `/home/pensativo/code/MME-Benchmark/roboqa_grpo_tool_use/.venv_vllm_srv`
- `SGLang`: uses a new repo-local env at `.venv_sglang_srv`
- `TensorRT-LLM`: uses a new repo-local env at `.venv_trtllm`

Model selectors:

- `thinking` -> `Qwen/Qwen3-VL-8B-Thinking`
- `instruct` -> `Qwen/Qwen3-VL-8B-Instruct`

Cached local snapshots currently resolved by `runtime_common.sh`:

- `Qwen/Qwen3-VL-8B-Instruct` -> `/home/pensativo/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Instruct/snapshots/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b`
- `Qwen/Qwen3-VL-8B-Thinking` -> `/home/pensativo/.cache/huggingface/hub/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b`

## vLLM

Start:

```bash
bash scripts/inference/start_vllm_server.sh thinking
PORT=8011 bash scripts/inference/start_vllm_server.sh instruct
```

Stop:

```bash
bash scripts/inference/stop_vllm_server.sh thinking
bash scripts/inference/stop_vllm_server.sh instruct
```

Smoke test:

```bash
python3 scripts/inference/smoke_openai_mm.py \
  --base-url http://127.0.0.1:8010/v1 \
  --model Qwen/Qwen3-VL-8B-Thinking
```

## SGLang

Create env:

```bash
bash scripts/inference/create_sglang_env.sh
```

Start:

```bash
bash scripts/inference/start_sglang_server.sh thinking
PORT=8021 bash scripts/inference/start_sglang_server.sh instruct
```

Stop:

```bash
bash scripts/inference/stop_sglang_server.sh thinking
bash scripts/inference/stop_sglang_server.sh instruct
```

Smoke test:

```bash
python3 scripts/inference/smoke_openai_mm.py \
  --base-url http://127.0.0.1:8020/v1 \
  --model Qwen/Qwen3-VL-8B-Thinking
```

## TensorRT-LLM

Create env:

```bash
bash scripts/inference/create_trtllm_env.sh
```

Current upstream limitation:

- The current TensorRT-LLM DGX Spark release notes validate DGX Spark for text `Qwen3-*` models and for `Phi-4-multimodal-instruct`, but not for `Qwen3-VL`.
- The current support matrix documents `Qwen2-VL` and `Qwen2.5-VL`, but does not document `Qwen3-VL`.
- This host also does not currently have an MPI runtime (`libmpi.so`), which TensorRT-LLM needs even for CLI import.

The wrapper therefore exits with a hard error for `Qwen3-VL-8B-Instruct` and `Qwen3-VL-8B-Thinking` instead of starting an unsupported server.
