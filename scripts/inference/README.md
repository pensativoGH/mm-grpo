# vLLM Inference

This folder adds repo-local `vLLM` helpers for DGX Spark-style serving and OpenAI-compatible multimodal benchmarking.

Files:

- `create_vllm_env.sh`: create a local `.venv_vllm_srv` using `requirements-vllm-spark.txt`
- `start_vllm_server.sh`: launch `vLLM` for `Qwen/Qwen3-VL-8B-Instruct` or `Qwen/Qwen3-VL-8B-Thinking`
- `stop_vllm_server.sh`: stop the detached `vLLM` server
- `benchmark_openai_mm.py`: benchmark real RoboVQA/BridgeV2 examples over the OpenAI-compatible API while saving `reasoning_text` separately from the final answer

## Create the env

```bash
bash scripts/inference/create_vllm_env.sh
```

Defaults:

- env path: `.venv_vllm_srv`
- Python: `python3.12`

## Start the server

```bash
bash scripts/inference/start_vllm_server.sh thinking
PORT=8011 bash scripts/inference/start_vllm_server.sh instruct
```

Defaults tuned for this repo's DGX Spark runs:

- `GPU_UTIL=0.75`
- `MAX_MODEL_LEN=8192`
- `LIMIT_MM_PER_PROMPT={"image":16}`

## Stop the server

```bash
bash scripts/inference/stop_vllm_server.sh thinking
bash scripts/inference/stop_vllm_server.sh instruct
```

## Quick check

```bash
curl -sS http://127.0.0.1:8010/v1/models
```

## Benchmark

```bash
python3 scripts/inference/benchmark_openai_mm.py \
  --base-url http://127.0.0.1:8010/v1 \
  --model Qwen/Qwen3-VL-8B-Thinking \
  --jsonl runs/bridgev2_inputs_20260314/bridgev2_benchmark_100.jsonl \
  --prompt-style bridgev2_action_prediction \
  --fps 4 \
  --max-frames 16 \
  --max-tokens 1024 \
  --out runs/inference/benchmark_vllm_bridgev2.json
```

This harness preserves:

- `reasoning_text`: streamed reasoning channel content
- `final_text`: final assistant answer text

Only `final_text` is parsed for benchmark accuracy.
