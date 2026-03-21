# mm-grpo

Multimodal GRPO for video datasets.

- Single-GPU RL using GRPO
- Compatible with vLLM-based inference workflows on DGX Spark

Benchmark snapshots from this codebase:

- RoboVQA, Qwen3-VL-8B-Thinking baseline: 87%
- RoboVQA, Qwen3-VL-8B-Thinking + GRPO: 93%
- BridgeV2 baseline: 31%
- BridgeV2 + GRPO: 46%

Included in this repository:

- `scripts/` for training, evaluation, and data-prep code
- `scripts/inference/` for repo-local `vLLM` serving and benchmarking helpers
- `configs/` for checked-in experiment configs
- `requirements.txt` for Python dependencies
- `requirements-vllm-spark.txt` for the optional DGX Spark `vLLM` runtime env

The checked-in examples default to `Qwen/Qwen3-VL-8B-Thinking`, but the training and evaluation code is not specific to Qwen3-VL 8B. It can be used with other compatible Hugging Face multimodal chat models that work with `AutoModelForImageTextToText`, `AutoProcessor`, and the same letter-based multiple-choice prompting/parsing path.

This repository includes:

- multimodal video inputs with explicit frame extraction
- Qwen3-VL-specific generation and chat-template handling
- custom parser and reward shaping for letter-based answers
- custom KL computation and LoRA adapter enable/disable flow
- exact control over rollout batching, trace saving, and eval behavior

## Running BridgeV2

BridgeV2 is the main built-in example in this repo.

Dataset references:

- BridgeData: https://rail-berkeley.github.io/bridgedata/
- Cosmos-Reason1 RL Dataset: https://huggingface.co/datasets/nvidia/Cosmos-Reason1-RL-Dataset

### Train on BridgeV2

Example:

```bash
python scripts/train_grpo_base.py \
  --config configs/bridgev2_grpo_base_mt1024.json \
  --train-jsonl data/bridgev2_train_228.jsonl \
  --val-jsonl data/bridgev2_val_12.jsonl \
  --output-dir runs/bridgev2_run
```

### Evaluate a BridgeV2 checkpoint

Example:

```bash
python scripts/eval_local_checkpoint.py \
  --base-model Qwen/Qwen3-VL-8B-Thinking \
  --adapter-dir runs/bridgev2_run/adapter_epoch4 \
  --jsonl runs/bridgev2_inputs_20260314/bridgev2_benchmark_100.jsonl \
  --prompt-style bridgev2_action_prediction \
  --enable-thinking \
  --max-new-tokens 1024 \
  --out-dir runs/bridgev2_eval
```


## Running RoboVQA

RoboVQA is also supported as a built-in dataset/task setup.

### Train on RoboVQA

Example:

```bash
python scripts/train_grpo_base.py   --config configs/robovqa_grpo_base.json   --train-jsonl /path/to/robovqa_train.jsonl   --val-jsonl /path/to/robovqa_val.jsonl   --output-dir runs/robovqa_run
```

### Evaluate a RoboVQA checkpoint

Example:

```bash
python scripts/eval_local_checkpoint.py   --base-model Qwen/Qwen3-VL-8B-Thinking   --adapter-dir runs/robovqa_run/adapter_epoch4   --jsonl /path/to/robovqa_test.jsonl   --prompt-style robovqa_06a   --enable-thinking   --max-new-tokens 64   --out-dir runs/robovqa_eval
```

## Running a custom dataset

This codebase is generic for video multiple-choice datasets that follow the same JSONL schema used by BridgeV2 and RoboVQA.

### Expected JSONL schema

Each line in `train.jsonl`, `val.jsonl`, or `test.jsonl` should look like:

```json
{
  "id": "sample-0001",
  "video_path": "/absolute/or/remappable/path/to/video.mp4",
  "question_text": "Given what the robot has done so far, what is the most plausible next immediate action?",
  "answer_letter": "B",
  "meta": {
    "index2ans": {
      "A": "move left",
      "B": "move forward",
      "C": "open gripper",
      "D": "close gripper"
    }
  }
}
```

Required fields:

- `id`: unique sample id
- `video_path`: path to the source video
- `question_text`: the question shown to the model
- `answer_letter`: the correct option letter
- `meta.index2ans`: mapping from option letter to option text

### Path handling

There are two supported ways to point the code at your videos:

- Put a valid absolute path in `video_path`
- Or pass `--video-root` and let the loader remap `video_path`

If `video_path` is already an existing absolute path, it is used directly. Otherwise the loader tries to rebuild the path under `--video-root`.

### Prompt styles

The built-in prompt styles are:

- `bridgev2_action_prediction`
- default fallback: `robovqa_06a`

For a new dataset, choose the closest existing prompt style. If your task is still multiple-choice video QA with answer letters, you usually do not need code changes.

### Train

Example:

```bash
python scripts/train_grpo_base.py \
  --config configs/bridgev2_grpo_base_mt1024.json \
  --train-jsonl /path/to/train.jsonl \
  --val-jsonl /path/to/val.jsonl \
  --video-root /optional/video/root \
  --output-dir runs/my_custom_run
```

Notes:

- `--video-root` is optional
- training requires CUDA
- the checked-in configs are examples; copy one and adjust it for your dataset

### Evaluate a local checkpoint

Example:

```bash
python scripts/eval_local_checkpoint.py \
  --base-model Qwen/Qwen3-VL-8B-Thinking \
  --adapter-dir runs/my_custom_run/adapter_epoch4 \
  --jsonl /path/to/test.jsonl \
  --video-root /optional/video/root \
  --prompt-style bridgev2_action_prediction \
  --enable-thinking \
  --max-new-tokens 1024 \
  --out-dir runs/my_custom_eval
```

This writes:

- `preds.jsonl`
- `metrics.json`

### When code changes are needed

You will likely need code changes only if:

- your dataset is not multiple-choice
- answers are not expressed as option letters
- options are not stored in `meta.index2ans`
- you need a different prompt format or parsing rule

If that happens, the main places to update are:

- [scripts/data.py](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/data.py)
- [scripts/parsing.py](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/parsing.py)

## vLLM on DGX Spark

This repo includes repo-local `vLLM` helpers under [scripts/inference/README.md](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/README.md).

Included files:

- [create_vllm_env.sh](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/create_vllm_env.sh): create the local `vLLM` environment for DGX Spark
- [start_vllm_server.sh](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/start_vllm_server.sh): launch an OpenAI-compatible `vLLM` server for `Qwen3-VL`
- [stop_vllm_server.sh](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/stop_vllm_server.sh): stop the detached server
- [smoke_openai_mm.py](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/smoke_openai_mm.py): quick multimodal API smoke test
- [benchmark_openai_mm.py](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/benchmark_openai_mm.py): benchmark RoboVQA or BridgeV2 over the OpenAI-compatible API
- [runtime_common.sh](/home/pensativo/code/MME-Benchmark/robovqa-grpo-base-main/scripts/inference/runtime_common.sh): shared runtime settings and model/path helpers

Typical setup:

```bash
bash scripts/inference/create_vllm_env.sh
bash scripts/inference/start_vllm_server.sh thinking
curl -sS http://127.0.0.1:8010/v1/models
```

Benchmark-style OpenAI-compatible evaluation:

```bash
python3 scripts/inference/benchmark_openai_mm.py \
  --base-url http://127.0.0.1:8010/v1 \
  --model Qwen/Qwen3-VL-8B-Thinking \
  --jsonl runs/bridgev2_inputs_20260314/bridgev2_benchmark_100.jsonl \
  --prompt-style bridgev2_action_prediction \
  --fps 4 \
  --max-frames 16 \
  --max-tokens 1024 \
  --out runs/inference/benchmark_vllm.json
```
