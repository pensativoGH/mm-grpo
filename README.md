# mm-grpo

Standalone GRPO base training code extracted from `robovqa-grpo-base`.

Included in this repository:

- `scripts/` for training, evaluation, and data-prep code
- `configs/` for checked-in experiment configs
- `requirements.txt` for Python dependencies

Excluded from version control:

- local secrets such as `.env`
- datasets and cached assets
- model weights and checkpoints
- run outputs, logs, smoke-test artifacts, and local runtime wrappers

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
- `robofail`
- `robofail_binary`
- `robofail_success`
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
