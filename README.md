# mm-grpo

Standalone GRPO base training code extracted from `robovqa-grpo-base`.

Included in this repository:

- `scripts/` for training, evaluation, and data-prep code
- `scripts/inference/` for local `vLLM`, `SGLang`, and `TensorRT-LLM` runtime wrappers
- `configs/` for checked-in experiment configs
- `requirements.txt` for Python dependencies

Excluded from version control:

- local secrets such as `.env`
- datasets and cached assets
- model weights and checkpoints
- run outputs, logs, and smoke-test artifacts
