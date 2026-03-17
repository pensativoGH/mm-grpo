#!/usr/bin/env python3
"""GRPO training for RoboVQA with base 06a prompt (no skills, no tool use).

Based on skillRL/src/skillrl/train_grpo_reason1.py patterns with:
- Cosine LR scheduler with warmup
- Epoch-based loop with per-epoch shuffling
- Adapter disable/enable for KL (single model, saves VRAM)
- FPS-based frame extraction (individual images, not native video)
- Per-sample generation loop for Qwen3-VL robustness

Usage:
    python scripts/train_grpo_base.py \
        --config configs/default.json \
        --train-jsonl data/train_239.jsonl \
        --val-jsonl data/val_13.jsonl \
        --output-dir runs/run1
"""
from __future__ import annotations

import argparse
import inspect
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from accelerate import Accelerator
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
    get_scheduler,
)

from data import RoboVQAExample, build_messages, load_robovqa_examples
from frame_cache import load_frames
from parsing import (
    ParsedOutput,
    maybe_enable_thinking_kwargs,
    parse_model_output,
    weighted_qa_reward,
)


# ---------------------------------------------------------------------------
# Model loading (from train_grpo_reason1.py)
# ---------------------------------------------------------------------------

def _torch_dtype(name: str) -> torch.dtype:
    n = (name or "").lower()
    if n == "bf16":
        return torch.bfloat16
    if n == "fp16":
        return torch.float16
    return torch.float32


def _model_from_pretrained(name_or_path: str, *, trust_remote_code: bool, dtype: torch.dtype):
    sig = inspect.signature(AutoModelForImageTextToText.from_pretrained).parameters
    kwargs = {"trust_remote_code": trust_remote_code}
    if "dtype" in sig:
        kwargs["dtype"] = dtype
    else:
        kwargs["torch_dtype"] = dtype
    model = AutoModelForImageTextToText.from_pretrained(name_or_path, **kwargs)
    model = model.to("cuda")
    return model


# ---------------------------------------------------------------------------
# LoRA setup (from lora.py)
# ---------------------------------------------------------------------------

def _infer_target_modules(model: Any) -> list[str]:
    candidates = [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
        "Wqkv", "wo", "w1", "w2", "w3",
        "c_attn", "c_proj", "fc1", "fc2",
    ]
    counts: dict[str, int] = {c: 0 for c in candidates}
    for name, module in model.named_modules():
        if not isinstance(module, torch.nn.Linear):
            continue
        last = name.split(".")[-1]
        if last in counts:
            counts[last] += 1
    return [k for k, v in counts.items() if v > 0]


def apply_lora(
    model: Any, *, r: int = 16, alpha: int = 32, dropout: float = 0.05,
    target_modules: list[str] | None = None,
) -> Any:
    if target_modules is None:
        target_modules = _infer_target_modules(model)
    if not target_modules:
        raise ValueError("Could not infer LoRA target_modules. Pass --target-modules explicitly.")
    cfg = LoraConfig(
        r=int(r), lora_alpha=int(alpha), lora_dropout=float(dropout),
        bias="none", task_type="CAUSAL_LM", target_modules=target_modules,
    )
    return get_peft_model(model, cfg)


# ---------------------------------------------------------------------------
# Chat template
# ---------------------------------------------------------------------------

def _chat_text(
    tokenizer: Any, messages: list[dict[str, Any]], *,
    add_generation_prompt: bool, enable_thinking: bool,
) -> str:
    kwargs = {}
    if enable_thinking:
        kwargs.update(maybe_enable_thinking_kwargs(tokenizer))
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs,
    )


def _iter_model_wrappers(model: Any) -> list[Any]:
    """Return likely wrapper/base objects to toggle generation-related settings."""
    objs: list[Any] = []
    seen: set[int] = set()

    def add(x: Any) -> None:
        if x is None:
            return
        xid = id(x)
        if xid in seen:
            return
        seen.add(xid)
        objs.append(x)

    add(model)
    add(getattr(model, "module", None))
    add(getattr(model, "base_model", None))
    mod = getattr(model, "module", None)
    add(getattr(mod, "base_model", None) if mod is not None else None)
    return objs


def _disable_gc_for_generation(model: Any) -> list[Any]:
    """Disable gradient checkpointing on wrapped/base modules that currently have it enabled."""
    toggled: list[Any] = []
    for obj in _iter_model_wrappers(model):
        if not bool(getattr(obj, "is_gradient_checkpointing", False)):
            continue
        if hasattr(obj, "gradient_checkpointing_disable"):
            obj.gradient_checkpointing_disable()
            toggled.append(obj)
    return toggled


def _restore_gc_after_generation(toggled: list[Any]) -> None:
    for obj in toggled:
        if hasattr(obj, "gradient_checkpointing_enable"):
            obj.gradient_checkpointing_enable()


def _save_checkpoint_state(
    ckpt_dir: Path,
    *,
    optimizer: Any,
    scheduler: Any,
    step: int,
    epoch: int,
    reward_hist: list[float],
    step_times: list[float],
    cfg: dict[str, Any],
) -> None:
    state = {
        "step": int(step),
        "epoch": int(epoch),
        "reward_hist": list(reward_hist),
        "step_times": list(step_times[-200:]),
        "epoch_rng_state": random.getstate(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "python_random_state": random.getstate(),
        "torch_random_state": torch.random.get_rng_state(),
        "torch_cuda_random_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "config_snapshot": dict(cfg),
    }
    torch.save(state, ckpt_dir / "trainer_state.pt")


def _load_checkpoint_state(ckpt_dir: Path) -> dict[str, Any]:
    state_path = ckpt_dir / "trainer_state.pt"
    if not state_path.exists():
        raise FileNotFoundError(f"trainer state not found: {state_path}")
    return torch.load(state_path, map_location="cpu")


# ---------------------------------------------------------------------------
# Log-prob computation
# ---------------------------------------------------------------------------

def generated_token_logps(
    model: Any,
    *,
    processor: Any,
    prefix_text: str,
    full_text: str,
    images: list[Image.Image],
) -> tuple[torch.Tensor, torch.Tensor]:
    boundary_inputs = processor(
        text=[prefix_text], images=images, return_tensors="pt",
        padding=True, truncation=False,
    )
    full_inputs = processor(
        text=[full_text], images=images, return_tensors="pt",
        padding=True, truncation=False,
    )

    device = next(model.parameters()).device
    boundary_inputs = {k: v.to(device) for k, v in boundary_inputs.items()}
    full_inputs = {k: v.to(device) for k, v in full_inputs.items()}
    boundary_len = int(boundary_inputs["input_ids"].shape[1])

    input_ids = full_inputs["input_ids"]
    attention_mask = full_inputs.get("attention_mask")
    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids, device=device)

    # Log-prob forward pass is a training path; disable cache explicitly to avoid GC/cache conflict.
    out = model(**full_inputs, use_cache=False)
    logits = out.logits  # [1, L, V]
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    shift_mask = attention_mask[:, 1:]

    logp = torch.log_softmax(shift_logits, dim=-1).gather(
        -1, shift_labels.unsqueeze(-1),
    ).squeeze(-1)
    logp = logp * shift_mask

    start = max(0, boundary_len - 1)
    if start >= logp.shape[1]:
        empty = torch.zeros((1, 0), device=device, dtype=logp.dtype)
        return empty, empty
    return logp[:, start:], shift_mask[:, start:].to(logp.dtype)


def logp_from_generated_ids(
    model: Any,
    *,
    processor: Any,
    prefix_text: str,
    full_text: str,
    images: list[Image.Image],
) -> torch.Tensor:
    """Compute sum log-prob over completion tokens (after prefix_text boundary)."""
    token_logp, token_mask = generated_token_logps(
        model,
        processor=processor,
        prefix_text=prefix_text,
        full_text=full_text,
        images=images,
    )
    if token_logp.numel() == 0:
        return torch.zeros((), device=next(model.parameters()).device, dtype=torch.float32)
    return (token_logp * token_mask).sum()


def completion_token_count(tokenizer: Any, text: str) -> int:
    txt = str(text or "")
    if not txt:
        return 0
    return int(len(tokenizer.encode(txt, add_special_tokens=False)))


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------

@torch.no_grad()
def generate_rollouts(
    model: Any, *, tokenizer: Any, processor: Any,
    messages: list[dict[str, Any]], frames: list[Image.Image],
    n_rollouts: int, max_new_tokens: int,
    min_new_tokens: int,
    temperature: float, top_p: float, top_k: int,
    rollout_batch_size: int,
    enable_thinking: bool,
) -> list[str]:
    """Generate n_rollouts completions for a single prompt, sequentially."""
    prefix = _chat_text(tokenizer, messages, add_generation_prompt=True, enable_thinking=enable_thinking)
    inputs = processor(
        text=[prefix], images=frames, return_tensors="pt", padding=True,
    )
    device = next(model.parameters()).device
    if device.type != "cuda":
        raise RuntimeError(f"Generation on {device}, expected CUDA. Aborting.")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    prompt_len = int(inputs["input_ids"].shape[1])

    # Keep KV-cache enabled during generation by disabling checkpointing only for this block.
    toggled_gc = _disable_gc_for_generation(model)
    try:
        results = []
        remaining = int(n_rollouts)
        batch_size = max(1, int(rollout_batch_size))
        while remaining > 0:
            bsz = min(batch_size, remaining)
            batched_inputs = {
                k: v.repeat((bsz,) + (1,) * (v.dim() - 1))
                for k, v in inputs.items()
            }
            do_sample = float(temperature) > 0.0
            out = model.generate(
                **batched_inputs,
                max_new_tokens=int(max_new_tokens),
                min_new_tokens=int(min_new_tokens),
                do_sample=do_sample,
                return_dict_in_generate=True,
                output_scores=False,
                use_cache=True,
                **(
                    {
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "top_k": int(top_k),
                    }
                    if do_sample
                    else {}
                ),
            )
            gen = out.sequences[:, prompt_len:]
            decoded = tokenizer.batch_decode(gen, skip_special_tokens=True)
            results.extend(decoded)
            remaining -= bsz
    finally:
        _restore_gc_after_generation(toggled_gc)
    return results


# ---------------------------------------------------------------------------
# Eval
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_examples(
    examples: list[RoboVQAExample], *,
    model: Any, tokenizer: Any, processor: Any,
    fps: int, max_frames: int, enable_thinking: bool,
    max_new_tokens: int, min_new_tokens: int, temperature: float, top_p: float, top_k: int,
    seed: int,
    prompt_style: str,
    frame_cache_root: str | None = None,
) -> dict[str, Any]:
    rng = random.Random(seed)
    xs = list(examples)
    rng.shuffle(xs)

    correct = 0
    parse_ok = 0
    rows: list[dict[str, Any]] = []

    for ex in xs:
        frames = load_frames(ex.video_path, fps=fps, max_frames=max_frames, cache_root=frame_cache_root)
        msgs = build_messages(ex.question_text, ex.options, len(frames), prompt_style=prompt_style)
        prefix = _chat_text(tokenizer, msgs, add_generation_prompt=True, enable_thinking=enable_thinking)

        inputs = processor(text=[prefix], images=frames, return_tensors="pt", padding=True)
        device = next(model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        toggled_gc = _disable_gc_for_generation(model)
        try:
            do_sample = float(temperature) > 0.0
            out = model.generate(
                **inputs, max_new_tokens=int(max_new_tokens),
                min_new_tokens=int(min_new_tokens),
                do_sample=do_sample,
                return_dict_in_generate=True, output_scores=False, use_cache=True,
                **(
                    {
                        "temperature": float(temperature),
                        "top_p": float(top_p),
                        "top_k": int(top_k),
                    }
                    if do_sample
                    else {}
                ),
            )
        finally:
            _restore_gc_after_generation(toggled_gc)
        gen = out.sequences[:, prompt_len:]
        raw = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]

        parsed = parse_model_output(raw)
        ok = bool(parsed.parse_ok and parsed.pred_answer is not None)
        parse_ok += int(ok)
        is_correct = bool(ok and parsed.pred_answer == ex.answer_letter)
        correct += int(is_correct)
        rows.append({
            "id": ex.id, "gt": ex.answer_letter, "pred": parsed.pred_answer,
            "correct": is_correct, "parse_ok": ok,
            "thinking_text": parsed.thinking_text, "final_text": parsed.final_text,
        })

    total = len(xs)
    return {
        "n": total,
        "accuracy": (correct / total) if total else 0.0,
        "parse_ok_rate": (parse_ok / total) if total else 0.0,
        "rows": rows,
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(description="GRPO training for RoboVQA with 06a base prompt.")
    ap.add_argument("--config", required=True, help="Path to JSON config file")
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--video-root", default=None, help="Override video root for path remapping")
    ap.add_argument("--init-adapter", default="", help="Optional LoRA adapter directory to continue training from as initialization.")
    ap.add_argument("--resume-from-checkpoint", default="", help="Checkpoint directory containing adapter files and trainer_state.pt.")
    ap.add_argument("--max-train-samples", type=int, default=0, help="Limit train set (for dry runs)")
    ap.add_argument("--max-val-samples", type=int, default=0, help="Limit val set (for dry runs)")
    ap.add_argument("--frame-cache-root", default="", help="Optional directory with pre-extracted frames keyed by video path and fps.")
    args = ap.parse_args()

    # Load config
    with open(args.config, encoding="utf-8") as f:
        cfg = json.load(f)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save merged config
    merged_cfg = {**cfg, **vars(args)}
    (out_dir / "config.json").write_text(json.dumps(merged_cfg, indent=2), encoding="utf-8")
    metrics_fp = out_dir / "metrics.jsonl"

    # Setup
    seed = int(cfg.get("seed", 42))
    rng = random.Random(seed)
    torch.manual_seed(seed)

    accelerator = Accelerator(gradient_accumulation_steps=1)  # We do manual grad accum

    def log_metric(obj: dict[str, Any]) -> None:
        if not accelerator.is_main_process:
            return
        with metrics_fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(obj) + "\n")

    # Load data
    train_ex = load_robovqa_examples(args.train_jsonl, video_root=args.video_root)
    val_ex = load_robovqa_examples(args.val_jsonl, video_root=args.video_root)
    if args.max_train_samples > 0:
        train_ex = train_ex[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_ex = val_ex[: args.max_val_samples]
    print(f"Data: {len(train_ex)} train, {len(val_ex)} val", flush=True)

    # --- GPU guard: abort early if no CUDA ---
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This script requires GPU. Aborting.")
    print(f"GPU: {torch.cuda.get_device_name(0)}, CUDA {torch.version.cuda}", flush=True)

    # Model config
    model_name = cfg["model"]
    dtype = _torch_dtype("bf16" if cfg.get("bf16", True) else "fp32")
    enable_thinking = bool(cfg.get("thinking_mode", True))
    fps = int(cfg.get("fps", 4))
    max_frames = int(cfg.get("max_frames", 32))
    grad_accum = int(cfg.get("grad_accum", 8))
    num_generations = int(cfg.get("num_generations", 16))
    rollout_batch_size = int(cfg.get("rollout_batch_size", 1))
    beta_kl = float(cfg.get("beta_kl", 0.01))
    max_completion_length = int(cfg.get("max_completion_length", 64))
    min_completion_length = int(cfg.get("min_new_tokens", 0))
    temperature = float(cfg.get("temperature", 0.6))
    top_p = float(cfg.get("top_p", 0.95))
    top_k = int(cfg.get("top_k", 20))
    lr = float(cfg.get("learning_rate", 1e-4))
    adv_clip = float(cfg.get("adv_clip", 0.0))
    warmup_ratio = float(cfg.get("warmup_ratio", 0.03))
    lr_scheduler_type = str(cfg.get("lr_scheduler_type", "cosine"))
    num_epochs = int(cfg.get("num_train_epochs", 4))
    print_every = int(cfg.get("print_every", 5))
    eval_n = int(cfg.get("eval_n", 13))
    checkpoint_every_steps = int(cfg.get("checkpoint_every_steps", 30))
    save_trace_every_steps = int(cfg.get("save_trace_every_steps", 0))
    prompt_style = str(cfg.get("prompt_style", "robovqa_06a"))
    reward_cfg = dict(cfg.get("reward", {}))
    frame_cache_root = str(args.frame_cache_root or "").strip() or None
    fail_fast_on_invalid_rollout = bool(cfg.get("fail_fast_on_invalid_rollout", False))

    # Derived schedule values
    steps_per_epoch = math.ceil(len(train_ex) / grad_accum)
    max_steps = steps_per_epoch * num_epochs
    warmup_steps = max(1, round(max_steps * warmup_ratio))

    print(f"Schedule: {steps_per_epoch} steps/epoch × {num_epochs} epochs = {max_steps} total steps", flush=True)
    print(f"Warmup: {warmup_steps} steps, LR scheduler: {lr_scheduler_type}", flush=True)
    if checkpoint_every_steps > 0:
        print(f"Checkpointing: every {checkpoint_every_steps} steps (+ epoch end)", flush=True)
    if frame_cache_root:
        print(f"Frame cache: {frame_cache_root}", flush=True)

    # Load model
    print(f"Loading model: {model_name}", flush=True)
    resume_ckpt = Path(str(args.resume_from_checkpoint or "").strip()) if str(args.resume_from_checkpoint or "").strip() else None
    if resume_ckpt is not None and not resume_ckpt.exists():
        raise FileNotFoundError(f"resume checkpoint not found: {resume_ckpt}")
    init_adapter = str(args.init_adapter or "").strip()
    if resume_ckpt is not None:
        init_adapter = str(resume_ckpt)
    if init_adapter and not Path(init_adapter).exists():
        raise FileNotFoundError(f"init adapter not found: {init_adapter}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)

    base_model = _model_from_pretrained(model_name, trust_remote_code=True, dtype=dtype)
    if cfg.get("gradient_checkpointing", True) and hasattr(base_model, "gradient_checkpointing_enable"):
        base_model.gradient_checkpointing_enable()

    # Apply LoRA / initialize from existing adapter
    if init_adapter:
        print(f"Loading init adapter: {init_adapter}", flush=True)
        policy = PeftModel.from_pretrained(base_model, init_adapter, is_trainable=True)
    else:
        policy = apply_lora(
            base_model,
            r=int(cfg.get("lora_r", 16)),
            alpha=int(cfg.get("lora_alpha", 32)),
            dropout=float(cfg.get("lora_dropout", 0.05)),
        )
    policy.train()
    if hasattr(policy, "enable_input_require_grads"):
        policy.enable_input_require_grads()

    # --- GPU guard: verify model is on CUDA ---
    model_device = next(policy.parameters()).device
    if model_device.type != "cuda":
        raise RuntimeError(
            f"Model is on {model_device}, expected CUDA. "
            f"device_map='auto' may have failed. Aborting."
        )
    print(f"Model device: {model_device}", flush=True)

    # Optimizer & scheduler
    optimizer = torch.optim.AdamW(
        [p for p in policy.parameters() if p.requires_grad],
        lr=lr, weight_decay=0.0,
    )
    scheduler = get_scheduler(
        lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max_steps,
    )

    policy, optimizer, scheduler = accelerator.prepare(policy, optimizer, scheduler)

    reward_hist: list[float] = []
    step_times: list[float] = []
    resume_state: dict[str, Any] | None = None
    resume_step = 0
    resume_epoch = 0

    if resume_ckpt is not None:
        resume_state = _load_checkpoint_state(resume_ckpt)
        optimizer.load_state_dict(resume_state["optimizer_state_dict"])
        scheduler.load_state_dict(resume_state["scheduler_state_dict"])
        reward_hist = list(resume_state.get("reward_hist", []))
        step_times = list(resume_state.get("step_times", []))
        resume_step = int(resume_state.get("step", 0))
        resume_epoch = int(resume_state.get("epoch", 0))
        if "torch_random_state" in resume_state:
            torch.random.set_rng_state(resume_state["torch_random_state"])
        cuda_states = resume_state.get("torch_cuda_random_state_all")
        if cuda_states is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(cuda_states)
        print(
            f"Resuming from checkpoint: {resume_ckpt} "
            f"(saved step={resume_step}, epoch={resume_epoch})",
            flush=True,
        )

    step = resume_step
    for epoch in range(num_epochs):
        rng.shuffle(train_ex)
        if epoch + 1 < resume_epoch:
            continue
        print(f"\n=== Epoch {epoch + 1}/{num_epochs} ===", flush=True)

        resume_epoch_steps = 0
        if epoch + 1 == resume_epoch and resume_step > 0:
            resume_epoch_steps = resume_step % steps_per_epoch
            if resume_epoch_steps == 0 and resume_step > 0:
                resume_epoch_steps = steps_per_epoch

        # Build micro-batch indices for this epoch
        for epoch_step in range(steps_per_epoch):
            if epoch_step < resume_epoch_steps:
                continue
            step += 1
            t0 = time.time()

            optimizer.zero_grad(set_to_none=True)
            loss_total = torch.zeros((), device=accelerator.device, dtype=torch.float32)
            micro_rewards: list[float] = []
            micro_answer_rewards: list[float] = []
            micro_format_rewards: list[float] = []
            micro_length_rewards: list[float] = []
            micro_parsed: list[ParsedOutput] = []
            step_trace_rows: list[dict[str, Any]] = []
            skipped_invalid_rollouts_total = 0

            for micro in range(grad_accum):
                idx = epoch_step * grad_accum + micro
                if idx >= len(train_ex):
                    break
                ex = train_ex[idx]

                # Extract frames
                frames = load_frames(ex.video_path, fps=fps, max_frames=max_frames, cache_root=frame_cache_root)
                msgs = build_messages(ex.question_text, ex.options, len(frames), prompt_style=prompt_style)
                prefix = _chat_text(
                    tokenizer, msgs, add_generation_prompt=True, enable_thinking=enable_thinking,
                )

                # --- Generate rollouts (no grad, disable grad checkpointing for KV-cache) ---
                policy.eval()
                if hasattr(accelerator.unwrap_model(policy), "gradient_checkpointing_disable"):
                    accelerator.unwrap_model(policy).gradient_checkpointing_disable()

                raws = generate_rollouts(
                    policy, tokenizer=tokenizer, processor=processor,
                    messages=msgs, frames=frames,
                    n_rollouts=num_generations, max_new_tokens=max_completion_length,
                    min_new_tokens=min_completion_length,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    rollout_batch_size=rollout_batch_size,
                    enable_thinking=enable_thinking,
                )

                # Re-enable training mode
                policy.train()
                if cfg.get("gradient_checkpointing", True):
                    if hasattr(accelerator.unwrap_model(policy), "gradient_checkpointing_enable"):
                        accelerator.unwrap_model(policy).gradient_checkpointing_enable()
                if hasattr(policy, "enable_input_require_grads"):
                    policy.enable_input_require_grads()

                # --- Parse & compute rewards/advantages ---
                parsed_group = [parse_model_output(r) for r in raws]
                raw_token_counts = [completion_token_count(tokenizer, r) for r in raws]
                reward_breakdowns = [
                    weighted_qa_reward(
                        ex.answer_letter,
                        p,
                        reward_cfg,
                        completion_token_count=tok_count,
                    )
                    for p, tok_count in zip(parsed_group, raw_token_counts)
                ]
                rewards_group = [rb.total for rb in reward_breakdowns]
                mean_r = sum(rewards_group) / len(rewards_group)
                adv_group = [r - mean_r for r in rewards_group]

                micro_rewards.extend(rewards_group)
                micro_answer_rewards.extend(rb.answer for rb in reward_breakdowns)
                micro_format_rewards.extend(rb.format for rb in reward_breakdowns)
                micro_length_rewards.extend(rb.length for rb in reward_breakdowns)
                micro_parsed.extend(parsed_group)
                if accelerator.is_main_process and save_trace_every_steps > 0 and step % save_trace_every_steps == 0:
                    for rollout_idx, (raw_text, parsed, rb, reward, adv, tok_count) in enumerate(
                        zip(raws, parsed_group, reward_breakdowns, rewards_group, adv_group, raw_token_counts)
                    ):
                        step_trace_rows.append({
                            "step": step,
                            "epoch": epoch + 1,
                            "example_id": ex.id,
                            "question_text": ex.question_text,
                            "gt_answer": ex.answer_letter,
                            "rollout_idx": rollout_idx,
                            "pred_answer": parsed.pred_answer,
                            "parse_ok": parsed.parse_ok,
                            "format_ok": parsed.format_ok,
                            "answer_reward": rb.answer,
                            "format_reward": rb.format,
                            "length_reward": rb.length,
                            "total_reward": reward,
                            "advantage": adv,
                            "raw_token_count": tok_count,
                            "raw_text": raw_text,
                            "thinking_text": parsed.thinking_text,
                            "final_text": parsed.final_text,
                        })

                # --- Compute GRPO loss over rollouts ---
                loss_sum_detached = torch.zeros((), device=next(policy.parameters()).device)
                rollout_count = 0
                for i, (raw_text, parsed, adv) in enumerate(zip(raws, parsed_group, adv_group)):
                    full_text = prefix + raw_text

                    # Policy log-prob (with grad)
                    lp_pol_tokens, response_mask = generated_token_logps(
                        policy, processor=processor, prefix_text=prefix,
                        full_text=full_text, images=frames,
                    )
                    lp_pol = (lp_pol_tokens * response_mask).sum()
                    if (lp_pol_tokens.numel() == 0) or (float(response_mask.sum().item()) <= 0.0) or (
                        not bool(getattr(lp_pol, "requires_grad", False))
                    ):
                        skipped_invalid_rollouts_total += 1
                        if fail_fast_on_invalid_rollout:
                            raise RuntimeError(
                                f"Invalid rollout detected at step={step} epoch={epoch + 1} "
                                f"example_id={ex.id} rollout_idx={i}"
                            )
                        continue

                    token_count = response_mask.sum().clamp_min(1.0)
                    lp_pol_mean = lp_pol / token_count

                    # Ref log-prob (disable adapters, no grad)
                    if beta_kl > 0:
                        with torch.no_grad():
                            accelerator.unwrap_model(policy).disable_adapter_layers()
                            try:
                                lp_ref_tokens, _ = generated_token_logps(
                                    policy, processor=processor, prefix_text=prefix,
                                    full_text=full_text, images=frames,
                                )
                            finally:
                                accelerator.unwrap_model(policy).enable_adapter_layers()
                        ref_minus_pol = lp_ref_tokens - lp_pol_tokens
                        kl_tokens = torch.exp(ref_minus_pol) - ref_minus_pol - 1.0
                        kl = (kl_tokens * response_mask).sum()
                        kl_mean = kl / token_count
                    else:
                        kl = torch.zeros_like(lp_pol)
                        kl_mean = kl

                    adv_eff = float(adv)
                    if adv_clip > 0:
                        adv_eff = max(-adv_clip, min(adv_clip, adv_eff))
                    adv_t = torch.tensor(adv_eff, device=lp_pol.device, dtype=lp_pol.dtype).detach()
                    loss_i = -(adv_t * lp_pol_mean) + beta_kl * kl_mean
                    denom = float(max(1, len(raws)) * max(1, grad_accum))
                    accelerator.backward(loss_i / denom)
                    loss_sum_detached = loss_sum_detached + loss_i.detach()
                    rollout_count += 1

                if rollout_count > 0:
                    micro_loss = (loss_sum_detached / float(rollout_count)) / float(max(1, grad_accum))
                else:
                    micro_loss = torch.zeros((), device=loss_sum_detached.device)
                loss_total = loss_total + micro_loss.detach()

            # Optimizer step
            torch.nn.utils.clip_grad_norm_(
                [p for p in policy.parameters() if p.requires_grad], max_norm=1.0,
            )
            optimizer.step()
            scheduler.step()

            dt = time.time() - t0
            step_times.append(dt)

            # --- Logging ---
            if micro_rewards:
                reward_mean = sum(micro_rewards) / len(micro_rewards)
                reward_std = (
                    sum((r - reward_mean) ** 2 for r in micro_rewards) / len(micro_rewards)
                ) ** 0.5
                parse_ok_rate = sum(1.0 for p in micro_parsed if p.parse_ok) / len(micro_parsed)
            else:
                reward_mean = reward_std = parse_ok_rate = 0.0
            answer_reward_mean = (
                sum(micro_answer_rewards) / len(micro_answer_rewards) if micro_answer_rewards else 0.0
            )
            format_reward_mean = (
                sum(micro_format_rewards) / len(micro_format_rewards) if micro_format_rewards else 0.0
            )
            length_reward_mean = (
                sum(micro_length_rewards) / len(micro_length_rewards) if micro_length_rewards else 0.0
            )

            reward_hist.append(reward_mean)
            if len(reward_hist) > 50:
                reward_hist = reward_hist[-50:]
            roll_mean = sum(reward_hist) / len(reward_hist)

            current_lr = scheduler.get_last_lr()[0] if scheduler.get_last_lr() else lr

            if accelerator.is_main_process:
                avg_dt = sum(step_times[-20:]) / max(1, len(step_times[-20:]))
                eta_min = max(0.0, (max_steps - step) * avg_dt / 60.0)

                log_metric({
                    "type": "train_step",
                    "step": step,
                    "epoch": epoch + 1,
                    "loss": float(loss_total.item()),
                    "reward_mean": reward_mean,
                    "answer_reward_mean": answer_reward_mean,
                    "format_reward_mean": format_reward_mean,
                    "length_reward_mean": length_reward_mean,
                    "reward_std": reward_std,
                    "reward_roll_mean": roll_mean,
                    "parse_ok_rate": parse_ok_rate,
                    "lr": current_lr,
                    "step_time_s": dt,
                    "eta_min": eta_min,
                    "n_micro": min(grad_accum, len(train_ex) - epoch_step * grad_accum),
                    "n_rollouts_total": len(micro_rewards),
                    "skipped_invalid_rollouts": int(skipped_invalid_rollouts_total),
                })

                if print_every > 0 and step % print_every == 0:
                    pred0 = micro_parsed[0].pred_answer if micro_parsed else None
                    print(
                        f"[step {step}/{max_steps} epoch {epoch+1} eta {eta_min:.1f}m] "
                        f"loss={float(loss_total.item()):.4f} "
                        f"R={reward_mean:.3f} ans={answer_reward_mean:.3f} fmt={format_reward_mean:.3f} len={length_reward_mean:.3f} "
                        f"std={reward_std:.3f} roll={roll_mean:.3f} "
                        f"parse={parse_ok_rate:.2f} lr={current_lr:.2e} pred0={pred0}",
                        flush=True,
                    )
                if step_trace_rows:
                    trace_dir = out_dir / "traces"
                    trace_dir.mkdir(parents=True, exist_ok=True)
                    trace_fp = trace_dir / f"step{step}.jsonl"
                    with trace_fp.open("w", encoding="utf-8") as f:
                        for row in step_trace_rows:
                            f.write(json.dumps(row) + "\n")
                    log_metric({"type": "trace_save", "step": step, "epoch": epoch + 1, "path": str(trace_fp)})
                    print(f"  Saved traces: {trace_fp}", flush=True)

            # --- Mid-epoch checkpointing ---
            if (
                checkpoint_every_steps > 0
                and step % checkpoint_every_steps == 0
                and step % steps_per_epoch != 0
            ):
                if accelerator.is_main_process:
                    ckpt = out_dir / f"adapter_step{step}"
                    ckpt.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(policy)
                    unwrapped.save_pretrained(str(ckpt))
                    tokenizer.save_pretrained(str(ckpt))
                    try:
                        processor.save_pretrained(str(ckpt))
                    except Exception:
                        pass
                    _save_checkpoint_state(
                        ckpt,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        epoch=epoch + 1,
                        reward_hist=reward_hist,
                        step_times=step_times,
                        cfg=merged_cfg,
                    )
                    log_metric({"type": "save", "step": step, "epoch": epoch + 1, "path": str(ckpt)})
                    print(f"  Saved checkpoint: {ckpt}", flush=True)

            # --- Eval & save at epoch boundaries ---
            if step % steps_per_epoch == 0:
                if accelerator.is_main_process:
                    print(f"\n--- Eval at step {step} (end of epoch {epoch+1}) ---", flush=True)

                policy.eval()
                if hasattr(accelerator.unwrap_model(policy), "gradient_checkpointing_disable"):
                    accelerator.unwrap_model(policy).gradient_checkpointing_disable()

                rep = eval_examples(
                    val_ex[:eval_n], model=policy, tokenizer=tokenizer, processor=processor,
                    fps=fps, max_frames=max_frames, enable_thinking=enable_thinking,
                    max_new_tokens=max_completion_length,
                    min_new_tokens=min_completion_length,
                    temperature=temperature, top_p=top_p, top_k=top_k,
                    seed=seed + step,
                    prompt_style=prompt_style,
                    frame_cache_root=frame_cache_root,
                )

                if accelerator.is_main_process:
                    log_metric({
                        "type": "eval", "step": step, "epoch": epoch + 1,
                        "accuracy": rep["accuracy"], "parse_ok_rate": rep["parse_ok_rate"],
                        "n": rep["n"],
                    })
                    (out_dir / f"eval_step{step}.preds.jsonl").write_text(
                        "\n".join(json.dumps(r, ensure_ascii=False) for r in rep["rows"]) + "\n",
                        encoding="utf-8",
                    )
                    print(
                        f"  Eval: acc={rep['accuracy']:.3f} parse_ok={rep['parse_ok_rate']:.3f} n={rep['n']}",
                        flush=True,
                    )

                    # Save checkpoint
                    ckpt = out_dir / f"adapter_epoch{epoch+1}"
                    ckpt.mkdir(parents=True, exist_ok=True)
                    unwrapped = accelerator.unwrap_model(policy)
                    unwrapped.save_pretrained(str(ckpt))
                    tokenizer.save_pretrained(str(ckpt))
                    try:
                        processor.save_pretrained(str(ckpt))
                    except Exception:
                        pass
                    _save_checkpoint_state(
                        ckpt,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        step=step,
                        epoch=epoch + 1,
                        reward_hist=reward_hist,
                        step_times=step_times,
                        cfg=merged_cfg,
                    )
                    log_metric({"type": "save", "step": step, "epoch": epoch + 1, "path": str(ckpt)})
                    print(f"  Saved checkpoint: {ckpt}", flush=True)

                # Restore training mode
                policy.train()
                if cfg.get("gradient_checkpointing", True):
                    if hasattr(accelerator.unwrap_model(policy), "gradient_checkpointing_enable"):
                        accelerator.unwrap_model(policy).gradient_checkpointing_enable()
                if hasattr(policy, "enable_input_require_grads"):
                    policy.enable_input_require_grads()

    # Final save
    if accelerator.is_main_process:
        final_dir = out_dir / "adapter_final"
        final_dir.mkdir(parents=True, exist_ok=True)
        unwrapped = accelerator.unwrap_model(policy)
        unwrapped.save_pretrained(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        try:
            processor.save_pretrained(str(final_dir))
        except Exception:
            pass
        _save_checkpoint_state(
            final_dir,
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            epoch=num_epochs,
            reward_hist=reward_hist,
            step_times=step_times,
            cfg=merged_cfg,
        )
        print(f"\nTraining complete. Final adapter: {final_dir}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
