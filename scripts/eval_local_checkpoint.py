#!/usr/bin/env python3
"""Evaluate a local GRPO adapter checkpoint on RoboVQA JSONL.

Uses the same 06a prompt path as training:
- system: "You are a helpful assistant."
- user: image placeholders + build_user_prompt(...)
No tools are used.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import subprocess
from pathlib import Path
from typing import Any

import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

from data import build_messages, load_robovqa_examples
from parsing import maybe_enable_thinking_kwargs, parse_model_output


def _chat_text(
    tokenizer: Any,
    messages: list[dict[str, Any]],
    *,
    add_generation_prompt: bool,
    enable_thinking: bool,
) -> str:
    kwargs = {}
    if enable_thinking:
        kwargs.update(maybe_enable_thinking_kwargs(tokenizer))
    return tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=add_generation_prompt, **kwargs
    )


def _find_ffmpeg() -> str:
    import shutil

    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def extract_frames_fps(video_path: str | Path, fps: int, max_frames: int) -> list[Image.Image]:
    ffmpeg = _find_ffmpeg()
    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(
            [
                ffmpeg,
                "-i",
                str(video_path),
                "-vf",
                f"fps={fps}",
                "-q:v",
                "2",
                f"{tmpdir}/frame_%04d.jpg",
                "-loglevel",
                "quiet",
            ],
            check=True,
        )
        frame_paths = sorted(Path(tmpdir).glob("frame_*.jpg"))
        if not frame_paths:
            raise RuntimeError(f"No frames extracted: {video_path}")
        if max_frames > 0 and len(frame_paths) > max_frames:
            if max_frames == 1:
                frame_paths = [frame_paths[0]]
            else:
                idx = [int(i * (len(frame_paths) - 1) / (max_frames - 1)) for i in range(max_frames)]
                frame_paths = [frame_paths[i] for i in idx]
        frames = [Image.open(fp).convert("RGB") for fp in frame_paths]
    return frames


@torch.no_grad()
def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate local adapter on RoboVQA JSONL.")
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Thinking")
    ap.add_argument("--adapter-dir", default="")
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--max-samples", type=int, default=0)
    ap.add_argument("--prompt-style", default="robovqa_06a")
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("CUDA required for this eval script.")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    processor = AutoProcessor.from_pretrained(args.base_model, trust_remote_code=True)
    base = AutoModelForImageTextToText.from_pretrained(
        args.base_model, trust_remote_code=True, torch_dtype=torch.bfloat16
    )
    model = base if not args.adapter_dir else PeftModel.from_pretrained(base, args.adapter_dir)
    model = model.to(device)
    model.eval()

    examples = load_robovqa_examples(args.jsonl, video_root=args.video_root)
    if args.max_samples > 0:
        examples = examples[: args.max_samples]

    rows: list[dict[str, Any]] = []
    correct = 0
    parse_ok = 0
    preds_path = out_dir / "preds.jsonl"
    metrics_path = out_dir / "metrics.json"
    preds_path.write_text("", encoding="utf-8")

    for i, ex in enumerate(examples, start=1):
        frames = extract_frames_fps(ex.video_path, fps=args.fps, max_frames=args.max_frames)
        msgs = build_messages(
            ex.question_text,
            ex.options,
            len(frames),
            prompt_style=args.prompt_style,
        )
        prefix = _chat_text(
            tokenizer, msgs, add_generation_prompt=True, enable_thinking=bool(args.enable_thinking)
        )
        inputs = processor(text=[prefix], images=frames, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        prompt_len = int(inputs["input_ids"].shape[1])

        do_sample = float(args.temperature) > 0.0
        gen_kwargs = {
            "max_new_tokens": int(args.max_new_tokens),
            "do_sample": do_sample,
            "return_dict_in_generate": True,
            "output_scores": False,
            "use_cache": True,
        }
        if do_sample:
            gen_kwargs["temperature"] = float(args.temperature)
            gen_kwargs["top_p"] = float(args.top_p)
            gen_kwargs["top_k"] = int(args.top_k)
        out = model.generate(**inputs, **gen_kwargs)
        gen = out.sequences[:, prompt_len:]
        raw = tokenizer.batch_decode(gen, skip_special_tokens=True)[0]
        parsed = parse_model_output(raw)
        ok = bool(parsed.parse_ok and parsed.pred_answer is not None)
        is_correct = bool(ok and parsed.pred_answer == ex.answer_letter)
        parse_ok += int(ok)
        correct += int(is_correct)
        row = {
            "id": ex.id,
            "gt": ex.answer_letter,
            "pred": parsed.pred_answer,
            "correct": is_correct,
            "parse_ok": ok,
            "final_text": parsed.final_text,
            "raw_text": parsed.raw_text,
        }
        rows.append(row)
        with preds_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        partial_metrics = {
            "processed": i,
            "n": len(examples),
            "accuracy_so_far": (correct / i) if i else 0.0,
            "parse_ok_rate_so_far": (parse_ok / i) if i else 0.0,
            "correct_so_far": correct,
            "parse_ok_so_far": parse_ok,
            "base_model": args.base_model,
            "adapter_dir": args.adapter_dir or "",
            "fps": args.fps,
            "max_frames": args.max_frames,
            "prompt_style": args.prompt_style,
        }
        metrics_path.write_text(json.dumps(partial_metrics, indent=2) + "\n", encoding="utf-8")
        print(
            f"[{i}/{len(examples)}] id={ex.id} gt={ex.answer_letter} pred={parsed.pred_answer} "
            f"correct={is_correct} parse_ok={ok}",
            flush=True,
        )

    n = len(rows)
    metrics = {
        "n": n,
        "accuracy": (correct / n) if n else 0.0,
        "parse_ok_rate": (parse_ok / n) if n else 0.0,
        "correct": correct,
        "parse_ok": parse_ok,
        "base_model": args.base_model,
        "adapter_dir": args.adapter_dir or "",
        "fps": args.fps,
        "max_frames": args.max_frames,
        "prompt_style": args.prompt_style,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
