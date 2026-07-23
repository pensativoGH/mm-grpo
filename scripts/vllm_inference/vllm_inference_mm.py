#!/usr/bin/env python3
from __future__ import annotations

import argparse
import base64
import json
import threading
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from io import BytesIO
from pathlib import Path
from statistics import mean
from typing import Any

import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
SCRIPTS_DIR = ROOT_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from data import build_system_prompt, build_user_prompt, load_robovqa_examples  # noqa: E402
from frame_cache import load_frames  # noqa: E402
from parsing import parse_model_output  # noqa: E402


@dataclass
class RequestResult:
    example_id: str
    gt: str
    pred: str | None
    correct: bool
    ttft_s: float | None
    total_time_s: float
    output_chars: int
    n_input_images: int
    final_text: str = ""
    reasoning_text: str = ""
    error: str = ""


def _jpeg_data_url(img: Any, quality: int = 85) -> str:
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{data}"


def _build_payload(
    model: str,
    system_text: str,
    prompt_text: str,
    image_urls: list[str],
    max_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
) -> dict[str, Any]:
    # Match the local eval message structure more closely: image placeholders
    # first, then the textual prompt.
    content = [{"type": "image_url", "image_url": {"url": url}} for url in image_urls]
    content.append({"type": "text", "text": prompt_text})
    payload = {
        "model": model,
        "stream": True,
        "max_tokens": max_tokens,
        "messages": [
            {
                "role": "system",
                "content": system_text,
            },
            {
                "role": "user",
                "content": content,
            },
        ],
    }
    do_sample = float(temperature) > 0.0
    payload["temperature"] = float(temperature)
    if do_sample:
        payload["top_p"] = float(top_p)
        payload["top_k"] = int(top_k)
    return payload


def _stream_chat(
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout_s: int,
) -> tuple[str, str, float | None, float]:
    req = urllib.request.Request(
        url=base_url.rstrip("/") + "/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    t0 = time.perf_counter()
    ttft = None
    text_parts: list[str] = []
    reasoning_parts: list[str] = []

    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        while True:
            raw = resp.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                break
            chunk = json.loads(data)
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            piece = delta.get("content")
            if piece:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                text_parts.append(piece)
            reasoning = delta.get("reasoning") or delta.get("reasoning_content")
            if reasoning:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                reasoning_parts.append(reasoning)

    total = time.perf_counter() - t0
    reasoning_text = "".join(reasoning_parts)
    final_text = "".join(text_parts)
    return final_text, reasoning_text, ttft, total


def _run_one(
    *,
    base_url: str,
    api_key: str,
    model: str,
    example: Any,
    fps: int,
    max_frames: int,
    frame_cache_root: str,
    max_tokens: int,
    timeout_s: int,
    prompt_style: str,
    temperature: float,
    top_p: float,
    top_k: int,
) -> RequestResult:
    try:
        frames = load_frames(example.video_path, fps=fps, max_frames=max_frames, cache_root=frame_cache_root)
        system_text = build_system_prompt(prompt_style=prompt_style)
        prompt = build_user_prompt(
            example.question_text,
            example.options,
            len(frames),
            prompt_style=prompt_style,
        )
        image_urls = [_jpeg_data_url(img) for img in frames]
        payload = _build_payload(
            model,
            system_text,
            prompt,
            image_urls,
            max_tokens,
            temperature,
            top_p,
            top_k,
        )
        final_text, reasoning_text, ttft_s, total_time_s = _stream_chat(
            base_url, api_key, payload, timeout_s
        )
        parsed = parse_model_output(final_text)
        pred = parsed.pred_answer
        return RequestResult(
            example_id=example.id,
            gt=example.answer_letter,
            pred=pred,
            correct=bool(pred == example.answer_letter),
            ttft_s=ttft_s,
            total_time_s=total_time_s,
            output_chars=len(final_text) + len(reasoning_text),
            n_input_images=len(image_urls),
            final_text=final_text,
            reasoning_text=reasoning_text,
        )
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        return RequestResult(
            example_id=example.id,
            gt=example.answer_letter,
            pred=None,
            correct=False,
            ttft_s=None,
            total_time_s=0.0,
            output_chars=0,
            n_input_images=0,
            error=f"HTTP {exc.code}: {detail}",
        )
    except Exception as exc:  # noqa: BLE001
        return RequestResult(
            example_id=example.id,
            gt=example.answer_letter,
            pred=None,
            correct=False,
            ttft_s=None,
            total_time_s=0.0,
            output_chars=0,
            n_input_images=0,
            error=str(exc),
        )


def _parallel_probe(
    *,
    base_url: str,
    api_key: str,
    model: str,
    examples: list[Any],
    fps: int,
    max_frames: int,
    frame_cache_root: str,
    max_tokens: int,
    timeout_s: int,
    prompt_style: str,
    temperature: float,
    top_p: float,
    top_k: int,
) -> dict[str, Any]:
    results: list[RequestResult | None] = [None] * len(examples)

    def worker(idx: int, ex: Any) -> None:
        results[idx] = _run_one(
            base_url=base_url,
            api_key=api_key,
            model=model,
            example=ex,
            fps=fps,
            max_frames=max_frames,
            frame_cache_root=frame_cache_root,
            max_tokens=max_tokens,
            timeout_s=timeout_s,
            prompt_style=prompt_style,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
        )

    threads = [threading.Thread(target=worker, args=(i, ex), daemon=True) for i, ex in enumerate(examples)]
    t0 = time.perf_counter()
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    wall = time.perf_counter() - t0
    finished = [r for r in results if r is not None]
    return {
        "n_parallel": len(finished),
        "wall_time_s": wall,
        "sum_individual_total_time_s": sum(r.total_time_s for r in finished),
        "mean_ttft_s": mean([r.ttft_s for r in finished if r.ttft_s is not None]) if finished else None,
        "all_ok": all(not r.error for r in finished),
        "results": [asdict(r) for r in finished],
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Benchmark an OpenAI-compatible multimodal server on RoboVQA examples.")
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--jsonl", default="data/bridgev2_val_12.jsonl")
    ap.add_argument("--video-root", default=None)
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--fps", type=int, default=1)
    ap.add_argument("--max-frames", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=64)
    ap.add_argument("--timeout-s", type=int, default=300)
    ap.add_argument("--api-key", default="EMPTY")
    ap.add_argument("--frame-cache-root", default="runs/inference/frame_cache")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parallel-probe", type=int, default=2)
    ap.add_argument("--prompt-style", default="bridgev2_action_prediction")
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--top-k", type=int, default=20)
    args = ap.parse_args()

    examples = load_robovqa_examples(args.jsonl, video_root=args.video_root)[: args.n]
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    per_example: list[RequestResult] = []
    for ex in examples:
        result = _run_one(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            example=ex,
            fps=args.fps,
            max_frames=args.max_frames,
            frame_cache_root=args.frame_cache_root,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            prompt_style=args.prompt_style,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )
        per_example.append(result)
        print(json.dumps(asdict(result), ensure_ascii=False), flush=True)

    ok_results = [r for r in per_example if not r.error]
    summary = {
        "base_url": args.base_url,
        "model": args.model,
        "jsonl": args.jsonl,
        "n": len(per_example),
        "n_ok": len(ok_results),
        "accuracy": (sum(1 for r in ok_results if r.correct) / len(ok_results)) if ok_results else 0.0,
        "mean_ttft_s": mean([r.ttft_s for r in ok_results if r.ttft_s is not None]) if ok_results else None,
        "mean_total_time_s": mean([r.total_time_s for r in ok_results]) if ok_results else None,
        "max_total_time_s": max([r.total_time_s for r in ok_results]) if ok_results else None,
        "mean_images_per_request": mean([r.n_input_images for r in ok_results]) if ok_results else None,
        "parallel_probe": None,
        "per_example": [asdict(r) for r in per_example],
    }
    if args.parallel_probe > 1 and len(examples) >= args.parallel_probe:
        summary["parallel_probe"] = _parallel_probe(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            examples=examples[: args.parallel_probe],
            fps=args.fps,
            max_frames=args.max_frames,
            frame_cache_root=args.frame_cache_root,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout_s,
            prompt_style=args.prompt_style,
            temperature=args.temperature,
            top_p=args.top_p,
            top_k=args.top_k,
        )

    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({"summary_path": str(out_path), **{k: v for k, v in summary.items() if k != "per_example"}}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
