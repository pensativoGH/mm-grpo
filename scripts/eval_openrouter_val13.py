#!/usr/bin/env python3
"""Evaluate val_13 via OpenRouter using the same prompt format as GRPO training."""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

from data import build_system_prompt, build_user_prompt, load_robovqa_examples
from parsing import parse_model_output


OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"


def load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        os.environ.setdefault(k, v)


def find_ffmpeg() -> str:
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def extract_frame_paths(video_path: str, fps: int, max_frames: int) -> list[Path]:
    ffmpeg = find_ffmpeg()
    with tempfile.TemporaryDirectory() as tmpdir:
        subprocess.run(
            [
                ffmpeg,
                "-i",
                video_path,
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
            raise RuntimeError(f"No frames extracted from {video_path}")
        if max_frames > 0 and len(frame_paths) > max_frames:
            if max_frames == 1:
                frame_paths = [frame_paths[0]]
            else:
                idx = [int(i * (len(frame_paths) - 1) / (max_frames - 1)) for i in range(max_frames)]
                frame_paths = [frame_paths[i] for i in idx]
        # Persist selected frames outside temporary directory.
        selected = []
        for fp in frame_paths:
            out = Path(tempfile.mkstemp(suffix=".jpg")[1])
            Image.open(fp).convert("RGB").save(out, format="JPEG", quality=90)
            selected.append(out)
        return selected


def frames_to_content(frame_paths: list[Path]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = []
    for fp in frame_paths:
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
            }
        )
    return content


def call_openrouter(
    api_key: str,
    model: str,
    image_content: list[dict[str, Any]],
    system_text: str,
    prompt_text: str,
    *,
    max_tokens: int,
    temperature: float,
    timeout_s: int,
    reasoning: dict[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": image_content + [{"type": "text", "text": prompt_text}]},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning:
        payload["reasoning"] = reasoning
    req = urllib.request.Request(
        OPENROUTER_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> int:
    ap = argparse.ArgumentParser(description="OpenRouter eval on val_13 with GRPO prompt.")
    ap.add_argument("--model", default="qwen/qwen3-vl-8b-thinking")
    ap.add_argument("--val-jsonl", default="data/val_13.jsonl")
    ap.add_argument(
        "--video-root",
        default="/home/pensativo/code/MME-Benchmark/skillRL/artifacts/reason1_rl_robovqa/videos_source/",
    )
    ap.add_argument("--fps", type=int, default=4)
    ap.add_argument("--max-frames", type=int, default=16)
    ap.add_argument("--prompt-style", default="robovqa_06a")
    ap.add_argument("--max-examples", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--enable-thinking", action="store_true", default=False)
    ap.add_argument("--reasoning-max-tokens", type=int, default=0)
    ap.add_argument("--timeout-s", type=int, default=180)
    ap.add_argument("--max-retries", type=int, default=3)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out-dir", default="runs/openrouter_val13_eval")
    args = ap.parse_args()

    # Load key from expected parent repo .env location first.
    load_env_file(Path("../.env"))
    load_env_file(Path("/home/pensativo/code/MME-Benchmark/.env"))
    api_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY not found in env or ../.env")

    examples = load_robovqa_examples(args.val_jsonl, video_root=args.video_root)
    if args.max_examples > 0:
        examples = examples[: args.max_examples]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    preds_path = out_dir / "preds.jsonl"
    metrics_path = out_dir / "metrics.json"
    traces_dir = out_dir / "traces"
    traces_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.time()
    system_text = build_system_prompt(prompt_style=args.prompt_style)
    reasoning_cfg = None
    if args.enable_thinking:
        reasoning_cfg = {"enabled": True}
        if int(args.reasoning_max_tokens) > 0:
            reasoning_cfg["max_tokens"] = int(args.reasoning_max_tokens)

    def run_one(item: tuple[int, Any]) -> tuple[int, dict[str, Any]]:
        i, ex = item
        frame_paths = extract_frame_paths(ex.video_path, fps=args.fps, max_frames=args.max_frames)
        try:
            image_content = frames_to_content(frame_paths)
            prompt_text = build_user_prompt(
                ex.question_text,
                ex.options,
                n_frames=len(frame_paths),
                prompt_style=args.prompt_style,
            )

            last_err = None
            resp = None
            for attempt in range(1, args.max_retries + 1):
                try:
                    resp = call_openrouter(
                        api_key,
                        args.model,
                        image_content,
                        system_text,
                        prompt_text,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        timeout_s=args.timeout_s,
                        reasoning=reasoning_cfg,
                    )
                    break
                except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as e:
                    last_err = str(e)
                    if attempt < args.max_retries:
                        time.sleep(2 * attempt)
            if resp is None:
                raise RuntimeError(last_err or "OpenRouter call failed")

            msg = resp["choices"][0]["message"]
            content = msg.get("content", "") or ""
            parsed = parse_model_output(content)
            ok = bool(parsed.parse_ok and parsed.pred_answer is not None)
            is_correct = bool(ok and parsed.pred_answer == ex.answer_letter)

            trace = {
                "index": i,
                "id": ex.id,
                "model": args.model,
                "request": {
                    "system_text": system_text,
                    "prompt_text": prompt_text,
                    "n_frames": len(frame_paths),
                    "fps": args.fps,
                    "max_frames": args.max_frames,
                    "max_tokens": args.max_tokens,
                    "temperature": args.temperature,
                    "reasoning": reasoning_cfg,
                },
                "response": resp,
                "parsed": {
                    "pred_answer": parsed.pred_answer,
                    "parse_ok": ok,
                    "final_text": parsed.final_text,
                    "raw_text": parsed.raw_text,
                },
            }
            (traces_dir / f"{i:03d}_{ex.id.replace('|', '_')}.json").write_text(
                json.dumps(trace, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )

            row = {
                "index": i,
                "id": ex.id,
                "gt": ex.answer_letter,
                "pred": parsed.pred_answer,
                "correct": is_correct,
                "parse_ok": ok,
                "final_text": parsed.final_text,
                "raw_text": parsed.raw_text,
            }
            return i, row
        finally:
            for fp in frame_paths:
                try:
                    fp.unlink(missing_ok=True)
                except Exception:
                    pass

    rows_by_index: dict[int, dict[str, Any]] = {}
    max_workers = max(1, int(args.workers))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex_pool:
        future_to_idx = {
            ex_pool.submit(run_one, (i, ex)): i
            for i, ex in enumerate(examples, start=1)
        }
        for fut in concurrent.futures.as_completed(future_to_idx):
            i = future_to_idx[fut]
            idx, row = fut.result()
            rows_by_index[idx] = row
            print(
                f"[{idx}/{len(examples)}] id={row['id']} gt={row['gt']} pred={row['pred']} "
                f"correct={row['correct']} parse_ok={row['parse_ok']}",
                flush=True,
            )

    rows = [rows_by_index[i] for i in sorted(rows_by_index)]
    correct = sum(1 for r in rows if r["correct"])
    parse_ok = sum(1 for r in rows if r["parse_ok"])

    preds_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    n = len(rows)
    metrics = {
        "n": n,
        "accuracy": (correct / n) if n else 0.0,
        "parse_ok_rate": (parse_ok / n) if n else 0.0,
        "correct": correct,
        "parse_ok": parse_ok,
        "model": args.model,
        "fps": args.fps,
        "max_frames": args.max_frames,
        "prompt_style": args.prompt_style,
        "enable_thinking": bool(args.enable_thinking),
        "elapsed_s": time.time() - t_start,
    }
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(metrics, indent=2), flush=True)
    print(f"Wrote: {preds_path}", flush=True)
    print(f"Wrote: {metrics_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
