"""Data loading, prompt building, and path remapping for RoboVQA GRPO training."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class RoboVQAExample:
    id: str
    video_path: str
    question_text: str
    options: dict[str, str]
    answer_letter: str


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def save_jsonl(rows: list[dict[str, Any]], path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def remap_video_path(video_path: str, video_root: str | None = None) -> str:
    """Remap absolute video paths for portability.

    If video_root is given, replace everything up to and including
    'videos_source/' with video_root.
    """
    original = Path(video_path)
    if original.is_absolute() and original.exists():
        return str(original)
    if not video_root:
        return video_path
    marker = "videos_source/"
    idx = video_path.find(marker)
    if idx >= 0:
        return str(Path(video_root) / video_path[idx + len(marker) :])
    candidate = Path(video_root) / video_path
    if candidate.exists():
        return str(candidate)
    # Fallback: just use the filename under video_root
    return str(Path(video_root) / Path(video_path).name)


def load_robovqa_examples(
    jsonl_path: str | Path, video_root: str | None = None,
) -> list[RoboVQAExample]:
    rows = load_jsonl(jsonl_path)
    examples = []
    for row in rows:
        vpath = remap_video_path(row["video_path"], video_root)
        options = row.get("meta", {}).get("index2ans", {})
        examples.append(
            RoboVQAExample(
                id=str(row["id"]),
                video_path=vpath,
                question_text=row["question_text"],
                options=options,
                answer_letter=row["answer_letter"],
            )
        )
    return examples


def _answer_letters_text(options: dict[str, str]) -> str:
    option_letters = [str(k).strip().upper() for k in sorted(options.keys())]
    return "/".join(option_letters) if option_letters else "A/B"


def build_system_prompt(prompt_style: str = "robovqa_06a") -> str:
    style = str(prompt_style or "robovqa_06a").strip().lower()
    if style in {"bridgev2_action", "bridgev2_action_prediction"}:
        return (
            "You are a robot action prediction assistant. "
            "Infer the most plausible next immediate robot action from the video frames and answer with only the option letter."
        )
    if style in {"robofail", "robofail_binary", "robofail_success"}:
        return (
            "You are a robot task-progress evaluator. "
            "Use the video frames and the provided answer options to decide the correct judgment, "
            "and answer with only the option letter."
        )
    return "You are a helpful assistant."


def build_user_prompt(
    question_text: str,
    options: dict[str, str],
    n_frames: int,
    *,
    prompt_style: str = "robovqa_06a",
) -> str:
    """Build user prompt text for RoboVQA or Bridge-style action prediction."""
    options_str = ", ".join(f"{k}: {options[k]}" for k in sorted(options))
    answer_letters = _answer_letters_text(options)
    style = str(prompt_style or "robovqa_06a").strip().lower()
    if style in {"bridgev2_action", "bridgev2_action_prediction"}:
        return (
            f"These are {n_frames} frames from a robot video shown in chronological order.\n\n"
            "Your task is to predict the most plausible next immediate robot action given the partial execution shown so far.\n"
            "Treat each option as a candidate low-level control action, and choose the single best next step.\n\n"
            f"{question_text}\n\n"
            f"Options: {options_str}\n\n"
            f"Answer with only the letter ({answer_letters})."
        )
    if style in {"robofail", "robofail_binary", "robofail_success"}:
        return (
            f"These are {n_frames} frames from a robot video shown in chronological order.\n\n"
            "Determine which provided option best answers the question about task progress, subtask success, "
            "task completion, or feasibility.\n"
            "Do not assume that A always means yes or B always means no. "
            "Use the option texts exactly as given for this example.\n\n"
            f"{question_text}\n\n"
            f"Options: {options_str}\n\n"
            f"Answer with only the letter ({answer_letters})."
        )
    return (
        f"These are {n_frames} frames from a video shown in chronological order.\n\n"
        f"{question_text}\n\n"
        f"Options: {options_str}\n\n"
        f"Answer with only the letter ({answer_letters})."
    )


def build_messages(
    question_text: str,
    options: dict[str, str],
    n_frames: int,
    *,
    prompt_style: str = "robovqa_06a",
) -> list[dict[str, Any]]:
    """Build chat messages with image placeholders for Qwen processor.

    Returns messages list. The caller must pass the actual PIL images
    to the processor separately.
    """
    prompt_text = build_user_prompt(question_text, options, n_frames, prompt_style=prompt_style)

    content: list[dict[str, Any]] = []
    for _ in range(n_frames):
        content.append({"type": "image"})
    content.append({"type": "text", "text": prompt_text})

    return [
        {"role": "system", "content": build_system_prompt(prompt_style=prompt_style)},
        {"role": "user", "content": content},
    ]
