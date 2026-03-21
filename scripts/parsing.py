"""Output parsing and reward computation for RoboVQA GRPO training.

Follows patterns from skillRL/src/skillrl/reason1_parsing.py.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any


_ONLY_LETTER_RE = re.compile(r"^\s*([A-Z])\s*$")
_ANSWER_TAG_RE = re.compile(r"<answer>\s*([A-Z])\s*</answer>", re.IGNORECASE)
_ANSWER_PATTERNS = (
    re.compile(r"\banswer\s*(?:is|:)?\s*([A-Z])\b", re.IGNORECASE),
    re.compile(r"\bfinal answer\s*(?:is|:)?\s*([A-Z])\b", re.IGNORECASE),
    re.compile(r"\bcorrect answer\s*(?:is|:)?\s*([A-Z])\b", re.IGNORECASE),
)


@dataclass(frozen=True)
class ParsedOutput:
    raw_text: str
    thinking_text: str
    final_text: str
    pred_answer: str | None
    parse_ok: bool
    format_ok: bool


@dataclass(frozen=True)
class RewardBreakdown:
    total: float
    answer: float
    format: float
    length: float
    rubric: float = 0.0


def split_think(raw_text: str) -> tuple[str, str]:
    """Split on </think> tag. Returns (thinking_text, final_text)."""
    t = (raw_text or "").strip()
    if "</think>" not in t:
        return "", t
    pre, post = t.split("</think>", 1)
    thinking = (pre + "</think>").strip()
    final = post.strip()
    return thinking, final


def extract_answer_letter(text: str) -> tuple[str | None, bool]:
    """Extract a conservatively signaled multiple-choice answer."""
    s = (text or "").strip()
    if not s:
        return None, False
    tagged = list(_ANSWER_TAG_RE.finditer(s))
    if tagged:
        return tagged[-1].group(1).upper(), True
    m = _ONLY_LETTER_RE.match(s.upper())
    if m:
        return m.group(1), True
    for pat in _ANSWER_PATTERNS:
        matches = list(pat.finditer(s))
        if matches:
            return matches[-1].group(1).upper(), True
    return None, False


def parse_model_output(raw_text: str) -> ParsedOutput:
    """Parse model output: split thinking, extract answer letter."""
    thinking, final = split_think(raw_text or "")
    parse_text = final if final else (raw_text or "")
    ans, ok = extract_answer_letter(parse_text)
    format_ok = bool(_ANSWER_TAG_RE.search(parse_text))
    return ParsedOutput(
        raw_text=str(raw_text or ""),
        thinking_text=thinking,
        final_text=final,
        pred_answer=ans,
        parse_ok=bool(ok),
        format_ok=bool(format_ok),
    )


def qa_reward(gt_letter: str, parsed: ParsedOutput) -> float:
    """Binary +1/-1 reward. -1 for unparseable."""
    if not parsed.parse_ok or parsed.pred_answer is None:
        return -1.0
    return 1.0 if parsed.pred_answer == gt_letter else -1.0


def weighted_qa_reward(
    gt_letter: str,
    parsed: ParsedOutput,
    reward_cfg: dict[str, Any] | None,
    *,
    completion_token_count: int = 0,
    rubric_score: float = 0.0,
    answer_is_correct: bool = False,
) -> RewardBreakdown:
    """Configurable answer + format reward with backward-compatible fallback."""
    cfg = dict(reward_cfg or {})
    if not cfg or not bool(cfg.get("enabled", False)):
        base = qa_reward(gt_letter, parsed)
        return RewardBreakdown(total=base, answer=base, format=0.0, length=0.0)

    answer_correct = float(cfg.get("answer_correct", 1.0))
    answer_incorrect = float(cfg.get("answer_incorrect", -1.0))
    format_ok = float(cfg.get("format_ok", 0.0))
    format_fail = float(cfg.get("format_fail", 0.0))
    short_below = int(cfg.get("length_short_below", 0))
    long_above = int(cfg.get("length_long_above", 0))
    short_penalty = float(cfg.get("length_short_penalty", 0.0))
    long_penalty = float(cfg.get("length_long_penalty", 0.0))
    in_range_reward = float(cfg.get("length_in_range_reward", 0.0))

    format_reward = format_ok if parsed.format_ok else format_fail
    if parsed.parse_ok and parsed.pred_answer is not None:
        answer_reward = answer_correct if parsed.pred_answer == gt_letter else answer_incorrect
    else:
        answer_reward = answer_incorrect

    token_count = int(completion_token_count)
    if short_below > 0 and token_count < short_below:
        length_reward = short_penalty
    elif long_above > 0 and token_count > long_above:
        length_reward = long_penalty
    else:
        length_reward = in_range_reward

    rubric_weight = float(cfg.get("rubric_weight", 0.0))
    rubric_reward = rubric_weight * rubric_score * (1.0 if answer_is_correct else 0.0)

    return RewardBreakdown(
        total=float(answer_reward + format_reward + length_reward + rubric_reward),
        answer=float(answer_reward),
        format=float(format_reward),
        length=float(length_reward),
        rubric=float(rubric_reward),
    )


def maybe_enable_thinking_kwargs(tokenizer: Any) -> dict[str, Any]:
    """Return enable_thinking kwarg if tokenizer supports it."""
    try:
        sig = inspect.signature(tokenizer.apply_chat_template).parameters
        if "enable_thinking" in sig:
            return {"enable_thinking": True}
    except Exception:
        pass
    return {}
