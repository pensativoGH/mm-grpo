"""Output parsing and reward computation for RoboVQA GRPO training.

Follows patterns from skillRL/src/skillrl/reason1_parsing.py.
"""
from __future__ import annotations

import inspect
import re
from dataclasses import dataclass
from typing import Any


_ONLY_LETTER_RE = re.compile(r"^\s*([A-Z])\s*$")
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
    ans, ok = extract_answer_letter(final if final else (raw_text or ""))
    return ParsedOutput(
        raw_text=str(raw_text or ""),
        thinking_text=thinking,
        final_text=final,
        pred_answer=ans,
        parse_ok=bool(ok),
    )


def qa_reward(gt_letter: str, parsed: ParsedOutput) -> float:
    """Binary +1/-1 reward. -1 for unparseable."""
    if not parsed.parse_ok or parsed.pred_answer is None:
        return -1.0
    return 1.0 if parsed.pred_answer == gt_letter else -1.0


def maybe_enable_thinking_kwargs(tokenizer: Any) -> dict[str, Any]:
    """Return enable_thinking kwarg if tokenizer supports it."""
    try:
        sig = inspect.signature(tokenizer.apply_chat_template).parameters
        if "enable_thinking" in sig:
            return {"enable_thinking": True}
    except Exception:
        pass
    return {}
