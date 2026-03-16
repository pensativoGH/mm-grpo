#!/usr/bin/env python3
"""Stratified 95/5 train/val split for RoboVQA GRPO training.

Stratifies by question category (task_completion vs feasibility) and
answer letter to ensure balanced splits.

Usage:
    python scripts/split_95_5.py \
        --src /path/to/items_full.jsonl \
        --out-dir data/
"""
from __future__ import annotations

import argparse
import random
from collections import defaultdict
from pathlib import Path

from data import load_jsonl, save_jsonl


def categorize(question_text: str) -> str:
    q = question_text.lower()
    if "successful" in q:
        return "task_completion"
    if "possible" in q or "feasib" in q:
        return "feasibility"
    return "other"


def stratified_split(
    rows: list[dict], val_ratio: float = 0.05, seed: int = 42,
) -> tuple[list[dict], list[dict]]:
    """Split rows into train/val, stratified by (category, answer_letter)."""
    rng = random.Random(seed)

    # Group by stratum
    strata: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        cat = categorize(row["question_text"])
        ans = row["answer_letter"]
        key = f"{cat}_{ans}"
        strata[key].append(row)

    train, val = [], []
    for key in sorted(strata.keys()):
        group = strata[key]
        rng.shuffle(group)
        n_val = max(1, round(len(group) * val_ratio))
        val.extend(group[:n_val])
        train.extend(group[n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    return train, val


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified 95/5 split for RoboVQA")
    ap.add_argument("--src", required=True, help="Source JSONL with all 252 examples")
    ap.add_argument("--out-dir", required=True, help="Output directory for split files")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_jsonl(args.src)
    print(f"Loaded {len(rows)} examples from {args.src}")

    train, val = stratified_split(rows, val_ratio=0.05, seed=args.seed)
    print(f"Split: {len(train)} train, {len(val)} val")

    # Print stratum breakdown
    for split_name, split_data in [("train", train), ("val", val)]:
        cats: dict[str, int] = defaultdict(int)
        for row in split_data:
            cat = categorize(row["question_text"])
            cats[cat] += 1
        print(f"  {split_name}: {dict(cats)}")

    out_dir = Path(args.out_dir)
    train_path = out_dir / f"train_{len(train)}.jsonl"
    val_path = out_dir / f"val_{len(val)}.jsonl"
    save_jsonl(train, train_path)
    save_jsonl(val, val_path)
    print(f"Saved: {train_path}, {val_path}")


if __name__ == "__main__":
    main()
