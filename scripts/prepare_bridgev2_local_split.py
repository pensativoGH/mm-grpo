#!/usr/bin/env python3
"""Prepare local BridgeV2 train/val JSONL manifests from the local RL dataset."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path


ROOT = Path("/home/pensativo/code/MME-Benchmark")
BRIDGE_RL_QA_JSON = ROOT / "data/hf/Cosmos-Reason1-RL-Dataset/bridgev2/bridgev2_rl_qa_pairs.json"
BRIDGE_VIDEO_ROOT = ROOT / "roboqa_grpo_tool_use/data/cosmos_reason1_videos/bridgev2"


def _write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_rows() -> list[dict]:
    data = json.loads(BRIDGE_RL_QA_JSON.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for idx, ex in enumerate(data):
        qa = ex["qa_pairs"]
        rows.append(
            {
                "id": f"bridgev2|{idx}",
                "video_path": str(BRIDGE_VIDEO_ROOT / ex["video"]),
                "question_text": qa["question"],
                "answer_letter": str(qa["answer"]).strip().upper(),
                "meta": {
                    "dataset_name": "bridgev2",
                    "task_type": "next_action_prediction",
                    "index2ans": {str(k).upper(): str(v) for k, v in qa["index2ans"].items()},
                },
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare local BridgeV2 95/5 train/val split.")
    ap.add_argument("--out-dir", default="data")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--val-ratio", type=float, default=0.05)
    args = ap.parse_args()

    rows = _load_rows()
    rng = random.Random(args.seed)
    rng.shuffle(rows)

    n_val = max(1, round(len(rows) * float(args.val_ratio)))
    val_rows = rows[:n_val]
    train_rows = rows[n_val:]

    out_dir = Path(args.out_dir)
    train_path = out_dir / f"bridgev2_train_{len(train_rows)}.jsonl"
    val_path = out_dir / f"bridgev2_val_{len(val_rows)}.jsonl"
    _write_jsonl(train_rows, train_path)
    _write_jsonl(val_rows, val_path)

    print(
        json.dumps(
            {
                "total_rows": len(rows),
                "train_rows": len(train_rows),
                "val_rows": len(val_rows),
                "train_path": str(train_path),
                "val_path": str(val_path),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
