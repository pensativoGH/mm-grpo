#!/usr/bin/env python3
"""Prepare local Cosmos Reason1 eval JSONL files."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.ipc as ipc


ROOT = Path("/home/pensativo/code/MME-Benchmark")
BRIDGE_RL_QA_JSON = ROOT / "data/hf/Cosmos-Reason1-RL-Dataset/bridgev2/bridgev2_rl_qa_pairs.json"
BRIDGE_BENCH_ARROW = (
    ROOT
    / "roboqa_grpo_tool_use/data/cosmos_reason1_raw/Cosmos-Reason1-Benchmark/bridgev2/benchmark/data-00000-of-00001.arrow"
)
BRIDGE_VIDEO_ROOT = ROOT / "roboqa_grpo_tool_use/data/cosmos_reason1_videos/bridgev2"
ROBOFAIL_ARROW = (
    ROOT
    / "roboqa_grpo_tool_use/data/cosmos_reason1_raw/Cosmos-Reason1-Benchmark/robofail/benchmark/data-00000-of-00001.arrow"
)
ROBOFAIL_VIDEO_ROOT = ROOT / "roboqa_grpo_tool_use/data/cosmos_reason1_videos/robofail_benchmark"


def _write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _bridge_rl_rows(n: int) -> list[dict]:
    data = json.loads(BRIDGE_RL_QA_JSON.read_text(encoding="utf-8"))
    rows: list[dict] = []
    for idx, ex in enumerate(data[:n]):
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


def _bridge_benchmark_rows(n: int) -> list[dict]:
    with pa.memory_map(str(BRIDGE_BENCH_ARROW), "r") as source:
        table = ipc.open_stream(source).read_all()
    items = table.to_pylist()
    if n > 0:
        items = items[:n]
    rows: list[dict] = []
    for idx, ex in enumerate(items):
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


def _robofail_rows(n: int) -> list[dict]:
    with pa.memory_map(str(ROBOFAIL_ARROW), "r") as source:
        table = ipc.open_stream(source).read_all()
    items = table.to_pylist()
    if n > 0:
        items = items[:n]
    rows: list[dict] = []
    for idx, ex in enumerate(items):
        qa = ex["qa_pairs"]
        rows.append(
            {
                "id": f"robofail|{idx}",
                "video_path": str(ROBOFAIL_VIDEO_ROOT / ex["video"]),
                "question_text": qa["question"],
                "answer_letter": str(qa["answer"]).strip().upper(),
                "meta": {
                    "dataset_name": "robofail",
                    "task_type": qa.get("task", ""),
                    "index2ans": {str(k).upper(): str(v) for k, v in qa["index2ans"].items()},
                },
            }
        )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare eval JSONL files for bridgev2 and robofail.")
    ap.add_argument("--n", type=int, default=2, help="0 means all available rows.")
    ap.add_argument("--variant", choices=["smoke", "benchmark"], default="smoke")
    ap.add_argument("--out-dir", default="runs/cosmos_reason1_smoke_inputs")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if args.variant == "benchmark":
        bridge_rows = _bridge_benchmark_rows(int(args.n))
    else:
        bridge_rows = _bridge_rl_rows(int(args.n))
    robofail_rows = _robofail_rows(int(args.n))

    _write_jsonl(bridge_rows, out_dir / "bridgev2_smoke.jsonl")
    _write_jsonl(robofail_rows, out_dir / "robofail_smoke.jsonl")

    summary = {
        "out_dir": str(out_dir),
        "bridgev2_n": len(bridge_rows),
        "robofail_n": len(robofail_rows),
        "bridgev2_video_root": str(BRIDGE_VIDEO_ROOT),
        "robofail_video_root": str(ROBOFAIL_VIDEO_ROOT),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
