#!/usr/bin/env python3
from __future__ import annotations

import argparse
import time
from pathlib import Path

from data import load_robovqa_examples
from frame_cache import ensure_cached_frames


def main() -> int:
    ap = argparse.ArgumentParser(description="Pre-extract video frames into a persistent fps-keyed cache.")
    ap.add_argument("--jsonl", action="append", required=True, help="Dataset JSONL path. Pass multiple times for train/val.")
    ap.add_argument("--fps", type=int, required=True)
    ap.add_argument("--cache-root", required=True)
    ap.add_argument("--video-root", default=None)
    args = ap.parse_args()

    examples = []
    for jsonl in args.jsonl:
        examples.extend(load_robovqa_examples(jsonl, video_root=args.video_root))

    seen: set[str] = set()
    unique_videos: list[str] = []
    for ex in examples:
        if ex.video_path in seen:
            continue
        seen.add(ex.video_path)
        unique_videos.append(ex.video_path)

    cache_root = Path(args.cache_root)
    cache_root.mkdir(parents=True, exist_ok=True)
    print(f"Videos: {len(unique_videos)} unique at fps={args.fps}", flush=True)
    print(f"Cache root: {cache_root}", flush=True)

    t0 = time.time()
    for idx, video_path in enumerate(unique_videos, start=1):
        ensure_cached_frames(video_path, fps=args.fps, cache_root=cache_root)
        if idx == 1 or idx % 10 == 0 or idx == len(unique_videos):
            dt = time.time() - t0
            rate = dt / idx if idx else 0.0
            eta_min = max(0.0, (len(unique_videos) - idx) * rate / 60.0)
            print(f"[{idx}/{len(unique_videos)}] eta={eta_min:.1f}m", flush=True)

    print(f"Done in {(time.time() - t0) / 60.0:.1f} minutes", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
