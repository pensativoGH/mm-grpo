from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

from PIL import Image


def find_ffmpeg() -> str:
    """Find ffmpeg binary, falling back to imageio-ffmpeg."""
    import shutil

    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass
    return "ffmpeg"


def frame_cache_dir(cache_root: str | Path, video_path: str | Path, fps: int) -> Path:
    src = str(Path(video_path).resolve())
    digest = hashlib.sha1(src.encode("utf-8")).hexdigest()[:16]
    return Path(cache_root) / f"fps{int(fps)}" / digest


def _select_frame_paths(frame_paths: list[Path], max_frames: int) -> list[Path]:
    if not frame_paths:
        return frame_paths
    if max_frames <= 0 or len(frame_paths) <= max_frames:
        return frame_paths
    if max_frames == 1:
        return [frame_paths[0]]
    indices = [int(i * (len(frame_paths) - 1) / (max_frames - 1)) for i in range(max_frames)]
    return [frame_paths[i] for i in indices]


def ensure_cached_frames(
    video_path: str | Path,
    *,
    fps: int,
    cache_root: str | Path,
) -> Path:
    video_path = str(video_path)
    out_dir = frame_cache_dir(cache_root, video_path, fps)
    done_fp = out_dir / "_SUCCESS"
    if done_fp.exists():
        return out_dir

    ffmpeg = find_ffmpeg()
    out_dir.mkdir(parents=True, exist_ok=True)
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
            raise RuntimeError(f"No frames extracted from {video_path} at {fps} fps")
        for src in frame_paths:
            dst = out_dir / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())

    meta = {"video_path": video_path, "fps": int(fps), "n_frames": len(list(out_dir.glob("frame_*.jpg")))}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    done_fp.write_text("ok\n", encoding="utf-8")
    return out_dir


def load_frames(
    video_path: str | Path,
    *,
    fps: int,
    max_frames: int = 0,
    cache_root: str | Path | None = None,
) -> list[Image.Image]:
    if cache_root:
        frame_dir = ensure_cached_frames(video_path, fps=fps, cache_root=cache_root)
        frame_paths = sorted(frame_dir.glob("frame_*.jpg"))
    else:
        ffmpeg = find_ffmpeg()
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
                raise RuntimeError(f"No frames extracted from {video_path} at {fps} fps")
            frame_paths = _select_frame_paths(frame_paths, max_frames)
            return [Image.open(fp).convert("RGB") for fp in frame_paths]

    if not frame_paths:
        raise RuntimeError(f"No cached frames found for {video_path} at {fps} fps")
    frame_paths = _select_frame_paths(frame_paths, max_frames)
    return [Image.open(fp).convert("RGB") for fp in frame_paths]
