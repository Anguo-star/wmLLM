"""Optional episode evidence. Only physical simulator steps belong in the trajectory."""

import hashlib
import re
from contextlib import ExitStack

from . import results
from .types import BenchmarkError


def safe_name(value):
    """Keep a readable stem and distinguish punctuation, case and truncated suffixes."""
    stem = re.sub(r"[^a-zA-Z0-9_-]+", "-", value).strip("-_")[:80] or "run"
    return f"{stem}-{hashlib.sha256(value.encode()).hexdigest()[:16]}"


def supports_recording(req):
    return req.benchmark == "libero" or (req.benchmark, req.protocol) in {
        ("robotwin", "nanoastra"),
        ("inspatio", "public-mujoco"),
    }


def require_file(path):
    if not path.is_file() or path.is_symlink() or not path.stat().st_size:
        raise BenchmarkError(f"缺失或空的录制文件：{path.name}", "INCOMPLETE", 500)


def validate_artifacts(req, upstream, samples):
    if not supports_recording(req):
        return
    if req.protocol == "nanoastra":
        episodes = list(upstream.rglob("episode_*/result.json"))
        if len(episodes) != len(samples):
            raise BenchmarkError("nanoAstra 录制局数不完整", "INCOMPLETE", 500)
        for result in episodes:
            require_file(result)
            if req.save_trajectories:
                require_file(result.with_name("trace.json"))
            if req.save_videos:
                require_file(result.with_name("video.mp4"))
        return
    for row in samples:
        name = safe_name(row["id"])
        if req.save_trajectories:
            require_file(upstream / "trajectories" / f"{name}.jsonl")
        if req.save_videos:
            require_file(upstream / "videos" / f"{name}.mp4")


class Video:
    """Open on the first RGB frame so disabled recording needs no OpenCV installation."""

    def __init__(self, path):
        self.path = path
        self.writer = None

    def write(self, rgb):
        try:
            import cv2

            size = (rgb.shape[1], rgb.shape[0])
            if self.writer is None:
                self.path.parent.mkdir(exist_ok=True)
                self.size = size
                writer = cv2.VideoWriter(str(self.path), cv2.VideoWriter_fourcc(*"mp4v"), 20, size)
                if not writer.isOpened():
                    writer.release()
                    raise ValueError("mp4v 编码器不可用")
                self.writer = writer
            if self.size != size or rgb.ndim != 3 or rgb.shape[2] != 3:
                raise ValueError("RGB 画面尺寸不一致")
            self.writer.write(rgb[:, :, ::-1].copy())
        except Exception as exc:
            raise BenchmarkError(f"无法录制视频：{exc}", "VIDEO_ERROR", 500) from exc

    def close(self):
        if self.writer is not None:
            try:
                self.writer.release()
            except Exception as exc:
                raise BenchmarkError(f"无法完成视频：{exc}", "VIDEO_ERROR", 500) from exc
            require_file(self.path)


class EpisodeRecorder(ExitStack):
    def __init__(self, req, sink, sample_id, instruction):
        super().__init__()
        self.instruction = instruction
        self.reply = None
        self.trajectory = self.video = None
        if sink is None:
            return
        name = safe_name(sample_id)
        if req.save_trajectories:
            self.trajectory = sink.upstream / "trajectories" / f"{name}.jsonl"
            self.trajectory.parent.mkdir(exist_ok=True)
        if req.save_videos:
            self.video = Video(sink.upstream / "videos" / f"{name}.mp4")
            self.callback(self.video.close)

    def step(self, step, proprio, action, terminated):
        if self.trajectory:
            results.append(
                self.trajectory,
                {
                    "type": "step",
                    "step": step,
                    "instruction": self.instruction,
                    "proprio": proprio,
                    "action": action,
                    "terminated": bool(terminated),
                    "raw_reply": self.reply,
                },
            )

    def finish(self, steps, success, **extra):
        if self.trajectory:
            results.append(
                self.trajectory,
                {
                    "type": "final",
                    "steps": steps,
                    "success": bool(success),
                    **extra,
                },
            )
