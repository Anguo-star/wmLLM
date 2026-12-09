"""Thread-safe JSONL trajectory sink for closed-loop evaluation, RL rollouts, and SFT curation."""

from __future__ import annotations

import base64
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wmllm.api.types import CameraFrame, EpisodeRecord


class TrajectorySink:
    """Appends completed EpisodeRecords to a JSONL file atomically per line."""

    def __init__(
        self,
        path: str | Path,
        *,
        save_frames: bool = False,
        frames_dir: str | Path | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames_dir: Path | None = (
            Path(frames_dir)
            if frames_dir is not None
            else (self.path.parent / "frames" if save_frames else None)
        )
        if self.frames_dir is not None:
            self.frames_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def persist_frames(
        self,
        episode_id: str,
        turn_index: int,
        frames: Sequence[CameraFrame],
    ) -> tuple[dict[str, Any], ...]:
        """Convert frames to metadata dicts, optionally writing inline base64 images to disk."""
        if self.frames_dir is None:
            return tuple(f.to_metadata_dict() for f in frames)

        saved: list[dict[str, Any]] = []
        for frame in frames:
            meta = frame.to_metadata_dict()
            if frame.path is None and frame.image_base64 is not None:
                ext = ".png" if "png" in (frame.mime_type or "").lower() else ".jpg"
                safe_cam = "".join(c if c.isalnum() or c in "_-" else "_" for c in frame.camera)
                out_file = self.frames_dir / f"{episode_id}_t{turn_index:02d}_{safe_cam}{ext}"
                b64 = frame.image_base64.strip()
                if b64.startswith("data:") and "," in b64:
                    b64 = b64.split(",", 1)[1]
                out_file.write_bytes(base64.b64decode(b64))
                meta["path"] = str(out_file.resolve())
            saved.append(meta)
        return tuple(saved)

    def write(self, record: EpisodeRecord) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
            self._count += 1
