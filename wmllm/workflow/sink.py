"""Thread-safe JSONL trajectory sink feeding SFT distillation and state-change labeling."""

from __future__ import annotations

import json
import threading
from pathlib import Path

from wmllm.api.types import EpisodeRecord


class TrajectorySink:
    """Appends completed EpisodeRecords to a JSONL file atomically per line."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._count = 0

    @property
    def count(self) -> int:
        return self._count

    def write(self, record: EpisodeRecord) -> None:
        line = json.dumps(record.to_dict(), ensure_ascii=False) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(line)
                stream.flush()
            self._count += 1
