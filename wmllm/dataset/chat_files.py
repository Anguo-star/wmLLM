"""Framework-agnostic prepared JSONL / Parquet multimodal chat dataset source."""

from __future__ import annotations

import json
import os
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from .honey_vqa import _resolve_images
from .registry import BaseDatasetSource, register_dataset_class


def _read_file_rows(path: Path) -> Iterator[dict[str, Any]]:
    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)
        columns = ["messages", "images"] if "images" in parquet.schema_arrow.names else ["messages"]
        for batch in parquet.iter_batches(batch_size=16, columns=columns):
            yield from batch.to_pylist()
    else:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)


def iter_chat_file_records(
    shards: list[tuple[str, int]] | tuple[tuple[str, int], ...],
    limit: int | None,
) -> Iterator[dict[str, Any]]:
    def _all_rows() -> Iterator[dict[str, Any]]:
        for filename, _ in shards:
            p = Path(filename)
            for row in _read_file_rows(p):
                yield {
                    "messages": row["messages"],
                    "images": _resolve_images(row.get("images"), p.parent),
                }

    yield from islice(_all_rows(), limit)


@register_dataset_class("chat_files")
class ChatFilesSource(BaseDatasetSource):
    """Prepared JSONL or Parquet multimodal conversation file(s)."""

    def validate(self) -> None:
        p = self.path.expanduser()
        if not p.exists():
            raise FileNotFoundError(
                f"Dataset 'chat_files' path does not exist: {p}. "
                "Update datasets in your training YAML or override --DATASET_PATH.chat_files=..."
            )
        if p.is_file():
            if p.suffix.lower() not in {".jsonl", ".parquet"}:
                raise ValueError(f"Dataset 'chat_files' expects .jsonl or .parquet, got {p}")
            if p.stat().st_size == 0:
                raise ValueError(f"Dataset 'chat_files' file is empty: {p}")

    def _discover_shards(self) -> list[tuple[str, int]]:
        p = self.path.expanduser().resolve()
        if p.is_file():
            return [(str(p), p.stat().st_mtime_ns)]
        files: list[Path] = []
        for dirpath, dirnames, filenames in os.walk(p):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for fname in sorted(filenames):
                if not fname.startswith(".") and Path(fname).suffix.lower() in {".jsonl", ".parquet"}:
                    files.append(Path(dirpath) / fname)
        if not files:
            raise ValueError(f"No .jsonl or .parquet files found in {p}")
        return [(str(f), f.stat().st_mtime_ns) for f in files]

    def generator_and_kwargs(
        self, limit: int | None = None
    ) -> tuple[Callable[..., Iterator[dict[str, Any]]], dict[str, Any]]:
        if limit is not None and limit < 1:
            raise ValueError("ChatFilesSource sample limit must be positive")
        shards: list[tuple[str, int]] | tuple[tuple[str, int], ...] = self._discover_shards()
        if limit is not None:
            shards = tuple(shards)
        return iter_chat_file_records, {"shards": shards, "limit": limit}
