"""Framework-agnostic prepared JSONL / Parquet multimodal chat dataset source."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from .honey_vqa import _resolve_images
from .split_files import split_files, stream_rows
from .registry import BaseDatasetSource, register_dataset_class


def _read_jsonl(shards, start, limit):
    path = Path(shards[0][0])
    with path.open("rb") as stream:
        stream.seek(start)
        while limit != 0 and (line := stream.readline()):
            if not line.strip():
                continue
            row = json.loads(line)
            yield stream.tell(), {
                "messages": row["messages"],
                "images": _resolve_images(row.get("images"), path.parent),
            }
            if limit is not None:
                limit -= 1


def iter_chat_file_records(
    shards: list[tuple[str, int]] | tuple[tuple[str, int], ...],
    limit: int | None,
) -> Iterator[dict[str, Any]]:
    def _all_rows() -> Iterator[dict[str, Any]]:
        for filename, _ in shards:
            p = Path(filename)
            for row in stream_rows(p):
                yield {
                    "messages": row["messages"],
                    "images": _resolve_images(row.get("images"), p.parent),
                }

    yield from islice(_all_rows(), limit)


@register_dataset_class("chat_files")
class ChatFilesSource(BaseDatasetSource):
    """Prepared JSONL or Parquet multimodal conversation file(s)."""

    def seekable_reader(self, shards):
        if len(shards) == 1 and Path(shards[0][0]).suffix.lower() == ".jsonl":
            return _read_jsonl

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
        files = split_files(self.path, self.split, (".jsonl", ".parquet"))
        return [(str(p), p.stat().st_mtime_ns) for p in files]

    def generator_and_kwargs(
        self, limit: int | None = None
    ) -> tuple[Callable[..., Iterator[dict[str, Any]]], dict[str, Any]]:
        if limit is not None and limit < 1:
            raise ValueError("ChatFilesSource sample limit must be positive")
        shards: list[tuple[str, int]] | tuple[tuple[str, int], ...] = self._discover_shards()
        if limit is not None:
            shards = tuple(shards)
        return iter_chat_file_records, {"shards": shards, "limit": limit}
