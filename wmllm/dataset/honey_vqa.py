"""Framework-agnostic Honey-Data-V2 Parquet multimodal dialogue dataset."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from itertools import islice
from pathlib import Path
from typing import Any

from .split_files import split_files, stream_rows, shuffled_locations
from .registry import BaseDatasetSource, register_dataset_class

_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "gpt": "assistant",
    "assistant": "assistant",
    "bot": "assistant",
    "system": "system",
}


def _normalize_messages(raw_messages: Any) -> list[dict[str, str]] | None:
    if not isinstance(raw_messages, list) or not raw_messages:
        return None
    normalized: list[dict[str, str]] = []
    for item in raw_messages:
        if not isinstance(item, dict):
            return None
        raw_role = item.get("role") if "role" in item else item.get("from")
        content = item.get("content") if "content" in item else item.get("value")
        if not isinstance(raw_role, str) or not isinstance(content, str):
            return None
        role = _ROLE_MAP.get(raw_role.strip().lower())
        if role is None:
            return None
        normalized.append({"role": role, "content": content})
    if not normalized or normalized[-1]["role"] != "assistant":
        return None
    return normalized


def _resolve_images(raw_images: Any, base_dir: Path) -> list[Any]:
    if not raw_images:
        return []
    # Defer symlink traversal to the parallel file reads. Resolving each path here serializes metadata I/O.
    base_dir = base_dir.absolute()
    resolved: list[Any] = []
    for item in raw_images:
        if isinstance(item, dict):
            item = item.get("bytes") or item.get("path")
            if not item:
                raise ValueError(f"Empty image entry in Parquet under {base_dir}")
        if isinstance(item, (bytes, bytearray, memoryview)):
            resolved.append({"bytes": bytes(item), "path": None})
        else:
            resolved.append({"bytes": None, "path": str(base_dir / item)})
    return resolved


def iter_honey_vqa_records(shards: list[tuple[str, int]] | tuple[tuple[str, int], ...], limit: int | None) -> Iterator[dict[str, Any]]:
    def _dialogues() -> Iterator[dict[str, Any]]:
        for filename, _ in shards:
            shard = Path(filename)
            for row in stream_rows(shard, columns=["data", "images"], batch_size=16):
                images = _resolve_images(row.get("images"), shard.parent)
                for dialogue in row.get("data") or []:
                    raw_msgs = dialogue.get("messages") if isinstance(dialogue, dict) else None
                    messages = _normalize_messages(raw_msgs)
                    if messages is not None:
                        yield {"messages": messages, "images": images}

    yield from islice(_dialogues(), limit)


def _dialogue_locations(path):
    """Locate individual dialogues using the annotation column only."""
    import numpy as np
    import pyarrow.compute as pc
    from pyarrow.parquet import ParquetFile

    groups = []
    with ParquetFile(path) as parquet:
        # The list offsets survive a single-leaf projection. Honey's turn count
        # is much smaller than the messages or embedded images in each row.
        paths = [parquet.schema.column(i).path for i in range(len(parquet.schema))]
        leaf = next((path for path in paths if path.startswith("data.") and path.endswith(".n_turns")), "data")
        for group in range(parquet.num_row_groups):
            data = parquet.read_row_group(group, columns=[leaf]).column("data")
            counts = pc.fill_null(pc.list_value_length(data), 0).to_numpy().astype(np.int64)
            rows = np.repeat(np.arange(len(counts)), counts)
            starts = np.repeat(counts.cumsum() - counts, counts)
            groups.append(np.column_stack((np.full(len(rows), group), rows, np.arange(len(rows)) - starts)))
    return np.concatenate(groups).astype(np.int32) if groups else np.empty((0, 3), dtype=np.int32)


def iter_shuffled_honey_records(shards, limit, seed, read_workers=4):
    for _, record in _read_shuffled(shards, limit, seed, read_workers, start=0):
        yield record


def _read_shuffled(shards, limit, seed, read_workers, start):
    from pyarrow.parquet import ParquetFile

    @lru_cache(maxsize=1)
    def read_group(filename, group):
        with ParquetFile(filename) as parquet:
            return parquet.read_row_group(group, columns=["data", "images"])

    def read_dialogue(location):
        filename, (group, row, dialogue) = location
        table = read_group(filename, int(group))
        data = table["data"][int(row)].as_py()[int(dialogue)]
        messages = _normalize_messages(data.get("messages")) if isinstance(data, dict) else None
        if messages is not None:
            images = _resolve_images(table["images"][int(row)].as_py(), Path(filename).parent)
            return {"messages": messages, "images": images}

    locations = shuffled_locations(shards, _dialogue_locations, seed, index_workers=16, start=start)
    # Refill one slot per result. A slow Parquet read must not hold up the next window.
    with ThreadPoolExecutor(max_workers=read_workers) as pool:
        pending = deque()
        while limit != 0:
            window = read_workers * 2 if limit is None else min(read_workers * 2, limit)
            for location in islice(locations, window - len(pending)):
                pending.append(pool.submit(read_dialogue, location))
            if not pending:
                return
            record = pending.popleft().result()
            start += 1  # Malformed dialogues consume a shuffled position too.
            if record is not None:
                yield start, record
                if limit is not None:
                    limit -= 1


@register_dataset_class("honey_vqa")
class HoneyVQASource(BaseDatasetSource):
    """Local Honey-Data-V2 (or compatible ShareGPT Parquet VQA) dataset source."""

    def seekable_reader(self, shards):
        if self.global_shuffle:
            return _read_shuffled

    def __init__(
        self,
        path: str | Path,
        *,
        split: str = "train",
        seed: int = 42,
        pattern: str | None = None,
        global_shuffle: bool = False,
        read_workers: int = 4,
    ) -> None:
        super().__init__(path, split=split, seed=seed)
        self.pattern = pattern
        self.global_shuffle = global_shuffle
        if read_workers < 1:
            raise ValueError("HoneyVQA read_workers must be positive")
        self.read_workers = read_workers

    def validate(self) -> None:
        resolved = self.path.expanduser()
        if not resolved.exists():
            raise FileNotFoundError(
                f"Dataset 'honey_vqa' path does not exist: {resolved}. "
                "Update datasets in your training YAML or override --DATASET_PATH.honey_vqa=..."
            )
        if resolved.is_file() and resolved.suffix.lower() != ".parquet":
            raise ValueError(f"Dataset 'honey_vqa' file must be .parquet, got {resolved}")

    def _discover_shards(self) -> list[tuple[str, int]]:
        root = self.path.expanduser().absolute()
        patterns = []
        if (root / "README.md").is_file() and root.name not in {"train", "test", "val", "validation"}:
            from datasets.data_files import sanitize_patterns
            from datasets.utils.metadata import MetadataConfigs
            from huggingface_hub import DatasetCard

            configs = MetadataConfigs.from_dataset_card_data(DatasetCard.load(root / "README.md").data)
            for config in configs.values():
                if "data_files" in config:
                    declared = sanitize_patterns(config["data_files"])
                    requested = "validation" if self.split == "val" else self.split
                    patterns.extend(declared.get(requested, []))
            if configs and all("data_files" in c for c in configs.values()) and not patterns:
                raise ValueError(f"No {self.split!r} split declared in {root}/README.md")
        files = split_files(root, self.split, (".parquet",), self.pattern, patterns=patterns or None)
        return [(str(p), p.stat().st_mtime_ns) for p in files]

    def generator_and_kwargs(
        self, limit: int | None = None
    ) -> tuple[Callable[..., Iterator[dict[str, Any]]], dict[str, Any]]:
        if limit is not None and limit < 1:
            raise ValueError("HoneyVQASource sample limit must be positive")
        shards: list[tuple[str, int]] | tuple[tuple[str, int], ...] = self._discover_shards()
        if self.global_shuffle:
            return iter_shuffled_honey_records, {"shards": tuple(shards), "limit": limit, "seed": self.seed,
                                                "read_workers": self.read_workers}
        if limit is not None:
            shuffled = list(shards)
            random.Random(self.seed).shuffle(shuffled)
            shards = tuple(shuffled)
        return iter_honey_vqa_records, {"shards": shards, "limit": limit}
