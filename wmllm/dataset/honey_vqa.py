"""Framework-agnostic Honey-Data-V2 Parquet multimodal dialogue dataset."""

from __future__ import annotations

import random
from collections.abc import Callable, Iterator
from itertools import islice
from pathlib import Path
from typing import Any

from .split_files import split_files, stream_rows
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
    resolved: list[Any] = []
    for item in raw_images:
        if isinstance(item, dict):
            data = item.get("bytes")
            if data:
                resolved.append({"bytes": bytes(data), "path": None})
            elif item.get("path"):
                p = Path(item["path"])
                full = p if p.is_absolute() else (base_dir / p).resolve()
                resolved.append({"bytes": None, "path": str(full)})
            else:
                raise ValueError(f"Empty image entry in Parquet under {base_dir}")
        elif isinstance(item, (bytes, bytearray, memoryview)):
            resolved.append({"bytes": bytes(item), "path": None})
        else:
            p = Path(item)
            full = p if p.is_absolute() else (base_dir / p).resolve()
            resolved.append({"bytes": None, "path": str(full)})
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


@register_dataset_class("honey_vqa")
class HoneyVQASource(BaseDatasetSource):
    """Local Honey-Data-V2 (or compatible ShareGPT Parquet VQA) dataset source."""

    def __init__(
        self,
        path: str | Path,
        *,
        split: str = "train",
        seed: int = 42,
        pattern: str | None = None,
    ) -> None:
        super().__init__(path, split=split, seed=seed)
        self.pattern = pattern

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
        if limit is not None:
            shuffled = list(shards)
            random.Random(self.seed).shuffle(shuffled)
            shards = tuple(shuffled)
        return iter_honey_vqa_records, {"shards": shards, "limit": limit}
