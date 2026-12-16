"""Framework-agnostic dataset class registry for wmLLM."""

from __future__ import annotations

import importlib
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from .spec import DatasetSpec

_DATASET_CLASSES: dict[str, type[BaseDatasetSource]] = {}


class BaseDatasetSource(ABC):
    """Base contract for every configurable training/evaluation dataset class.

    Subclasses receive their explicit ``path`` and typed keyword ``options``
    directly in ``__init__`` rather than reading global environment variables.
    """

    read_workers: int = 4

    def __init__(
        self,
        path: str | Path,
        *,
        split: str = "train",
        seed: int = 42,
    ) -> None:
        self.path = Path(path)
        self.split = split
        self.seed = seed

    @abstractmethod
    def validate(self) -> None:
        """Fail-fast validation before training processes are spawned."""

    @abstractmethod
    def generator_and_kwargs(
        self, limit: int | None = None
    ) -> tuple[Callable[..., Iterator[dict[str, Any]]], dict[str, Any]]:
        """Return a top-level picklable generator function and Arrow-cacheable kwargs."""

    def iter_records(self, limit: int | None = None) -> Iterator[dict[str, Any]]:
        """Iterate normalized multimodal conversation records ``{'messages', 'images'}``."""
        fn, kwargs = self.generator_and_kwargs(limit=limit)
        return fn(**kwargs)

    def seekable_reader(self, shards):
        """Optional streaming reader yielding (next offset, record) from a saved offset."""
        return None


def register_dataset_class(name: str) -> Callable[[type[BaseDatasetSource]], type[BaseDatasetSource]]:
    """Decorator registering a DatasetSource class under ``name``."""
    if not name or not isinstance(name, str):
        raise ValueError("Dataset registration name must be a non-empty string")

    def decorator(cls: type[BaseDatasetSource]) -> type[BaseDatasetSource]:
        _DATASET_CLASSES[name] = cls
        return cls

    return decorator


def list_dataset_classes() -> list[str]:
    return sorted(_DATASET_CLASSES)


def get_dataset_class(name: str) -> type[BaseDatasetSource]:
    if ":" in name:
        module_name, class_name = name.split(":", 1)
        module = importlib.import_module(module_name)
        cls = getattr(module, class_name)
        if not isinstance(cls, type) or not issubclass(cls, BaseDatasetSource):
            raise TypeError(f"{name!r} must be a subclass of wmllm.dataset.BaseDatasetSource")
        return cls
    if name not in _DATASET_CLASSES:
        available = ", ".join(list_dataset_classes())
        raise ValueError(
            f"Unknown dataset class {name!r}. Registered classes: {available} "
            "(or pass 'package.module:ClassName')."
        )
    return _DATASET_CLASSES[name]


def create_dataset_source(spec: DatasetSpec, *, validate: bool = True) -> BaseDatasetSource:
    cls = get_dataset_class(spec.reader)
    try:
        source = cls(
            spec.path,
            split=spec.split,
            seed=spec.seed,
            **spec.options,
        )
    except TypeError as exc:
        raise ValueError(
            f"Invalid options for dataset {spec.name!r} ({cls.__name__}): {exc}"
        ) from exc
    if validate:
        try:
            source.validate()
        except FileNotFoundError as exc:
            if spec.name == spec.reader or source.path.exists():
                raise
            section = "val" if spec.split in {"val", "validation"} else "train"
            raise FileNotFoundError(
                f"Dataset {spec.name!r} ({spec.reader}) path does not exist: {source.path}. "
                f"Override --DATASET_PATH.{section}.{spec.name}=..."
            ) from exc
    return source
