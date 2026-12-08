"""Materialize registered SFT dataset sources for both preparation and training."""

import importlib
import os
from collections.abc import Iterator
from contextlib import nullcontext
from pathlib import Path
from typing import Any

from datasets import Dataset, IterableDataset

from wmllm.dataset import DatasetSpec, PreparedArrowSource, create_dataset_source
from wmllm.dataset.prepared_arrow import reuse_or_build, snapshot_key, wait_for_import
from wmllm.trainer.backends.swift.dataset_format import SWIFT_MULTIMODAL_FEATURES, swift_images


def _iter_swift_records(
    gen_module: str,
    gen_func: str,
    **gen_kwargs: Any,
) -> Iterator[dict[str, Any]]:
    fn = getattr(importlib.import_module(gen_module), gen_func)
    for record in fn(**gen_kwargs):
        yield {
            "messages": record["messages"],
            "images": swift_images(record.get("images")),
        }


def materialize(spec: DatasetSpec, *, limit=None, num_proc=1, streaming=False, sync=nullcontext):
    """Open or build one split. Training supplies its distributed synchronization context."""
    source = create_dataset_source(spec, validate=True)
    if isinstance(source, PreparedArrowSource):
        dataset = source.open(limit)
        return dataset.to_iterable_dataset() if streaming else dataset

    gen_fn, gen_kwargs = source.generator_and_kwargs(limit=limit)
    bridge_kwargs = {
        "gen_module": gen_fn.__module__,
        "gen_func": gen_fn.__name__,
        **gen_kwargs,
    }
    if streaming:
        return IterableDataset.from_generator(
            _iter_swift_records,
            gen_kwargs=bridge_kwargs,
            features=SWIFT_MULTIMODAL_FEATURES,
        )

    def build(cache_dir=None):
        return Dataset.from_generator(
            _iter_swift_records,
            gen_kwargs=bridge_kwargs,
            features=SWIFT_MULTIMODAL_FEATURES,
            num_proc=1 if limit is not None else num_proc,
            cache_dir=cache_dir,
        )

    prepared_dir = os.environ.get("prepared_data_dir")
    if prepared_dir:
        mount = Path(os.environ["WM_AG_DATA"]).resolve().parent
        key = snapshot_key(spec.name, spec.split, gen_fn, gen_kwargs, mount, source_path=spec.path)
        rebuild = os.environ.get("rebuild_dataset", "false").lower() == "true"
        if not rebuild:
            wait_for_import(prepared_dir, key)
        with sync():
            return reuse_or_build(prepared_dir, key, build,
                                 rebuild and int(os.environ.get("RANK", 0)) == 0,
                                 namespace=(spec.name, spec.split))
    with sync():
        return build()
