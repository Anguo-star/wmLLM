"""Materialize registered SFT dataset sources for both preparation and training."""

import importlib
import os
from collections import deque
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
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


def _read_local_image(path):
    try:
        return Path(path).read_bytes()
    except OSError:
        return None  # Let Swift handle an unreadable path through its normal error policy.


def submit_images(row, files):
    """Queue local reads and return a callable that collects them in camera order."""
    reads = []
    for image in row.get("images") or ():
        if isinstance(image, dict) and "bytes" in image and not image["bytes"]:
            path = image.get("path")
            if path and os.path.isabs(path):
                reads.append((image, files.submit(_read_local_image, path)))

    def collect():
        for image, read in reads:
            image["bytes"] = read.result()
        return row

    return collect


def prefetch(rows, depth):
    """Advance a single ordered stream in the background with bounded lookahead."""
    end = object()
    rows = iter(rows)
    with ThreadPoolExecutor(max_workers=1) as producer:
        ready = deque(producer.submit(next, rows, end) for _ in range(depth))
        while (row := ready.popleft().result()) is not end:
            ready.append(producer.submit(next, rows, end))
            yield row


def _iter_stream_records(stream_workers, rows=None, **kwargs):
    records = iter(rows) if rows is not None else _iter_swift_records(**kwargs)
    if stream_workers == 1:
        yield from records
        return

    with ThreadPoolExecutor(max_workers=stream_workers) as files:
        reads = (submit_images(row, files) for row in records)
        for collect in prefetch(reads, stream_workers):
            yield collect()


def materialize(spec: DatasetSpec, *, limit=None, num_proc=1, streaming=False, sync=nullcontext, prefetch_images=True):
    """Open or build one split. Training supplies its distributed synchronization context."""
    source = create_dataset_source(spec, validate=True)
    if streaming and spec.read_workers is not None and "read_workers" not in spec.options:
        source.read_workers = spec.read_workers
    workers = source.read_workers if prefetch_images else 1
    if isinstance(source, PreparedArrowSource):
        dataset = source.open(limit)
        if not streaming or workers == 1:
            return dataset.to_iterable_dataset() if streaming else dataset
        return IterableDataset.from_generator(
            _iter_stream_records, gen_kwargs={"rows": dataset, "stream_workers": workers},
            features=dataset.features,
        )

    gen_fn, gen_kwargs = source.generator_and_kwargs(limit=limit)
    bridge_kwargs = {
        "gen_module": gen_fn.__module__,
        "gen_func": gen_fn.__name__,
        **gen_kwargs,
    }
    if streaming:
        return IterableDataset.from_generator(
            _iter_stream_records,
            gen_kwargs=dict(bridge_kwargs, stream_workers=workers),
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
