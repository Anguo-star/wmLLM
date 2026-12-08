"""Universal Swift dataset bridge backed by wmllm.dataset registry."""

from __future__ import annotations

import importlib
from pathlib import Path
import os
from collections.abc import Iterator
from typing import Any

from datasets import Dataset, IterableDataset
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.loader import DatasetLoader
from swift.utils import safe_ddp_context

from wmllm.dataset import DatasetSpec, PreparedArrowSource, create_dataset_source, deserialize_dataset_specs
from wmllm.dataset.prepared_arrow import reuse_or_build, snapshot_key, wait_for_import
from wmllm.trainer.backends.swift.dataset_format import SWIFT_MULTIMODAL_FEATURES, swift_images

_REGISTERED_SPECS: dict[str, DatasetSpec] = {}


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


class WmSwiftDatasetLoader(DatasetLoader):
    """Generic Swift DatasetLoader delegating to any registered wmllm.dataset class."""

    def load(self, dataset_syntax, dataset_meta, *, use_hf=None):
        del use_hf
        swift_id = dataset_meta.dataset_name
        spec = _REGISTERED_SPECS.get(swift_id)
        if spec is None:
            raise KeyError(f"Dataset {swift_id!r} was not registered in WM_DATASET_SPECS")

        syntax_limit = getattr(dataset_syntax, "dataset_sample", None)
        if syntax_limit is not None and syntax_limit < 1:
            raise ValueError(f"Dataset #{syntax_limit} sample_size for {swift_id!r} must be positive")
        limit = spec.samples if syntax_limit is None else syntax_limit

        source = create_dataset_source(spec, validate=True)
        if isinstance(source, PreparedArrowSource):
            dataset = source.open(limit)
            return dataset.to_iterable_dataset() if self.streaming else dataset

        gen_fn, gen_kwargs = source.generator_and_kwargs(limit=limit)
        bridge_kwargs = {
            "gen_module": gen_fn.__module__,
            "gen_func": gen_fn.__name__,
            **gen_kwargs,
        }
        if self.streaming:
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
                num_proc=1 if limit is not None else self.num_proc,
                cache_dir=cache_dir,
            )

        prepared_dir = os.environ.get("prepared_data_dir")
        if prepared_dir and spec.name in {"fineart_fast", "honey_vqa"}:
            mount = Path(os.environ["WM_AG_DATA"]).resolve().parent
            key = snapshot_key(spec.name, spec.split, gen_fn, gen_kwargs, mount)
            rebuild = os.environ.get("rebuild_dataset", "false").lower() == "true"
            if not rebuild:
                wait_for_import(prepared_dir, key)
            with safe_ddp_context(None, True):
                return reuse_or_build(prepared_dir, key, build, rebuild and int(os.environ.get("RANK", 0)) == 0)
        with safe_ddp_context(None, True):
            return build()



def register_swift_dataset_specs(specs: list[DatasetSpec]) -> list[str]:
    """Register a list of DatasetSpecs into Swift's global dataset registry."""
    registered_ids: list[str] = []
    for idx, spec in enumerate(specs):
        swift_id = spec.swift_id or f"{spec.name}_{spec.split}_{idx}"
        normalized = DatasetSpec(
            name=spec.name,
            path=spec.path,
            split=spec.split,
            samples=spec.samples,
            weight=spec.weight,
            options=dict(spec.options),
            seed=spec.seed,
            swift_id=swift_id,
        )
        _REGISTERED_SPECS[swift_id] = normalized
        register_dataset(
            DatasetMeta(
                dataset_name=swift_id,
                ms_dataset_id=swift_id,
                hf_dataset_id=swift_id,
                loader=WmSwiftDatasetLoader,
            ),
            exist_ok=True,
        )
        registered_ids.append(swift_id)
    return registered_ids


if _raw_specs := os.environ.get("WM_DATASET_SPECS"):
    register_swift_dataset_specs(deserialize_dataset_specs(_raw_specs))
