"""Universal Swift dataset bridge backed by wmllm.dataset registry."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from functools import partial, wraps

from swift.dataset import DatasetMeta, EncodePreprocessor, register_dataset
from swift.dataset.loader import DatasetLoader
from swift.utils import safe_ddp_context

from wmllm.dataset import DatasetSpec, deserialize_dataset_specs
from wmllm.dataset.materialize import materialize
from wmllm.trainer.sft import native_flags

_REGISTERED_SPECS: dict[str, DatasetSpec] = {}


def _configure_stream_prefetch():
    from swift.dataloader import DataLoaderDispatcher
    from swift.trainers.mixin import DataLoaderMixin

    build = DataLoaderMixin.get_train_dataloader
    if getattr(build, "_wm_stream_prefetch", False):
        return

    # Swift fills an omitted factor with 2 before constructing the trainer.
    auto_depth = "dataloader_prefetch_factor" not in native_flags(sys.argv[1:])

    @wraps(build)
    def get_train_dataloader(trainer, *args, **kwargs):
        loader = build(trainer, *args, **kwargs)
        if isinstance(loader, DataLoaderDispatcher):
            reader = loader.base_dataloader
            if loader.rank != 0:
                # These ranks only receive batches. Starting workers would read and discard the same images.
                reader.num_workers = 0
                reader.prefetch_factor = None
            elif reader.num_workers and auto_depth:
                # Prepare the next optimizer step while the current one runs on the GPUs.
                rounds = max(trainer.args.dataloader_prefetch_factor or 2, trainer.args.gradient_accumulation_steps)
                reader.prefetch_factor = rounds * loader.world_size
        return loader

    get_train_dataloader._wm_stream_prefetch = True
    DataLoaderMixin.get_train_dataloader = get_train_dataloader


class _CoveragePreprocessor(EncodePreprocessor):
    """Strict FineART encoding while retaining Swift's overlength skip for Honey dialogues."""

    def preprocess(self, row):
        from swift.template import MaxLengthError

        try:
            return super().preprocess(row)
        except MaxLengthError:
            source = _REGISTERED_SPECS.get(row.get("dataset"))
            if source is None or source.name != "honey_vqa":
                raise
            return None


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

        return materialize(spec, limit=limit, num_proc=self.num_proc, streaming=self.streaming,
                           sync=partial(safe_ddp_context, None, True))


def register_swift_dataset_specs(specs: list[DatasetSpec]) -> list[str]:
    """Register a list of DatasetSpecs into Swift's global dataset registry."""
    registered_ids: list[str] = []
    for idx, spec in enumerate(specs):
        swift_id = spec.swift_id or f"{spec.name}_{spec.split}_{idx}"
        normalized = replace(spec, swift_id=swift_id, options=dict(spec.options))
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
    if any(s.name == "fineart_fast" and s.options.get("task_stratified") for s in specs):
        from swift.pipelines.train import sft

        sft.EncodePreprocessor = _CoveragePreprocessor
    return registered_ids


if _raw_specs := os.environ.get("WM_DATASET_SPECS"):
    register_swift_dataset_specs(deserialize_dataset_specs(_raw_specs))
    if os.environ.get("TRAIN_BACKEND", "swift") == "swift":
        _configure_stream_prefetch()
