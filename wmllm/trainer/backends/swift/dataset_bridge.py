"""Universal Swift dataset bridge backed by wmllm.dataset registry."""

from __future__ import annotations

import os
import sys
from dataclasses import replace
from functools import partial, wraps

from datasets import Dataset
from swift.dataset import (
    DatasetMeta,
    EncodePreprocessor,
    LazyLLMDataset,
    register_dataset,
)
from swift.dataset.loader import DatasetLoader
from swift.utils import safe_ddp_context

from wmllm.dataset import DatasetSpec, create_dataset_source, deserialize_dataset_specs
from wmllm.dataset.materialize import materialize
from wmllm.trainer.backends.swift.node_dispatch import NodeDispatcher, node_size
from wmllm.trainer.backends.swift.step_timing import attach_step_timing
from wmllm.trainer.sft import native_flags

_PACKED_READERS = {"spar_v4", "spar_v5", "spar_v6", "spar_v7", "wm_fast_v1"}
_REGISTERED_SPECS: dict[str, DatasetSpec] = {}


def _fixed_validation(spec: DatasetSpec | None) -> bool:
    return (spec is not None and spec.split == "validation" and spec.reader == "chat_files"
            and spec.samples is not None and os.getenv("TRAIN_BACKEND", "swift") == "swift")


def _configure_stream_prefetch():
    from swift.dataloader import DataLoaderDispatcher
    from swift.trainers.mixin import DataLoaderMixin

    from wmllm.trainer.backends.swift.stream_resume import checkpoint_stream

    build = DataLoaderMixin.get_train_dataloader
    if getattr(build, "_wm_stream_prefetch", False):
        return

    # Swift fills an omitted factor with 2 before constructing the trainer.
    auto_depth = "dataloader_prefetch_factor" not in native_flags(sys.argv[1:])

    @wraps(build)
    def get_train_dataloader(trainer, *args, **kwargs):
        if any(s.reader in _PACKED_READERS for s in _REGISTERED_SPECS.values()):
            from wmllm.trainer.backends.swift.packed_stream import (
                PackedStream,
                packed_loader,
            )

            if isinstance(trainer.train_dataset, PackedStream):
                loader = packed_loader(trainer, *args, **kwargs)
                attach_step_timing(trainer, loader)
                return loader
        loader = build(trainer, *args, **kwargs)
        if isinstance(loader, DataLoaderDispatcher):
            reader = loader.base_dataloader
            depth = trainer.args.dataloader_prefetch_factor or 2
            if auto_depth:
                depth = max(depth, trainer.args.gradient_accumulation_steps)
            group_by_length = getattr(trainer.args, "group_by_length", False)
            local = node_size(group_by_length)
            # Sequence-parallel dispatchers share inputs across ranks and keep their own routing.
            if local and type(loader) is DataLoaderDispatcher and hasattr(reader.dataset, "_wm_stream"):
                steps = trainer.args.gradient_accumulation_steps if group_by_length else None
                loader = NodeDispatcher(loader, local, depth, group_steps=steps,
                                        padding_free=trainer.template.padding_free)
            loader = checkpoint_stream(trainer, loader)
            if loader.rank != 0:
                # These ranks only receive batches. Starting workers would read and discard the same images.
                reader.num_workers = 0
                reader.prefetch_factor = None
            elif reader.num_workers and auto_depth:
                # Prepare the next optimizer step while the current one runs on the GPUs.
                reader.prefetch_factor = depth * loader.world_size
        attach_step_timing(trainer, loader)
        return loader

    get_train_dataloader._wm_stream_prefetch = True
    DataLoaderMixin.get_train_dataloader = get_train_dataloader


class _CoveragePreprocessor(EncodePreprocessor):
    """Skip overlength Honey dialogues while encoding all other sources strictly."""

    def __call__(self, dataset, **kwargs):
        if isinstance(dataset, Dataset) and len(dataset) and kwargs.get("strict"):
            spec = _REGISTERED_SPECS.get(dataset[0].get("dataset"))
            if spec and spec.reader in _PACKED_READERS:
                from wmllm.trainer.backends.swift.packed_stream import PackedStream

                return PackedStream(create_dataset_source(spec, validate=False), list(dataset), self.template)
            if _fixed_validation(spec):
                # Accelerate shards map-style indices before Swift opens images and encodes.
                return LazyLLMDataset(dataset, self.preprocess, strict=True, random_state=spec.seed)
        encoded = super().__call__(dataset, **kwargs)
        if node_size(group_by_length=True) and kwargs.get("strict") and not hasattr(dataset, "__len__"):
            workers = max((s.options.get("read_workers") or s.read_workers or 4
                           for s in _REGISTERED_SPECS.values() if s.split == "train"), default=4)
            encoded._wm_stream = dataset, self.preprocess, workers
        return encoded

    def preprocess(self, row, *, return_length=True):
        from swift.template import MaxLengthError

        # Arrow fills absent fields with null. Qwen4 checks key presence, including on user turns.
        for message in row.get("messages", ()):
            if message.get("loss") is None:
                message.pop("loss", None)
        try:
            return self.template.encode(row, return_length=return_length)
        except MaxLengthError:
            source = _REGISTERED_SPECS.get(row.get("dataset"))
            if source is None or source.reader != "honey_vqa":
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

        if spec.reader in _PACKED_READERS:
            if not self.streaming or not self.strict or limit is not None:
                raise ValueError("Packed SPAR needs streaming, strict and no dialogue limit")
            return Dataset.from_list(create_dataset_source(spec, validate=False).manifest())

        if self.streaming and self.strict and syntax_limit is None and _fixed_validation(spec):
            # Keep just the bounded validation manifest in memory, never the image payloads.
            rows = materialize(spec, limit=limit, streaming=True, prefetch_images=False)
            return Dataset.from_list(list(rows), features=rows.features)

        local_reads = self.streaming and self.strict and spec.split == "train" and node_size()
        return materialize(spec, limit=limit, num_proc=self.num_proc, streaming=self.streaming,
                           sync=partial(safe_ddp_context, None, True),
                           prefetch_images=not local_reads)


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
    if node_size() or any(s.reader in {"honey_vqa", *_PACKED_READERS} or _fixed_validation(s) for s in specs):
        from swift.pipelines.train import sft

        sft.EncodePreprocessor = _CoveragePreprocessor
    return registered_ids


if _raw_specs := os.environ.get("WM_DATASET_SPECS"):
    register_swift_dataset_specs(deserialize_dataset_specs(_raw_specs))
    if os.environ.get("TRAIN_BACKEND", "swift") == "swift":
        _configure_stream_prefetch()
