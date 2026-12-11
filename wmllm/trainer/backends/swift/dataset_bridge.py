"""Universal Swift dataset bridge backed by wmllm.dataset registry."""

from __future__ import annotations

import os
from functools import partial

from swift.dataset import DatasetMeta, EncodePreprocessor, register_dataset
from swift.dataset.loader import DatasetLoader
from swift.utils import safe_ddp_context

from wmllm.dataset import DatasetSpec, deserialize_dataset_specs
from wmllm.dataset.materialize import materialize

_REGISTERED_SPECS: dict[str, DatasetSpec] = {}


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
    if any(s.name == "fineart_fast" and s.options.get("task_stratified") for s in specs):
        from swift.pipelines.train import sft

        sft.EncodePreprocessor = _CoveragePreprocessor
    return registered_ids


if _raw_specs := os.environ.get("WM_DATASET_SPECS"):
    register_swift_dataset_specs(deserialize_dataset_specs(_raw_specs))
