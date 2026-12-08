"""Load prepared local chat files on Swift runtimes with older Arrow features."""

import json
import os
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, IterableDataset
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.loader import DatasetLoader
from swift.utils import safe_ddp_context

from wmllm.trainer.backends.swift.dataset_format import NATIVE_JSON_MESSAGES, SWIFT_MULTIMODAL_FEATURES, swift_images


def read_rows(path):
    if path.suffix.lower() == ".parquet":
        parquet = pq.ParquetFile(path)
        columns = ["messages", "images"] if "images" in parquet.schema_arrow.names else ["messages"]
        for batch in parquet.iter_batches(batch_size=16, columns=columns):
            yield from batch.to_pylist()
    else:
        with path.open() as stream:
            yield from (json.loads(line) for line in stream if line.strip())


def iter_prepared_rows(filename, mtime_ns, limit):
    # Including the modification time in generator arguments invalidates stale Arrow caches.
    path = Path(filename)
    for row in islice(read_rows(path), limit):
        yield {"messages": row["messages"], "images": swift_images(row.get("images"), path.parent)}


class PreparedChatLoader(DatasetLoader):
    def load(self, dataset_syntax, dataset_meta, *, use_hf=None):
        path = Path(dataset_syntax.dataset)
        limit = dataset_syntax.dataset_sample
        if limit is not None and limit < 1:
            raise ValueError("A prepared dataset #sample_size must be positive")
        kwargs = {"filename": str(path), "mtime_ns": path.stat().st_mtime_ns, "limit": limit}
        if self.streaming:
            return IterableDataset.from_generator(
                iter_prepared_rows, gen_kwargs=kwargs, features=SWIFT_MULTIMODAL_FEATURES,
            )
        with safe_ddp_context(None, True):
            return Dataset.from_generator(
                iter_prepared_rows, gen_kwargs=kwargs, features=SWIFT_MULTIMODAL_FEATURES,
            )


if not NATIVE_JSON_MESSAGES:
    for filename in json.loads(os.environ.get("WM_SWIFT_PREPARED_FILES", "[]")):
        register_dataset(DatasetMeta(dataset_path=filename, loader=PreparedChatLoader))
