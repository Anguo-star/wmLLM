"""Read local Honey-Data-V2 Parquet as Swift multimodal conversations."""

import os
import random
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
from datasets import Dataset, IterableDataset
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.loader import DatasetLoader
from swift.dataset.preprocessor import MessagesPreprocessor
from swift.utils import safe_ddp_context

from wmllm.trainer.backends.swift.dataset_format import SWIFT_MULTIMODAL_FEATURES, swift_images


def iter_honey_dialogues(shards):
    preprocess = MessagesPreprocessor(role_key="from", content_key="value").preprocess
    for filename, _ in shards:
        shard = Path(filename)
        for batch in pq.ParquetFile(shard).iter_batches(batch_size=16, columns=["data", "images"]):
            for row in batch.to_pylist():
                images = swift_images(row["images"], shard.parent)
                for dialogue in row["data"] or []:
                    example = preprocess({"messages": dialogue["messages"]})
                    if example and example["messages"][-1]["role"] == "assistant":
                        yield {"messages": example["messages"], "images": images}


def iter_honey_samples(shards, limit):
    yield from islice(iter_honey_dialogues(shards), limit)


class HoneyVQALoader(DatasetLoader):
    def load(self, dataset_syntax, dataset_meta, *, use_hf=None):
        root = Path(os.environ["HONEY_DATA_ROOT"])
        files = sorted(path for path in root.rglob("train*.parquet")
                       if not any(part.startswith(".") for part in path.relative_to(root).parts))
        if not files:
            raise ValueError(f"No Honey-Data-V2 training Parquet files found in {root}")
        shards = [(str(path), path.stat().st_mtime_ns) for path in files]
        limit = dataset_syntax.dataset_sample
        if limit is not None:
            if limit < 1:
                raise ValueError("A Honey-Data-V2 #sample_size must be positive")
            random.Random(int(os.environ.get("SEED") or "42")).shuffle(shards)
            # Keep the limit across the whole source, even with multiple workers configured.
            shards = tuple(shards)
        generator_args = {"shards": shards, "limit": limit}
        if self.streaming:
            return IterableDataset.from_generator(
                iter_honey_samples, gen_kwargs=generator_args, features=SWIFT_MULTIMODAL_FEATURES,
            )
        with safe_ddp_context(None, True):
            return Dataset.from_generator(
                iter_honey_samples, gen_kwargs=generator_args, features=SWIFT_MULTIMODAL_FEATURES,
                num_proc=1 if limit is not None else self.num_proc,
            )


register_dataset(DatasetMeta(dataset_name="honey_vqa", ms_dataset_id="honey_vqa",
                             hf_dataset_id="honey_vqa", loader=HoneyVQALoader))
