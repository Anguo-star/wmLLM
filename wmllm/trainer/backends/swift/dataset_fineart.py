"""Register the verified FineART FAST manifests as local Swift datasets."""

import json
import os
from functools import partial
from itertools import islice
from pathlib import Path

from datasets import Dataset, IterableDataset
from swift.dataset import DatasetMeta, register_dataset
from swift.dataset.loader import DatasetLoader
from swift.utils import safe_ddp_context

from wmllm.dataset.fineart_fast import FineARTFastDataset, _has_progress
from wmllm.trainer.backends.swift.dataset_format import SWIFT_MULTIMODAL_FEATURES, swift_images


def map_data_path(path: Path, data_root: Path) -> Path:
    for index, component in enumerate(path.parts[:-1]):
        if component in {"wm_share", "ag_data"} and path.parts[index + 1] == "data":
            return data_root.joinpath(*path.parts[index + 2:])
    return path


def read_shards(groups_dir: Path, data_root: Path, validation: bool) -> list[tuple]:
    groups = json.loads((groups_dir / "groups.json").read_text())["groups"]
    if not groups:
        raise ValueError(f"No FineART groups in {groups_dir}")
    val_group = int(os.environ.get("FINEART_VAL_GROUP", groups[-1]["group"]))
    if val_group not in {group["group"] for group in groups}:
        raise ValueError(f"Validation group {val_group} is absent from {groups_dir}")
    shards = []
    for group in groups:
        number = group["group"]
        if (number == val_group) != validation:
            continue
        index = groups_dir / "runs" / f"group-{number}" / "fast/index.json"
        manifest = json.loads(index.read_text())
        if manifest["unfinished"] or len(manifest["files"]) != group["files"]:
            raise ValueError(f"Incomplete FineART index {index}")
        for entry in manifest["files"].values():
            if entry["status"] != "data_path_verified":
                raise ValueError(f"Unverified FineART shard in {index}")
            if entry["rows"]:
                path = map_data_path(index.parent / entry["jsonl"], data_root)
                prompt = path.with_name("system_prompt.txt")
                shards.append((str(path), path.stat().st_mtime_ns, prompt.stat().st_mtime_ns))
    if not shards:
        raise ValueError(f"FineART {'validation' if validation else 'training'} has no rows")
    return shards


def iter_rows(shards, data_root, require_progress, position_unit, limit):
    path_mapper = partial(map_data_path, data_root=Path(data_root))
    remaining = limit
    for offset, (filename, _, _) in enumerate(shards):
        if remaining == 0:
            break
        path = Path(filename)
        renderer = FineARTFastDataset(
            [],
            path.with_name("system_prompt.txt").read_text(),
            require_progress=require_progress,
            position_unit=position_unit,
            map_path=path_mapper,
        )
        with path.open() as stream:
            records = (json.loads(line) for line in stream)
            if require_progress:
                records = (row for row in records if _has_progress(row["messages"]))
            if remaining is not None:
                pending_shards = len(shards) - offset
                records = islice(records, max(1, (remaining + pending_shards - 1) // pending_shards))
            for record in records:
                example = renderer.render(record)
                example["images"] = swift_images(example["images"])
                yield example
                if remaining is not None:
                    remaining -= 1


class FineARTLoader(DatasetLoader):
    def load(self, dataset_syntax, dataset_meta, *, use_hf=None):
        validation = dataset_meta.dataset_name == "fineart_val"
        data_root = Path(os.environ["WM_DATA_ROOT"])
        groups_dir = Path(os.environ["FINEART_GROUPS_DIR"])
        default_limit = int(os.environ["FINEART_VAL_SAMPLES" if validation else "FINEART_TRAIN_SAMPLES"])
        sample_size = getattr(dataset_syntax, "dataset_sample", None)
        limit = default_limit if sample_size is None else sample_size
        if limit < 0 or sample_size == 0:
            raise ValueError("FineART environment limits must be nonnegative and #sample_size must be positive")
        shards = read_shards(groups_dir, data_root, validation)
        kwargs = dict(
            # A list is split into independent generators by datasets. Keep a
            # capped selection together so the limit belongs to the whole split.
            shards=tuple(shards) if limit else shards,
            data_root=str(data_root),
            require_progress=os.environ["FINEART_REQUIRE_PROGRESS"] == "true",
            position_unit=os.environ["FINEART_POSITION_UNIT"],
            limit=limit or None,
        )
        if self.streaming:
            return IterableDataset.from_generator(
                iter_rows, gen_kwargs=kwargs, features=SWIFT_MULTIMODAL_FEATURES,
            )
        with safe_ddp_context(None, True):
            return Dataset.from_generator(
                iter_rows, gen_kwargs=kwargs, features=SWIFT_MULTIMODAL_FEATURES,
                num_proc=1 if limit else self.num_proc,
            )


for name in ("fineart_train", "fineart_val"):
    register_dataset(DatasetMeta(dataset_name=name, ms_dataset_id=name, hf_dataset_id=name,
                                 loader=FineARTLoader))
