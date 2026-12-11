"""Read a completed Hugging Face generator split without rebuilding its Arrow files."""

import json
from pathlib import Path

from .registry import BaseDatasetSource, register_dataset_class


def read_manifest(path):
    path = Path(path)
    metadata = path / "dataset_info.json"
    if path.name.endswith(".incomplete") or not metadata.is_file():
        raise ValueError(f"Expected a completed Arrow dataset with dataset_info.json: {path}")
    info = json.loads(metadata.read_text())
    if info.get("builder_name") != "generator" or set(info.get("features", {})) != {"messages", "images"}:
        raise ValueError(f"Expected a prepared messages/images generator dataset: {path}")
    return info


def open_arrow(path, limit=None):
    from datasets import Dataset, DatasetInfo
    from datasets.arrow_reader import ArrowReader
    from datasets.fingerprint import Hasher

    info = DatasetInfo.from_dict(read_manifest(path))
    split = info.splits["train"]  # HF generator names each separately materialized source 'train'.
    size = split.num_examples if limit is None else min(limit, split.num_examples)
    instruction = "train" if size == split.num_examples else f"train[:{size}]"
    reader = ArrowReader(str(path), info)
    # A published generator directory is immutable. Like HF builders, pass a
    # source fingerprint so opening the snapshot never hashes its Arrow payload.
    metadata = (Path(path) / "dataset_info.json").resolve()
    fingerprint = Hasher.hash((str(metadata), metadata.stat().st_mtime_ns, instruction))
    dataset = Dataset(fingerprint=fingerprint, **reader.read(info.dataset_name, instruction, [split], in_memory=False))
    if len(dataset) != size:
        raise ValueError(f"Expected {size} rows in {path}, found {len(dataset)}")
    return dataset


def iter_arrow(path, limit):
    yield from open_arrow(path, limit)


@register_dataset_class("prepared_arrow")
class PreparedArrowSource(BaseDatasetSource):
    def validate(self):
        read_manifest(self.path)

    def open(self, limit=None):
        return open_arrow(self.path, limit)

    def generator_and_kwargs(self, limit=None):
        return iter_arrow, {"path": str(self.path), "limit": limit}


def snapshot_key(name, split, gen_fn, kwargs, mount, *, reader_mount=None, source_path=None):
    """Identify one rendered split, including its inputs and image path namespace."""
    import hashlib
    import inspect

    if name not in {"fineart_fast", "honey_vqa"}:
        # Custom sources supply their input versions in generator_and_kwargs.
        from datasets.fingerprint import Hasher

        return Hasher.hash((name, split, source_path, str(mount), gen_fn, kwargs))

    # Preserve the signatures of the already published cloud snapshots.
    module = Path(inspect.getfile(gen_fn))
    shards = [(str(Path(path).relative_to(mount) if Path(path).is_relative_to(mount) else path), *versions)
              for path, *versions in kwargs["shards"]]
    code = hashlib.sha256(module.read_bytes())
    if name == "fineart_fast" and kwargs.get("task_split"):
        code.update(module.with_name("fineart_sampling.py").read_bytes())
    payload = [name, split, str(reader_mount or mount), gen_fn.__name__,
               code.hexdigest(),
               {**kwargs, "shards": shards}]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def wait_for_import(root, key):
    """Wait on an already running cloud import before any distributed barriers."""
    import logging
    import time

    ref = Path(root) / "index" / key
    if not ref.is_symlink() or (ref / "dataset_info.json").is_file():
        return
    pending = (ref.parent / ref.readlink()).with_suffix(".pending.json")
    if not pending.is_file():
        return
    candidates = [pending.parent / p for p in json.loads(pending.read_text())]
    logging.getLogger(__name__).info("Waiting for existing data preparation: %s", pending)
    while not (ref / "dataset_info.json").is_file():
        if not any(p.is_dir() or p.with_name(p.name + ".incomplete").is_dir() for p in candidates):
            break
        time.sleep(30)


def reuse_or_build(root, key, build, rebuild=False, *, namespace=None):
    """Serialize cache misses across jobs and publish only a finished generator split."""
    import os
    import tempfile
    from filelock import FileLock

    index = Path(root) / "index"
    index.mkdir(parents=True, exist_ok=True)
    ref = index / key
    directory = Path(root)
    if namespace:
        from urllib.parse import quote

        # Registry names can include a module path. Keep each component local.
        for part in namespace:
            if not part or part in {".", ".."}:
                raise ValueError(f"Invalid dataset directory component: {part!r}")
            directory /= quote(part, safe="._-")
        directory.mkdir(parents=True, exist_ok=True)
        entry = directory / key
        relative = os.path.relpath(ref, directory)
        try:
            entry.symlink_to(relative, target_is_directory=True)
        except FileExistsError:
            if not entry.is_symlink() or str(entry.readlink()) != relative:
                raise ValueError(f"Unexpected dataset entry at {entry}")

    def ready():
        return (ref / "dataset_info.json").is_file()

    if not rebuild and ready():
        return open_arrow(ref.resolve())

    with FileLock(str(ref) + ".lock"):
        if not rebuild and ready():
            return open_arrow(ref.resolve())
        # Fresh directory also bypasses HF's independent from_generator cache on rebuild.
        cache = tempfile.mkdtemp(prefix=".build-", dir=directory)
        dataset = build(cache)
        complete = Path(dataset.cache_files[0]["filename"]).parent
        read_manifest(complete)
        temp = ref.with_suffix(f".{os.getpid()}.tmp")
        temp.symlink_to(os.path.relpath(complete, index))
        temp.replace(ref)
        return dataset
