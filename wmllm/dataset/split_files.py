"""HF-backed discovery and streaming for local dataset shards."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os


def split_files(path: Path, split: str, suffixes: tuple[str, ...], pattern: str | None = None,
                *, patterns: list[str] | None = None) -> list[Path]:
    from datasets.data_files import DEFAULT_PATTERNS_ALL, DataFilesList, get_data_patterns

    root = path.expanduser().absolute()
    if root.is_file():
        return [root.resolve()]

    requested = "validation" if split == "val" else split
    if patterns is not None:
        patterns = list(dict.fromkeys(patterns))
    elif root.name in {"train", "val", "validation", "test"}:
        patterns = ["**"]
    else:
        splits = get_data_patterns(str(root))
        if splits == DEFAULT_PATTERNS_ALL:
            patterns = splits["train"]
        elif requested in splits:
            patterns = splits[requested]
        else:
            raise ValueError(f"No {split!r} split in {root}. Available: {sorted(splits)}")
    files = DataFilesList.from_patterns(patterns, base_path=str(root), allowed_extensions=list(suffixes))
    paths = [Path(f).resolve() for f in files if not pattern or Path(f).match(pattern)]
    if not paths:
        raise ValueError(f"No matching {suffixes} files for {split!r} in {root}")
    return sorted(set(paths))


def stream_rows(path: Path, **reader_options):
    """Read one source shard with HF while retaining its base directory for image paths."""
    from datasets import load_dataset

    reader = "parquet" if path.suffix.lower() == ".parquet" else "json"
    rows = load_dataset(reader, data_files=str(path), split="train", streaming=True, **reader_options)
    # Raw Arrow keeps embedded image bytes available to the Swift image processor.
    for batch in rows.with_format("arrow").iter(batch_size=16):
        yield from batch.to_pylist()


def _location_cache(shards, build_index):
    """Identify the ordered set of immutable shard versions across cloud mount prefixes."""
    from datasets import config

    root = Path(os.environ.get("HF_DATASETS_CACHE") or config.HF_DATASETS_CACHE) / "wm-row-index"
    data_dir = Path(os.environ["DATA_DIR"]).resolve() if os.environ.get("DATA_DIR") else None
    digest = hashlib.sha256(f"v2:{build_index.__name__}".encode())
    for filename, modified, *_ in shards:
        path = Path(filename)
        name = path.relative_to(data_dir) if data_dir and path.is_relative_to(data_dir) else path
        digest.update(os.fsencode(name) + b"\0")
        digest.update(str(modified or path.stat().st_mtime_ns).encode() + b"\0")
    return root / f"{digest.hexdigest()}.npz"


def _location_index(shards, build_index, workers):
    """Publish one compact index per split. Concurrent readers share the finished file."""
    import numpy as np
    from filelock import FileLock
    from tempfile import NamedTemporaryFile

    cache = _location_cache(shards, build_index)
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.is_file():
        with FileLock(str(cache) + ".lock"):
            if not cache.is_file():
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    parts = list(pool.map(build_index, (Path(shard[0]) for shard in shards)))
                ends = np.cumsum([len(part) for part in parts], dtype=np.int64)
                with NamedTemporaryFile(dir=cache.parent, delete=False) as tmp:
                    try:
                        np.savez(tmp, ends=ends, locations=np.concatenate(parts))
                        tmp.flush()
                        os.replace(tmp.name, cache)
                    finally:
                        Path(tmp.name).unlink(missing_ok=True)
    with np.load(cache, allow_pickle=False) as index:
        return index["ends"], index["locations"]


def shuffled_locations(shards, build_index, seed, *, index_workers=4, order=None, start=0):
    """Shuffle individual sample locations across the entire split without rewriting its data."""
    import numpy as np

    if not shards:
        return
    ends, locations = _location_index(shards, build_index, index_workers)
    if order is None:
        order = np.random.default_rng(seed).permutation(len(locations))
    for begin in range(start, len(order), 8192):
        rows = order[begin:begin + 8192]
        shard_ids = np.searchsorted(ends, rows, side="right")
        for shard, location in zip(shard_ids, locations[rows]):
            yield shards[shard][0], location
