"""HF-backed discovery and streaming for local dataset shards."""

from pathlib import Path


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
