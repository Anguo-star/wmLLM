"""Stream Honey training dialogues into bounded, independently resumable Swift packs."""

import hashlib
import random
from collections.abc import Iterable, Iterator
from itertools import islice
from pathlib import Path

from .honey_vqa import HoneyVQASource, _normalize_messages, _resolve_images

_PACK_LENGTH = 16384
_OPEN_PACKS = 3  # Encoded rows include image tensors. Bound memory independently of shard size.


def best_fit(rows: Iterable[dict], max_length: int = _PACK_LENGTH, *,
             pending: list[list[dict]] | None = None) -> Iterator[list[dict]]:
    """Pack whole encoded rows, flushing every tail when the input ends.

    At each yield, pending holds all consumed but uncommitted rows in order. To
    restart, reconstruct these packs from their row IDs and resume the source
    at its next unread row. No hidden lookahead is needed.
    """
    if pending is None:
        pending = []
    free = [max_length - sum(len(row["input_ids"]) for row in pack) for pack in pending]
    if (max_length <= 0 or len(pending) > _OPEN_PACKS
            or any(not 0 < n < max_length for n in free)):
        raise ValueError("Invalid pack size or pending packs")
    for row in rows:
        size = len(row["input_ids"])
        if not 0 < size <= max_length:
            raise ValueError(f"Cannot pack {size} tokens into {max_length}")
        if size == max_length:
            yield [row]
            continue
        target = min((i for i, n in enumerate(free) if n >= size), key=free.__getitem__, default=None)
        if target is None:
            pending.append([row])
            free.append(max_length - size)
            if len(pending) <= _OPEN_PACKS:
                continue
            target = free.index(min(free))
        else:
            pending[target].append(row)
            free[target] -= size
            if free[target]:
                continue
        free.pop(target)
        yield pending.pop(target)
    while pending:
        yield pending.pop(0)


def _candidates(files, seed, after, restore):
    """Visit each dialogue once. During resume reopen only groups with pending rows."""
    import pyarrow.compute as pc
    from pyarrow.parquet import ParquetFile

    old_groups = {key[:2] for key in restore}
    old_files = {key[0] for key in restore}
    for i, path in enumerate(files):
        if i < after[0] and i not in old_files:
            continue
        with ParquetFile(path) as parquet:
            groups = list(range(parquet.num_row_groups))
            random.Random(f"{seed}/{i}").shuffle(groups)
            for j, group in enumerate(groups):
                if (i, j) < after[:2] and (i, j) not in old_groups:
                    continue
                table = parquet.read_row_group(group, columns=["data", "images"], use_threads=False)
                data = table["data"]
                counts = pc.list_value_length(data).to_pylist()
                order = [(r, d) for r, count in enumerate(counts) for d in range(count or 0)]
                random.Random(f"{seed}/{i}/{j}").shuffle(order)
                for k, (r, d) in enumerate(order):
                    key = (i, j, k)
                    if key <= after and key not in restore:
                        continue
                    item = data[r].values[d].as_py()
                    messages = _normalize_messages(item.get("messages")) if isinstance(item, dict) else None
                    if messages:
                        images = _resolve_images(table["images"][r].as_py(), path.parent)
                        yield key, {"messages": messages, "images": images}


def _encoded(candidates, template):
    from swift.template import MaxLengthError

    for key, row in candidates:
        try:
            sample = template.encode(row, return_length=True)
        except MaxLengthError:
            continue
        if len(sample["input_ids"]) > _PACK_LENGTH or not any(t != -100 for t in sample["labels"]):
            continue
        sample["_honey_key"] = key
        yield sample


def honey_packs(root: Path, template, *, seed: int, rank: int, world_size: int,
                cursor: dict | None = None) -> Iterator[list[dict]]:
    """Yield 16K packs. Rank is the global reader ID, including DataLoader workers.

    Keep a copy of cursor after each consumed pack, then pass it back on resume
    with the same source, seed, reader topology and template. It contains only
    positions, never the JPEG payloads or the encoded image tensors.
    """
    # The official Honey-Data-V2 layout declares Category/Subset/train-*.
    # Avoid stat() on all 25K Parquet files in each worker on a remote mount.
    root = Path(root)
    paths = sorted(root.glob("*/*/train-*.parquet"))
    if not paths:
        paths = [Path(p) for p, _ in HoneyVQASource(root)._discover_shards()]
    if not 0 <= rank < world_size <= len(paths):
        raise ValueError("Honey needs a distinct training shard for each reader")
    random.Random(seed).shuffle(paths)
    files = paths[rank::world_size]
    state = {} if cursor is None else cursor
    layout = [p.relative_to(root).as_posix() if p.is_relative_to(root) else p.name for p in files]
    source = hashlib.sha256(repr((seed, rank, world_size, layout)).encode()).hexdigest()
    if state and state.get("source") != source:
        raise ValueError("Honey cursor belongs to a different source, seed or reader")
    epoch = state.get("epoch", 0)
    after = tuple(state.get("after", (-1, -1, -1)))
    saved = [[tuple(key) for key in pack] for pack in state.get("pending", [])]
    while True:
        order = files.copy()
        random.Random(f"{seed}/{epoch}").shuffle(order)
        restore = {key for pack in saved for key in pack}
        candidates = _candidates(order, f"{seed}/{epoch}", after, restore)
        encoded = _encoded(candidates, template)
        recovered = {row["_honey_key"]: row for row in islice(encoded, len(restore))}
        if recovered.keys() != restore:
            raise ValueError("Honey cursor no longer matches the training data")
        pending = [[recovered[key] for key in pack] for pack in saved]
        del recovered

        def remaining(rows):
            nonlocal after
            for row in rows:
                after = row["_honey_key"]
                yield row

        for pack in best_fit(remaining(encoded), pending=pending):
            if cursor is not None:
                state.update(source=source, epoch=epoch, after=after, pending=[
                    [row["_honey_key"] for row in batch] for batch in pending
                ])
            for row in pack:
                del row["_honey_key"]
            yield pack
        if after[0] < 0:
            raise ValueError(f"No valid Honey training dialogue on reader {rank}")
        epoch += 1
        after, saved = (-1, -1, -1), []
