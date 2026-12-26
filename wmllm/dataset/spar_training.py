"""Read full SPAR windows and mix independent 16K robot and VLM packs."""

import json
import os
import random
from functools import lru_cache
from itertools import count, islice, pairwise
from pathlib import Path

from .registry import BaseDatasetSource, register_dataset_class
from .spar import _POOL, safe_path, shard_index

BLOCK_SIZE = 64
INDEX_FORMAT = "spar-dialogues-index-v1"


def read_record(doc, binary):
    from .spar_dialogue import v4_sample

    messages, refs = v4_sample(doc)
    # A restored document owns a single contiguous range in the source JPEG bin.
    start = end = refs[0]["offset"]
    for ref in refs:
        if (ref["bin_path"] != "part-0000_frames.bin" or ref["is_video"]
                or ref["offset"] != end or end < 0 or not 0 < ref["length"] <= 32 * 1024 * 1024):
            raise ValueError("Invalid SPAR JPEG range")
        end += ref["length"]
    # pread also works if loader workers inherited an open file during Swift's preview.
    with _POOL.open(binary) as stream:
        data = os.pread(stream.fileno(), end - start, start)
    images = []
    for ref in refs:
        pos = ref["offset"] - start
        image = data[pos:pos + ref["length"]]
        if len(image) != ref["length"] or not image.startswith(b"\xff\xd8"):
            raise ValueError("Truncated or invalid SPAR JPEG")
        images.append({"bytes": image, "path": None})
    return {"messages": messages, "images": images}


def dialogues(shards, limit):
    def rows():
        for shard in shards:
            with open(shard["records"], "rb") as stream:
                for line in stream:
                    yield read_record(json.loads(line), shard["images"])

    yield from islice(rows(), limit)


@register_dataset_class("spar_v4")
class SparTrainingSource(BaseDatasetSource):
    """The offline manifest contains no tokenizer or system prompt."""

    def __init__(self, path, *, shards_root, robot_percent, honey_root=None, anneal_after=0,
                 focus_embodiments=None, focus_percent=0, split="train", seed=42):
        super().__init__(path, split=split, seed=seed)
        self.root = Path(shards_root)
        self.honey = Path(honey_root) if honey_root else None
        self.robot_percent = robot_percent
        self.anneal_after = anneal_after
        self.focus = [] if focus_embodiments is None else focus_embodiments
        self.focus_percent = focus_percent

    def validate(self):
        if (self.split != "train" or not self.path.is_dir()
                or not isinstance(self.robot_percent, int) or not 0 < self.robot_percent <= 100
                or (self.robot_percent < 100 and (self.honey is None or not self.honey.is_dir()))
                or not isinstance(self.anneal_after, int) or self.anneal_after < 0
                or not isinstance(self.focus_percent, int) or not 0 <= self.focus_percent <= 100
                or not isinstance(self.focus, list) or (self.focus_percent and not self.focus)):
            raise ValueError("Invalid SPAR V4 roots, split or pack schedule")
        shards = self.manifest()
        if not set(self.focus) <= {s["embodiment"] for s in shards}:
            raise ValueError("Missing SPAR focus embodiment")

    def manifest(self):
        from wmllm.protocols.action_primitives import strict_json

        entries = shard_index(self.root.parent)["shards"]
        index = strict_json(safe_path(self.path, "index.json").read_bytes())
        if (index["format"] != INDEX_FORMAT or index["block_size"] != BLOCK_SIZE
                or len(index["shards"]) != len(entries)):
            raise ValueError("Incomplete SPAR V4 dialogue index")
        shards = []
        for entry, block in zip(entries, index["shards"], strict=True):
            name = entry["chunk_id"]
            folder = safe_path(self.path.parent, "dialogues", name)
            file = safe_path(folder, "dialogues.jsonl")
            images = safe_path(self.root, name, "part-0000_frames.bin")
            summary = strict_json(safe_path(folder, "summary.json").read_bytes())
            offsets = block["offsets"]
            count = block["documents"]
            if (block["shard"] != name or summary["shard"] != name or summary["format"] != "spar-dialogues-v1"
                    or count < 1 or count != sum(summary["source_documents"].values())
                    or block["sha256"] != summary["sha256"][file.name] or summary["total_rows"] != entry["rows"]
                    or len(offsets) != (count - 1) // BLOCK_SIZE + 2
                    or offsets[0] != 0 or offsets[-1] != file.stat().st_size
                    or any(b <= a for a, b in pairwise(offsets))
                    or images.stat().st_size != entry["bin_bytes"]):
                raise ValueError(f"Invalid SPAR V4 manifest: {name}")
            shards.append({"records": str(file), "images": str(images), "offsets": offsets,
                           "sha256": block["sha256"], "embodiment": entry["embodiment_tag"]})
        return shards

    def generator_and_kwargs(self, limit=None):
        return dialogues, {"shards": self.manifest(), "limit": limit}


def _quota(index, percent):
    """Cumulative rounding keeps any interval within one pack of its quota."""
    return (index * percent + 50) // 100


def pack_kind(index, global_batch, source):
    robot = _quota(index, source.robot_percent)
    if robot == _quota(index + 1, source.robot_percent):
        return "honey"
    offset = robot - _quota(source.anneal_after * global_batch, source.robot_percent)
    if offset >= 0 and _quota(offset + 1, source.focus_percent) > _quota(offset, source.focus_percent):
        return "focus"
    return "robot"


def robot_packs(shards, template, seed, rank, world_size, cursor):
    """Partition shuffled blocks without replacement. Resume pending rows by location."""
    from .honey_packs import best_fit
    from .spar_dialogue import encoded_dialogue

    blocks = [(i, j) for i, shard in enumerate(shards) for j in range(len(shard["offsets"]) - 1)]
    if not 0 <= rank < world_size <= len(blocks):
        raise ValueError("Insufficient SPAR blocks for data workers")

    @lru_cache(maxsize=4)
    def read_block(i, j):
        shard = shards[i]
        start, stop = shard["offsets"][j:j+2]
        with open(shard["records"], "rb") as stream:
            stream.seek(start)
            data = stream.read(stop - start)
        if len(data) != stop - start or not data.endswith(b"\n"):
            raise ValueError("Incomplete SPAR block")
        return data.splitlines()

    def encode(key):
        i, j, k = key
        doc = json.loads(read_block(i, j)[k])
        row = encoded_dialogue(template, read_record(doc, shards[i]["images"]))
        row["_location"] = key
        return row

    def rows():
        epoch, block, start = cursor.get("next", (0, 0, 0))
        for cycle in count(epoch):
            order = blocks.copy()
            random.Random(f"{seed}/{cycle}").shuffle(order)
            for n, (i, j) in enumerate(order[rank::world_size]):
                if n < block:
                    continue
                sequence = list(range(len(read_block(i, j))))
                random.Random(f"{seed}/{cycle}/{i}/{j}").shuffle(sequence)
                for offset in range(start, len(sequence)):
                    row = encode((i, j, sequence[offset]))
                    cursor["next"] = (cycle, n, offset + 1)
                    yield row
                start = 0
            block = 0

    pending = [[encode(key) for key in group] for group in cursor.get("pending", [])]
    for pack in best_fit(rows(), pending=pending):
        cursor["pending"] = [[row["_location"] for row in group] for group in pending]
        for row in pack:
            del row["_location"]
        yield pack


def mixed_packs(source, shards, template, *, rank, world, worker, workers, accumulation, cursor):
    """One pack per DP rank and microstep. The optimizer step sets the curriculum."""
    from .honey_packs import honey_packs

    reader, readers = worker * world + rank, workers * world
    streams = {"robot": robot_packs(shards, template, source.seed, reader, readers, cursor.setdefault("robot", {}))}
    if source.robot_percent < 100:
        streams["honey"] = honey_packs(source.honey, template, seed=source.seed, rank=reader, world_size=readers,
                                       cursor=cursor.setdefault("honey", {}))
    if source.focus_percent:
        focused = [s for s in shards if s["embodiment"] in source.focus]
        streams["focus"] = robot_packs(focused, template, source.seed + 1, reader, readers,
                                       cursor.setdefault("focus", {}))
    for microstep in count(cursor.get("next_microstep", worker), workers):
        # Rotate ranks within each microstep. A fixed stride can otherwise
        # reserve every focus pack for the same subset of workers.
        slot = (rank + microstep // workers) % world
        kind = pack_kind(microstep * world + slot, accumulation * world, source)
        pack = next(streams[kind])
        cursor["next_microstep"] = microstep + workers
        yield pack
