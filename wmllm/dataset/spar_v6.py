"""SPAR V6 adds two-step control rollouts to robot-only training by default.

Known subtasks constrain both steps to the same stage. Filtered Honey packs are opt-in.
"""

import hashlib
import json
import random
from functools import lru_cache
from io import BytesIO
from itertools import count, islice
from pathlib import Path

from . import spar_v5
from .honey_packs import _PACK_LENGTH, best_fit
from .honey_vqa import _normalize_messages, _resolve_images
from .registry import BaseDatasetSource, register_dataset_class
from .spar import compact
from .spar_training import BLOCK_SIZE

HASH_FILE = Path(__file__).resolve().parents[2] / "configs/protocols" / "action/eef_delta_cm_rad_v3/eval_image_dhashes.json"


def image_dhash(image):
    """64 horizontal grayscale comparisons, most significant bit first."""
    from PIL import Image

    pixels = image.convert("L").resize((9, 8), Image.Resampling.LANCZOS).tobytes()
    result = 0
    for i, value in enumerate(pixels):
        if i % 9:
            result = (result << 1) | (value > pixels[i - 1])
    return result


@lru_cache(maxsize=1)
def eval_hashes():
    hashes = json.loads(HASH_FILE.read_bytes())
    if not hashes or not all(type(h) is int and 0 <= h < 2**64 for h in hashes):
        raise ValueError("Invalid V6 evaluation image hashes")
    return frozenset(hashes)


def overlaps_eval(image, hashes):
    # Re-encoding or resizing a COCO image can flip several near-equal gradients.
    value = image_dhash(image)
    return any((value ^ ref).bit_count() <= 4 for ref in hashes)


def v6_sample(doc, rng, rollout_percent=30, *, binary=None):
    """Keep the full Fast window if the sampled rollout would leave its known stage."""
    from wmllm.protocols.action_primitives import strict_json
    from wmllm.protocols.eef_delta import _step
    from wmllm.protocols.eef_delta.fast import subtask_update
    from wmllm.protocols.eef_delta.rollout import (
        measured_outcome,
        rollout_system,
        rollout_user,
    )
    from wmllm.protocols.robot_profile import robot_profiles

    control = spar_v5._VIEWS.get(doc["task_type"]) == "control"
    raw = doc["messages"]
    n = len(raw) // 2
    rollout = control and n >= 3 and rng.randrange(100) < rollout_percent
    visible = doc
    if rollout:
        t = rng.randrange(n - 2)
        cameras = raw[1]["content"].count("<image>")
        if len(raw) != 2 * n + 1 or len(doc["images"]) != n * cameras:
            raise ValueError("Malformed SPAR control window")
        # Only the prefix determines the prompt. The next label can veto the cut.
        stages = spar_v5._control_stages(raw[2:2 * t + 3:2])
        if stages is not None:
            update = subtask_update(raw[2 * t + 4]["content"])
            rollout = update is None or update == stages[-1]
        if rollout:
            visible = dict(doc, messages=raw[:2 * t + 3], images=doc["images"][:(t + 1) * cameras])
    if binary is None:
        messages, images = spar_v5.v5_sample(visible)
    else:
        row = spar_v5.read_record(visible, binary)
        messages, images = row["messages"], row["images"]
    if control:
        messages[0]["content"] = rollout_system(messages[0]["content"])
    if rollout:
        arms = tuple(robot_profiles()[doc["embodiment"]]["arms"])
        observations = raw[2 * t + 1:2 * t + 6:2]
        if any(m["role"] != "user" for m in observations):
            raise ValueError("Missing SPAR rollout measurement")
        states = [strict_json(m["content"].partition("\n")[0]) for m in observations]
        reply = json.loads(messages[-1]["content"])
        first = reply.pop("action")
        # Only the payload of the second command is a target. Its stage is hidden.
        answer = raw[2 * t + 4]
        _, marker, payload = answer["content"].strip().rpartition("```json\n")
        if answer["role"] != "assistant" or not marker or not payload.endswith("\n```"):
            raise ValueError("Missing second SPAR action")
        second = _step(strict_json(payload[:-4]), arms, pack=True)
        reply["rollout"] = [
            {"action": first, "outcome": measured_outcome(states[0], states[1], arms)},
            {"action": second, "outcome": measured_outcome(states[1], states[2], arms)},
        ]
        messages[-2]["content"] = rollout_user(messages[-2]["content"], "subtask" in reply)
        messages[-1]["content"] = compact(reply)
    return messages, images


def read_record(doc, binary, *, seed, location, rollout_percent):
    cycle, i, j, k = location
    rng = random.Random(f"{seed}/{cycle}/{i}/{j}/{k}")
    messages, images = v6_sample(doc, rng, rollout_percent, binary=binary)
    return {"messages": messages, "images": images}


def dialogues(shards, limit, seed, rollout_percent):
    def rows():
        for i, shard in enumerate(shards):
            with open(shard["records"], "rb") as stream:
                for offset, line in enumerate(stream):
                    yield read_record(json.loads(line), shard["images"], seed=seed,
                                      location=(0, i, *divmod(offset, BLOCK_SIZE)), rollout_percent=rollout_percent)

    yield from islice(rows(), limit)


@register_dataset_class("spar_v6")
class SparV6Source(BaseDatasetSource):
    def __init__(self, path, *, shards_root, honey_root=None, robot_percent: float = 100,
                 rollout_percent: int = 30, decontaminate_honey: bool = True, split="train", seed=42):
        super().__init__(path, split=split, seed=seed)
        if (type(robot_percent) not in (int, float) or not 0 < robot_percent <= 100
                or abs(robot_percent * 10 - round(robot_percent * 10)) >= 1e-9
                or round(robot_percent * 10) < 1):
            raise ValueError("robot_percent must be 0.1 to 100 in increments of 0.1")
        if type(rollout_percent) is not int or not 0 <= rollout_percent <= 100:
            raise ValueError("rollout_percent must be an integer from 0 to 100")
        if type(decontaminate_honey) is not bool:
            raise ValueError("decontaminate_honey must be boolean")
        self.root = Path(shards_root)
        self.robot_permille = round(robot_percent * 10)
        self.rollout_percent = rollout_percent
        self.decontaminate_honey = decontaminate_honey
        self.honey = Path(honey_root) if self.robot_permille < 1000 and honey_root else None
        if self.robot_permille < 1000 and self.honey is None:
            raise ValueError("SPAR V6 mixing requires honey_root")

    def validate(self):
        if self.honey is not None:
            if not self.honey.is_dir() or not next(self.honey.glob("*/*/train-*.parquet"), None):
                raise ValueError("Missing Honey training shards")
            if self.decontaminate_honey:
                eval_hashes()
        self.manifest()

    def manifest(self):
        return spar_v5.SparV5Source(self.path, split=self.split, shards_root=self.root).manifest()

    def generator_and_kwargs(self, limit=None):
        return dialogues, {"shards": self.manifest(), "limit": limit, "seed": self.seed,
                           "rollout_percent": self.rollout_percent}


def _packed(rows, encode, cursor):
    pending = [[encode(tuple(key)) for key in group] for group in cursor.get("pending", [])]
    if any(row is None for pack in pending for row in pack):
        raise ValueError("Saved V6 row no longer matches the training data")
    for pack in best_fit(rows, pending=pending):
        cursor["pending"] = [[row["_location"] for row in group] for group in pending]
        for row in pack:
            del row["_location"]
        yield pack


def _robot_packs(source, shards, template, rank, world_size, cursor):
    seed = source.seed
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
        _, i, j, k = key
        doc = json.loads(read_block(i, j)[k])
        record = read_record(doc, shards[i]["images"], seed=seed, location=key, rollout_percent=source.rollout_percent)
        row = spar_v5.encoded_v5_dialogue(template, record)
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
                    row = encode((cycle, i, j, sequence[offset]))
                    cursor["next"] = (cycle, n, offset + 1)
                    yield row
                start = 0
            block = 0

    yield from _packed(rows(), encode, cursor)


def encoded_honey_dialogue(template, row, hashes):
    """Filter all images before Swift sees a dialogue. Retain real Honey reasoning."""
    from PIL import Image

    from wmllm.protocols.eef_delta.fast import EMPTY_THINK

    images = []
    try:
        for ref in row["images"]:
            if not ref or not (ref.get("bytes") or ref.get("path")):
                return None
            with Image.open(BytesIO(ref["bytes"]) if ref.get("bytes") else ref["path"]) as raw:
                image = raw.convert("RGB")
            if hashes and overlaps_eval(image, hashes):
                return None
            images.append(image)
        if not images or sum(m["content"].count("<image>") for m in row["messages"]) != len(images):
            return None
        encoded = template.encode(dict(row, images=images), return_length=True)
    except (OSError, Image.DecompressionBombError, ValueError, SyntaxError):
        # Broken media or Swift MaxLengthError. Never train on a truncated answer.
        return None
    ids, labels = encoded["input_ids"], encoded["labels"]
    if len(ids) > _PACK_LENGTH:
        return None
    header = template.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    prefix = header + template.tokenizer.encode(EMPTY_THINK, add_special_tokens=False)
    for start, token in enumerate(ids):
        if token == header[0] and ids[start:start + len(prefix)] == prefix:
            labels[start:start + len(prefix)] = [-100] * len(prefix)
    return encoded if any(t != -100 for t in labels) else None


def _honey_packs(source, template, rank, world_size, cursor):
    """Address shuffled dialogues by file, row group, row and dialogue within a row."""
    import pyarrow.compute as pc
    from pyarrow.parquet import ParquetFile

    seed = source.seed
    hashes = eval_hashes() if source.decontaminate_honey else None
    files = sorted(source.honey.glob("*/*/train-*.parquet"))
    if not 0 <= rank < world_size <= len(files):
        raise ValueError("Honey needs a distinct training shard for each reader")
    random.Random(seed).shuffle(files)
    files = files[rank::world_size]
    layout = [str(p.relative_to(source.honey)) for p in files]
    identity = hashlib.sha256(repr((seed, rank, world_size, layout)).encode()).hexdigest()
    if cursor.setdefault("source", identity) != identity:
        raise ValueError("Honey reader or file list changed")

    @lru_cache(maxsize=1)
    def group(i, j):
        with ParquetFile(files[i]) as parquet:
            return parquet.read_row_group(j, columns=["data", "images"], use_threads=False)

    def encode(key):
        i, j, r, d = key
        table = group(i, j)
        item = table["data"][r].values[d].as_py()
        messages = _normalize_messages(item.get("messages")) if isinstance(item, dict) else None
        if not messages:
            return None
        try:
            images = _resolve_images(table["images"][r].as_py(), files[i].parent)
        except (TypeError, ValueError):
            return None
        row = encoded_honey_dialogue(template, {"messages": messages, "images": images}, hashes)
        if row is not None:
            row["_location"] = key
        return row

    def rows():
        epoch, file_idx, group_idx, start = cursor.get("next", (0, 0, 0, 0))
        for cycle in count(epoch):
            order = list(range(len(files)))
            random.Random(f"{seed}/{cycle}").shuffle(order)
            found = bool(file_idx or group_idx or start)
            for n in range(file_idx, len(order)):
                i = order[n]
                with ParquetFile(files[i]) as parquet:
                    groups = list(range(parquet.num_row_groups))
                random.Random(f"{seed}/{cycle}/{n}").shuffle(groups)
                for m in range(group_idx, len(groups)):
                    j = groups[m]
                    counts = pc.list_value_length(group(i, j)["data"]).to_pylist()
                    pairs = [(r, d) for r, size in enumerate(counts) for d in range(size or 0)]
                    random.Random(f"{seed}/{cycle}/{n}/{m}").shuffle(pairs)
                    for k in range(start, len(pairs)):
                        row = encode((i, j, *pairs[k]))
                        if row is not None:
                            found = True
                            cursor["next"] = (cycle, n, m, k + 1)
                            yield row
                    start = 0
                group_idx = 0
            file_idx = 0
            if not found:
                raise ValueError(f"No valid Honey training dialogue on reader {rank}")

    yield from _packed(rows(), encode, cursor)


def _permille_quota(index, robot_permille):
    return (index * robot_permille + 500) // 1000


def v6_packs(source, shards, template, *, rank, world, worker, workers, accumulation, cursor):
    reader, readers = worker * world + rank, workers * world
    robot = _robot_packs(source, shards, template, reader, readers, cursor.setdefault("robot", {}))
    ratio = source.robot_permille
    if ratio < 1000:
        honey = _honey_packs(source, template, reader, readers, cursor.setdefault("honey", {}))
    for microstep in count(cursor.get("next_microstep", worker), workers):
        slot = (rank + microstep // workers) % world
        index = microstep * world + slot
        is_robot = _permille_quota(index, ratio) != _permille_quota(index + 1, ratio)
        pack = next(robot if is_robot else honey)
        cursor["next_microstep"] = microstep + workers
        yield pack
