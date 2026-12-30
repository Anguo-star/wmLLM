"""SPAR V7. Deterministic mixtures of physical control and filtered VQA packs."""

import hashlib
import json
import random
import re
from functools import lru_cache
from io import BytesIO
from itertools import count, islice, pairwise
from pathlib import Path

from . import spar_v5, spar_v6
from .fineart_fast import _line_offsets, read_fineart_shards
from .registry import BaseDatasetSource, register_dataset_class
from .spar import V3_TASK_TAGS, compact, safe_path
from .spar_v7_adapters import (
    HY_UMI,
    CalibratedUmiSpec,
    fineart_to_v7_dialogue,
    hy_umi_raw_to_eef_state,
    hy_umi_to_v7_dialogue,
)
from .split_files import _location_index, split_files

__all__ = [
    "CalibratedUmiSpec", "SparV7Source", "fineart_to_v7_dialogue", "hy_umi_raw_to_eef_state",
    "hy_umi_to_v7_dialogue", "v7_packs", "v7_spar_sample",
]


def _control_cut(doc, rng, chunk_percent, rollout_percent, max_actions):
    """Choose the visible prefix before inspecting any future annotations."""
    raw = doc["messages"]
    n = len(raw) // 2
    cameras = raw[1]["content"].count("<image>")
    if len(raw) != 2 * n + 1 or len(doc["images"]) != n * cameras:
        raise ValueError("Malformed SPAR control window")
    draw = rng.randrange(100)
    if draw < chunk_percent and n >= 2:
        kind, t = "actions", rng.randrange(n - 1)
    elif chunk_percent <= draw < chunk_percent + rollout_percent and n >= 3 and max_actions >= 2:
        kind, t = "rollout", rng.randrange(n - 2)
    else:
        return doc, "action"
    return dict(doc, messages=raw[:2 * t + 3], images=doc["images"][:(t + 1) * cameras]), kind


def _state(message):
    from wmllm.protocols.action_primitives import strict_json

    if message["role"] != "user":
        raise ValueError("Missing SPAR measurement")
    return strict_json(message["content"].partition("\n")[0])


def _segment(raw, t, kind, stage, first, arms, max_actions):
    from wmllm.protocols.eef_delta.fast import fast_delta_reply, subtask_update
    from wmllm.protocols.eef_delta.rollout import measured_outcome

    steps = [first]
    stop = min(t + max_actions, len(raw) // 2 - (kind == "rollout"))
    for i in range(t + 1, stop):
        answer = raw[2 * i + 2]
        update = subtask_update(answer["content"])
        if stage == "" or update == "" or (update is not None and update != stage):
            break
        if answer["role"] != "assistant":
            raise ValueError("Missing SPAR segment action")
        steps.append(json.loads(fast_delta_reply(answer["content"], view="control", arms=arms))["action"])
    if kind == "actions":
        return {"actions": steps}
    if len(steps) < 2:
        return {"action": first}
    states = [_state(raw[2 * i + 1]) for i in range(t, t + len(steps) + 1)]
    return {"rollout": [{"action": step, "outcome": measured_outcome(a, b, arms)}
                        for step, (a, b) in zip(steps, pairwise(states), strict=True)]}


def v7_spar_sample(doc, rng, chunk_percent=35, rollout_percent=15, max_actions=4,
                   think_mode="fast", *, binary=None):
    """Validate the restored V5-compatible prefix and render every turn under V4 cm/rad."""
    from wmllm.protocols.eef_delta.fast import subtask_update
    from wmllm.protocols.eef_delta.unified import (
        control_request,
        format_assistant_turn,
        parse_unified_delta_reply,
        render_unified_delta_system,
        render_unified_user_prefix,
    )
    from wmllm.protocols.robot_profile import robot_profiles

    view = spar_v5._VIEWS[doc["task_type"]]
    visible, kind = doc, "action"
    if view == "control":
        visible, kind = _control_cut(doc, rng, chunk_percent, rollout_percent, max_actions)
    if binary is None:
        messages, images = spar_v5.v5_sample(visible)
    else:
        row = spar_v5.read_record(visible, binary)
        messages, images = row["messages"], row["images"]

    raw = doc["messages"]
    robot = robot_profiles()[doc["embodiment"]]
    arms = tuple(robot["arms"])
    environment, _, task = raw[0]["content"].partition("## TASK\n")
    cameras = environment.partition("Cameras:\n")[2].partition("\n\n")[0].strip()
    camera = spar_v5._MEDIA.search(raw[1]["content"])[1] if view == "grounding_2d3d" else None
    messages[0]["content"] = render_unified_delta_system(
        view=view, tag=V3_TASK_TAGS[view], robot=robot, width=robot["gripper"]["max_width_mm"] / 10,
        cameras=cameras, camera=camera, task=task.strip(), think_mode=think_mode,
    )
    stage = None
    for i, answer in enumerate(messages[2::2]):
        source = raw[2 * i + 2]["content"]
        reply = answer["content"]
        options = {}
        if view == "control":
            # A later missing label must not change any earlier prompt or answer.
            update = subtask_update(source)
            if update is not None:
                stage = update
            payload = {"action": json.loads(reply)["action"]}
            if i == len(messages) // 2 - 1 and kind != "action":
                payload = _segment(raw, i, kind, stage, payload["action"], arms, max_actions)
            mode = "rollout" if "rollout" in payload else "adaptive"
            instruction, allowed = control_request(mode, bool(stage), max_actions)
            prefix = render_unified_user_prefix(_state(raw[2 * i + 1]), instruction=instruction)
            media = "".join(f"[{name}]<image>" for name in spar_v5._MEDIA.findall(raw[2 * i + 1]["content"]))
            messages[2 * i + 1]["content"] = prefix + media
            reply = compact({"subtask": stage, **payload} if stage else payload)
            options = {"require_subtask": bool(stage), "allowed_kinds": allowed, "max_actions": max_actions}
        reasoning = source.removeprefix("<think>").partition("</think>")[0] if think_mode == "cot" else ""
        turn = format_assistant_turn(reply, think_mode=think_mode, reasoning=reasoning)
        parse_unified_delta_reply(turn["content"], view=view, arms=arms, think_mode=think_mode, **options)
        messages[2 * i + 2] = turn
    return messages, images


def _permille(name, value):
    if type(value) not in (int, float) or not 0 <= value <= 100 or value * 10 != round(value * 10):
        raise ValueError(f"{name}_percent must be 0 to 100 in increments of 0.1")
    return round(value * 10)


def _descriptor(name, path, version):
    # Identify immutable prepared shards by their layout and version without hashing TB of media.
    digest = hashlib.sha256(repr((name, str(path), version)).encode()).hexdigest()
    return {"stream": name, "records": str(path), "sha256": digest, "offsets": None, "images": None, "embodiment": None}


@register_dataset_class("spar_v7")
class SparV7Source(BaseDatasetSource):
    def __init__(self, path, *, shards_root=None, fineart_root=None, hy_umi_root=None, honey_root=None,
                 extra_umi_sources: dict | None = None, spar_percent: float = 50.0, fineart_percent: float = 25.0,
                 hy_umi_percent: float = 15.0, honey_percent: float = 10.0, chunk_percent: int = 35,
                 rollout_percent: int = 15, max_actions: int = 4, think_mode: str = "fast",
                 decontaminate_honey: bool = True, split="train", seed=42):
        super().__init__(path, split=split, seed=seed)
        if split != "train":
            raise ValueError("SPAR V7 requires the train split")
        if (not all(type(p) is int and 0 <= p <= 100 for p in (chunk_percent, rollout_percent))
                or chunk_percent + rollout_percent > 100):
            raise ValueError("chunk_percent and rollout_percent must be integers in [0,100] totalling at most 100")
        if type(max_actions) is not int or not 1 <= max_actions <= 4:
            raise ValueError("max_actions must be an integer in [1,4]")
        if think_mode not in ("fast", "cot"):
            raise ValueError("think_mode must be fast or cot")
        if type(decontaminate_honey) is not bool:
            raise ValueError("decontaminate_honey must be boolean")
        self.chunk_percent, self.rollout_percent = chunk_percent, rollout_percent
        self.max_actions, self.think_mode = max_actions, think_mode
        self.decontaminate_honey = decontaminate_honey

        roots = {"spar": shards_root, "fineart": fineart_root, "hy_umi": hy_umi_root}
        weights = {"spar": spar_percent, "fineart": fineart_percent, "hy_umi": hy_umi_percent}
        self.umi_specs = {"hy_umi": HY_UMI}
        if extra_umi_sources is not None:
            if not isinstance(extra_umi_sources, dict) or not all(
                isinstance(k, str) and re.fullmatch(r"[A-Za-z][\w-]*", k)
                and k not in (*roots, "honey", "next_microstep") for k in extra_umi_sources
            ):
                raise ValueError("Invalid or reserved extra_umi_sources name")
            for name, options in sorted(extra_umi_sources.items()):
                try:
                    config = options.copy()
                    roots[name] = config.pop("path")
                    weights[name] = config.pop("percent")
                    self.umi_specs[name] = CalibratedUmiSpec(**config)
                except (AttributeError, KeyError, TypeError) as exc:
                    raise ValueError(f"Invalid extra_umi_sources entry {name}") from exc
        roots["honey"], weights["honey"] = honey_root, honey_percent
        self.permille = {k: w for k, v in weights.items() if (w := _permille(k, v))}
        if sum(self.permille.values()) != 1000:
            raise ValueError("SPAR V7 stream percentages must sum to 100")
        self.roots = {}
        for name in self.permille:
            if not isinstance(roots[name], (str, Path)) or not str(roots[name]).strip():
                option = "shards_root" if name == "spar" else f"{name}_root"
                raise ValueError(f"SPAR V7 requires {option} for {name}")
            self.roots[name] = Path(roots[name]).expanduser()
        self.honey = self.roots.get("honey")
        self._slots = tuple(name for name, weight in self.permille.items() for _ in range(weight))

    def pack_kind(self, index):
        """613 is coprime to 1000, so every 1000 consecutive indices visit every slot."""
        return self._slots[(index * 613) % 1000]

    def manifest(self):
        shards = []
        for name, root in self.roots.items():
            if name == "spar":
                path = self.path
                sibling = path.parent / "v6"
                if (path.name == "v7" and not safe_path(path, "index.json").exists()
                        and (sibling / "index.json").is_file()):
                    path = sibling
                entries = spar_v5.SparV5Source(path, split=self.split, shards_root=root).manifest()
                shards.extend(dict(entry, stream=name) for entry in entries)
            elif name == "honey":
                paths = sorted(str(p.relative_to(root)) for p in root.glob("*/*/train-*.parquet"))
                if not paths:
                    raise ValueError("Missing Honey training shards")
                shards.append(_descriptor(name, root, paths))
            elif name == "fineart":
                for file, modified, prompt in read_fineart_shards(root, split=self.split):
                    shards.append(_descriptor(name, file, (modified, prompt)))
            else:
                # Restrict discovery to JSONL. The sibling images directory has millions of files.
                pattern = f"{self.split}/*.jsonl" if (root / self.split).is_dir() else "*.jsonl"
                for file in split_files(root, self.split, (".jsonl",), patterns=[pattern]):
                    shards.append(_descriptor(name, file, file.stat().st_mtime_ns))
        return shards

    def validate(self):
        if self.honey is not None and self.decontaminate_honey:
            spar_v6.eval_hashes()
        self.manifest()

    def generator_and_kwargs(self, limit=None):
        return dialogues, {"source": self, "shards": self.manifest(), "limit": limit}


def _spar_reader(source, shards):
    @lru_cache(maxsize=4)
    def block(i, j):
        shard = shards[i]
        start, stop = shard["offsets"][j:j + 2]
        with open(shard["records"], "rb") as stream:
            stream.seek(start)
            data = stream.read(stop - start)
        if len(data) != stop - start or not data.endswith(b"\n"):
            raise ValueError("Incomplete SPAR block")
        return data.splitlines()

    def record(key, rng):
        _, i, j, k = key
        messages, images = v7_spar_sample(
            json.loads(block(i, j)[k]), rng, source.chunk_percent, source.rollout_percent,
            source.max_actions, source.think_mode, binary=shards[i]["images"],
        )
        return {"messages": messages, "images": images}

    blocks = [(i, j) for i, shard in enumerate(shards) for j in range(len(shard["offsets"]) - 1)]
    return blocks, block, record


def _jsonl_reader(source, name, shards, shared):
    paths = [Path(s["records"]) for s in shards]

    @lru_cache(maxsize=2)
    def offsets(i, _):
        path = paths[i]
        if shared:
            # HY-UMI has one large file. Build its offsets once across all ranks.
            return _location_index([(str(path), path.stat().st_mtime_ns)], _line_offsets, 1)[1]
        return _line_offsets(path)

    def record(key, rng):
        _, i, _, k = key
        path = paths[i]
        with path.open("rb") as stream:
            stream.seek(int(offsets(i, 0)[k]))
            row = json.loads(stream.readline())
        options = {"shard_path": path, "chunk_percent": source.chunk_percent, "max_actions": source.max_actions,
                   "think_mode": source.think_mode}
        if name == "fineart":
            return fineart_to_v7_dialogue(row, rng, rollout_percent=source.rollout_percent, **options)
        return hy_umi_to_v7_dialogue(row, rng, spec=source.umi_specs[name], **options)

    return [(i, 0) for i in range(len(paths))], offsets, record


_RAW = object()


def _encoded_cot_dialogue(template, row):
    """Mask the assistant header and opening tag, preserving all annotated reasoning."""
    tokenizer = template.tokenizer
    header = tokenizer.encode("<|im_start|>assistant\n<think>\n", add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    kwargs = {"enable_thinking": True, "preserve_thinking": True, "reasoning_effort": "medium"}
    encoded = template.encode(dict(row, chat_template_kwargs=kwargs), return_length=True)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    # The V7 system prompt itself contains <think>. Only assistant headers start targets.
    starts = [i for i, token in enumerate(ids) if token == header[0] and ids[i:i + len(header)] == header]
    replies = row["messages"][2::2]
    if not replies or len(starts) != len(replies):
        raise ValueError("Missing or unexpected V7 reasoning turn")
    for start, reply in zip(starts, replies, strict=True):
        body = tokenizer.encode(reply["content"].removeprefix("<think>\n"), add_special_tokens=False) + [end]
        first = start + len(header)
        if ids[first:first + len(body)] != body:
            raise ValueError("Swift changed or truncated a V7 reasoning turn")
        if reply.get("loss") is not False:
            labels[first:first + len(body)] = body
    encoded["labels"] = labels
    if "loss_scale" in encoded:
        encoded["loss_scale"] = [float(label != -100) for label in labels]
    return encoded


def _robot_stream(source, name, shards, template, reader, readers, cursor):
    """Partition blocks or shards, striding the lines when readers share a JSONL file."""
    shards = [s for s in shards if s.get("stream", "spar") == name]
    if name == "spar":
        units, contents, record = _spar_reader(source, shards)
        if readers > len(units):
            raise ValueError("Insufficient SPAR blocks for data workers")
    else:
        units, contents, record = _jsonl_reader(source, name, shards, readers > len(shards))
    if not units:
        raise ValueError(f"No shards for {name}")
    # If units are scarce, all readers assigned the same unit must use the same permutation.
    groups = min(readers, len(units))
    group, lane = reader % groups, reader // groups
    lanes = len(range(group, readers, groups))
    seed = f"{source.seed}/{name}"

    def encode(key):
        rng = random.Random(f"{seed}/{key}")
        row = record(key, rng)
        if row is None or template is _RAW:
            return row
        encoder = _encoded_cot_dialogue if source.think_mode == "cot" else spar_v5.encoded_v5_dialogue
        row = encoder(template, row)
        row["_location"] = key
        return row

    def rows():
        epoch, unit, start = cursor.get("next", (0, 0, 0))
        for cycle in count(epoch):
            order = units.copy()
            random.Random(f"{seed}/{cycle}").shuffle(order)
            order = order[group::groups]
            found = bool(unit or start)
            for n in range(unit, len(order)):
                i, j = order[n]
                lines = list(range(len(contents(i, j))))
                random.Random(f"{seed}/{cycle}/{i}/{j}").shuffle(lines)
                lines = lines[lane::lanes]
                for offset in range(start, len(lines)):
                    row = encode((cycle, i, j, lines[offset]))
                    if row is not None:
                        found = True
                        cursor["next"] = (cycle, n, offset + 1)
                        yield row
                start = 0
            if template is _RAW:
                return
            if not found:
                raise ValueError(f"No valid {name} training dialogue on reader {reader}")
            unit = 0

    if template is _RAW:
        yield from rows()
    else:
        yield from spar_v6._packed(rows(), encode, cursor)


def v7_packs(source, shards, template, *, rank, world, worker, workers, accumulation, cursor):
    reader, readers = worker * world + rank, workers * world
    if not 0 <= rank < world or not 0 <= worker < workers:
        raise ValueError("Invalid SPAR V7 reader")
    streams = {}
    for name in source.permille:
        state = cursor.setdefault(name, {})
        if name == "honey":
            streams[name] = spar_v6._honey_packs(source, template, reader, readers, state)
        else:
            streams[name] = _robot_stream(source, name, shards, template, reader, readers, state)
    for microstep in count(cursor.get("next_microstep", worker), workers):
        slot = (rank + microstep // workers) % world
        pack = next(streams[source.pack_kind(microstep * world + slot)])
        cursor["next_microstep"] = microstep + workers
        yield pack


def _honey_dialogues(source):
    """Unpacked inspection uses the same media filter as the Swift training reader."""
    from PIL import Image

    from .honey_vqa import iter_honey_vqa_records

    hashes = spar_v6.eval_hashes() if source.decontaminate_honey else None
    paths = sorted(source.honey.glob("*/*/train-*.parquet"))
    random.Random(source.seed).shuffle(paths)
    for row in iter_honey_vqa_records([(str(path), 0) for path in paths], None):
        if not row["images"] or sum(m["content"].count("<image>") for m in row["messages"]) != len(row["images"]):
            continue
        try:
            for ref in row["images"]:
                with Image.open(BytesIO(ref["bytes"]) if ref["bytes"] else ref["path"]) as image:
                    image.load()
                    if hashes and spar_v6.overlaps_eval(image.convert("RGB"), hashes):
                        break
            else:
                yield row
        except (OSError, Image.DecompressionBombError, ValueError, SyntaxError):
            continue


def dialogues(source, shards, limit):
    """Finite, unencoded inspection of the configured streams."""
    streams = {name: (_honey_dialogues(source) if name == "honey" else
                      _robot_stream(source, name, shards, _RAW, 0, 1, {})) for name in source.permille}

    def rows():
        for index in count():
            name = source.pack_kind(index)
            if name not in streams:
                continue
            try:
                yield next(streams[name])
            except StopIteration:
                del streams[name]
                if not streams:
                    return

    yield from islice(rows(), limit)
