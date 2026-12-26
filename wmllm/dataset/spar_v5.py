"""Pure SPAR V5. Read restored windows and supervise only compact JSON and im_end."""

import json
import os
import random
import re
from functools import lru_cache
from itertools import count, islice
from pathlib import Path

from .honey_packs import best_fit
from .registry import BaseDatasetSource, register_dataset_class
from .spar import V3_TASK_TAGS, _POOL
from .spar_training import SparTrainingSource

_ORIGINAL = {
    "control": "End your response with one json block containing the next action.",
    "future_action": "Plan the next 4 actions.",
    "idm": "Output the exact incremental action JSON that moved the robot from BEFORE to AFTER.",
    "grounding_2d3d": "Output JSON with keys current_point_2d, target_point_2d, and action.",
}
_PREFIX = "<think>\n"
_VIEWS = {"subtask_multiturn": "control", "rot_multiturn": "control", "multistep_waypoints": "future_action",
          "idm": "idm", "grounding_2d3d": "grounding_2d3d"}
_MEDIA = re.compile(r"\[([^\[\]]+)\]<image>")


def v5_system_prompt(*, view, embodiment, width, cameras, task, camera=None):
    from wmllm.protocols.eef_delta.fast import render_fast_delta_system
    from wmllm.protocols.robot_profile import checked_profile

    return render_fast_delta_system(
        view=view, tag=V3_TASK_TAGS[view], robot=checked_profile(embodiment, width, cameras),
        width=width, cameras=cameras, task=task, camera=camera,
    )


def _control_stages(answers):
    """Use one instruction throughout the window. Never infer a missing initial stage."""
    from wmllm.protocols.eef_delta.fast import subtask_update

    stages = []
    for answer in answers:
        update = subtask_update(answer["content"])
        if update == "" or (update is None and not stages):
            return None
        stages.append(stages[-1] if update is None else update)
    return stages


def v5_sample(doc):
    """Preserve reliable control stages while dropping numeric plans and exact zeros."""
    from wmllm.protocols.eef_delta.fast import (
        CONTROL_ACTION_REPLY, CONTROL_SUBTASK_REPLY, FUTURE_ACTION_REPLY, IDM_REPLY, fast_delta_reply,
    )
    from wmllm.protocols.robot_profile import robot_profiles, source_embodiment_policy

    kind, tag = doc["task_type"], doc["embodiment"]
    if kind not in _VIEWS:
        raise ValueError("Unknown SPAR task")
    view = _VIEWS[kind]
    allowed = source_embodiment_policy(doc["source"], tag)
    if ("subtask_multiturn" if view == "future_action" else kind) not in allowed:
        raise ValueError("Unsupported source task")
    system, *body = doc["messages"]
    if (system["role"] != "system" or not body or len(body) % 2
            or (view != "control" and len(body) != 2)):
        raise ValueError("Malformed SPAR dialogue")
    environment, _, task = system["content"].partition("## TASK\n")
    header, _, cameras = environment.partition("Cameras:\n")
    width = re.search(r"0 closed, ([0-9.]+) open", header)
    if not width or "with +z pointing upward" not in header:
        raise ValueError("Unknown SPAR measurement conventions")
    cameras = cameras.partition("\n\n")[0].strip()
    names = [line[2:].split(":", 1)[0] for line in cameras.splitlines()]
    camera = None
    if view == "grounding_2d3d":
        camera, = names = _MEDIA.findall(body[0]["content"])
    elif view == "idm":
        names = [f"{phase}:{name}" for phase in ("before", "after") for name in names]
    if len(doc["images"]) != len(names) * (len(body) // 2):
        raise ValueError("Unexpected SPAR image count")
    prompt = v5_system_prompt(
        view=view, embodiment=tag, width=float(width[1]), cameras=cameras, task=task.strip(), camera=camera,
    )
    messages = [{"role": "system", "content": prompt}]
    answers = body[1::2]
    stages = _control_stages(answers) if view == "control" else None
    original = _ORIGINAL[view]
    instruction = {
        "control": CONTROL_SUBTASK_REPLY if stages is not None else CONTROL_ACTION_REPLY,
        "future_action": FUTURE_ACTION_REPLY,
        "idm": IDM_REPLY,
        "grounding_2d3d": original,
    }[view]
    for i, (user, answer) in enumerate(zip(body[::2], answers, strict=True)):
        if (user["role"] != "user" or _MEDIA.findall(user["content"]) != names
                or user["content"].count("<image>") != len(names)):
            raise ValueError("SPAR camera order mismatch")
        if (answer["role"] != "assistant" or not answer["content"].startswith(_PREFIX)
                or answer.get("supervised_from") != len(_PREFIX) or answer.get("supervise_end") is not True):
            raise ValueError("Unsupported SPAR supervision boundary")
        if user["content"].count(original) != 1:
            raise ValueError(f"Unexpected SPAR {view} instruction")
        user = dict(user, content=user["content"].replace(original, instruction))
        reply = fast_delta_reply(answer["content"], view=view, arms=robot_profiles()[tag]["arms"],
                                 subtask=stages[i] if stages is not None else None)
        messages.extend((user, {"role": "assistant", "content": reply}))
    return messages, doc["images"]


def encoded_v5_dialogue(template, row):
    """Verify each complete Swift turn, masking even the empty thinking prefix."""
    from wmllm.protocols.eef_delta.fast import EMPTY_THINK

    if getattr(template, "enable_thinking", False) or not getattr(template, "add_non_thinking_prefix", False):
        raise ValueError("SPAR V5 requires enable_thinking=False and add_non_thinking_prefix=True")
    if template.template_meta.non_thinking_prefix != EMPTY_THINK:
        raise ValueError("Unexpected SPAR V5 non-thinking prefix")
    tokenizer = template.tokenizer
    header = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    prefix = tokenizer.encode(EMPTY_THINK, add_special_tokens=False)
    end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    replies = row["messages"][2::2]
    encoded = template.encode(row, return_length=True)
    ids = encoded["input_ids"]
    labels = [-100] * len(ids)
    starts = [i for i, token in enumerate(ids) if token == header[0] and ids[i:i + len(header)] == header]
    if not replies or len(starts) != len(replies):
        raise ValueError("Missing or unexpected SPAR V5 assistant turn")
    for start, reply in zip(starts, replies, strict=True):
        body = tokenizer.encode(reply["content"], add_special_tokens=False) + [end]
        first = start + len(header) + len(prefix)
        stop = first + len(body)
        if reply["role"] != "assistant" or ids[start:stop] != header + prefix + body:
            raise ValueError("Swift changed or truncated a SPAR V5 assistant reply")
        if reply.get("loss") is not False:
            labels[first:stop] = body
    encoded["labels"] = labels
    if "loss_scale" in encoded:
        encoded["loss_scale"] = [float(label != -100) for label in labels]
    return encoded


def read_record(doc, binary):
    messages, refs = v5_sample(doc)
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


@register_dataset_class("spar_v5")
class SparV5Source(BaseDatasetSource):
    """The two indices share the same raw window format, never the rendered labels."""

    def __init__(self, path, *, shards_root, robot_percent: int = 100, split="train", seed=42, **options):
        super().__init__(path, split=split, seed=seed)
        if type(robot_percent) is not int or robot_percent != 100 or options:
            raise ValueError("SPAR V5 requires robot_percent=100 and accepts no Honey or mixing options")
        self.root = Path(shards_root)
        self.robot_percent = robot_percent

    def validate(self):
        self.manifest()

    def manifest(self):
        if self.split != "train" or not self.path.is_dir():
            raise ValueError("Invalid SPAR V5 root or split")
        return SparTrainingSource(self.path, shards_root=self.root, robot_percent=100).manifest()

    def generator_and_kwargs(self, limit=None):
        return dialogues, {"shards": self.manifest(), "limit": limit}


def v5_packs(source, shards, template, *, rank, world, worker, workers, accumulation, cursor):
    """Partition shuffled 64-dialogue blocks across ranks and workers without replacement."""
    seed = source.seed
    rank, world_size = worker * world + rank, workers * world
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
        row = encoded_v5_dialogue(template, read_record(doc, shards[i]["images"]))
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
    microstep = cursor.get("next_microstep", worker)
    for pack in best_fit(rows(), pending=pending):
        microstep += workers
        cursor["next_microstep"] = microstep
        cursor["pending"] = [[row["_location"] for row in group] for group in pending]
        for row in pack:
            del row["_location"]
        yield pack
