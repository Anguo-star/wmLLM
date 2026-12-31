"""SPAR V7. Deterministic mixtures of physical control and filtered VQA packs."""

import hashlib
import json
import math
import random
import re
from copy import deepcopy
from functools import lru_cache
from io import BytesIO
from itertools import count, islice, pairwise
from pathlib import Path

from . import spar_v5, spar_v6, spar_v7_sim
from .fineart_fast import _line_offsets, read_fineart_shards
from .registry import BaseDatasetSource, register_dataset_class
from .spar import V3_TASK_TAGS, compact, safe_path
from .spar_v7_adapters import (
    HY_UMI,
    CalibratedUmiSpec,
    _fineart_format,
    _has_visual_history,
    fineart_to_v7_dialogue,
    hy_umi_raw_to_eef_state,
    hy_umi_to_v7_dialogue,
)
from .split_files import _location_index

__all__ = [
    "CalibratedUmiSpec", "SparV7Source", "WmFastV1Source", "fineart_to_v7_dialogue", "hy_umi_raw_to_eef_state",
    "hy_umi_to_v7_dialogue", "v7_packs", "v7_spar_sample",
]


def _control_endpoint(n, rng, chunk_percent, rollout_percent, max_actions):
    """Choose the visible prefix before inspecting any future annotations."""
    draw = rng.randrange(100)
    if draw < chunk_percent and n >= 2:
        return "actions", rng.randrange(n - 1)
    if chunk_percent <= draw < chunk_percent + rollout_percent and n >= 3 and max_actions >= 2:
        return "rollout", rng.randrange(n - 2)
    return "action", n - 1


def _control_cut(doc, rng, chunk_percent, rollout_percent, max_actions):
    raw = doc["messages"]
    n = len(raw) // 2
    cameras = raw[1]["content"].count("<image>")
    if len(raw) != 2 * n + 1 or len(doc["images"]) != n * cameras:
        raise ValueError("Malformed SPAR control window")
    kind, t = _control_endpoint(n, rng, chunk_percent, rollout_percent, max_actions)
    if kind == "action":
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


def _image_size(size):
    if size is None:
        return None
    if not isinstance(size, (tuple, list)) or len(size) != 2 or not all(type(n) is int and n > 0 for n in size):
        raise ValueError("Expected a simulation image size of [width, height] or None")
    return tuple(size)


def _descriptor(name, path, version, data_format=None):
    # Identify immutable prepared shards by their layout and version without hashing TB of media.
    if data_format:
        version = (version, data_format)
    digest = hashlib.sha256(repr((name, str(path), version)).encode()).hexdigest()
    return {"stream": name, "records": str(path), "sha256": digest, "offsets": None,
            "images": None, "embodiment": None, "format": data_format}


def _jsonl_files(root, split):
    # Never ask generic split discovery to walk the sibling images directory.
    if root.is_file() and root.suffix == ".jsonl":
        return [root.resolve()]
    for directory in (root / split, root):
        files = sorted({p.resolve() for p in directory.glob("*.jsonl") if p.is_file()})
        if files:
            return files
    raise ValueError(f"No {split} JSONL shards in {root}")


def _first_messages(path):
    with path.open("rb") as stream:
        line = stream.readline()
    return json.loads(line)["messages"] if line.strip() else []


def _fineart_shards(root, split, data_format):
    indexes = ("groups.json", "fast/index.json", "index.json", f"{split}/index.json")
    indexed = root.name == "index.json" or any((root / index).is_file() for index in indexes)
    if data_format == "auto" and (root / split / "train.jsonl").is_file():
        data_format = "nanoastra_events"
    if indexed and data_format != "nanoastra_events":
        files = [root]
        data_format = "ee_delta_v3"
    else:
        files = _jsonl_files(root, split)
        if data_format == "auto":
            # The deployed fineart_fast also has train/*.jsonl (symlinks to candidates).
            data_format = "ee_delta_v3" if (root / "runs").is_dir() else _fineart_format(_first_messages(files[0]))
    for path in files:
        if data_format == "ee_delta_v3":
            for file, modified, prompt in read_fineart_shards(path, split=split):
                yield _descriptor("fineart", file, (modified, prompt), data_format)
        else:
            yield _descriptor("fineart", path, path.stat().st_mtime_ns, data_format)


def _umi_format(root, file):
    if root.is_file():
        root = root.parent
    if root.name == "train":
        root = root.parent
    if any((root / "audit" / name).is_file() for name in ("train_metrics.json", "counts.json")):
        return "nanoastra_events"
    return "nanoastra_events" if _has_visual_history(_first_messages(file)) else "legacy_v7"


_REAL = ("spar", "fineart", "hy_umi")
_GROUPS = ("head", "mid", "priority")


def _number(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _load_strata(root):
    if root.is_file():
        root = root.parent
    if root.name == "train":
        root = root.parent
    audit = root / "audit"
    path = audit / "strata.json"
    if not path.exists():
        return None
    data = path.read_bytes()
    meta = json.loads(data)
    ids = (audit / "strata_uint8.bin").read_bytes()
    targets = meta["target_epochs"]
    counts = [ids.count(k) for k in range(3)]
    if (len(targets) != 3 or not all(_number(w) for w in targets)
            or sum(counts) != len(ids) or meta.get("counts", counts) != counts
            or ("sha256" in meta and meta["sha256"] != hashlib.sha256(ids).hexdigest())):
        raise ValueError(f"Invalid strata index in {audit}")
    return ids, targets, hashlib.sha256(data + ids).hexdigest()


@register_dataset_class("spar_v7")
class SparV7Source(BaseDatasetSource):
    def __init__(self, path, *, shards_root=None, fineart_root=None, hy_umi_root=None, honey_root=None,
                 spar_sim_root: str | Path | None = None, spar_sim_percent: dict[str, float] | float = 0.0,
                 sim_window_turns: int = 8, sim_libero_image_size: tuple[int, int] | list[int] | None = (256, 256),
                 sim_robodojo_image_size: tuple[int, int] | list[int] | None = (480, 360),
                 fineart_format: str = "auto", hy_umi_format: str = "auto",
                 extra_umi_sources: dict | None = None, spar_percent: float = 50.0, fineart_percent: float = 25.0,
                 hy_umi_percent: float = 15.0, honey_percent: float = 10.0, chunk_percent: int = 35,
                 rollout_percent: int = 15, max_actions: int = 4, think_mode: str = "fast",
                 decontaminate_honey: bool = True, split="train", seed=42, sim_offset_windows: bool = False,
                 stratified_after_cycles: int | None = None, spar_embodiment_weights: dict | None = None,
                 use_strata_index: bool = False, sim_max_epochs: float | None = None,
                 honey_max_supervised_percent: float | None = None, honey_soft_supervised_percent: float | None = None):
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
        if fineart_format not in ("auto", "ee_delta_v3", "nanoastra_events"):
            raise ValueError("Invalid fineart_format")
        if hy_umi_format not in ("auto", "legacy_v7", "nanoastra_events"):
            raise ValueError("Invalid hy_umi_format")
        self.fineart_format, self.hy_umi_format = fineart_format, hy_umi_format
        self.chunk_percent, self.rollout_percent = chunk_percent, rollout_percent
        self.max_actions, self.think_mode = max_actions, think_mode
        self.decontaminate_honey = decontaminate_honey

        roots = {"spar": shards_root, "fineart": fineart_root, "hy_umi": hy_umi_root}
        weights = {"spar": spar_percent, "fineart": fineart_percent, "hy_umi": hy_umi_percent}
        if type(sim_window_turns) is not int or sim_window_turns < 1:
            raise ValueError("sim_window_turns must be a positive integer")
        if type(sim_offset_windows) is not bool or (sim_offset_windows and sim_window_turns % 2):
            raise ValueError("sim_offset_windows requires an even window size")
        if type(use_strata_index) is not bool:
            raise ValueError("use_strata_index must be boolean")
        if stratified_after_cycles is not None and (
                type(stratified_after_cycles) is not int or stratified_after_cycles < 0):
            raise ValueError("Invalid stratified_after_cycles")
        if stratified_after_cycles is not None and spar_embodiment_weights is None:
            spar_embodiment_weights = {"head": 0.25, "mid": 3.35, "priority": 4.50}
        if spar_embodiment_weights is not None and (
                not isinstance(spar_embodiment_weights, dict) or set(spar_embodiment_weights) != set(_GROUPS)
                or not all(_number(v) for v in spar_embodiment_weights.values())
                or not any(spar_embodiment_weights.values())):
            raise ValueError("Expected nonnegative head, mid and priority residual weights")
        if sim_max_epochs is not None and not _number(sim_max_epochs):
            raise ValueError("Invalid sim_max_epochs")
        if honey_max_supervised_percent is not None and (
                not _number(honey_max_supervised_percent) or honey_max_supervised_percent > 100):
            raise ValueError("Invalid honey_max_supervised_percent")
        if honey_soft_supervised_percent is not None and (
                honey_max_supervised_percent is None or not _number(honey_soft_supervised_percent)
                or honey_soft_supervised_percent > honey_max_supervised_percent):
            raise ValueError("Invalid honey_soft_supervised_percent")
        self.sim_offset_windows = sim_offset_windows
        self.stratified_after_cycles = stratified_after_cycles
        self.spar_embodiment_weights = spar_embodiment_weights
        self.use_strata_index = use_strata_index
        self.sim_max_epochs = sim_max_epochs
        self.honey_max_supervised_percent = honey_max_supervised_percent
        if honey_soft_supervised_percent is None and honey_max_supervised_percent is not None:
            honey_soft_supervised_percent = 0.9 * honey_max_supervised_percent
        self.honey_soft_supervised_percent = honey_soft_supervised_percent
        self.sim_window_turns = sim_window_turns
        self.sim_libero_image_size = _image_size(sim_libero_image_size)
        self.sim_robodojo_image_size = _image_size(sim_robodojo_image_size)
        if type(spar_sim_percent) in (float, int) and spar_sim_percent == 0:
            spar_sim_percent = {}
        elif not isinstance(spar_sim_percent, dict):
            raise ValueError("spar_sim_percent must be zero or a mapping of suite percentages")
        for suite in spar_sim_percent:
            spar_v7_sim.check_suite(suite)
        if spar_sim_root is not None:
            if not isinstance(spar_sim_root, (str, Path)) or not str(spar_sim_root).strip():
                raise ValueError("Invalid spar_sim_root")
            spar_sim_root = Path(spar_sim_root).expanduser()
            if set(spar_sim_root.parts) & {"robotwin2_clean", "robotwin2_rand"}:
                raise ValueError("Unsupported SPAR simulation root")
        for suite in spar_v7_sim.SIM_SUITES:
            name = f"sim_{suite}"
            percent = spar_sim_percent.get(suite, 0)
            if not _permille(name, percent):
                continue
            if think_mode != "fast":
                raise ValueError("SPAR simulation streams require fast mode")
            if spar_sim_root is None:
                raise ValueError("SPAR simulation streams require spar_sim_root")
            roots[name], weights[name] = spar_sim_root / suite, percent
        self.umi_specs = {"hy_umi": HY_UMI}
        if extra_umi_sources is not None:
            if not isinstance(extra_umi_sources, dict) or not all(
                isinstance(k, str) and re.fullmatch(r"[A-Za-z][\w-]*", k)
                and not k.startswith("sim_") and k not in (*roots, "honey", "next_microstep",
                                                           "rerouted", "honey_soft_slots")
                for k in extra_umi_sources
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
        self.guarded = ((sim_max_epochs is not None and any(k.startswith("sim_") for k in self.roots))
                        or (self.honey is not None and honey_max_supervised_percent is not None))
        if self.guarded and not set(_REAL).intersection(self.roots):
            raise ValueError("Runtime guards require a real-robot stream")
        # Swift reconstructs the source separately from the Arrow manifest.
        self.strata = self._indices()
        self._slots = tuple(name for name, weight in self.permille.items() for _ in range(weight))

    def _indices(self):
        if not self.use_strata_index:
            return {}
        return {name: index for name in ("fineart", "hy_umi")
                if name in self.roots and (index := _load_strata(self.roots[name])) is not None}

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
                # Arrow infers the columns of the whole mixture from the first record.
                shards.extend(dict(entry, stream=name, format=None) for entry in entries)
            elif name == "honey":
                paths = sorted(str(p.relative_to(root)) for p in root.glob("*/*/train-*.parquet"))
                if not paths:
                    raise ValueError("Missing Honey training shards")
                shards.append(_descriptor(name, root, paths))
            elif name == "fineart":
                shards.extend(_fineart_shards(root, self.split, self.fineart_format))
            elif name.startswith("sim_"):
                suite = name.removeprefix("sim_")
                files = spar_v7_sim.parquet_files(root, suite)
                # PackedStream hashes descriptor digests. Include the adapter and calibration here.
                version = (hashlib.sha256(Path(spar_v7_sim.__file__).read_bytes()).hexdigest(),
                           self.sim_window_turns, self.sim_libero_image_size, self.sim_robodojo_image_size,
                           sorted(spar_v7_sim.libero_eval_tasks()) if suite == "libero" else None,
                           [(p.name, (stat := p.stat()).st_size, stat.st_mtime_ns) for p in files])
                shards.append(_descriptor(name, root, version))
            else:
                files = _jsonl_files(root, self.split)
                data_format = self.hy_umi_format
                if data_format == "auto":
                    data_format = _umi_format(root, files[0])
                for file in files:
                    shards.append(_descriptor(name, file, file.stat().st_mtime_ns, data_format))
        self.strata = self._indices()
        version = (self.sim_offset_windows, self.stratified_after_cycles, self.use_strata_index,
                   sorted((self.spar_embodiment_weights or {}).items()), self.sim_max_epochs,
                   self.honey_max_supervised_percent, self.honey_soft_supervised_percent)
        for shard in shards:
            index = self.strata.get(shard["stream"])
            identity = (shard["sha256"], version, index[2] if index else None)
            shard["sha256"] = hashlib.sha256(repr(identity).encode()).hexdigest()
        return shards

    def validate(self):
        if self.honey is not None and self.decontaminate_honey:
            spar_v6.eval_hashes()
        self.manifest()

    def generator_and_kwargs(self, limit=None):
        return dialogues, {"source": self, "shards": self.manifest(), "limit": limit}


@register_dataset_class("wm_fast_v1")
class WmFastV1Source(SparV7Source):
    """Fast V1 uses V7's packed training and checkpoint contract."""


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
            # V11 streams have one large file. Build its offsets once across all ranks.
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
            return fineart_to_v7_dialogue(row, rng, fineart_format=shards[i]["format"],
                                          rollout_percent=source.rollout_percent, **options)
        return hy_umi_to_v7_dialogue(row, rng, hy_umi_format=shards[i]["format"],
                                     spec=source.umi_specs[name], **options)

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


def _embodiment_group(tag):
    tag = tag.lower()
    if "agibot" in tag:
        return 0
    if any(key in tag for key in ("agilex", "piper", "franka_3rgb", "franka_dual")):
        return 2
    return 1


def _stratified_order(pools, weights, cycle, seed):
    """Rotate a fixed random permutation per stratum, shuffling the combined quota.

    One cycle exhausts the heaviest stratum. Fractional quotas carry across
    cycles, including when a small stratum earns less than one row per cycle.
    """
    scale = max((w for p, w in zip(pools, weights, strict=True) if p), default=0)
    if not scale:
        raise ValueError("No positive stratum weight on this reader")
    selected = []
    for pool, weight in zip(pools, weights, strict=True):
        size = len(pool)
        if not size or not weight:
            continue
        quota = size * (weight / scale)
        start, end = int(cycle * quota), int((cycle + 1) * quota)
        selected.extend(pool[i % size] for i in range(start, end))
    random.Random(f"{seed}/quota/{cycle}").shuffle(selected)
    return selected


def _sampling_pools(source, name, shards, units, contents, reader, readers, seed):
    """Use whole homogeneous SPAR blocks and line-level V11 indices."""
    pools = [[], [], []]
    if name == "spar":
        order = units.copy()
        random.Random(f"{seed}/ownership").shuffle(order)
        for i, j in order[reader::readers]:
            pools[_embodiment_group(shards[i]["embodiment"])].append((i, j))
        weights = [source.spar_embodiment_weights[k] for k in _GROUPS]
    else:
        ids, targets, _ = source.strata[name]
        base = 0
        for i, j in units:
            size = len(contents(i, j))
            if base + size > len(ids):
                raise ValueError(f"Short strata index for {name}")
            for k in range((reader - base) % readers, size, readers):
                pools[ids[base + k]].append((i, j, k))
            base += size
        if base != len(ids):
            raise ValueError(f"Strata index length mismatch for {name}")
        weights = [max(0, target - source.stratified_after_cycles) for target in targets]
    for k, pool in enumerate(pools):
        random.Random(f"{seed}/stratum/{k}").shuffle(pool)
    return pools, weights


def _init_counts(state):
    for name in ("packs", "exposed_windows", "total_tokens", "supervised_tokens"):
        state.setdefault(name, 0)


def _account(state, pack):
    state["packs"] += 1
    state["exposed_windows"] += len(pack)
    state["total_tokens"] += sum(len(r["input_ids"]) for r in pack)
    state["supervised_tokens"] += sum(1 for r in pack for t in r.get("labels", ()) if t != -100)


def _robot_stream(source, name, shards, template, reader, readers, cursor):
    """Partition blocks or shards, striding the lines when readers share a JSONL file."""
    if template is not _RAW:
        _init_counts(cursor)
    shards = [s for s in shards if s.get("stream", "spar") == name]
    sim = name.startswith("sim_")
    if sim:
        suite = name.removeprefix("sim_")
        spar_v7_sim.check_suite(suite)
        if len(shards) != 1:
            raise ValueError(f"Expected one {name} manifest entry")
        blocks, record = spar_v7_sim.reader(source, suite, shards[0], reader, readers)
        units = list(blocks)
        if source.sim_max_epochs is not None and template is not _RAW:
            cursor["max_windows"] = math.ceil(source.sim_max_epochs * sum(map(len, blocks.values())))
            if cursor["max_windows"] == 0:
                return
        # Simulation blocks have already been partitioned by window count.
        group, groups, lane, lanes = 0, 1, 0, 1
    elif name == "spar":
        units, contents, record = _spar_reader(source, shards)
        if readers > len(units):
            raise ValueError("Insufficient SPAR blocks for data workers")
    else:
        units, contents, record = _jsonl_reader(source, name, shards, readers > len(shards))
    if not units:
        raise ValueError(f"No shards for {name}")
    # If units are scarce, all readers assigned the same unit must use the same permutation.
    if not sim:
        groups = min(readers, len(units))
        group, lane = reader % groups, reader // groups
        lanes = len(range(group, readers, groups))
    seed = f"{source.seed}/{name}"
    stratify = source.stratified_after_cycles is not None and (
        (name == "spar" and source.spar_embodiment_weights is not None) or name in source.strata)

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
        if stratify:
            pools, weights = _sampling_pools(source, name, shards, units, contents, reader, readers, seed)
        for cycle in count(epoch):
            if stratify:
                residual = cycle - source.stratified_after_cycles
                if residual < 0:
                    order = [item for pool in pools for item in pool]
                    random.Random(f"{seed}/{cycle}").shuffle(order)
                else:
                    order = _stratified_order(pools, weights, residual, seed)
            else:
                order = units.copy()
                random.Random(f"{seed}/{cycle}").shuffle(order)
                order = order[group::groups]
            found = bool(unit or start)
            for n in range(unit, len(order)):
                if stratify and name != "spar":
                    row = encode((cycle, *order[n]))
                    if row is not None:
                        found = True
                        cursor["next"] = (cycle, n + 1, 0)
                        yield row
                    continue
                i, j = order[n]
                lines = blocks[i, j].copy() if sim else list(range(len(contents(i, j))))
                random.Random(f"{seed}/{cycle}/{i}/{j}").shuffle(lines)
                if lanes > 1:
                    lines = lines[lane::lanes]
                for offset in range(start, len(lines)):
                    location = lines[offset] if sim else (i, j, lines[offset])
                    row = encode((cycle, *location))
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
        records = rows()
        if sim and source.sim_max_epochs is not None:
            # Pending pack tails are already read but have not yet been exposed.
            pending = sum(map(len, cursor.get("pending", ())))
            remaining = cursor["max_windows"] - cursor.get("exposed_windows", 0) - pending
            records = islice(records, remaining)
        for pack in spar_v6._packed(records, encode, cursor):
            _account(cursor, pack)
            yield pack


def _reroute(source, cursor, rank):
    weights = [(name, source.permille[name]) for name in _REAL if name in source.permille]
    total = sum(w for _, w in weights)
    # A coprime stride spreads redirections even when only a few slots are exhausted.
    stride = next(k for k in range(round(total * 0.618), total + 1) if math.gcd(k, total) == 1)
    n = cursor.get("rerouted", 0)
    cursor["rerouted"] = n + 1
    slot = (rank + n * stride) % total
    for name, weight in weights:
        if slot < weight:
            return name
        slot -= weight


def _defer_honey(source, cursor, pack):
    states = [cursor[k] for k in source.permille]
    if sum(s.get("packs", 0) for s in states) < 20:
        return False
    total = sum(s.get("supervised_tokens", 0) for s in states)
    honey = cursor["honey"].get("supervised_tokens", 0)
    extra = sum(int(t != -100) for row in pack for t in row["labels"])
    if 100 * (honey + extra) > source.honey_max_supervised_percent * (total + extra):
        return True
    if total and 100 * honey >= source.honey_soft_supervised_percent * total:
        cursor["honey_soft_slots"] = cursor.get("honey_soft_slots", 0) + 1
        return cursor["honey_soft_slots"] % 2 == 1
    return False


def v7_packs(source, shards, template, *, rank, world, worker, workers, accumulation, cursor):
    reader, readers = worker * world + rank, workers * world
    if not 0 <= rank < world or not 0 <= worker < workers:
        raise ValueError("Invalid SPAR V7 reader")
    if source.guarded and workers != 1:
        raise ValueError("Rank-wide supervision and epoch guards require one packed reader per rank")
    streams = {}
    for name in source.permille:
        state = cursor.setdefault(name, {})
        _init_counts(state)
        if name == "honey":
            # Keep speculative Honey positions private until a pack passes the token guard.
            honey_state = deepcopy(state)
            streams[name] = spar_v6._honey_packs(source, template, reader, readers, honey_state)
        else:
            streams[name] = _robot_stream(source, name, shards, template, reader, readers, state)
    candidate = None
    for microstep in count(cursor.get("next_microstep", worker), workers):
        slot = (rank + microstep // workers) % world
        name = source.pack_kind(microstep * world + slot)
        pack = None
        if name == "honey":
            if candidate is None:
                candidate = next(streams[name])
            if source.honey_max_supervised_percent is not None and _defer_honey(source, cursor, candidate):
                name = _reroute(source, cursor, rank)
            else:
                pack, candidate = candidate, None
                _account(honey_state, pack)
                cursor["honey"] = deepcopy(honey_state)
        elif name.startswith("sim_") and source.sim_max_epochs is not None:
            state = cursor[name]
            if state.get("exposed_windows", 0) < state.get("max_windows", math.inf):
                pack = next(streams[name], None)
            if pack is None:
                name = _reroute(source, cursor, rank)
        if pack is None:
            pack = next(streams[name])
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
