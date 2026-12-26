"""Render multiple training views from one compiled SPAR window and the original JPEG bin."""

import hashlib
import json
import math
import random
import re
import unicodedata
from bisect import bisect_right
from collections import OrderedDict, deque
from contextlib import contextmanager
from fractions import Fraction
from functools import lru_cache
from itertools import accumulate, chain, islice
from pathlib import Path
from threading import Lock
from typing import NamedTuple

from .registry import BaseDatasetSource, register_dataset_class

VIEWS = ("control", "future_action", "next_state", "idm", "transition_idm", "grounding_2d3d")
_SEQUENCE_VIEWS = ("control", "future_action", "next_state", "transition_idm")
KIND_VIEWS = {"control": _SEQUENCE_VIEWS, "rotation": _SEQUENCE_VIEWS,
              "idm": ("idm",), "grounding_2d3d": ("grounding_2d3d",)}
V3_FORMAT = "spar-fast-v3"
V3_FILES = ("control.jsonl", "rotation.jsonl")
V3_ACTION_VIEWS = ("control", "future_action")
V3_TASK_TAGS = {
    "control": "[ROBOT_CONTROL]",
    "future_action": "[FUTURE_ACTION]",
    "idm": "[INVERSE_DYNAMICS]",
    "grounding_2d3d": "[GROUNDING]",
}


def _kinds(source, embodiment):
    # The launcher can import the registry before its mounted PyYAML environment is available.
    from wmllm.protocols.robot_profile import TASK_KINDS, source_embodiment_policy

    return tuple(TASK_KINDS[t] for t in source_embodiment_policy(source, embodiment))


def _supported_tasks(source, embodiment):
    kinds = set(_kinds(source, embodiment))
    if "control" in kinds:
        kinds.update(_SEQUENCE_VIEWS)
    return kinds


def fast_files(source, embodiment):
    return (*(f"{kind}.jsonl" for kind in _kinds(source, embodiment)), "rejected.jsonl")


def safe_path(root, *parts):
    """Reject symlinks at every component below the configured root, including dangling ones."""
    path = Path(root)
    if path.is_symlink():
        raise ValueError(f"Unsafe SPAR symlink: {path}")
    for part in parts:
        if part in ("", ".", "..") or Path(part).name != part:
            raise ValueError(f"Unsafe SPAR path: {part}")
        path /= part
        if path.is_symlink():
            raise ValueError(f"Unsafe SPAR symlink: {path}")
    return path


def summary_paths(root):
    return sorted(safe_path(root, p.parent.name, p.name) for p in Path(root).glob("*/summary.json"))


def shard_index(root):
    from wmllm.protocols.action_primitives import strict_json

    index = strict_json(safe_path(root, "all_full", "row_sources.json").read_bytes())
    entries = index["shards"]
    if (not entries or len(entries) != index["total_chunks"]
            or index.get("completed_chunks", len(entries)) != len(entries)
            or ("total_rows" in index and sum(e["rows"] for e in entries) != index["total_rows"])):
        raise ValueError("Incomplete SPAR index")
    numbered = "chunk_index" in entries[0]
    indices = set()
    for entry in entries:
        name = entry["chunk_id"]
        match = re.fullmatch(r"chunk_([0-9]+)_([A-Za-z0-9_.-]+)", name)
        if (not match or match[2] != f"{entry['source']}__{entry['embodiment_tag']}"
                or ("chunk_index" in entry) != numbered
                or (numbered and entry["chunk_index"] != int(match[1]))):
            raise ValueError(f"Inconsistent or unsafe SPAR chunk identity: {name}")
        indices.add(int(match[1]))
    if indices != set(range(len(entries))):
        raise ValueError("Missing SPAR chunk indices")
    return index


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _normalized_goal(text):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def valid_subgoal(task, label):
    return (isinstance(label, str) and 0 < len(label) <= 200 and label.isprintable()
            and not any(token in label for token in ("<", ">", "`", "Subtask:", "Action plan:"))
            and _normalized_goal(label) not in ("", "done", _normalized_goal(task)))


def _v3_template(name):
    from wmllm.protocols.robot_system_prompt import PROTOCOL

    return PROTOCOL / name


@lru_cache(maxsize=2)
def _v3_response(name):
    return _v3_template(name).read_text(encoding="utf-8").strip()


def _revision(v3):
    from wmllm.protocols.robot_system_prompt import prompt_revision

    legacy = prompt_revision()
    if not v3:
        return legacy
    from wmllm.api import action_response

    digest = hashlib.sha256(legacy.encode() + compact(V3_TASK_TAGS).encode())
    for path in (_v3_template("fast_v3.txt"),
                 Path(action_response.__file__), Path(__file__)):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def render_spar_prompt(doc, view, *, horizon=None, camera=None, v3=False):
    """Build the system message for training or inference from public robot metadata only."""
    from wmllm.protocols.robot_profile import robot_profiles
    from wmllm.protocols.robot_system_prompt import render_system_prompt

    if view == "transition_idm":
        view = "idm"
    elif view == "rotation":
        view = "control"
    # V3 shares the robot and action header. The legacy planning prompt requires a fixed length.
    base = "control" if v3 and view == "future_action" else view
    system = render_system_prompt(doc, base, horizon=horizon, camera=camera)
    if not v3:
        return system
    if view not in V3_TASK_TAGS:
        raise ValueError(f"Unsupported V3 view: {view}")
    if view in V3_ACTION_VIEWS:
        header, sep, _ = system.rpartition("\n## EXECUTION\n")
        if not sep:
            raise ValueError("Missing SPAR execution section")
        arms = robot_profiles()[doc["embodiment"]]["arms"]
        single = len(arms) == 1
        history = ("Each prior reply describes one subtask. The following observation was recorded "
                   "after its entire action sequence. Use it to decide the next subtask.")
        instruction = "Identify the current subtask and predict its complete action sequence."
        if view == "future_action":
            history = "Only the current observation is given."
            instruction = "Predict the remaining actions of the current subtask from this observation."
        system = header + "\n" + _v3_response("fast_v3.txt").format(
            motion=("Combine the arm's motions into one target." if single else
                    "Both arms act in parallel. Combine each arm's motions into one target."),
            commands='one "arm" command array' if single else '"left" and "right" command arrays',
            history=history, instruction=instruction,
        )
    return V3_TASK_TAGS[view] + "\n" + system


def _stage_end(turns, start):
    """Exclusive endpoint shared by full subtask control and remaining-action forecasts."""
    goal = _normalized_goal(turns[start]["subgoal"])
    end = start + 1
    while end < len(turns):
        turn = turns[end]
        if not turn["supervise"]:
            break
        if turn["index"] != turns[end - 1]["index"] + 1 or turn["names"] != turns[start]["names"]:
            raise ValueError("Non-adjacent SPAR observations")
        if _normalized_goal(turn["subgoal"]) != goal:
            break
        end += 1
    return end


def _v3_answer(segment, turn, arms):
    from wmllm.protocols.action_primitives import parse_step

    start = turn["index"] - segment[0]["index"]
    if not 0 <= start < len(segment) or segment[start] != turn:
        raise ValueError("Mismatched V3 window")
    end = _stage_end(segment, start)
    actions = [t["step"] for t in segment[start:end]]
    for step in actions[1:]:
        parse_step(step, arms)
    return {"subtask": turn["subgoal"], "actions": actions}


def sample(doc, view, turns, *, v3=False):
    from wmllm.protocols.action_primitives import (
        grounding_points,
        motion,
        parse_step,
        validate_state,
    )
    from wmllm.protocols.robot_profile import robot_profiles
    from wmllm.protocols.robot_system_prompt import task_config

    if view in ("next_state", "transition_idm"):
        before, after = turns
        if after["index"] != before["index"] + 1 or before["names"] != after["names"]:
            raise ValueError("Mismatched SPAR subtask endpoint")
    if view == "transition_idm":
        # Use the same pair as next_state without passing the second pose or command.
        names = [f"{phase}:{camera}" for phase in ("before", "after") for camera in before["names"]]
        turns = [dict(before, frames=before["frames"] + after["frames"], names=names)]
        view = "idm"
    task = task_config(view)
    camera = None
    if view == "grounding_2d3d":
        if len(turns) != 1 or len(turns[0]["names"]) != 1:
            raise ValueError("Expected one grounding observation")
        camera = turns[0]["names"][0]
    system = render_spar_prompt(doc, view, horizon=len(turns), camera=camera, v3=v3)
    robot = robot_profiles()[doc["embodiment"]]
    arms = tuple(robot["arms"])
    v3_action = v3 and view in V3_ACTION_VIEWS
    messages = [{"role": "system", "content": system}]
    cameras = [camera] if camera else [c["name"] for c in robot["cameras"]]
    for turn in turns:
        validate_state(turn["state"], arms)
    # A forward target uses only the successor measurement, never its command.
    for t in (turns[:1] if view == "next_state" else turns):
        parse_step(t["step"], arms)
    observations = turns if view == "control" else turns[:1]
    if v3_action:
        if any(not valid_subgoal(doc["task"], t.get("subgoal")) for t in turns):
            raise ValueError("Invalid SPAR subgoal")
        if not all(t["supervise"] for t in turns):
            raise ValueError("Masked SPAR forecast")
    if view == "idm":
        cameras = [f"{phase}:{name}" for phase in ("before", "after") for name in cameras]
    refs = []
    for i, turn in enumerate(observations):
        names = turn["names"]
        if names != cameras or len(turn["frames"]) != len(cameras):
            raise ValueError("Image order disagrees with robot profile")
        refs.extend(turn["frames"])
        images = "".join(f"[{name}]<image>" for name in names)
        user = images + "\n"
        if task["include_task"]:
            user += f"TASK: {doc['task']}\n"
        user += "CURRENT STATE: " + compact(turn["state"])
        if task["output"] == "state":
            user += "\nCOMMAND: " + compact({"steps": [turn["step"]]})
            answer = turns[1]["state"]
        elif view == "grounding_2d3d":
            answer = {**grounding_points(turn), "action": {"steps": [turn["step"]]}}
        elif v3_action:
            answer = _v3_answer(doc["turns"], turn, arms)
            if i + 1 < len(observations) and observations[i + 1]["index"] != turn["index"] + len(answer["actions"]):
                raise ValueError("Non-adjacent SPAR stages")
        else:
            steps = [turn["step"]]
            if view == "future_action":
                user += f"\nPredict {len(turns)} steps."
                steps = [t["step"] for t in turns]
            answer = {"progress": ", then ".join(map(motion, steps)) + ".", "steps": steps}
        messages.append({"role": "user", "content": user})
        reply = {"role": "assistant", "content": compact(answer)}
        if not turn["supervise"]:
            reply["loss"] = False
        messages.append(reply)
    return messages, refs


def windows(doc, view, max_turns, horizon):
    """No joining documents, rejected steps, unknown transitions or masked auxiliary labels."""
    turns = doc["turns"]
    if horizon is None and view == "control":
        # A control turn starts at a stage boundary. Never replay a suffix as history.
        starts = []
        i = 0
        while i < len(turns):
            if not turns[i]["supervise"]:
                if starts:
                    yield starts
                    starts = []
                i += 1
                continue
            starts.append(turns[i])
            i = _stage_end(turns, i)
            if len(starts) == max_turns:
                yield starts
                starts = []
        if starts:
            yield starts
    elif horizon is None and view == "future_action":
        # Stage starts are already supervised by control. Only show new observations.
        i = 0
        while i < len(turns):
            if not turns[i]["supervise"]:
                i += 1
                continue
            end = _stage_end(turns, i)
            for j in range(i + 1, end):
                yield [turns[j]]
            i = end
    elif view == "control":
        for i in range(0, len(turns), max_turns):
            chunk = turns[i:i + max_turns]
            while chunk and not chunk[-1]["supervise"]:
                chunk = chunk[:-1]
            if chunk:
                yield chunk
    elif view in ("idm", "grounding_2d3d"):
        if len(turns) != 1:
            raise ValueError(f"Expected a single {view} turn")
        if turns[0]["supervise"]:
            yield turns
    elif view in ("future_action", "next_state", "transition_idm"):
        size = horizon if view == "future_action" else 2
        for i in range(len(turns) - size + 1):
            chunk = turns[i:i + size]
            # A masked *following* action does not invalidate its measured observation.
            targets = chunk if view == "future_action" else chunk[:1]
            if all(t["supervise"] for t in targets):
                yield chunk
    else:
        raise ValueError(f"Unknown SPAR view: {view}")


def read_image(stream, ref):
    offset, length, digest = ref
    if offset < 0 or not 0 < length <= 32 * 1024 * 1024:
        raise ValueError("Invalid SPAR JPEG span")
    stream.seek(offset)
    data = stream.read(length)
    if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SPAR JPEG mismatch")
    return {"bytes": data, "path": None}


class _FilePool:
    """Process-wide LRU. Hold the lock only while seeking and reading, never across a yield."""

    def __init__(self, max_open=64):
        if max_open < 1:
            raise ValueError("Expected a positive file limit")
        self.max_open = max_open
        self.files = OrderedDict()
        self.lock = Lock()

    @contextmanager
    def open(self, path):
        with self.lock:
            stream = self.files.pop(path, None)
            if stream is None:
                if len(self.files) == self.max_open:
                    self.files.popitem(last=False)[1].close()
                stream = open(path, "rb")  # noqa: SIM115 - retained until LRU eviction or records() cleanup
            self.files[path] = stream
            yield stream

    def close(self, paths=None):
        with self.lock:
            for path in list(self.files) if paths is None else paths:
                stream = self.files.pop(path, None)
                if stream is not None:
                    stream.close()


_POOL = _FilePool()


def _lines(filename, seed):
    # A suspended reader owns only byte offsets. Another stream may evict either file.
    with _POOL.open(filename) as stream:
        end = stream.seek(0, 2)
        split = 0
        if seed is not None and end:
            key = f"{seed}/{Path(filename).parent.name}/{Path(filename).name}"
            offset = random.Random(key).randrange(end)
            if offset:
                stream.seek(offset - 1)
                stream.readline()
                split = stream.tell() % end
    for pos, stop in ((split, end), (0, split)):
        while pos < stop:
            with _POOL.open(filename) as stream:
                stream.seek(pos)
                line = stream.readline()
                pos = stream.tell()
            if not line or pos > stop:
                raise ValueError(f"Changed SPAR shard: {filename}")
            yield line


def _shard_rows(shard, view, max_turns, horizon, seed=None, v3=False):
    from wmllm.protocols.action_primitives import strict_json

    filename, container, *_ = shard
    kind = Path(filename).stem
    if view not in KIND_VIEWS.get(kind, ()):
        raise ValueError("Wrong SPAR view for document")
    seen = 0
    # Different views of control.jsonl use independent, reproducible offsets.
    separate = view == "future_action" or (v3 and view == "transition_idm")
    offset_seed = f"{seed}/{view}" if seed is not None and separate else seed
    for line in _lines(filename, offset_seed):
        seen += 1
        doc = strict_json(line)
        if seed is not None:
            source, embodiment, _ = shard[4:]
            if (doc["source"], doc["embodiment"], doc["shard"]) != (source, embodiment, Path(filename).parent.name):
                raise ValueError(f"Wrong SPAR document source: {filename}")
        if doc["kind"] != kind:
            raise ValueError("Wrong SPAR kind for file")
        for chunk in windows(doc, view, max_turns, horizon):
            messages, refs = sample(doc, view, chunk, v3=v3)
            with _POOL.open(container) as images:
                payload = [read_image(images, ref) for ref in refs]
            yield {"messages": messages, "images": payload}
    if seed is not None and seen != shard[-1]:
        raise ValueError(f"SPAR segment count mismatch: {filename}")


def records(shards, view, max_turns, horizon, limit, protocol_revision, interleave=False, seed=None,
            v3=False, max_passes=1):
    if protocol_revision != _revision(v3):
        raise ValueError("SPAR prompt configuration changed after dataset preparation")

    def generate(pass_seed):
        streams = deque(_shard_rows(shard, view, max_turns, horizon, pass_seed, v3) for shard in shards)
        while streams:
            row = next(streams[0], None)
            if row is None:
                streams.popleft()
                continue
            yield row
            if interleave:
                streams.rotate(-1)

    try:
        passes = (generate(None if seed is None else seed + i) for i in range(max_passes))
        yield from islice(chain.from_iterable(passes), limit)
    finally:
        _POOL.close(path for shard in shards for path in shard[:2])


def _check_complete(folder, info, entry, kind, view):
    from wmllm.protocols.robot_profile import conversion_matches

    source, tag = entry["source"], entry["embodiment_tag"]
    names = V3_FILES if info["format"] == V3_FORMAT else fast_files(source, tag)
    if f"{kind}.jsonl" not in names:
        raise ValueError(f"Unsupported SPAR view {view} for {source}/{tag}")
    if (info["total_rows"] != entry["rows"] or info["stats"]["rows"] != entry["rows"]
            or info.get("input", {}).get("rows", entry["rows"]) != entry["rows"]
            or not conversion_matches(info, source, tag, folder.name)):
        raise ValueError(f"Incomplete or stale SPAR shard: {folder}")
    counts = info.get("views_at_4_turns_horizon_3", {})
    counted_view = "control" if info["format"] == V3_FORMAT else view
    if info["segments"].get(kind, 0) <= 0 or counts.get(f"{kind}/{counted_view}", 0) <= 0:
        raise ValueError(f"No usable SPAR {view} windows in {folder}")
    # Publication and resume verify content digests. Avoid rehashing all streams at startup.
    hashes = info.get("sha256", {})
    for name in names:
        path = safe_path(folder, name)
        if not path.is_file():
            raise FileNotFoundError(path)
        if (not re.fullmatch("[0-9a-f]{64}", hashes.get(name, ""))
                or (info["segments"].get(path.stem) and not path.stat().st_size)):
            raise ValueError(f"Incomplete SPAR file: {path}")


class Substream(NamedTuple):
    id: str
    probability: float
    reader: "SparSource"


def sample_indices(probabilities, seed):
    """Replay the inner draw order independently of Swift interleaving and prefetch."""
    rng = random.Random(seed)
    cumulative = tuple(accumulate(probabilities))
    while True:
        yield bisect_right(cumulative, rng.random() * cumulative[-1], hi=len(cumulative) - 1)


def mixed_records(streams, probabilities, seed, limit):
    """Keep one row of lookahead per active stream to detect its last window immediately."""
    active = {}
    ready = {}
    try:
        for n, i in enumerate(islice(sample_indices(probabilities, seed), limit), 1):
            if i not in active:
                active[i] = records(**streams[i])
                ready[i] = next(active[i], None)
                if ready[i] is None:
                    raise ValueError("Empty SPAR substream")
            yield ready.pop(i)
            if n == limit:
                return
            ready[i] = next(active[i], None)
            if ready[i] is None:
                return
    finally:
        for iterator in active.values():
            iterator.close()


def _mapping(value, label):
    if not isinstance(value, dict) or not value or any(not isinstance(k, str) for k in value):
        raise ValueError(f"Expected a nonempty string-keyed SPAR {label} mapping")
    return value


def _weights(value, label):
    for weight in _mapping(value, label).values():
        if type(weight) not in (int, float) or weight <= 0 or (type(weight) is float and not math.isfinite(weight)):
            raise ValueError(f"Expected finite positive SPAR {label} weights")
    # Preserve decimal boundaries when a task uses exactly its eligible groups' budget.
    return {key: Fraction(str(weight)) for key, weight in value.items()}


def _task_probabilities(groups, tasks):
    """Allocate global task shares without changing the source/embodiment shares."""
    total = sum(weight for _, _, weight, _ in groups)
    remaining = [Fraction(weight, total) for _, _, weight, _ in groups]
    task_total = sum(tasks.values())
    eligible = {task: [i for i, group in enumerate(groups) if task in group[3]] for task in tasks}
    probabilities = [{} for _ in groups]
    # SPAR support is nested: allocate restricted tasks (DROID grounding) before shared tasks.
    for task, indices in sorted(eligible.items(), key=lambda item: len(item[1])):
        target = tasks[task] / task_total
        available = sum(remaining[i] for i in indices)
        if target > available:
            raise ValueError(f"SPAR task {task} needs {float(target):.2%} of robot samples, "
                             f"but eligible groups have only {float(available):.2%} available")
        for i in indices:
            share = remaining[i] * target / available
            probabilities[i][task] = share
            remaining[i] -= share
    return probabilities


@register_dataset_class("spar")
class SparSource(BaseDatasetSource):
    """One legacy view or a hierarchical mixture of source/embodiment and task."""

    def __init__(self, path, *, shards_root, view="control", rotation=False, max_turns=4,
                 horizon=None, split="train", seed=42, allow_sample=False, interleave_shards=None,
                 source=None, embodiment=None, tasks=None, sources=None, v3_root=None, max_passes=1):
        super().__init__(path, split=split, seed=seed)
        self.root = Path(shards_root)
        self.view = view
        self.rotation = rotation
        if type(max_passes) is not int or max_passes < 1:
            raise ValueError("Expected a positive integer max_passes")
        self.max_passes = max_passes
        self.max_turns = max_turns
        self.horizon = 3 if horizon is None and v3_root is None else horizon
        self.allow_sample = allow_sample
        self.interleave_shards = interleave_shards
        self.source = source
        self.embodiment = embodiment
        self.tasks = tasks
        self.sources = sources
        self.v3_root = Path(v3_root) if v3_root is not None else None
        if sources is not None and tasks is None:
            raise ValueError("SPAR sources require tasks")
        if tasks is not None:
            if view != "control" or rotation is not False or source is not None or embodiment is not None:
                raise ValueError("SPAR tasks and single-view options are mutually exclusive")
            if (sources is None) == (interleave_shards is None):
                raise ValueError("SPAR tasks require exactly one of sources or interleave_shards")
            self.tasks = _weights(tasks, "tasks")
            unknown = self.tasks.keys() - {*VIEWS, "rotation"}
            if unknown:
                raise ValueError(f"Unknown SPAR tasks: {sorted(unknown)}")
        if self.v3_root is not None and (view == "next_state" or "next_state" in (self.tasks or {})):
            raise ValueError("Unsupported V3 view: next_state")
        if (source is not None or tasks is not None) and type(seed) is not int:
            raise ValueError("Expected an integer SPAR seed")
        if source is not None and interleave_shards is not None:
            raise ValueError("source and interleave_shards are mutually exclusive")
        if source is None and embodiment is not None:
            raise ValueError("embodiment requires source")

    def _interleave_reports(self, root=None):
        names = self.interleave_shards
        if (not isinstance(names, list) or not names or
                any(not isinstance(n, str) or not n.startswith("chunk_") or Path(n).name != n for n in names)
                or len(set(names)) != len(names)):
            raise ValueError("interleave_shards must name distinct SPAR chunk directories")
        return [safe_path(root or self.path, name, "summary.json") for name in names]

    def _groups(self):
        from wmllm.protocols.action_primitives import strict_json

        if self.sources is None:
            # Early AgiBot summaries store the pair only in the canonical chunk name.
            for report in self._interleave_reports():
                info = strict_json(report.read_bytes())
                match = re.fullmatch(r"chunk_\d+_(.+)__(.+)", report.parent.name)
                pair = info.get("source"), info.get("embodiment")
                if match:
                    if pair != (None, None) and pair != match.groups():
                        raise ValueError(f"Inconsistent SPAR source/embodiment: {report}")
                    pair = match.groups()
                if self.tasks.keys() - _supported_tasks(*pair):
                    raise ValueError(f"Unsupported SPAR task for {report.parent.name}")
            yield None, None, 1, self.tasks
            return
        for source, tags in _mapping(self.sources, "sources").items():
            for tag, weight in _weights(tags, "embodiments").items():
                supported = _supported_tasks(source, tag)
                tasks = {k: w for k, w in self.tasks.items() if k in supported}
                if not tasks:
                    raise ValueError(f"No supported SPAR tasks for {source}/{tag}")
                yield source, tag, weight, tasks

    def substreams(self):
        """Expand in recipe order. Reuse single-view readers for validation, counts and training."""
        if self.tasks is None:
            task = "rotation" if self.rotation else self.view
            return (Substream(task, 1.0, self),)
        groups = list(self._groups())
        probabilities = _task_probabilities(groups, self.tasks)
        streams = []
        for (source, tag, _, tasks), shares in zip(groups, probabilities, strict=True):
            prefix = f"{source}/{tag}" if source else "interleave"
            for task in tasks:
                if not shares[task]:
                    continue
                reader = SparSource(
                    self.path, shards_root=self.root, source=source, embodiment=tag,
                    view="control" if task == "rotation" else task, rotation=task == "rotation",
                    max_turns=self.max_turns, horizon=self.horizon, seed=self.seed, split=self.split,
                    allow_sample=self.allow_sample, interleave_shards=self.interleave_shards,
                    v3_root=self.v3_root, max_passes=self.max_passes,
                )
                probability = float(shares[task])
                streams.append(Substream(f"{prefix}/{task}", probability, reader))
        # Absorb floating point roundoff in the last interval.
        streams[-1] = streams[-1]._replace(probability=1.0 - sum(s.probability for s in streams[:-1]))
        if any(s.probability <= 0 for s in streams):
            raise ValueError("SPAR weights exceed sampling precision")
        return tuple(streams)

    @property
    def _uses_v3_index(self):
        return self.v3_root is not None and self.view in V3_ACTION_VIEWS

    @property
    def _root(self):
        return self.v3_root if self._uses_v3_index else self.path

    def _inputs(self, *, lower_bound=False):
        from wmllm.protocols.action_primitives import strict_json

        kind = self.view if self.view in ("idm", "grounding_2d3d") else ("rotation" if self.rotation else "control")
        if self.view not in KIND_VIEWS[kind] or (self.rotation and kind != "rotation"):
            raise ValueError("Invalid SPAR kind/view")
        files = []
        count = 0
        count_key = f"{kind}/{self.view}"
        selected = {}
        root = self._root
        if self.source is not None:
            entries = shard_index(self.root.parent)["shards"]
            selected = {e["chunk_id"]: e for e in entries if e["source"] == self.source
                        and (self.embodiment is None or e["embodiment_tag"] == self.embodiment)}
            if not selected:
                raise ValueError(f"No indexed SPAR shards for {self.source}/{self.embodiment}")
            reports = [safe_path(root, name, "summary.json") for name in selected]
            random.Random(self.seed).shuffle(reports)
        elif self.interleave_shards is None:
            reports = summary_paths(root)
        else:
            reports = self._interleave_reports(root)
        for report in reports:
            info = strict_json(report.read_bytes())
            if info["shard"] != report.parent.name or info["format"] != (V3_FORMAT if self._uses_v3_index else "spar-fast-v1"):
                raise ValueError(f"Invalid SPAR manifest {report}")
            if self._uses_v3_index:
                parents = {"fast": self.path, "dialogue": safe_path(self.path.parent, "dialogues")}
                for key, directory in parents.items():
                    original = safe_path(directory, info["shard"], "summary.json")
                    if info.get(f"{key}_manifest_sha256") != hashlib.sha256(original.read_bytes()).hexdigest():
                        raise ValueError(f"Stale SPAR V3 input: {original}")
            if selected:
                _check_complete(report.parent, info, selected[info["shard"]], kind, self.view)
            if not self.allow_sample and info["stats"]["rows"] != info["total_rows"]:
                raise ValueError(f"Sampled SPAR shard, set allow_sample only for diagnostics: {report}")
            if not info["segments"].get(kind):
                if self.interleave_shards is not None:
                    raise ValueError(f"Frozen SPAR shard lacks {kind} segments: {report}")
                continue
            if self._uses_v3_index:
                if self.view == "control":
                    stats = info.get("dialogues_at_4_stages", {}) if self.max_turns == 4 else {}
                    # A segment always yields at least one dialogue, including on legacy indexes.
                    size = stats.get(kind, info["segments"][kind] if lower_bound else None)
                else:
                    size = info.get("interior_starts", {}).get(kind)
            else:
                key = "views_at_4_turns_horizon_3" if self.v3_root else (
                    f"views_at_{self.max_turns}_turns_horizon_{self.horizon}")
                size = info.get(key, {}).get(count_key)
            count = None if count is None or size is None else count + size
            path = safe_path(report.parent, f"{kind}.jsonl")
            container = safe_path(self.root, info["shard"], "part-0000_frames.bin")
            if selected:
                entry = selected[info["shard"]]
                if not container.is_file():
                    raise FileNotFoundError(container)
                if container.stat().st_size != entry["bin_bytes"]:
                    raise ValueError(f"Wrong SPAR image container size: {container}")
            item = (str(path), str(container), path.stat().st_mtime_ns, container.stat().st_size)
            if selected:
                item += (entry["source"], entry["embodiment_tag"], info["segments"][kind])
            files.append(item)
        if not files:
            raise ValueError(f"No completed SPAR {kind} in {root}")
        return files, count

    def window_count(self, *, lower_bound=False):
        """Return the exact count when known, optionally a conservative sampling bound."""
        if self.tasks is None:
            return self._inputs(lower_bound=lower_bound)[1]
        counts = [s.reader.window_count(lower_bound=lower_bound) for s in self.substreams()]
        return None if None in counts else sum(counts)

    def validate(self):
        if self.tasks is not None:
            for stream in self.substreams():
                stream.reader.validate()
            return
        if self.split != "train":
            raise ValueError("SPAR packs lack verified episode splits. Use a separate held-out source.")
        if (self.view not in VIEWS or type(self.max_turns) is not int or self.max_turns < 1
                or (self.v3_root is None and (type(self.horizon) is not int or self.horizon not in (2, 3, 4)))
                or type(self.rotation) is not bool):
            raise ValueError("Invalid SPAR view, window or horizon")
        if self.rotation and self.view == "idm":
            raise ValueError("IDM has its own source documents")
        if self._uses_v3_index and self.horizon is not None:
            raise ValueError("SPAR V3 uses subtask boundaries. Set horizon: null.")
        if self.window_count() == 0:
            raise ValueError(f"No usable SPAR {self.view} windows in {self._root}")

    def generator_and_kwargs(self, limit=None):
        if self.tasks is not None:
            streams = self.substreams()
            return mixed_records, {
                "streams": tuple(s.reader.generator_and_kwargs()[1] for s in streams),
                "probabilities": tuple(s.probability for s in streams),
                "seed": self.seed, "limit": limit,
            }
        files, _ = self._inputs()
        interleave = self.interleave_shards is not None or self.source is not None
        # Auxiliary tasks use V3 prompts with their original, unfiltered shards.
        v3 = self.v3_root is not None
        # Keep an explicit round-robin mix as one logical stream, including its global sample limit.
        return records, {"shards": tuple(files) if interleave else files, "interleave": interleave,
                             **({"v3": True} if v3 else {}),
                             **({"max_passes": self.max_passes} if self.max_passes > 1 else {}),
                             "view": self.view, "max_turns": self.max_turns, "horizon": self.horizon,
                             "seed": self.seed if self.source is not None else None,
                             "limit": limit, "protocol_revision": _revision(v3)}
