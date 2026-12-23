"""Render multiple training views from one compiled SPAR window and the original JPEG bin."""

import hashlib
import json
from collections import deque
from itertools import islice
from pathlib import Path

from wmllm.protocols.action_primitives import motion
from wmllm.protocols.robot_profile import robot_profiles
from wmllm.protocols.robot_system_prompt import (
    prompt_revision,
    render_system_prompt,
    task_config,
)

from .registry import BaseDatasetSource

VIEWS = ("control", "future_action", "next_state", "idm", "transition_idm")


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def sample(doc, view, turns):
    if view in ("next_state", "transition_idm"):
        before, after = turns
        if after["index"] != before["index"] + 1 or before["names"] != after["names"]:
            raise ValueError("Mismatched adjacent SPAR observations")
    if view == "transition_idm":
        # Use the same pair as next_state without passing the second pose or command.
        names = [f"{phase}:{camera}" for phase in ("before", "after") for camera in before["names"]]
        turns = [dict(before, frames=before["frames"] + after["frames"], names=names)]
        view = "idm"
    task = task_config(view)
    system = render_system_prompt(doc, view, horizon=len(turns))
    messages = [{"role": "system", "content": system}]
    cameras = [c["name"] for c in robot_profiles()[doc["embodiment"]]["cameras"]]
    if view == "idm":
        cameras = [f"{phase}:{name}" for phase in ("before", "after") for name in cameras]
    refs = []
    for turn in (turns if view == "control" else turns[:1]):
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
    if view == "control":
        for i in range(0, len(turns), max_turns):
            chunk = turns[i:i + max_turns]
            while chunk and not chunk[-1]["supervise"]:
                chunk = chunk[:-1]
            if chunk:
                yield chunk
    elif view == "idm":
        if turns[0]["supervise"]:
            yield turns
    else:
        size = horizon if view == "future_action" else 2
        for i in range(len(turns) - size + 1):
            chunk = turns[i:i + size]
            # A masked *following* action does not invalidate its measured observation.
            targets = chunk if view == "future_action" else chunk[:1]
            if all(t["supervise"] for t in targets):
                yield chunk


def read_image(stream, ref):
    offset, length, digest = ref
    if offset < 0 or not 0 < length <= 32 * 1024 * 1024:
        raise ValueError("Invalid SPAR JPEG span")
    stream.seek(offset)
    data = stream.read(length)
    if len(data) != length or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("SPAR JPEG mismatch")
    return {"bytes": data, "path": None}


def _shard_rows(shard, view, max_turns, horizon):
    filename, container, *_ = shard
    with open(filename, encoding="utf-8") as source, open(container, "rb") as images:
        for line in source:
            doc = json.loads(line)
            if (doc["kind"] == "idm") != (view == "idm"):
                raise ValueError("Wrong SPAR view for document")
            for chunk in windows(doc, view, max_turns, horizon):
                messages, refs = sample(doc, view, chunk)
                yield {"messages": messages, "images": [read_image(images, ref) for ref in refs]}


def records(shards, view, max_turns, horizon, limit, protocol_revision, interleave=False):
    if protocol_revision != prompt_revision():
        raise ValueError("SPAR prompt configuration changed after dataset preparation")

    def generate():
        streams = deque(_shard_rows(shard, view, max_turns, horizon) for shard in shards)
        while streams:
            row = next(streams[0], None)
            if row is None:
                streams.popleft()
                continue
            yield row
            if interleave:
                streams.rotate(-1)

    yield from islice(generate(), limit)


class SparSource(BaseDatasetSource):
    """Select a view by dataset options. Only completed compiler outputs are visible."""

    def __init__(self, path, *, shards_root, view="control", rotation=False, max_turns=4,
                 horizon=3, split="train", seed=42, allow_sample=False, interleave_shards=None):
        super().__init__(path, split=split, seed=seed)
        self.root = Path(shards_root)
        self.view = view
        self.rotation = rotation
        self.max_turns = max_turns
        self.horizon = horizon
        self.allow_sample = allow_sample
        self.interleave_shards = interleave_shards

    def _inputs(self):
        kind = "idm" if self.view == "idm" else ("rotation" if self.rotation else "control")
        files = []
        count = 0
        count_key = f"{kind}/{self.view}"
        if self.interleave_shards is None:
            reports = sorted(self.path.glob("*/summary.json"))
        else:
            names = self.interleave_shards
            if (not isinstance(names, list) or not names or
                    any(not isinstance(n, str) or not n.startswith("chunk_") or Path(n).name != n for n in names)
                    or len(set(names)) != len(names)):
                raise ValueError("interleave_shards must name distinct SPAR chunk directories")
            reports = [self.path / name / "summary.json" for name in names]
        for report in reports:
            info = json.loads(report.read_text())
            if info["shard"] != report.parent.name or info["format"] != "spar-fast-v1":
                raise ValueError(f"Invalid SPAR manifest {report}")
            if not self.allow_sample and info["stats"]["rows"] != info["total_rows"]:
                raise ValueError(f"Sampled SPAR shard, set allow_sample only for diagnostics: {report}")
            if not info["segments"].get(kind):
                if self.interleave_shards is not None:
                    raise ValueError(f"Frozen SPAR shard lacks {kind} segments: {report}")
                continue
            stats = info.get(f"views_at_{self.max_turns}_turns_horizon_{self.horizon}", {})
            if count is not None:
                count = count + stats[count_key] if count_key in stats else None
            path = report.parent / f"{kind}.jsonl"
            container = self.root / info["shard"] / "part-0000_frames.bin"
            files.append((str(path), str(container), path.stat().st_mtime_ns, container.stat().st_size))
        if not files:
            raise ValueError(f"No completed SPAR {kind} in {self.path}")
        return files, count

    def window_count(self):
        """Return the compiler's exact count, or None for an unmeasured window size."""
        return self._inputs()[1]

    def validate(self):
        if self.split != "train":
            raise ValueError("SPAR packs lack verified episode splits. Use a separate held-out source.")
        if (self.view not in VIEWS or type(self.max_turns) is not int or self.max_turns < 1
                or type(self.horizon) is not int or self.horizon not in (2, 3, 4)
                or type(self.rotation) is not bool):
            raise ValueError("Invalid SPAR view, window or horizon")
        if self.rotation and self.view == "idm":
            raise ValueError("IDM has its own source documents")
        if self.window_count() == 0:
            raise ValueError(f"No usable SPAR {self.view} windows in {self.path}")

    def generator_and_kwargs(self, limit=None):
        files, _ = self._inputs()
        interleave = self.interleave_shards is not None
        # Keep an explicit round-robin mix as one logical stream, including its global sample limit.
        return records, {"shards": tuple(files) if interleave else files, "interleave": interleave,
                             "view": self.view, "max_turns": self.max_turns, "horizon": self.horizon,
                             "limit": limit, "protocol_revision": prompt_revision()}
