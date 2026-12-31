"""Nero raw recorder adapter. Enumerating a split only reads recording headers."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from wmllm.agent.rua.nero import image_feature
from wmllm.env.kinematics import asset_sha256

SIDES = ("left", "right")


def inventory(root: Path):
    rows = []
    for path in sorted(root.glob("*/meta.json")):
        if path.resolve() != path:
            raise ValueError("Indirect recording header")
        meta = json.loads(path.read_bytes())
        name = path.parent.name
        source = meta["source_episode_id"]
        if (
            not isinstance(source, str)
            or not source.strip()
            or meta["episode_id"] != name
            or meta["robot"] != "nero_dual"
            or meta["dry_run"]
            or meta["sample_hz"] != 20
            or len(meta["task_colors"]) not in (2, 4)
            or not isinstance(meta["task_colors"], list)
            or len(set(meta["task_colors"])) != len(meta["task_colors"])
            or set(meta["task_colors"]) - {"red", "blue", "yellow", "green"}
        ):
            raise ValueError(f"Invalid Nero recording header: {name}")
        rows.append({"episode": name, "source": source, "header": asset_sha256(path)})
    if not rows:
        raise ValueError("No raw Nero recordings under " + str(root))
    return rows


def partition(rows, recipe):
    groups = {}
    for fold, ids in recipe["groups"].items():
        for number in ids:
            source = f"demo_both_pick{number}"
            if source in groups:
                raise ValueError(f"Overlapping source: {source}")
            groups[source] = fold
    if {r["source"] for r in rows} != set(groups):
        raise ValueError("Source inventory differs from the pinned recipe. Use fresh for new data.")
    result = {fold: [] for fold in ("train", "dev", "test", "reserve")}
    for r in rows:
        result[groups[r["source"]]].append(r)
    if not all(result.values()) or len({r["episode"] for r in rows}) != len(rows):
        raise ValueError("Empty split or duplicate episode")
    return result


def independent(rows, split):
    known = [r for entries in split.values() for r in entries]
    for key in ("source", "episode", "header"):
        if {r[key] for r in rows} & {r[key] for r in known}:
            raise ValueError(f"Fresh data shares a recorded {key}")


@dataclass
class Recording:
    episode: str
    colors: list
    image: np.ndarray
    state: np.ndarray
    commands: np.ndarray
    flange: np.ndarray
    stages: dict
    score: int | None
    evidence: dict
    policy_version: str | None = None
    success: bool | None = None


def read(root, row, exports=None):
    import av

    path = root / row["episode"]

    def file(name):
        child = path / name
        if child.resolve() != child or not child.is_file():
            raise ValueError(f"Missing or indirect input {child}")
        return child

    meta = json.loads(file("meta.json").read_bytes())
    if asset_sha256(file("meta.json")) != row["header"]:
        raise ValueError("Recording metadata changed")
    if exports and path.name in exports:
        video_path = (
            root.parents[1]
            / "pour_rice_simplified/videos/observation.images.head/chunk-000"
            / f"file-{exports[path.name]:03d}.mp4"
        )
        if video_path.resolve() != video_path or len(meta["task_colors"]) != 2:
            raise ValueError("Invalid head camera export")
    else:
        video_path = file("videos/rgb/head.mp4")
    with av.open(str(video_path)) as video:
        frame = next(video.decode(video=0), None)
        if frame is None:
            raise ValueError(f"Missing head image in {path.name}")
        feature = image_feature(frame.to_ndarray(format="rgb24"))
    n = meta["sample_count"]
    if type(n) is not int or not 2 <= n <= 100000:
        raise ValueError(f"Invalid sample count: {path.name}")
    data = np.empty((n, 44))
    telemetry = hashlib.sha256()
    count = 0
    last = -1
    with file("telemetry.jsonl").open("rb") as stream:
        for i, line in enumerate(stream):
            telemetry.update(line)
            tick = json.loads(line)
            if i >= n or i != tick["sample_index"] or tick["wall_time_ns"] <= last:
                raise ValueError(f"Bad sample sequence at {path.name}/{i}")
            last = tick["wall_time_ns"]
            values = []
            for name, key in (("arms", "gripper_width_m"), ("command_arms", "gripper")):
                for arm in SIDES:
                    side = tick[name][arm]
                    if len(side["joint_angles"]) != 7:
                        raise ValueError("Expected seven joint angles per arm")
                    values.extend((*side["joint_angles"], side[key]))
            for arm in SIDES:
                pose = tick["arms"][arm]["flange_pose"]
                if len(pose) != 6:
                    raise ValueError("Expected XYZ and RPY for both flanges")
                values.extend(pose)
            data[i] = values
            count += 1
    if count != n or not np.isfinite(data).all():
        raise ValueError(f"Incomplete telemetry: {path.name}")
    with file("events.jsonl").open("rb") as stream:
        starts = [e["payload"] for e in map(json.loads, stream) if e["event"] == "subtask_start"]
    names = [s["name"] for s in starts]
    edges = [s["samples"] for s in starts] + [n]
    if (
        not names
        or len(set(names)) != len(names)
        or edges[0] < 0
        or any(type(v) is not int for v in edges)
        or min(np.diff(edges)) < 2
        or [s["index"] for s in starts] != list(range(len(names)))
    ):
        raise ValueError(f"Bad subtask boundaries: {path.name}")
    labels = json.loads(file("labels.json").read_bytes())
    score = labels.get("score")
    if score is not None and (type(score) is not int or not 1 <= score <= 5):
        raise ValueError(f"Bad score: {path.name}")
    if labels.get("success") is not None and type(labels["success"]) is not bool:
        raise ValueError("Expected a boolean task outcome or null")
    evidence = {
        "video": video_path.name,
        "telemetry": telemetry.hexdigest(),
        "events": asset_sha256(file("events.jsonl")),
        "labels": asset_sha256(file("labels.json")),
        "head": hashlib.sha256(feature.tobytes()).hexdigest(),
    }
    return Recording(
        path.name,
        meta["task_colors"],
        feature,
        data[:, :16],
        data[:, 16:32],
        data[:, 32:].reshape(n, 2, 6),
        {name: slice(a, b) for name, a, b in zip(names, edges, edges[1:])},
        score,
        evidence,
        meta.get("policy_version"),
        labels.get("success"),
    )
