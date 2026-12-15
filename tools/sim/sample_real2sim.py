"""Bind a real state to its robot. Only read state columns, never video, actions or outcomes."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

from wmllm.api.types import ActionChunk, ActionSpace
from wmllm.env import create_env
from wmllm.env.kinematics import PROFILES, bind, digest, make_model
from wmllm.env.scene import write_scene

ROOT = Path(__file__).resolve().parents[2]


def read_window(path, source, episode, frame, count):
    import pyarrow.parquet as pq

    if episode < 0 or frame < 0 or count < 1:
        raise ValueError("Expected a nonnegative episode/frame and a positive count")
    lance_path = path / (path.name + ".lance")
    keys = ["episode_index", "dataset_from_index", "dataset_to_index"]
    if not lance_path.is_dir():
        keys += ["data/chunk_index", "data/file_index"]
    index = pq.read_table(path / "meta/episodes", columns=keys, filters=[("episode_index", "=", episode)])
    if index.num_rows != 1:
        raise ValueError(f"Missing or duplicate episode {episode} in {path}")
    meta = index.to_pylist()[0]
    start = meta["dataset_from_index"] + frame
    if start + count > meta["dataset_to_index"]:
        raise ValueError("Requested window crosses the episode boundary")
    columns = ["episode_index", "frame_index", "timestamp"] + [key for key, _ in source["fields"]]
    if source.get("reference"):
        columns.append(source["reference"])
    if lance_path.is_dir():
        import lance

        table = lance.dataset(str(lance_path)).take(list(range(start, start + count)), columns=columns)
    else:
        chunk, file = meta["data/chunk_index"], meta["data/file_index"]
        shard = path / f"data/chunk-{chunk:03d}/file-{file:03d}.parquet"
        table = pq.read_table(
            shard,
            columns=columns,
            filters=[
                ("episode_index", "=", episode),
                ("frame_index", ">=", frame),
                ("frame_index", "<", frame + count),
            ],
        )
    rows = sorted(table.to_pylist(), key=lambda row: row["frame_index"])
    if len(rows) != count or any(
        r["episode_index"] != episode
        or r["frame_index"] != frame + i
        or not math.isfinite(r["timestamp"])
        or (i and r["timestamp"] <= rows[i - 1]["timestamp"])
        for i, r in enumerate(rows)
    ):
        raise ValueError("Incomplete, unordered or mismatched state window")
    return rows


def _xyzw(rpy):
    r, p, y = (v / 2 for v in rpy)
    sr, sp, sy = map(math.sin, (r, p, y))
    cr, cp, cy = map(math.cos, (r, p, y))
    return [
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ]


def decode(row, source, robot):
    """Decode the declared fields in source order, then key by arm name."""
    values = []
    for field, width in source["fields"]:
        v = row[field]
        v = v if isinstance(v, (list, tuple)) else [v]
        if len(v) != width or not all(type(x) in (float, int) and math.isfinite(x) for x in v):
            raise ValueError(f"Expected {width} finite numbers for {field}")
        values.extend(v)
    if "indices" in source:
        indices = source["indices"]
        if len(set(indices)) != len(indices) or any(
            type(i) != int or i < 0 or i >= len(values) for i in indices
        ):
            raise ValueError("Invalid source indices")
        values = [values[i] for i in indices]
    layout = source["layout"]
    if (layout == "joints") != ("urdf" in robot):
        raise ValueError("Robot and observation layout disagree")
    arms = {}
    for name in source["order"]:
        if name not in robot["arms"] or name in arms:
            raise ValueError("Unknown or duplicate arm")
        if layout == "joints":
            n = len(robot["arms"][name]["joints"])
            if len(values) < n:
                raise ValueError("Missing joint positions")
            arm = {"joints_rad": values[:n]}
        elif layout in ("xyz_rpy", "xyz_xyzw"):
            n = 6 if layout == "xyz_rpy" else 7
            if len(values) < n:
                raise ValueError("Missing pose")
            arm = {"position_m": values[:3], "quaternion_xyzw": _xyzw(values[3:n]) if n == 6 else values[3:n]}
            if not any(arm["quaternion_xyzw"]):
                raise ValueError(f"Missing {name} pose at frame {row['frame_index']} (zero quaternion)")
        else:
            raise ValueError(f"Unsupported state layout {layout}")
        if "gripper" in robot:
            if len(values) <= n:
                raise ValueError("Missing gripper state")
            arm["gripper"] = values[n]
            n += 1
        arms[name] = arm
        values = values[n:]
    if values or arms.keys() != robot["arms"].keys():
        raise ValueError("Source dimensions or arms do not match robot")
    return arms


def sample(source_id, profiles, path, episode, frame, count, out):
    source = profiles["sources"][source_id]
    profile = source["robot"]
    robot = profiles["robots"][profile]
    info = json.loads((path / "meta/info.json").read_text())
    rows = read_window(path, source, episode, frame, count)
    model = make_model(profile, robot, info["fps"])
    states = [decode(row, source, robot) for row in rows]
    initial = {
        # DROID directory names encode the outcome. Never expose them in the task ID.
        "id": source_id + "_" + digest([path.name, episode, frame, states[0]])[:20],
        "profile_id": profile,
        "timestamp_s": rows[0]["timestamp"],
        "arms": states[0],
        "source": source_id,
    }
    task = bind(model, initial)
    env = create_env(task.env_name)
    space = ActionSpace.JOINT_POS if "urdf" in robot else ActionSpace.EE_POSE
    errors = []
    angles = []
    try:
        first = env.reset(task)
        for i, row in enumerate(rows):
            current = (
                first
                if i == 0
                else env.step(ActionChunk.from_arm_targets([states[i]], space=space)).observation
            )
            if "reference" in source:
                ref = row[source["reference"]]
                tip = current.arms[source["order"][0]]
                errors.append(math.dist(tip.position_mm, [x * 1000 for x in ref[:3]]))
                dot = sum(a * b for a, b in zip(tip.quaternion_xyzw, _xyzw(ref[3:])))
                angles.append(math.degrees(2 * math.acos(min(1, abs(dot)))))
    finally:
        env.close()
    check = {
        "source": source_id,
        "profile_id": profile,
        "episode": episode,
        "frame": frame,
        "gripper": first.extra,
        "frames": count,
        "action_space": space.value,
        "initial": {k: v.to_dict() for k, v in first.arms.items()},
        "contact_dynamics": False,
    }
    if errors:
        check["recorded_tip_max_mm"] = max(errors)
        check["recorded_tip_max_deg"] = max(angles)
    out.mkdir(parents=True, exist_ok=False)
    write_scene(model, out / "scene.yaml")
    for name, data in [
        ("model.json", model),
        ("observation.json", initial),
        ("task.jsonl", task.to_dict()),
        ("check.json", check),
    ]:
        (out / name).write_text(
            json.dumps(data, allow_nan=False, indent=None if name.endswith("jsonl") else 2) + "\n"
        )
    if count > 1:
        with (out / "reference.jsonl").open("w") as stream:
            for row, arms in zip(rows[1:], states[1:]):
                stream.write(
                    json.dumps({"timestamp_s": row["timestamp"], "arms": arms}, allow_nan=False) + "\n"
                )
    print(json.dumps(check, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, help="fineart, droid, bridge, hy or a configured source")
    parser.add_argument("--profiles", type=Path, default=PROFILES)
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--root", type=Path, help="Dataset root containing meta/")
    location.add_argument("--subset", help="DROID success/failure or Hy table_000 through table_005")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument(
        "--count", type=int, default=1, help="Optional offline replay length including the initial state"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    profiles = json.loads(args.profiles.read_text())
    if args.source not in profiles["sources"]:
        parser.error(f"Choose one of {list(profiles['sources'])}")
    base = Path(os.environ.get("WM_AG_DATA", ROOT.parent.parent))
    data = Path(os.environ.get("DATA_DIR", base / "data"))
    source = profiles["sources"][args.source]
    if args.subset and (
        "subset" not in source or Path(args.subset).name != args.subset or args.subset == ".."
    ):
        parser.error("Expected a single subdirectory for a partitioned dataset")
    path = args.root or data / source["dataset"] / (args.subset or source.get("subset", ""))
    try:
        sample(args.source, profiles, path, args.episode, args.frame, args.count, args.out_dir)
    except (ValueError, OSError, ImportError) as exc:
        parser.error(f"{path}, episode {args.episode}, frame {args.frame}: {exc}")


if __name__ == "__main__":
    main()
