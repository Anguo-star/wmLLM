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
from wmllm.real2sim import dataset_dir

ROOT = Path(__file__).resolve().parents[2]


def _parquet_rows(path, info, meta, columns, frame, count, *, list_indices=False):
    import pyarrow.parquet as pq

    template = info.get("data_path") or "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    if not isinstance(template, str):
        raise TypeError("Expected a Parquet data_path template")
    chunk, file = meta["data/chunk_index"], meta["data/file_index"]
    size = info.get("chunks_size", 1000)
    if any(type(n) is not int or n < 0 for n in (chunk, file, size)) or not size:
        raise ValueError("Invalid Parquet shard indices or chunks_size")
    episode = meta["episode_index"]
    filters = [
        ("episode_index", "=", episode),
        ("frame_index", ">=", frame),
        ("frame_index", "<", frame + count),
    ]
    if list_indices:
        # Nero v3 stores the three scalars as fixed_size_list[1]. Filter
        # in Arrow, before materializing a potentially very large shard.
        import pyarrow.compute as pc
        import pyarrow.dataset as ds

        ep = pc.list_element(ds.field("episode_index"), 0)
        idx = pc.list_element(ds.field("frame_index"), 0)
        filters = (ep == episode) & (idx >= frame) & (idx < frame + count)
    rows = []
    first = 0
    while len(rows) < count:
        shard = Path(template.format(chunk_index=chunk, file_index=file))
        if shard.is_absolute() or ".." in shard.parts or shard.suffix != ".parquet":
            raise ValueError("Expected a relative Parquet data_path")
        shard = path / shard
        table = pq.read_table(shard, columns=columns, filters=filters)
        if list_indices:
            for key in ("episode_index", "frame_index", "timestamp"):
                if getattr(table[key].type, "list_size", None) != 1:
                    raise ValueError(f"Expected a singleton list for {key}")
                table = table.set_column(columns.index(key), key, pc.list_element(table[key], 0))
        rows.extend(table.to_pylist())
        if len(rows) >= count:
            break
        # Follow only a contiguous episode at the end of a shard. Never scan other partitions.
        with pq.ParquetFile(shard) as parquet:
            if not parquet.num_row_groups:
                break
            tail = parquet.read_row_group(parquet.num_row_groups - 1, ["episode_index", "frame_index"])
            if not tail.num_rows:
                break
            tail_episode = tail["episode_index"][-1].as_py()
            last = tail["frame_index"][-1].as_py()
            if list_indices:
                (tail_episode,), (last,) = tail_episode, last
            if tail_episode != episode:
                break
        if type(last) is not int or last < first or len(rows) != max(0, last + 1 - frame):
            break
        first = last + 1
        file += 1
        if file == size:
            chunk, file = chunk + 1, 0
    return sorted(rows, key=lambda row: row["frame_index"])


def read_window(path, source, episode, frame, count, *, info=None, expected_length=None):
    import pyarrow.parquet as pq

    if any(type(i) is not int for i in (episode, frame, count)) or episode < 0 or frame < 0 or count < 1:
        raise ValueError("Expected a nonnegative episode/frame and a positive count")
    lance_path = path / (path.name + ".lance")
    keys = ["episode_index", "dataset_from_index", "dataset_to_index"]
    if not lance_path.is_dir():
        keys += ["data/chunk_index", "data/file_index"]
    index = pq.read_table(path / "meta/episodes", columns=keys, filters=[("episode_index", "=", episode)])
    if index.num_rows != 1:
        raise ValueError(f"Missing or duplicate episode {episode} in {path}")
    meta = index.to_pylist()[0]
    begin, end = meta["dataset_from_index"], meta["dataset_to_index"]
    if type(begin) is not int or type(end) is not int or not 0 <= begin < end:
        raise ValueError("Invalid episode boundaries")
    if expected_length is not None and end - begin != expected_length:
        raise ValueError("Subtask frame count differs from Parquet episode length")
    start = begin + frame
    if start + count > end:
        raise ValueError("Requested window crosses the episode boundary")
    columns = ["episode_index", "frame_index", "timestamp"] + [key for key, _ in source["fields"]]
    if len(set(columns)) != len(columns):
        raise ValueError("Duplicate state or index column")
    if source.get("reference") and source["reference"] not in columns:
        columns.append(source["reference"])
    if lance_path.is_dir():
        import lance

        table = lance.dataset(str(lance_path)).take(list(range(start, start + count)), columns=columns)
        rows = table.to_pylist()
    else:
        rows = _parquet_rows(
            path, info or {}, meta, columns, frame, count, list_indices=source.get("list_indices", False)
        )
    if len(rows) != count or any(
        type(r["episode_index"]) is not int
        or r["episode_index"] != episode
        or type(r["frame_index"]) is not int
        or r["frame_index"] != frame + i
        or type(r["timestamp"]) not in (int, float)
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


def _values(row, field, width):
    values = row[field]
    values = values if isinstance(values, (list, tuple)) else [values]
    if (
        type(width) is not int
        or width <= 0
        or len(values) != width
        or not all(type(x) in (float, int) and math.isfinite(x) for x in values)
    ):
        raise ValueError(f"Expected {width} finite numbers for {field} at frame {row.get('frame_index')}")
    return values


def _tip_error(tip, reference):
    """XYZ in metres, roll/pitch/yaw in radians. Use the shorter arc for q and -q."""
    expected = _xyzw(reference[3:])
    q = tip.quaternion_xyzw
    diff = math.dist(q, expected)
    total = math.dist(q, [-v for v in expected])
    angle = 4 * math.atan2(min(diff, total), max(diff, total))
    return math.dist(tip.position_mm, [v * 1000 for v in reference[:3]]), math.degrees(angle)


def decode(row, source, robot):
    """Decode the declared fields in source order, then key by arm name."""
    values = []
    for field, width in source["fields"]:
        values.extend(_values(row, field, width))
    if "indices" in source:
        indices = source["indices"]
        if (
            not isinstance(indices, (list, tuple))
            or any(type(i) is not int or not 0 <= i < len(values) for i in indices)
            or len(set(indices)) != len(indices)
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
                raise ValueError(f"Missing {name} pose at frame {row.get('frame_index')} (zero quaternion)")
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


def _replay(env, task, states, space):
    yield env.reset(task)
    for state in states[1:]:
        yield env.step(ActionChunk.from_arm_targets([state], space=space)).observation


def _stats(values):
    ordered = sorted(values)
    return ordered[math.ceil(len(ordered) * 0.95) - 1], ordered[-1]


def sample(source_id, profiles, path, episode, frame, count, out, *, trace=False, demonstration=None):
    if out.exists():
        raise FileExistsError(out)
    source = profiles["sources"][source_id]
    profile = source["robot"]
    robot = profiles["robots"][profile]
    info = json.loads((path / "meta/info.json").read_text(encoding="utf-8"))
    if profile == "nero_dual":
        from tools.sim.nero_rua import validate_layout

        validate_layout(info, source, robot)
    model = make_model(profile, robot, info["fps"])
    rows = read_window(
        path,
        source,
        episode,
        frame,
        count,
        info=info,
        expected_length=demonstration["frames"] if demonstration else None,
    )
    if profile == "nero_dual" and any(
        abs(row["timestamp"] - row["frame_index"] / info["fps"]) > 1e-4 for row in rows
    ):
        raise ValueError("Nero timestamps disagree with the 20 Hz frame grid")
    states = [decode(row, source, robot) for row in rows]
    reference = source.get("reference")
    ref_arms = source.get("reference_arms", [source.get("reference_arm", source["order"][0])])
    if (reference or "reference_arm" in source or "reference_arms" in source) and (
        not reference
        or not isinstance(ref_arms, list)
        or not ref_arms
        or len(set(ref_arms)) != len(ref_arms)
        or not set(ref_arms) <= states[0].keys()
    ):
        raise ValueError("reference_arm requires a reference column and configured arm names")
    initial = {
        # DROID directory names encode the outcome. Never expose them in the task ID.
        "id": source_id + "_" + digest([path.name, episode, frame, states[0]])[:20],
        "profile_id": profile,
        "timestamp_s": rows[0]["timestamp"],
        "arms": states[0],
        "source": source_id,
    }
    task = bind(model, initial)
    space = ActionSpace.JOINT_POS if "urdf" in robot else ActionSpace.EE_POSE
    check = {
        "source": source_id,
        "profile_id": profile,
        "episode": episode,
        "frame": frame,
        "frames": count,
        "action_space": space.value,
        "contact_dynamics": False,
    }
    if robot.get("frame"):
        check["coordinate_frame"] = robot["frame"]
    errors, angles, track = [], [], []
    env = create_env(task.env_name)
    try:
        if demonstration:
            from wmllm.agent.rua.demonstration import fit, rollout

            policy = fit(task, states, demonstration)
            calls = []
            check["rua"] = dict(demonstration, keyframes=len(policy["keyframes"]))
            check["rua"].update(max_joint_rad=0.0, max_width_mm=0.0)
            observations = rollout(env, task, policy, calls, check["rua"])
        else:
            observations = _replay(env, task, states, space)
        for i, (row, current) in enumerate(zip(rows, observations, strict=True)):
            if i == 0:
                check["initial"] = {k: v.to_dict() for k, v in current.arms.items()}
                check["gripper"] = current.extra
            if demonstration:
                report = check["rua"]
                for side, actual in current.arms.items():
                    expected = states[i][side]
                    delta = [abs(a - b) for a, b in zip(actual.qpos, expected["joints_rad"], strict=True)]
                    width = abs(current.extra["gripper"][side] - expected["gripper"])
                    report["max_joint_rad"] = max(report["max_joint_rad"], *delta)
                    report["max_width_mm"] = max(report["max_width_mm"], width * 1000)
            if trace:
                track.append(
                    {
                        "frame": row["frame_index"],
                        "time": row["timestamp"],
                        "arms": {k: v.to_dict() for k, v in current.arms.items()},
                        "gripper": current.extra["gripper"],
                    }
                )
            if reference:
                ref = _values(row, reference, 6 * len(ref_arms))
                for j, arm in enumerate(ref_arms):
                    mm, deg = _tip_error(current.arms[arm], ref[6 * j : 6 * j + 6])
                    errors.append(mm)
                    angles.append(deg)
    finally:
        env.close()
    if errors:
        check["recorded_tip_arm"] = " / ".join(ref_arms)
        check["recorded_tip_field"] = reference
        check["recorded_tip_p95_mm"], check["recorded_tip_max_mm"] = _stats(errors)
        check["recorded_tip_p95_deg"], check["recorded_tip_max_deg"] = _stats(angles)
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
    if trace:
        (out / "trace.json").write_text(json.dumps(track, allow_nan=False), encoding="utf-8")
    if demonstration:
        (out / "rua_policy.json").write_text(json.dumps(policy, allow_nan=False), encoding="utf-8")
        with (out / "rua_calls.jsonl").open("w", encoding="utf-8") as stream:
            for call in calls:
                print(json.dumps(call, allow_nan=False), file=stream)
    print(json.dumps(check, allow_nan=False))
    return check


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", required=True, help="nero, fineart, droid, bridge, hy or a configured source"
    )
    parser.add_argument("--profiles", type=Path, default=os.environ.get("WM_REAL2SIM_PROFILES") or PROFILES)
    parser.add_argument("--trace", action="store_true", help="Save replay states with recorded timestamps")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--root", type=Path, help="Dataset root containing meta/")
    location.add_argument("--subset", help="Subdirectory to use for a partitioned dataset")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument(
        "--count", type=int, default=1, help="Optional offline replay length including the initial state"
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        profiles = json.loads(args.profiles.read_text(encoding="utf-8"))
        if args.source not in profiles["sources"]:
            parser.error(f"Choose one of {list(profiles['sources'])}")
        source = profiles["sources"][args.source]
        if not isinstance(source, dict):
            parser.error("Expected a source mapping")
        subset = args.subset if args.subset is not None else source.get("subset")
        if (
            args.root is None
            and subset is not None
            and ("subset" not in source or not subset or Path(subset).name != subset or subset == "..")
        ):
            parser.error("Expected a single subdirectory for a partitioned dataset")
        path = args.root or dataset_dir(source) / (subset or "")
        sample(
            args.source, profiles, path, args.episode, args.frame, args.count, args.out_dir, trace=args.trace
        )
    except (ValueError, TypeError, KeyError, OverflowError, OSError, ImportError, RuntimeError) as exc:
        parser.error(f"{args.source}, episode {args.episode}, frame {args.frame}: {exc}")


if __name__ == "__main__":
    main()
