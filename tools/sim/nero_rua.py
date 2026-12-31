"""Generate and run a stage-aligned RUA demonstration policy on Nero kinematics."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from wmllm.env.kinematics import PROFILES, asset_sha256, digest
from wmllm.real2sim import dataset_dir

MODES = ("rua-sim", "rua-clean")
SUBSETS = ("pour_rice_simplified", "pour_rice")


def validate_layout(info, source, robot):
    sides = ["left", "right"]
    joints, poses = [], []
    for side in sides:
        joints.extend([*robot["arms"][side]["joints"], f"{side}_gripper_width_m"])
        poses.extend(f"{side}_{key}" for key in ("x", "y", "z", "roll", "pitch", "yaw"))
    if (
        info["robot_type"] != "nero_dual"
        or info["fps"] != 20
        or source["order"] != sides
        or source.get("reference_arms") != sides
        or source["fields"] != [["observation.state", 16]]
        or "indices" in source
        or source["reference"] != "observation.state.ee_pose"
        or info["features"]["observation.state"]["names"]["axes"] != joints
        or info["features"]["observation.state.ee_pose"]["names"]["axes"] != poses
    ):
        raise ValueError("Unexpected Nero axes, arm order or fps")


def _index(doc):
    indexed = {}
    for row in doc["episodes"]:
        i = row["episode_index"]
        if type(i) is not int or i < 0 or i in indexed:
            raise ValueError("Invalid or duplicate episode_index")
        indexed[i] = row
    return indexed


def episodes(path):
    """Small UI/CLI index. The old nero_manifest episode list is in a different order."""
    meta = path / "meta"
    info = json.loads((meta / "info.json").read_bytes())
    tasks = json.loads((meta / "subtasks.json").read_bytes())
    scores = _index(json.loads((meta / "scores.json").read_bytes()))
    rows = _index(tasks)
    if (
        info["robot_type"] != "nero_dual"
        or info["fps"] != tasks["fps"]
        or rows.keys() != scores.keys()
        or len(rows) != info["total_episodes"]
        or len({row["episode_id"] for row in rows.values()}) != len(rows)
    ):
        raise ValueError("Inconsistent Nero episode indexes")
    result = {}
    for i, row in sorted(rows.items()):
        score = scores[i]
        if (
            score["episode_id"] != row["episode_id"]
            or score["score"] != row["score"]
            or type(score["score"]) is not int
            or not 1 <= score["score"] <= 5
        ):
            raise ValueError(f"Nero score mismatch at episode {i}")
        stages = []
        for j, step in enumerate(row["subtasks"]):
            first, last = step["start_frame"], step["end_frame"]
            if (
                type(first) is not int
                or type(last) is not int
                or step["index"] != j
                or not 0 <= first <= last < row["frames"]
                or (j and first != stages[-1]["end_frame"] + 1)
            ):
                raise ValueError(f"Invalid subtask boundary at episode {i}, subtask {j}")
            stages.append({k: step[k] for k in ("index", "name", "label", "arm", "start_frame", "end_frame")})
        if not stages or stages[-1]["end_frame"] != row["frames"] - 1:
            raise ValueError(f"Incomplete Nero subtasks at episode {i}")
        result[i] = {
            "episode_id": row["episode_id"],
            "frames": row["frames"],
            "colors": row["colors"],
            "score": score["score"],
            "note": score.get("note", ""),
            "stages": stages,
        }
    return result


def select(index, episode, subtask, mode):
    if type(episode) is not int or episode not in index or mode not in MODES:
        raise ValueError("请选择有效的 Nero 轨迹和 RUA 模式")
    item = index[episode]
    stages = item["stages"]
    if subtask is not None:
        if type(subtask) is not int or not 0 <= subtask < len(stages):
            raise ValueError("请选择有效的子任务编号")
        stages = [stages[subtask]]
    return dict(item, stages=stages, execution_mode=mode)


def generate(profiles, path, episode, subtask, mode, out, *, index=None):
    from tools.sim.sample_real2sim import sample

    demo = select(index if index is not None else episodes(path), episode, subtask, mode)
    first, last = demo["stages"][0]["start_frame"], demo["stages"][-1]["end_frame"]
    if profiles["sources"]["nero"]["robot"] != "nero_dual" or last <= first:
        raise ValueError("Expected a Nero demonstration with at least two frames")
    check = sample(
        "nero", profiles, path, episode, first, last - first + 1, out, trace=True, demonstration=demo
    )
    # A CLI output under outputs/native can be reopened directly by the console.
    label = f"Nero · {path.name} · EP {episode} · {mode}"
    if subtask is not None:
        label += f" · {subtask} {demo['stages'][0]['label']}"
    entry = {
        "mode": "rua",
        "label": label,
        "task": digest(json.loads((out / "task.jsonl").read_bytes())),
        "trace": digest([check, json.loads((out / "trace.json").read_bytes())]),
        "policy": digest(json.loads((out / "rua_policy.json").read_bytes())),
        "calls": asset_sha256(out / "rua_calls.jsonl"),
    }
    (out / "replay.json").write_text(json.dumps(entry), encoding="utf-8")
    return check


def batch(profiles, root, subsets, mode, out):
    """Publish the index only when every selected episode has been replayed."""
    indexes = {part: episodes(root / part) for part in subsets}
    out.mkdir(parents=True, exist_ok=False)
    results = []
    for part, index in indexes.items():
        for i in index:
            folder = out / part / f"ep{i:03d}"
            check = generate(profiles, root / part, i, None, mode, folder, index=index)
            demo = check["rua"]
            results.append(
                {
                    "subset": part,
                    "episode": i,
                    "policy": (folder / "rua_policy.json").relative_to(out).as_posix(),
                    **{k: v for k, v in demo.items() if k != "stages"},
                    "stages": len(demo["stages"]),
                    "start": check["frame"],
                    "replay_frames": check["frames"],
                    **{
                        k: v
                        for k, v in check.items()
                        if k.startswith(("recorded_tip_p95", "recorded_tip_max"))
                    },
                }
            )
    (out / "index.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=Path, default=os.environ.get("WM_REAL2SIM_PROFILES") or PROFILES)
    parser.add_argument("--source", choices=["nero"], default="nero")
    location = parser.add_mutually_exclusive_group()
    location.add_argument("--root", type=Path, help="Nero LeRobot directory containing meta/")
    location.add_argument("--subset", help="pour_rice_simplified (default) or pour_rice")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--episode", type=int, default=0)
    choice.add_argument("--all", action="store_true", help="All episodes in both datasets or one --subset")
    parser.add_argument("--subtask", type=int, help="Zero-based stage, default all annotated stages")
    parser.add_argument("--execution-mode", choices=MODES, default=MODES[0])
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    try:
        profiles = json.loads(args.profiles.read_bytes())
        source = profiles["sources"][args.source]
        if args.all:
            if args.root is not None or args.subtask is not None or args.subset not in (None, *SUBSETS):
                parser.error("--all accepts a named --subset, without --root or --subtask")
            subsets = [args.subset] if args.subset else SUBSETS
            batch(profiles, dataset_dir(source), subsets, args.execution_mode, args.out_dir)
            return
        subset = args.subset if args.subset is not None else source["subset"]
        if not subset or Path(subset).name != subset or subset == "..":
            raise ValueError("Expected a single subset directory")
        path = args.root or dataset_dir(source) / subset
        generate(profiles, path, args.episode, args.subtask, args.execution_mode, args.out_dir)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError, ImportError, OverflowError) as exc:
        parser.error(f"Nero episode {args.episode}: {exc}")


if __name__ == "__main__":
    main()
