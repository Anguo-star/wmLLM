"""Read-only audit of SPAR RoboDesk packs. Never exports training records.

Use the original Qwen3.5 tokenizer. The rotation probe preserves the recorded
reference point and frame. It does not establish physical TCP equivalence.
"""

import argparse
import hashlib
import io
import itertools
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from wmllm.protocols.robot_profile import source_part_keys


def documents(tokens, types, meta, tokenizer):
    """Yield source text, media and aligned token/mask spans including the EOS sentinel."""
    if tokens.shape != types.shape or tokens.ndim != 1:
        raise ValueError("Inconsistent pack arrays")
    ends = np.flatnonzero(tokens == -1)
    if not len(ends) or len(ends) != len(meta["task_types"]):
        raise ValueError("Inconsistent conversation boundaries")
    tail = slice(ends[-1] + 1, None)
    if not np.all(tokens[tail] == tokenizer.token_to_id("<|endoftext|>")) or np.any(types[tail] == 32):
        raise ValueError("Unexpected non-padding tail")
    if not np.isin(types, [31, 32]).all() or np.count_nonzero(types == 32) != meta["supervised_tokens"]:
        raise ValueError("Inconsistent source mask")
    start = 0
    for end, task, frames in zip(ends, meta["task_types"], meta["images_info"], strict=True):
        ids = tokens[start:end]
        if np.count_nonzero(ids == tokenizer.token_to_id("<|image_pad|>")) != len(frames):
            raise ValueError("Image count mismatch")
        text = tokenizer.decode(ids.tolist(), skip_special_tokens=False)
        if not text.startswith("<|im_start|>system\n") or text.count("<|im_start|>system\n") != 1:
            raise ValueError("Unexpected system boundary")
        yield task, text, frames, tokens[start:end + 1], types[start:end + 1]
        start = end + 1


def unpack(tokens, types, meta, tokenizer):
    for task, text, frames, _, _ in documents(tokens, types, meta, tokenizer):
        yield task, text, frames


def rotation_probe(rpy, delta):
    """Compare naive angle conversion and fixed-axis composition in degrees."""
    current = Rotation.from_euler("xyz", rpy)
    target = Rotation.from_euler("xyz", rpy + delta)
    relative = target * current.inv()
    naive_error = (Rotation.from_euler("xyz", delta) * relative.inv()).magnitude()
    written = relative.as_euler("xyz", degrees=True).round(1)
    recovered = Rotation.from_euler("xyz", written, degrees=True) * current
    return np.rad2deg(naive_error), np.rad2deg((recovered * target.inv()).magnitude())


def check_next_pose(directory):
    """Compare the emitted fixed-axis commands and two interpretations of SPAR against observations."""
    axes = ("roll", "pitch", "yaw")
    pairs = []
    for kind in ("control", "rotation"):
        with (directory / f"{kind}.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                turns = json.loads(line)["turns"]
                for current, following in itertools.pairwise(turns):
                    if following["index"] != current["index"] + 1:
                        raise ValueError("Discontinuous turn indices")
                    for side in current["state"]:
                        pose, _ = source_part_keys(side)
                        delta = [current["delta"][pose][k] for k in axes]
                        if not any(delta):
                            continue
                        written = [0.0] * 3
                        for command in current["step"][side]:
                            if command.startswith("rotate "):
                                _, axis, number = command.split()
                                written[axes.index(axis)] = float(number)
                        pairs.append((current["state"][side]["rpy_deg"], delta,
                                      following["state"][side]["rpy_deg"], written))
    if not pairs:
        return {"n": 0}
    start, delta, observed, written = np.asarray(pairs).transpose(1, 0, 2)
    initial = Rotation.from_euler("xyz", start, degrees=True)
    inverse = Rotation.from_euler("xyz", observed, degrees=True).inv()
    estimates = {
        "source": Rotation.from_euler("xyz", np.deg2rad(start) + delta),
        "naive": Rotation.from_euler("xyz", delta) * initial,
        "fast": Rotation.from_euler("xyz", written, degrees=True) * initial,
    }
    results = {"n": len(pairs)}
    for name, target in estimates.items():
        degrees = np.rad2deg((target * inverse).magnitude())
        results[name] = {"median_deg": float(np.median(degrees)), "max_deg": float(degrees.max()),
                             "over_5deg": int(np.sum(degrees > 5))}
    return results


def check_labels(shard, compiled, dialogues):
    """Audit exact waypoint overlap and gripper outcomes without joining or relabeling training data."""
    from tools.data.build_spar_fast import normalized

    summaries = [json.loads((folder / "summary.json").read_text()) for folder in (compiled, dialogues)]
    if (any(info["shard"] != shard.name for info in summaries)
            or summaries[0]["input"] != summaries[1]["input"]):
        raise ValueError("Mismatched SPAR restoration inputs")
    counts = Counter()
    plans = defaultdict(list)
    with (shard / "part-0000_frames.bin").open("rb") as frames, (dialogues / "dialogues.jsonl").open() as rows:
        for line in rows:
            doc = json.loads(line)
            if doc["task_type"] != "multistep_waypoints":
                continue
            system, user, answer = doc["messages"]
            task = system["content"].partition("## TASK\n")[2].strip()
            state = json.loads(user["content"].splitlines()[0])
            actions = json.loads(answer["content"].rpartition("```json")[2].strip().removesuffix("```"))
            if not isinstance(actions, list) or len(actions) not in (3, 4):
                raise ValueError("Expected three or four waypoint actions")
            hashes = []
            for ref in doc["images"]:
                if ref["bin_path"] != "part-0000_frames.bin" or not 0 < ref["length"] <= 32 * 1024 * 1024:
                    raise ValueError("Invalid waypoint image reference")
                frames.seek(ref["offset"])
                data = frames.read(ref["length"])
                if len(data) != ref["length"]:
                    raise ValueError("Truncated waypoint image")
                hashes.append(hashlib.sha256(data).hexdigest())
            counts[f"waypoints_{len(actions)}"] += 1
            plans[tuple(hashes)].append((state, task, actions, Counter()))

    for kind in ("control", "rotation"):
        with (compiled / f"{kind}.jsonl").open() as rows:
            for line in rows:
                doc = json.loads(line)
                turns, width = doc["turns"], doc["width_cm"]
                if any(b["index"] != a["index"] + 1 for a, b in itertools.pairwise(turns)):
                    raise ValueError("Non-adjacent turns inside a compiled segment")
                for i, turn in enumerate(turns):
                    key = tuple(ref[2] for ref in turn["frames"])
                    for state, task, actions, matches in plans.get(key, ()):
                        segment = turns[i:i + len(actions)]
                        if (len(segment) != len(actions) or not all(t["supervise"] for t in segment)
                                or normalized(state, width, tuple(turn["state"])) != turn["state"]
                                or actions != [t["delta"] for t in segment]):
                            continue
                        matches["motion"] += 1
                        if task and task == doc["task"]:
                            matches["task"] += 1
                    if i + 1 < len(turns):
                        _check_opening(turns, i, width, counts)
    for group in plans.values():
        for _, _, _, matches in group:
            for field in ("motion", "task"):
                counts[f"unique_{field}"] += int(matches[field] == 1)
                counts[f"ambiguous_{field}"] += int(matches[field] > 1)
    return counts


def _check_opening(turns, i, width, counts):
    """Count each arm separately. A later measurement is usable only without an intervening command."""
    before, after = turns[i], turns[i + 1]
    for side in before["state"]:
        _, gripper = source_part_keys(side)
        initial = before["state"][side]["measured_opening"] * width
        observed = after["state"][side]["measured_opening"] * width
        delta = before["delta"][gripper]["width"]
        gap = abs(observed - (initial + delta))
        if not delta:
            counts["no_command_over_5mm"] += int(gap > 0.500001)
            continue
        counts["commands"] += 1
        counts["endpoint_targets"] += int(abs(initial + delta - (width if delta > 0 else 0)) < 1e-5)
        counts["over_5mm"] += int(gap > 0.500001)
        if i + 2 < len(turns) and not after["delta"][gripper]["width"]:
            later = turns[i + 2]["state"][side]["measured_opening"] * width
            gap2 = abs(later - (initial + delta))
            counts["uninterrupted_followups"] += 1
            counts["gap_shrank_over_5mm"] += int(gap - gap2 > 0.500001)
            counts["later_within_5mm"] += int(gap2 <= 0.500001)


def inspect_control(text, counts, rotations):
    """Probe consecutive measured states only within the same control window."""
    chunks = text.split("<|im_start|>user\n")[1:]
    if not chunks:
        raise ValueError("Missing observations")
    counts["control_windows"] += 1
    counts["control_turns"] += len(chunks)
    observations = []
    for chunk in chunks:
        user, assistant = chunk.split("<|im_start|>assistant\n")
        state = json.loads(user.splitlines()[0])
        action = json.loads(assistant.rsplit("```json", 1)[1].split("```")[0])
        observations.append((state, action))
    for index, (state, action) in enumerate(observations):
        for name, values in action.items():
            if "roll" in values:
                axes = ("roll", "pitch", "yaw")
                rotations.append([state[name][k] for k in axes] + [values[k] for k in axes])
            if not values.get("width") or index + 1 == len(observations):
                continue
            target = state[name]["width"] + values["width"]
            following, next_action = observations[index + 1]
            gap = abs(following[name]["width"] - target)
            counts["gripper_changes_with_next_state"] += 1
            counts["width_residual_over_5mm"] += int(gap > 0.500001)
            if index + 2 < len(observations) and next_action[name]["width"] == 0:
                later = observations[index + 2][0]
                counts["changes_with_second_obs_and_no_intervening_command"] += 1
                counts["gap_shrank_by_over_5mm"] += int(gap - abs(later[name]["width"] - target) > 0.500001)


def audit(shard, tokenizer, rows, check_images):
    prefix = shard / "part-0000"
    tokens = np.load(f"{prefix}_tokens.data.npy", mmap_mode="r")
    types = np.load(f"{prefix}_token_types.data.npy", mmap_mode="r")
    if tokens.shape != types.shape or tokens.ndim != 2:
        raise ValueError("Inconsistent pack arrays")
    selected = set(np.linspace(0, len(tokens) - 1, min(rows or len(tokens), len(tokens)), dtype=int))
    counts, tasks = Counter(), Counter()
    rotations = []
    hashes = defaultdict(set)
    with open(f"{prefix}_metas.data", encoding="utf-8") as metadata, open(f"{prefix}_frames.bin", "rb") as images:
        for index, line in enumerate(metadata):
            if index >= len(tokens):
                raise ValueError("Extra metadata rows")
            if index not in selected:
                continue
            meta = json.loads(line)
            counts["rows"] += 1
            counts["rows_with_episode_id"] += int("episode_id" in meta)
            for task, text, frames in unpack(tokens[index], types[index], meta, tokenizer):
                tasks[task] += 1
                counts["image_refs"] += len(frames)
                if task in {"subtask_multiturn", "rot_multiturn"}:
                    inspect_control(text, counts, rotations)
                if check_images:
                    for frame in frames:
                        if frame["bin_path"] != f"{prefix.name}_frames.bin":
                            raise ValueError("Unexpected image container")
                        images.seek(frame["offset"])
                        data = images.read(frame["length"])
                        if len(data) != frame["length"]:
                            raise ValueError("Truncated image container")
                        with Image.open(io.BytesIO(data)) as image:
                            if image.format != "JPEG" or image.size != (frame["width"], frame["height"]):
                                raise ValueError("Image metadata mismatch")
                            image.load()
                        hashes[hashlib.sha256(data).digest()].add(task)
    if counts["rows"] != len(selected):
        raise ValueError("Missing metadata rows")
    if check_images:
        counts["unique_jpegs"] = len(hashes)
        counts["jpegs_in_multiple_task_types"] = sum(len(tasks_seen) > 1 for tasks_seen in hashes.values())
    result = {"shard": shard.name, "counts": counts, "tasks": tasks}
    if rotations:
        data = np.asarray(rotations)
        moving = data[np.any(data[:, 3:] != 0, axis=1)]
        if len(moving):
            naive, recovered = rotation_probe(moving[:, :3], moving[:, 3:])
            result["nonzero_rpy"] = {
                "arms": len(moving),
                "naive_over_5deg": int(np.count_nonzero(naive > 5)),
                "naive_median_deg": round(float(np.median(naive)), 4),
                "composed_max_deg": round(float(recovered.max()), 4),
            }
    return result


if __name__ == "__main__":
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("shard", type=Path)
    parser.add_argument("tokenizer", help="Path to Qwen3.5 tokenizer.json")
    parser.add_argument("--rows", type=int, default=32, help="Evenly spaced rows, 0 for all")
    parser.add_argument("--check-images", action="store_true", help="Decode JPEGs and count exact duplicates")
    parser.add_argument("--compiled", type=Path, help="Also check the emitted steps in this compiled shard")
    parser.add_argument("--dialogues", type=Path, help="Compare a complete restored dialogue directory with --compiled")
    args = parser.parse_args()
    if args.dialogues and not args.compiled:
        parser.error("--dialogues requires --compiled")
    if args.rows < 0:
        parser.error("--rows must be nonnegative")
    report = audit(args.shard, Tokenizer.from_file(args.tokenizer), args.rows, args.check_images)
    if args.compiled:
        if args.compiled.name != args.shard.name or not (args.compiled / "summary.json").is_file():
            parser.error("Expected matching completed shard")
        report["compiled_next_pose"] = check_next_pose(args.compiled)
    if args.dialogues:
        report["all_compiled_labels"] = check_labels(args.shard, args.compiled, args.dialogues)
    print(json.dumps(report, indent=2, sort_keys=True))
