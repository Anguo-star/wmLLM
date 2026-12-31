"""Fast V7 control windows from the four admitted SPAR-CoSFT-Sim suites."""

import json
import re
from bisect import bisect_right
from collections import defaultdict
from functools import cache, lru_cache
from io import BytesIO
from itertools import accumulate
from pathlib import Path

from .spar import compact
from .split_files import _location_index

SIM_SUITES = ("calvin", "robocasa", "libero", "robodojo")
_METADATA = ["id", "suite", "embodiment", "replay_success", "turn_n", "masked_turns"]
_XYZ = ("x", "y", "z")
_RPY = ("roll", "pitch", "yaw")
_CAMERA_RULES = "Use the listed camera order. Do not assume a fixed projection for wrist cameras."
_PANDA_POINT = ("Keep the recorded end-effector reference point. "
                "A downward-facing gripper has roll near +3.14 or -3.14 and pitch near zero.")
_PROFILES = {
    "calvin": {
        "embodiment": "CALVIN Franka Panda", "arms": ("arm",), "width_cm": 8.0,
        "frame": "The arm uses the fixed tabletop world frame with +x right, +y forward and +z up. "
                 "Euler angles use fixed x, y, z axes in order.",
        "reference_point": _PANDA_POINT,
        "views": ("agentview", "wrist"),
        "cameras": {
            "ext1": "Fixed third-person camera observing the tabletop workspace and robot arm.",
            "wrist": "Moving camera mounted on the gripper looking forward along the fingers.",
        },
    },
    "robocasa": {
        "embodiment": "RoboCasa Franka Panda Omron", "arms": ("arm",), "width_cm": 8.0,
        "frame": "The arm uses its kitchen workstation base frame with +x forward toward the counter and "
                 "appliances, +y left and +z up. Euler angles use fixed x, y, z axes in order.",
        "reference_point": _PANDA_POINT,
        "views": ("left_view", "right_view", "wrist_view"),
        "cameras": {
            "ext1": "Fixed third-person camera on the robot's left (+y) side looking forward and down "
                    "across the arm and kitchen workspace.",
            "ext2": "Fixed third-person camera on the robot's right (-y) side looking forward and down "
                    "across the arm and kitchen workspace.",
            "wrist": "Moving camera mounted on the wrist looking forward along the two parallel fingers.",
        },
    },
    "libero": {
        "embodiment": "LIBERO Franka Panda", "arms": ("arm",), "width_cm": 8.0,
        "frame": "The arm uses its own fixed base frame with +z up. "
                 "+x points forward away from the robot base and +y points to the robot's left. "
                 "Euler angles use fixed x, y, z axes in order.",
        "reference_point": "Keep the recorded end-effector reference point. "
                           "Position is measured at the Panda flange, not the fingertips. "
                           "Orientation is the hand body orientation. "
                           "A downward-facing gripper has roll near +3.14 or -3.14 and pitch near zero.",
        "views": ("agentview", "wrist"),
        "cameras": {
            "ext1": "Fixed exterior camera facing the robot. The robot base is toward the top of the image. "
                    "On the workspace, +x points toward the bottom and +y toward the right. +z points upward.",
            "wrist": "Moving camera on the gripper looking toward the workspace. "
                     "When pointing straight down at yaw 0, +x points toward the top of the image and +y toward the left.",
        },
    },
    "robodojo": {
        "embodiment": "RoboDojo ARX-X5 bimanual", "arms": ("left", "right"), "width_cm": 8.8,
        "frame": "Both arms share a fixed frame at the mounting midpoint with +x forward, +y left and +z up. "
                 "The left arm works on the +y side and the right arm on the -y side. "
                 "Euler angles use fixed x, y, z axes in order.",
        "reference_point": "Keep the recorded ARX-X5 end-effector reference point. Both grippers start pointing "
                           "forward near roll -1.57, pitch 0, yaw 1.57; adding +1.57 roll points straight down. "
                           "Pointing down, yaw 1.57 pinches along y and yaw 0 pinches along x.",
        "views": ("head", "left_wrist", "right_wrist"),
        "cameras": {
            "head": "Fixed overhead camera looking forward and down; up in the image is +x and left is +y.",
            **{f"{side}_wrist": f"Moving camera on the {side} gripper looking along its fingers; "
               "pointing straight down at yaw 1.57, up in the image is +x and left is +y."
               for side in ("left", "right")},
        },
    },
}


def check_suite(suite):
    if suite not in SIM_SUITES:
        raise ValueError(f"Unsupported SPAR simulation suite: {suite!r}")


@lru_cache(maxsize=1)
def libero_eval_tasks():
    # The repository manifest covers all ten original tasks in each evaluation suite.
    path = Path(__file__).resolve().parents[2] / "configs/eval/manifests/libero_plus_v1.json"
    samples = json.loads(path.read_bytes())["samples"]
    tasks = set()
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        originals = {s["original"] for s in samples if s["suite"] == suite}
        if len(originals) != 10:
            raise ValueError(f"Incomplete evaluation task list for {suite}")
        tasks.update(originals)
    return frozenset(tasks)


def admitted(suite, row):
    check_suite(suite)
    if row.get("replay_success") is not True or row.get("suite") != suite:
        return False
    if suite != "libero":
        return True
    ident = row.get("id")
    if not isinstance(ident, str) or not ident.startswith("libero/libero_90/"):
        return False
    slug = ident.split("/")[2]
    return (bool(re.fullmatch(r"(?:KITCHEN|LIVING_ROOM|STUDY)_SCENE[1-9]\d*_[a-z]+(?:_[a-z]+)*", slug))
            and slug not in libero_eval_tasks())


def task_text(suite, row, system):
    check_suite(suite)
    if suite == "libero":
        slug = row["id"].split("/")[2]
        task = re.sub(r"^[A-Z0-9_]*?SCENE\d+_", "", slug).replace("_", " ").strip()
    else:
        task = system.partition("## TASK\n")[2].strip() or row["task"].strip()
    if not task:
        raise ValueError(f"Missing {suite} task")
    return task


# Only these labels occur in the source. Never capture the free-form motion plan.
_STAGE = re.compile(
    r"(?:\bStage:\s*|\bContinuing\s+|\bProgress\s+\d+/\d+\s*\()"
    r"(initial approach|approach target|grasp|transport and align|continuous manipulation|"
    r"release|final alignment|retract and finish)\b"
)


def subtask(answer):
    match = _STAGE.search(answer.get("reasoning_content") or "")
    return match[1] if match else None


def calibrated_turn(suite, user, answer):
    """Return full-precision measurements and sparse executable commands in the same frame."""
    from wmllm.protocols.action_primitives import strict_json
    from wmllm.protocols.eef_delta import _split, _step
    from wmllm.protocols.robot_profile import source_part_keys

    check_suite(suite)
    if user["role"] != "user" or answer["role"] != "assistant":
        raise ValueError("Malformed simulation control turn")
    profile = _PROFILES[suite]
    state = strict_json(user["content"][0]["text"].partition("\n")[0])
    _, delta = _split(answer["content"])
    _step(state, profile["arms"], pack=True)
    _step(delta, profile["arms"], pack=True)
    if suite == "libero":
        from scipy.spatial.transform import Rotation

        pose, change = state["arm"], delta["arm"]
        angles = [[pose[k] for k in _RPY], [pose[k] + change[k] for k in _RPY]]
        # The grip site swings around the flange as the hand rotates.
        before, after = 9.65 * Rotation.from_euler("xyz", angles).as_matrix()[:, :, 2]
        for i, key in enumerate(_XYZ):
            pose[key] -= float(before[i])
            change[key] = round(change[key] + float(before[i] - after[i]), 2)
        for key in _RPY:
            change[key] = round(change[key], 2)
    for side in profile["arms"]:
        _, grip = source_part_keys(side)
        width, dw = state[grip]["width"], delta[grip]["width"]
        limit = profile["width_cm"]
        w0 = state[grip]["width"] = max(0.0, min(width, limit))
        w1 = max(0.0, min(width + dw, limit))
        delta[grip]["width"] = round(w1 - w0, 2) if dw else 0.0
    return state, _step(delta, profile["arms"], pack=True)


def _display(state):
    return {part: {k: round(v, 2 if k in _RPY else 1) for k, v in values.items()}
            for part, values in state.items()}


def _images(suite, images, content, i, size):
    from PIL import Image

    views = _PROFILES[suite]["views"]
    if len(content) != 1 + 2 * len(views):
        raise ValueError("Unexpected simulation camera count")
    for j, view in enumerate(views):
        label, image = content[1 + 2 * j:3 + 2 * j]
        index = i * len(views) + j
        if label["text"] != f"[{view}]" or image["type"] != "image" or image["image_index"] != index:
            raise ValueError("Simulation camera order or frame mismatch")
        data = images[index]["bytes"]
        if not isinstance(data, bytes):
            data = data.as_py()  # Arrow binary scalar, only for a visible frame.
        if suite in ("calvin", "robocasa"):
            yield {"bytes": data, "path": None}
        else:
            with Image.open(BytesIO(data)) as original:
                rgb = original.convert("RGB")
            if suite == "libero":
                rgb = rgb.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            yield rgb.resize(size, Image.Resampling.BILINEAR) if size else rgb


def window_cut(start, stop, masked, rng, chunk_percent, rollout_percent, max_actions):
    """Draw a causal endpoint among potentially trainable prefixes, including masked history."""
    from .spar_v7 import _control_endpoint

    first = next((i for i in range(start, stop) if i not in masked), None)
    if first is None:
        return None
    kind, offset = _control_endpoint(stop - first, rng, chunk_percent, rollout_percent, max_actions)
    t = first + offset
    while t in masked:
        t -= 1
    return kind, t


def window_starts(row, window_turns, offsets=False):
    """Keep the final short base context. Offsets must span a full window."""
    n = row["turn_n"]
    masked = set(row["masked_turns"])
    for start in range(0, n, window_turns):
        if any(i not in masked for i in range(start, min(n, start + window_turns))):
            yield start
    if offsets:
        for start in range(window_turns // 2, n - window_turns + 1, window_turns):
            if any(i not in masked for i in range(start, start + window_turns)):
                yield start


def _segment(kind, turn, raw, t, stop, masked, arms, max_actions):
    from wmllm.protocols.eef_delta.rollout import measured_outcome

    _, first, stage = turn(t)
    if kind == "action" or not stage:
        return {"action": first}

    def same_stage(i):
        return i < stop and i not in masked and subtask(raw[2 * i + 2]) == stage

    steps = []
    for i in range(t, min(t + max_actions, stop)):
        if not same_stage(i):
            break
        state, action, _ = turn(i)
        if kind == "actions":
            steps.append(action)
            if any(part.endswith("gripper") for part in action):
                break
        else:
            # A rollout consumes one additional measurement, also inside the clean stage.
            if not same_stage(i + 1):
                break
            steps.append({"action": action, "outcome": measured_outcome(state, turn(i + 1)[0], arms)})
    if kind == "rollout" and len(steps) < 2:
        return {"action": first}
    return {kind: steps}


def sim_to_v7_dialogue(row, suite, start, rng, *, window_turns=8, chunk_percent=35, rollout_percent=15,
                       max_actions=4, libero_image_size=(256, 256), robodojo_image_size=(480, 360),
                       sim_offset_windows=False):
    from wmllm.protocols.eef_delta.unified import (
        control_request,
        format_assistant_turn,
        parse_unified_delta_reply,
        render_unified_delta_system,
        render_unified_user_prefix,
    )

    if not admitted(suite, row):
        return None
    stop = min(row["turn_n"], start + window_turns)
    masked = set(row["masked_turns"])
    if sim_offset_windows and start % window_turns == 0:
        cut = next((("action", i) for i in reversed(range(start, stop)) if i not in masked), None)
    elif sim_offset_windows:
        if start % window_turns != window_turns // 2 or stop - start != window_turns:
            raise ValueError("Invalid simulation offset")
        cut = window_cut(start, stop, masked, rng, 70, 30, max_actions)
    else:
        cut = window_cut(start, stop, masked, rng, chunk_percent, rollout_percent, max_actions)
    if cut is None:
        return None
    kind, t = cut

    raw = json.loads(row["messages"]) if isinstance(row["messages"], str) else row["messages"]
    profile = _PROFILES[suite]
    arms, cameras = profile["arms"], profile["cameras"]
    if (len(raw) != 1 + 2 * row["turn_n"] or raw[0]["role"] != "system"
            or len(row["images"]) != row["turn_n"] * len(cameras)):
        raise ValueError("Malformed simulation episode")
    system = render_unified_delta_system(
        robot=dict(profile, camera_rules=_CAMERA_RULES), width=profile["width_cm"],
        cameras="\n".join(f"- {name}: {desc}" for name, desc in cameras.items()),
        task=task_text(suite, row, raw[0]["content"]), think_mode="fast",
    )
    messages, images = [{"role": "system", "content": system}], []
    media = "".join(f"[{name}]<image>" for name in cameras)
    size = libero_image_size if suite == "libero" else robodojo_image_size

    @cache
    def turn(i):
        user, answer = raw[2 * i + 1:2 * i + 3]
        return *calibrated_turn(suite, user, answer), subtask(answer)

    for i in range(start, t + 1):
        state, action, stage = turn(i)
        payload = _segment(kind, turn, raw, i, stop, masked, arms, max_actions) if i == t else {"action": action}
        mode = "rollout" if "rollout" in payload else "adaptive"
        instruction, allowed = control_request(mode, bool(stage), max_actions)
        prefix = render_unified_user_prefix(_display(state), instruction=instruction)
        messages.append({"role": "user", "content": prefix + media})
        images.extend(_images(suite, row["images"], raw[2 * i + 1]["content"], i, size))
        reply = compact({"subtask": stage, **payload} if stage else payload)
        parse_unified_delta_reply(reply, arms=arms, require_subtask=bool(stage),
                                  allowed_kinds=allowed, max_actions=max_actions, think_mode="fast")
        answer = format_assistant_turn(reply, think_mode="fast")
        if i in masked:
            answer["loss"] = False
        messages.append(answer)
    return {"messages": messages, "images": images}


def parquet_files(root, suite):
    check_suite(suite)
    if root.name != suite or root.is_symlink():
        raise ValueError(f"Expected a dedicated {suite} directory")
    paths = sorted(root.glob("train-*.parquet"))
    if not paths or any(p.is_symlink() for p in paths):
        raise ValueError(f"Expected local {suite} training shards in {root}")
    return paths


def reader(source, suite, shard, reader, readers):
    """Own a contiguous window range, then shuffle within and across its row groups."""
    import numpy as np
    from pyarrow.parquet import ParquetFile

    paths = parquet_files(Path(shard["records"]), suite)
    indices = {path: i for i, path in enumerate(paths)}

    def sim_windows(path):
        with ParquetFile(path) as file:
            metadata = file.read(columns=_METADATA).to_pylist()
        def starts(row):
            if source.sim_offset_windows or source.sim_max_epochs is not None:
                return window_starts(row, source.sim_window_turns, source.sim_offset_windows)
            # Preserve V7's original rank boundaries and shuffle (skip masked windows on decode).
            return range(0, row["turn_n"], source.sim_window_turns)

        locations = [(indices[path], j, start)
                     for j, row in enumerate(metadata) if admitted(suite, row)
                     for start in starts(row)]
        return np.asarray(locations, dtype=np.int32).reshape(-1, 3)

    # The manifest digest includes the index policy, window size and every file version.
    versions = [(str(path), shard["sha256"]) for path in paths]
    _, locations = _location_index(versions, sim_windows, 4)
    begin = len(locations) * reader // readers
    end = len(locations) * (reader + 1) // readers
    bounds, blocks = {}, defaultdict(list)
    for i, row, start in locations[begin:end].tolist():
        if i not in bounds:
            with ParquetFile(paths[i]) as file:
                sizes = (file.metadata.row_group(g).num_rows for g in range(file.num_row_groups))
                bounds[i] = list(accumulate(sizes, initial=0))
        group = bisect_right(bounds[i], row) - 1
        blocks[i, group].append((i, row, start))

    @lru_cache(maxsize=1)
    def row_group(i, group):
        with ParquetFile(paths[i]) as file:
            return file.read_row_group(group, columns=[*_METADATA, "task", "messages", "images"])

    def record(key, rng):
        _, i, j, start = key
        group = bisect_right(bounds[i], j) - 1
        table = row_group(i, group)
        offset = j - bounds[i][group]
        row = {k: table[k][offset].as_py() for k in (*_METADATA, "task", "messages")}
        row["images"] = table["images"][offset].values
        return sim_to_v7_dialogue(
            row, suite, start, rng, window_turns=source.sim_window_turns,
            chunk_percent=source.chunk_percent, rollout_percent=source.rollout_percent,
            max_actions=source.max_actions, libero_image_size=source.sim_libero_image_size,
            robodojo_image_size=source.sim_robodojo_image_size,
            sim_offset_windows=source.sim_offset_windows,
        )

    return blocks, record
