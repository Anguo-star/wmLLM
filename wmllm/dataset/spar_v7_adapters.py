"""Physical calibration of prepared FineART and UMI visual control turns."""

import math
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from pathlib import Path

from .fineart_fast import CAMERAS, resolve_fineart_local_path
from .spar import _POOL, compact

_ARMS = ("left", "right")
_XYZ = ("x", "y", "z")
_RPY = ("roll", "pitch", "yaw")
_FINEART = {
    "embodiment": "FineART Trossen dual-arm robot",
    "frame": "Both arms share a right-handed world frame with +z up. "
             "The right base is at the origin and the left base at (0, 91.5, 0) cm.",
    "reference_point": "Each pose is measured at the arm's ee_gripper_link.",
    "cameras": dict(CAMERAS),
    "width_cm": 8.8,
}


@dataclass(frozen=True)
class CalibratedUmiSpec:
    """Calibration for dual UMI records with HY-style commands and ordered views.

    Opening fractions already describe full travel. For raw sensor readings use
    (reading - gripper_offset_mm) * gripper_scale_cm_per_unit, with a signed
    scale and the reading at closure as the offset.
    """

    width_cm: float
    gripper_offset_mm: float
    gripper_scale_cm_per_unit: float
    embodiment: str
    frame: str
    reference_point: str
    cameras: dict[str, str] | list[str] | tuple[str, ...]

    def __post_init__(self):
        values = self.width_cm, self.gripper_offset_mm, self.gripper_scale_cm_per_unit
        if (not all(type(v) in (float, int) and math.isfinite(v) for v in values)
                or self.width_cm <= 0 or self.gripper_scale_cm_per_unit == 0):
            raise ValueError("Invalid UMI gripper calibration")
        cameras = self.cameras
        if isinstance(cameras, (tuple, list)) and all(isinstance(c, str) for c in cameras):
            if len(set(cameras)) != len(cameras):
                raise ValueError("Duplicate UMI camera")
            cameras = {name: name.replace("_", " ") for name in cameras}
        if not isinstance(cameras, dict) or not cameras:
            raise ValueError("Expected ordered UMI cameras")
        fields = (self.embodiment, self.frame, self.reference_point, *cameras, *cameras.values())
        if not all(isinstance(s, str) and s.strip() and s.isprintable() and "<" not in s for s in fields):
            raise ValueError("Invalid UMI profile or camera description")
        object.__setattr__(self, "cameras", dict(cameras))

    def raw_width_cm(self, reading):
        import numpy as np

        return float(np.clip((reading - self.gripper_offset_mm) * self.gripper_scale_cm_per_unit,
                             0.0, self.width_cm))


HY_UMI = CalibratedUmiSpec(
    width_cm=9.0, gripper_offset_mm=90.0, gripper_scale_cm_per_unit=-0.1,
    embodiment="HY-UMI dual handheld grippers",
    frame="Fixed right-handed scene frame with +x forward, +y left and +z up.",
    reference_point="Position is the recorded grasp point. Wrist +z points along the fingers "
                    "and +y points toward the left jaw.",
    cameras={"overview": "scene camera", "left_camera": "left wrist camera", "right_camera": "right wrist camera"},
)


def _wrist_rpy(wrist):
    # Match robotwin_delta without importing the simulator or its nanoAstra runtime.
    m = wrist.as_matrix()
    horizontal = math.hypot(m[0, 0], m[1, 0])
    if horizontal >= 1e-3:
        yaw = math.atan2(m[1, 0], m[0, 0])
        row = math.cos(yaw) * m[1] - math.sin(yaw) * m[0]
        return [math.atan2(-row[2], row[1]), math.atan2(-m[2, 0], horizontal), yaw]
    pitch = math.copysign(math.pi / 2, -m[2, 0])
    yaw = math.atan2(m[1, 2], m[0, 2])
    if pitch > 0:
        yaw = math.remainder(yaw + math.pi, math.tau)
    return [math.pi, pitch, yaw]


def _wrist(axes):
    from scipy.spatial.transform import Rotation

    # The wrist columns are [-normal, finger axis, approach].
    return Rotation.from_matrix(axes @ [[0, 0, 1], [0, 1, 0], [-1, 0, 0]])


def hy_umi_raw_to_eef_state(raw_state_8d):
    """Return one unrounded x/y/z, roll/pitch/yaw, width measurement in cm/rad."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    raw = np.asarray(raw_state_8d, dtype=float)
    if raw.shape != (8,) or not np.isfinite(raw).all():
        raise ValueError("Expected xyz meters, quaternion xyzw and gripper reading")
    rotation = Rotation.from_quat(raw[3:7]).as_matrix()
    wrist = _wrist(rotation[..., [2, 0, 1]])
    pose = dict(zip(_XYZ + _RPY, (raw[:3] * 100.0).tolist() + _wrist_rpy(wrist), strict=True))
    return dict(pose, width=float(np.clip((90.0 - raw[7]) / 10.0, 0.0, 9.0)))


def _measurement(poses, widths, *, display=True):
    state = {}
    for side in _ARMS:
        state[side + "_arm"] = {
            key: round(float(v), 1 if key in _XYZ else 2) if display else float(v)
            for key, v in zip(_XYZ + _RPY, poses[side], strict=True)
        }
    for side in _ARMS:
        state[side + "_gripper"] = {"width": round(widths[side], 1) if display else widths[side]}
    return state


def _delta(step, side, translation, before, after, dwidth):
    angles = [math.remainder(b - a, math.tau) for a, b in zip(before, after, strict=True)]
    pose = {k: round(float(v), 2) for k, v in zip(_XYZ + _RPY, [*translation, *angles], strict=True)}
    if changed := {k: v for k, v in pose.items() if v}:
        step[side + "_arm"] = changed
    if change := round(dwidth, 2):
        step[side + "_gripper"] = {"width": change}


def _read_turn(user, answer, *, history=False):
    from wmllm.api.protocol import split_think_and_body
    from wmllm.protocols.action_primitives import strict_json

    if (user["role"] != "user" or answer["role"] != "assistant"
            or (answer.get("loss") is False) != history):
        raise ValueError("Expected masked history and a supervised visual control turn")
    reasoning, body = split_think_and_body(answer["content"])
    obj = strict_json(body)
    progress = obj.get("progress")
    label = " ".join(progress.split()) if isinstance(progress, str) else ""
    reasoning = reasoning or answer.get("reasoning_content") or obj.get("reasoning") or ""
    return user["content"], label, obj["steps"], reasoning


@lru_cache(maxsize=256)
def _pack_path(rel_bin, base):
    base = Path(base)
    return str(resolve_fineart_local_path(rel_bin, base) if Path(rel_bin).is_absolute() else (base / rel_bin).resolve())


def resolve_media_ref(ref, base):
    """Resolve a JPEG filename or read one byte range from an immutable JPEG pack."""
    if isinstance(ref, str) and ".bin@" in ref:
        rel_bin, span = ref.rsplit("@", 1)
        offset_str, length_str = span.split(":", 1)
        if (not rel_bin.endswith(".bin") or Path(rel_bin).name == ".bin"
                or not all(s.isascii() and s.isdigit() for s in (offset_str, length_str))):
            raise ValueError(f"Invalid JPEG span: {ref}")
        offset, length = int(offset_str), int(length_str)
        # Even a representable offset can make pread fail with EINVAL if the end overflows off_t.
        if offset < 0 or not 0 < length <= 32 * 1024 * 1024 or offset + length > 2**63 - 1:
            raise ValueError(f"Invalid JPEG span: {ref}")
        with _POOL.open(_pack_path(rel_bin, str(base))) as stream:
            try:
                data = os.pread(stream.fileno(), length, offset)
            except OverflowError as exc:
                raise ValueError(f"Invalid JPEG offset: {ref}") from exc
        if len(data) != length or not data.startswith(b"\xff\xd8"):
            raise ValueError(f"Truncated or invalid JPEG: {ref}")
        return {"bytes": data, "path": None}
    base = Path(base)
    return str(resolve_fineart_local_path(ref, base) if Path(ref).is_absolute() else (base / ref).resolve())


def _dialogue(row, shard_path, task, turns, max_actions, think_mode,
              *, embodiment, frame, reference_point, cameras, width_cm):
    from wmllm.protocols.eef_delta.unified import (
        control_request,
        format_assistant_turn,
        parse_unified_delta_reply,
        render_unified_delta_system,
        render_unified_user_prefix,
    )

    if len(row["images"]) != len(cameras) * len(turns):
        raise ValueError("Unexpected visual control camera count")
    robot = {"embodiment": embodiment, "arms": _ARMS, "frame": frame, "reference_point": reference_point,
             "camera_rules": "Use the listed camera order. Wrist cameras move with the grippers."}
    system = render_unified_delta_system(
        robot=robot, width=width_cm, task=task.strip(), think_mode=think_mode,
        cameras="\n".join(f"- {name}: {description}" for name, description in cameras.items()),
    )
    messages = [{"role": "system", "content": system}]
    media = "".join(f"[{name}]<image>" for name in cameras)
    for index, (state, label, actions, kind, reasoning) in enumerate(turns):
        mode = "rollout" if kind == "rollout" else "adaptive"
        instruction, allowed = control_request(mode, bool(label), max_actions)
        user = render_unified_user_prefix(state, instruction=instruction) + media
        payload = {kind: actions[0] if kind == "action" else actions}
        reply = compact({"subtask": label, **payload} if label else payload)
        answer = format_assistant_turn(reply, think_mode=think_mode, reasoning=reasoning if think_mode == "cot" else "")
        parse_unified_delta_reply(answer["content"], arms=_ARMS, think_mode=think_mode, require_subtask=bool(label),
                                  allowed_kinds=allowed, max_actions=max_actions)
        if index < len(turns) - 1:
            answer["loss"] = False
        messages.extend(({"role": "user", "content": user}, answer))
    images = row["images"]
    if shard_path is not None:
        base = Path(shard_path).parent
        images = [resolve_media_ref(p, base) for p in images]
    return {"messages": messages, "images": images}


def _fineart_pose(arm):
    from scipy.spatial.transform import Rotation

    angles = Rotation.from_quat(arm.quaternion_xyzw).as_euler("xyz").tolist()
    width = min(8.8, max(0.0, 2.0 * arm.carriage_mm / 10.0))
    return [v / 10.0 for v in arm.position_mm] + angles, width


def _fineart_state(raw):
    from wmllm.api.types import ArmState

    arms, poses, widths = {}, {}, {}
    for side in _ARMS:
        arm = raw[side]
        if any(arm.get(key) is None for key in ("quaternion_xyzw", "position_mm", "carriage_mm")):
            raise ValueError("Missing FineART arm measurement")
        if len(arm["quaternion_xyzw"]) != 4 or len(arm["position_mm"]) != 3:
            raise ValueError("Malformed FineART arm measurement")
        arms[side] = ArmState.from_dict(arm)
        poses[side], widths[side] = _fineart_pose(arms[side])
    return arms, poses, widths


def fineart_to_v7_dialogue(row, rng, *, shard_path=None, chunk_percent=35, rollout_percent=15,
                           max_actions=4, think_mode="fast", fineart_format="auto"):
    """Use the recorded fingertip frame for events and ee_gripper_link for legacy mm/deg commands."""
    if fineart_format == "auto":
        fineart_format = _fineart_format(row["messages"])
    if fineart_format == "nanoastra_events":
        spec = _fineart_event_spec(row["messages"][0]["content"])
        return _nanoastra_dialogue(row, spec, shard_path, max_actions, think_mode)
    if fineart_format != "ee_delta_v3":
        raise ValueError("Invalid fineart_format")

    from wmllm.api.protocol import FineARTEeDeltaProtocol, compose_arm_step
    from wmllm.protocols.action_primitives import strict_json
    from wmllm.protocols.eef_delta.rollout import measured_outcome

    user, label, steps, reasoning = _read_turn(*row["messages"][-2:])
    if not label or not steps:
        return None
    *views, body = user.split("\n", len(CAMERAS))
    if views != [f"{name}: <image>" for name, _ in CAMERAS]:
        raise ValueError("Unexpected FineART camera order")
    obs = strict_json(body)
    if obs.get("action_profile", {}).get("protocol_id", "ee_delta_mm_deg_v3") != "ee_delta_mm_deg_v3":
        raise ValueError("Unexpected FineART action profile")
    arms, poses, widths = _fineart_state(obs["state"])
    state = _measurement(poses, widths)
    draw = rng.randrange(100)
    kind = "actions" if draw < chunk_percent else "action"
    steps = steps[:max_actions]
    post = (row.get("post_action_observations") or {}).get("steps", [])[:len(steps)]
    # Image-only observations cannot supply measured outcomes.
    if (chunk_percent <= draw < chunk_percent + rollout_percent and len(post) == len(steps)
            and all(isinstance(item.get("state"), dict) for item in post)):
        kind = "rollout"
        # Round only the difference, so crossing a display tick cannot create motion.
        states = [_measurement(poses, widths, display=False)]
        for item in post:
            _, measured, openings = _fineart_state(item["state"])
            states.append(_measurement(measured, openings, display=False))
    if kind == "action":
        steps = steps[:1]
    batch = FineARTEeDeltaProtocol(position_unit="mm").parse_response(compact({"steps": steps}))
    actions = []
    for commands in batch.steps:
        step = {}
        for side in _ARMS:
            start = arms[side]
            end = compose_arm_step(start, commands[side])
            pose, width = _fineart_pose(end)
            move = [(b - a) / 10.0 for a, b in zip(start.position_mm, end.position_mm, strict=True)]
            _delta(step, side, move, poses[side][3:], pose[3:], width - widths[side])
            arms[side], poses[side], widths[side] = end, pose, width
        actions.append(step)
    if kind == "rollout":
        actions = [{"action": step, "outcome": measured_outcome(a, b, _ARMS)}
                   for step, (a, b) in zip(actions, pairwise(states), strict=True)]
    turn = state, label, actions, kind, reasoning
    return _dialogue(row, shard_path, obs["task"], [turn], max_actions, think_mode, **_FINEART)


def _fineart_format(messages):
    if len(messages) >= 2 and messages[-2]["content"].startswith("cam_high: <image>"):
        return "ee_delta_v3"
    return "nanoastra_events"


def _declared_cameras(system):
    views = re.search(r"^IMAGES \((?:attached every turn|when present), in this order\):[ \t]*\n"
                      r"((?:-[^\n]+(?:\n|$))+)", system, re.MULTILINE)
    if not views:
        raise ValueError("Missing nanoAstra camera declarations")
    cameras = {}
    for line in views[1].splitlines():
        name, sep, description = line[1:].strip().partition(":")
        if not sep or not name or name in cameras:
            raise ValueError("Invalid or duplicate camera")
        cameras[name] = description.strip()
    return cameras


def _fineart_event_spec(system):
    frame = re.search(r"^COORDINATE FRAME:(.*?)(?=\n[ \t]*\n|\nWORKSPACE:|\nIMAGES \(|\Z)",
                      system, re.MULTILINE | re.DOTALL)
    if not frame:
        raise ValueError("Missing FineART coordinate frame")
    cameras = _declared_cameras(system)
    if len(cameras) < 2 or cameras.keys() - {"overview", "low_camera", "left_camera", "right_camera"}:
        raise ValueError("Unexpected FineART cameras")
    return CalibratedUmiSpec(
        width_cm=8.8, gripper_offset_mm=0, gripper_scale_cm_per_unit=0.2,
        embodiment=_FINEART["embodiment"], frame=" ".join(frame[1].split()),
        reference_point="Position is the midpoint between the fingertips. Wrist +z points along the fingers "
                        "and +y points toward the left jaw.",
        cameras=cameras,
    )


_UMI_ARM = re.compile(
    r"^(LEFT|RIGHT) grasp point = \(([^)]+)\) cm, approach = \(([^)]+)\), "
    r"finger axis = \(([^)]+)\), measured opening = ([+\-\d.]+)( mm)?(?=,|$)", re.MULTILINE,
)


def _umi_state(text, spec, *, event=False):
    import numpy as np

    poses, wrists, widths = {}, {}, {}
    for name, xyz, approach, finger, opening, mm in _UMI_ARM.findall(text):
        side = name.lower()
        pos, x, y = np.array([s.split(",") for s in (xyz, approach, finger)], dtype=float)
        if side in wrists or pos.shape != (3,) or not np.isfinite([pos, x, y]).all():
            raise ValueError("Invalid UMI vectors")
        nx, ny = np.linalg.norm(x), np.linalg.norm(y)
        if min(nx, ny) < 1e-6 or not math.isfinite(nx * ny) or np.linalg.norm(np.cross(x, y)) < 1e-6:
            raise ValueError("Degenerate UMI wrist basis")
        # Source axes are rounded to hundredths. Only correct small rounding errors.
        if event and abs(np.dot(x, y)) > 0.03 * nx * ny:
            raise ValueError("Non-orthogonal wrist basis")
        x /= nx
        y -= x * np.dot(x, y)
        y /= np.linalg.norm(y)
        wrists[side] = _wrist(np.column_stack((x, y, np.cross(x, y))))
        poses[side] = pos.tolist() + _wrist_rpy(wrists[side])
        value = float(opening)
        if not math.isfinite(value) or (event and not mm and not 0 <= value <= 1):
            raise ValueError("Invalid measured opening")
        widths[side] = spec.raw_width_cm(value) if mm else float(np.clip(value * spec.width_cm, 0.0, spec.width_cm))
    if set(wrists) != set(_ARMS):
        raise ValueError("Missing UMI wrist measurements")
    return _measurement(poses, widths), wrists, widths


def _umi_step(commands, wrist, width, spec):
    from scipy.spatial.transform import Rotation

    move = [0.0] * 3
    for command in commands:
        match command.split():
            case ["wait"]:
                continue
            case ["move", axis, value]:
                move[_XYZ.index(axis)] += float(value)
            case ["rotate", axis, value]:
                wrist = Rotation.from_euler(_XYZ[_RPY.index(axis)], float(value), degrees=True) * wrist
            case ["gripper", target] | [("open" | "close") as target]:
                fraction = float({"open": "1", "close": "0"}.get(target, target))
                if not 0 <= fraction <= 1:
                    raise ValueError("Invalid UMI gripper target")
                width = fraction * spec.width_cm
            case _:
                raise ValueError(f"Unknown UMI command {command!r}")
    return move, wrist, width


def _umi_turn(user, label, steps, reasoning, spec, kind, *, event):
    from wmllm.protocols.action_primitives import exact

    task = re.search(r"TASK:[ \t]*([^\n]+)", user)
    if not task or "CURRENT STATE:" not in user or user.count("<image>") != len(spec.cameras):
        raise ValueError("Malformed UMI visual turn")
    for order in re.findall(r"^IMAGES:([^\n]*)", user, re.MULTILINE):
        if [s.strip() for s in order.strip().rstrip(".").split(",")] != list(spec.cameras):
            raise ValueError("Unexpected UMI camera order")
    state, wrists, widths = _umi_state(user.partition("CURRENT STATE:")[2], spec, event=event)
    actions = []
    for commands in steps:
        exact(commands, *_ARMS)
        step = {}
        for side in _ARMS:
            move, wrist, width = _umi_step(commands[side], wrists[side], widths[side], spec)
            _delta(step, side, move, _wrist_rpy(wrists[side]), _wrist_rpy(wrist), width - widths[side])
            wrists[side], widths[side] = wrist, width
        actions.append(step)
    return task[1].strip(), (state, label, actions, kind, reasoning)


def _has_visual_history(messages):
    return len(messages) == 5 and "<image>" in messages[1]["content"]


def _nanoastra_dialogue(row, spec, shard_path, max_actions, think_mode, *, event=True, rng=None, chunk_percent=35):
    """V8/V9 text history has no frames. V11 has one complete, masked observation/action pair."""
    messages = row["messages"]
    pairs = [messages[-2:]]
    if event:
        if len(messages) not in (3, 5) or messages[0]["role"] != "system":
            raise ValueError("Expected one or two nanoAstra turns")
        if _has_visual_history(messages):
            pairs.insert(0, messages[1:3])
        if (len(row["images"]) != len(pairs) * len(spec.cameras)
                or any(pair[0]["content"].count("<image>") != len(spec.cameras) for pair in pairs)):
            raise ValueError("Unexpected visual control camera count")

    turns = []
    for i, pair in enumerate(pairs):
        history = i < len(pairs) - 1
        user, label, steps, reasoning = _read_turn(*pair, history=history)
        if event:
            if steps and steps[-1] == "done":
                steps = steps[:-1]
            if len(steps) > max_actions:
                raise ValueError("Event exceeds max_actions")
            if "done" in steps or (history and not steps):
                raise ValueError("Invalid nanoAstra event boundary")
            kind = "action" if len(steps) == 1 else "actions"
        else:
            steps = [step for step in steps if step != "done"][:max_actions]
        if not steps or (not label and not history):
            return None
        if not event:
            kind = "actions" if rng.randrange(100) < chunk_percent else "action"
            if kind == "action":
                steps = steps[:1]
        task, turn = _umi_turn(user, label, steps, reasoning, spec, kind, event=event)
        turns.append(turn)
    return _dialogue(row, shard_path, task, turns, max_actions, think_mode,
                     embodiment=spec.embodiment, frame=spec.frame, reference_point=spec.reference_point,
                     cameras=spec.cameras, width_cm=spec.width_cm)


def hy_umi_to_v7_dialogue(row, rng, *, shard_path=None, chunk_percent=35, max_actions=4,
                          think_mode="fast", spec=HY_UMI, hy_umi_format="auto"):
    """Only legacy micro-actions are sampled. Event boundaries are indivisible."""
    if hy_umi_format == "auto":
        hy_umi_format = "nanoastra_events" if _has_visual_history(row["messages"]) else "legacy_v7"
    if hy_umi_format not in ("legacy_v7", "nanoastra_events"):
        raise ValueError("Invalid hy_umi_format")
    event = hy_umi_format == "nanoastra_events"
    if event:
        system = row["messages"][0]["content"]
        if "IMAGES (" in system and list(_declared_cameras(system)) != list(spec.cameras):
            raise ValueError("Unexpected UMI system camera order")
    return _nanoastra_dialogue(row, spec, shard_path, max_actions, think_mode, event=event,
                               rng=rng, chunk_percent=chunk_percent)
