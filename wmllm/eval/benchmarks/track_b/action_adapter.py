"""Strict EEF language boundary. Native execution reuses the worker's ActionBatch."""

from __future__ import annotations

import math
from dataclasses import replace
from functools import lru_cache

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import ActionBatch, Observation, ParsedCommand
from wmllm.protocols.action_primitives import (
    RPY,
    _commands,
    compose_rotation,
    exact,
    finite,
    parse_step,
    relative_rpy,
    rotation,
    strict_json,
    validate_state,
)
from wmllm.protocols.robot_profile import ARMS, ROOT, read_config

# Replay and forward metrics also import these protocol helpers from this adapter.
__all__ = [
    "DELTA",
    "EEF",
    "RPY",
    "_commands",
    "arm_errors",
    "command_target",
    "decode_action",
    "encode_state",
    "exact",
    "finite",
    "profile_config",
    "relative_rpy",
    "rotation",
    "strict_json",
    "to_native",
    "validate_state",
]

EEF = "eef_primitives_v1"
DELTA = "ee_delta_mm_deg_v3"
CONFIG = ROOT.parent / "eval/track_b/robots.yaml"


@lru_cache
def profile_config(profile):
    cfg = read_config(CONFIG)[profile]
    if profile == "agibot":
        src = read_config(ROOT / "robots" / cfg["profile"])
        width = src["gripper"]["max_width_mm"]
        return dict(
            src,
            cameras=[c["name"] for c in src["cameras"]],
            gripper={"sensor_mm": width, "command_mm": width},
        )
    return cfg


def arm_errors(actual, target):
    angle = (rotation(actual["rpy_deg"]) * rotation(target["rpy_deg"]).inv()).magnitude()
    return {
        "pos_l2_mm": 10 * math.dist(actual["position_cm"], target["position_cm"]),
        "rot_deg": math.degrees(angle),
        "opening_mae": abs(actual["measured_opening"] - target["measured_opening"]),
    }


def encode_state(observation: Observation, profile: str) -> dict:
    import numpy as np
    from scipy.spatial.transform import Rotation

    cfg = profile_config(profile)
    state = {}
    for side, arm in exact(observation.arms, *ARMS).items():
        pos = np.asarray(arm.position_mm, dtype=float)
        rot = Rotation.from_quat(arm.quaternion_xyzw)
        if profile == "robotwin":
            frame = Rotation.from_matrix(cfg["world_to_task"])
            pos = frame.apply(pos + rot.apply(cfg["wrist_offset_mm"]) - cfg["origin_mm"])
            rot = frame * rot
            lo, hi = observation.extra["joint_limits_mm"][side]
            opening = (arm.carriage_mm - lo) / (hi - lo)
        else:
            opening = arm.carriage_mm / cfg["gripper"]["sensor_mm"]
        state[side] = {
            "position_cm": (pos / 10).tolist(),
            "rpy_deg": rot.as_euler("xyz", degrees=True).tolist(),
            "measured_opening": float(opening),
        }
    return validate_state(state)


def decode_action(text, *, protocol=EEF, horizon=1) -> ActionBatch:
    obj = strict_json(text)
    if type(obj) is not dict or set(obj) - {"steps", "progress"}:
        raise ValueError("unknown action fields")
    steps, progress = obj.get("steps"), obj.get("progress")
    if (
        type(horizon) is not int
        or not 1 <= horizon <= 24
        or type(steps) is not list
        or len(steps) != horizon
    ):
        raise ValueError("action horizon mismatch")
    if progress is not None and (not isinstance(progress, str) or progress.strip().lower() == "done"):
        raise ValueError("invalid progress")
    if protocol == DELTA:
        return FineARTEeDeltaProtocol(position_unit="mm").parse_response(text)
    if protocol != EEF:
        raise ValueError("unknown protocol")
    parsed = tuple(parse_step(step, ARMS) for step in steps)
    return ActionBatch(text, progress, parsed, protocol_id=EEF)


def _target(arm, commands, profile, limits=None):
    import numpy as np

    cfg = profile_config(profile)["gripper"]
    pos = np.array(arm["position_cm"], dtype=float)
    rot = compose_rotation(commands, rotation(arm["rpy_deg"]))
    opening = arm["measured_opening"]
    for c in commands:
        if c.kind == "move":
            pos["xyz".index(c.axis)] += c.value / 10
        if c.kind == "gripper":
            opening = (
                c.value if profile == "robotwin" else c.value * cfg["command_mm"] / cfg["sensor_mm"]
            )
        if c.kind == "grip":
            if profile == "robotwin":
                if limits is None:
                    raise ValueError("missing measured gripper range")
                opening += c.value / (limits[1] - limits[0])
                valid = 0 <= opening <= 1
            else:
                width = opening * cfg["sensor_mm"] + c.value
                valid = 0 <= width <= cfg["command_mm"]
                opening = width / cfg["sensor_mm"]
            if not valid:
                raise ValueError("gripper travel exceeded")
    return {
        "position_cm": pos.tolist(),
        "rpy_deg": rot.as_euler("xyz", degrees=True).tolist(),
        "measured_opening": opening,
    }


def command_target(batch, state, profile, limits=None):
    if len(batch.steps) != 1:
        raise ValueError("reobserve before each step")
    return {s: _target(state[s], batch.steps[0][s], profile, (limits or {}).get(s)) for s in ARMS}


def to_native(batch: ActionBatch, measured: Observation, profile: str) -> ActionBatch:
    """One waypoint per fresh measurement. Preserve even zero-distance explicit grip targets."""
    import numpy as np
    from scipy.spatial.transform import Rotation

    state = encode_state(measured, profile)
    target = command_target(batch, state, profile, measured.extra.get("joint_limits_mm"))
    cfg = profile_config(profile)
    step = {}
    for side, commands in batch.steps[0].items():
        arm = measured.arms[side]
        motion = [c for c in commands if c.kind in ("move", "rotate")]
        grip = any(c.kind in ("gripper", "grip") for c in commands)
        opening = target[side]["measured_opening"]
        if profile == "robotwin":
            # Invert the task frame and move the wrist around the commanded grasp point.
            if motion:
                frame = Rotation.from_matrix(cfg["world_to_task"]).inv()
                rot = frame * rotation(target[side]["rpy_deg"])
                wrist = (
                    frame.apply(np.multiply(target[side]["position_cm"], 10))
                    + cfg["origin_mm"]
                    - rot.apply(cfg["wrist_offset_mm"])
                )
                relative = rot * Rotation.from_quat(arm.quaternion_xyzw).inv()
                motion = [
                    ParsedCommand("rotate", a, float(x), "deg")
                    for a, x in zip(RPY, relative.as_euler("xyz", degrees=True))
                    if abs(x) > 1e-10
                ]
                motion += [
                    ParsedCommand("move", a, float(x), "mm")
                    for a, x in zip("xyz", wrist - arm.position_mm)
                    if abs(x) > 1e-10
                ]
            if grip:
                motion.append(ParsedCommand("grip", None, opening, "target_01"))
        elif grip:
            width = opening * cfg["gripper"]["sensor_mm"]
            motion.append(ParsedCommand("grip", None, width - arm.carriage_mm, "mm"))
        step[side] = tuple(motion) or (ParsedCommand("wait", None, 0, ""),)
    return replace(batch, steps=(step,), protocol_id=DELTA)
