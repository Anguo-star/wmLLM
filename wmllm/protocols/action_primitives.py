"""Strict Fast EEF commands. Wire distances use cm, ParsedCommand uses mm."""

import json
import math
import re

from wmllm.api.types import ParsedCommand

from .robot_profile import ARMS, SINGLE

RPY = ("roll", "pitch", "yaw")


def exact(obj, *keys):
    if type(obj) is not dict or obj.keys() != set(keys):
        raise ValueError(f"Expected exactly {keys}")
    return obj


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def strict_json(text):
    def unique(pairs):
        data = dict(pairs)
        if len(data) != len(pairs):
            raise ValueError("duplicate JSON key")
        return data

    def number(raw):
        value = float(raw)
        if not math.isfinite(value):
            raise ValueError("non-finite number")
        return value

    if not isinstance(text, (str, bytes)):
        raise TypeError("expected JSON")
    return json.loads(text, object_pairs_hook=unique, parse_float=number, parse_constant=number)


def validate_state(state, arms=ARMS):
    for arm in exact(state, *arms).values():
        exact(arm, "position_cm", "rpy_deg", "measured_opening")
        for key in ("position_cm", "rpy_deg"):
            v = arm[key]
            if type(v) is not list or len(v) != 3 or not all(finite(x) for x in v):
                raise ValueError("expected a finite 3-vector")
        if not finite(arm["measured_opening"]) or not 0 <= arm["measured_opening"] <= 1:
            raise ValueError("opening outside [0,1]")
    return state


def rotation(rpy):
    from scipy.spatial.transform import Rotation

    return Rotation.from_euler("xyz", rpy, degrees=True)


def relative_rpy(current, raw_delta):
    """Convert ONLY source Euler-coordinate differences into fixed-axis primitives."""
    import numpy as np

    return (rotation(np.add(current, raw_delta)) * rotation(current).inv()).as_euler("xyz", degrees=True)


def compose_rotation(commands, initial=None):
    """Apply fixed-axis rotations in written order to a measured orientation."""
    from scipy.spatial.transform import Rotation

    result = Rotation.identity() if initial is None else initial
    for cmd in commands:
        if cmd.kind == "rotate":
            result = Rotation.from_euler("xyz"[RPY.index(cmd.axis)], cmd.value, degrees=True) * result
    return result


def _commands(items, *, compose=True):
    if items == ["wait"]:
        return (ParsedCommand("wait", None, 0, ""),)
    if type(items) is not list or not 1 <= len(items) <= 7:
        raise ValueError("invalid command count")
    seen = set()
    result = []
    for item in items:
        if not isinstance(item, str):
            raise TypeError("expected command string")
        if m := re.fullmatch(r"gripper (open|close|[01](?:\.[0-9]+)?)", item):
            value = float({"open": "1", "close": "0"}.get(m[1], m[1]))
            if not 0 <= value <= 1:
                raise ValueError("gripper target outside [0,1]")
            cmd = ParsedCommand("gripper", None, value, "absolute")
        elif m := re.fullmatch(r"(move|rotate) ([a-z]+) ([+-](?:0|[1-9][0-9]*)(?:\.[0-9]+)?)", item):
            kind, axis, raw = m.groups()
            move = kind == "move"
            value = float(raw)
            if axis not in (tuple("xyz") if move else RPY) or not 0 < abs(value) <= (30 if move else 90):
                raise ValueError("invalid axis or motion limit")
            cmd = ParsedCommand(kind, axis, value * 10 if move else value, "mm" if move else "deg")
        else:
            raise ValueError("unknown or mixed primitive")
        if cmd.axis in seen:
            raise ValueError("duplicate axis")
        seen.add(cmd.axis)
        result.append(cmd)
    # The template specifies written order. Normalize unusual orders for the native XYZ composer.
    turns = [c for c in result if c.kind == "rotate"]
    if turns and compose:
        rot = compose_rotation(turns)
        if math.degrees(rot.magnitude()) > 90 + 1e-10:
            raise ValueError("rotation limit")
        if turns != sorted(turns, key=lambda c: RPY.index(c.axis)):
            result = [
                ParsedCommand("rotate", axis, float(v), "deg")
                for axis, v in zip(RPY, rot.as_euler("xyz", degrees=True))
                if v
            ] + [c for c in result if c.kind != "rotate"]
    return tuple(result)


def parse_step(step, arms):
    if tuple(arms) not in (SINGLE, ARMS):
        raise ValueError("unsupported_arm")
    return {s: _commands(v) for s, v in exact(step, *arms).items()}


def grounding_points(data):
    points = {}
    for key in ("current_point_2d", "target_point_2d"):
        point = data[key]
        if (type(point) is not list or len(point) != 2
                or not all(type(x) is int and 0 <= x <= 1000 for x in point)):
            raise ValueError("invalid_grounding_point")
        points[key] = point
    return points


def describe_primitives(primitives):
    if set(primitives) != {"move", "rotate", "gripper", "wait"}:
        raise ValueError("Unsupported EEF primitive set")
    return "\n".join(primitives.values())


def motion(step, arms=None):
    if arms is None:
        arms = SINGLE if "arm" in step else ARMS
    exact(step, *arms)
    parts = []
    for side in arms:
        commands = step[side]
        if commands == ["wait"]:
            continue
        verbs = []
        for command in commands:
            if command.startswith("gripper "):
                value = command.split()[1]
                verb = value if value in {"open", "close"} else "adjust gripper"
            else:
                verb = command.split()[0]
            if verb not in verbs:
                verbs.append(verb)
        parts.append(("" if side == "arm" else side + " arm ") + " and ".join(verbs))
    return ", ".join(parts).capitalize() if parts else "Wait"
