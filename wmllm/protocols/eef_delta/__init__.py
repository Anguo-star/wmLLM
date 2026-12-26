"""Lossless wire format for SPAR incremental actions in cm and Euler radians."""

import json
from functools import lru_cache

from ..action_primitives import exact, finite, grounding_points, strict_json
from ..robot_profile import ARMS, ROOT, SINGLE, read_config, source_part_keys

_POSE = ("x", "y", "z", "roll", "pitch", "yaw")
_FENCE = "```json\n"
_END = "\n```"


def _step(action, arms, *, pack):
    if arms not in (ARMS, SINGLE) or not isinstance(action, dict):
        raise ValueError("Expected an EEF delta object and known robot arms")
    schema = {}
    for side in arms:
        pose, gripper = source_part_keys(side)
        schema[pose] = _POSE
        schema[gripper] = ("width",)
    if pack:
        exact(action, *schema)
    if action.keys() - schema.keys():
        raise ValueError("Unknown EEF part")
    result = {}
    for part in action if pack else schema:
        values = action.get(part, {})
        keys = schema[part]
        if (not isinstance(values, dict) or values.keys() - set(keys)
                or not all(finite(x) for x in values.values())):
            raise ValueError(f"Invalid EEF delta for {part}")
        if pack:
            exact(values, *keys)
            if nonzero := {k: x for k, x in values.items() if x != 0}:
                result[part] = nonzero
        else:
            result[part] = {k: values.get(k, 0) for k in keys}
    return result


def _map_actions(obj, view, arms, *, pack):
    if view == "future_action":
        if not isinstance(obj, list) or len(obj) != 4:
            raise ValueError("Expected four incremental waypoints")
        return [_step(a, arms, pack=pack) for a in obj]
    if view == "grounding_2d3d":
        exact(obj, "current_point_2d", "target_point_2d", "action")
        return {**grounding_points(obj), "action": _step(obj["action"], arms, pack=pack)}
    if view not in ("control", "rotation", "idm"):
        raise ValueError("Unknown EEF task")
    return _step(obj, arms, pack=pack)


def _split(text):
    prefix, fence, payload = text.strip().rpartition(_FENCE)
    if fence:
        if not payload.endswith(_END) or _FENCE in prefix:
            raise ValueError("Expected one complete fenced JSON answer")
        if prefix and not (prefix.startswith("<think>\n") and prefix.rstrip().endswith("</think>")):
            raise ValueError("Unexpected text before delta JSON")
        return prefix + fence, strict_json(payload[:-len(_END)])
    return "", strict_json(payload)


def compact_delta_reply(text, *, view, arms):
    """Keep source reasoning intact. Require complete fields before removing exact zeros."""
    prefix, obj = _split(text)
    if not prefix:
        raise ValueError("SPAR supervision requires a fenced JSON block")
    sparse = _map_actions(obj, view, tuple(arms), pack=True)
    return prefix + json.dumps(sparse, separators=(",", ":"), allow_nan=False) + _END


def parse_delta_reply(text, *, view, arms):
    """Expand an inferred delta before applying it to a measured pose. {} is a hold."""
    _, obj = _split(text)
    return _map_actions(obj, view, tuple(arms), pack=False)


@lru_cache(maxsize=1)
def _protocol():
    return read_config(ROOT / "action/eef_delta_cm_rad_v1/prompt.yaml")


def render_delta_system(*, view, tag, robot, width, cameras, task, camera=None):
    """Only the robot profile and the current camera projections are shared with Fast."""
    rules = robot["camera_rules"]
    if view == "grounding_2d3d":
        if camera not in ("ext1", "ext2"):
            raise ValueError("Grounding requires one exterior view")
        cameras = next(line for line in cameras.splitlines() if line.startswith(f"- {camera}:"))
        rules = "Use this exterior view only."
    if (view == "idm") != (not task) or any(x in task for x in ("<|", "<image>", "<think>")):
        raise ValueError("Unexpected task in SPAR dialogue")
    parts = ("arm and gripper" if tuple(robot["arms"]) == SINGLE else
             "left_arm, right_arm, left_gripper and right_gripper")
    spec = _protocol()
    return spec["system"].format(
        tag=tag, embodiment=robot["embodiment"], parts=parts, frame=robot["frame"],
        reference_point=robot["reference_point"], width=width, cameras=cameras, camera_rules=rules,
        instruction=spec["tasks"][view], goal=f"\n\n## TASK\n{task}" if task else "",
    )
