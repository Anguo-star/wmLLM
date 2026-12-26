"""V5 keeps the SPAR physical schema and emits the action JSON directly."""

import json
from functools import lru_cache

from ..robot_profile import ROOT, SINGLE, read_config
from . import _map_actions, _split

EMPTY_THINK = "<think>\n\n</think>\n\n"
CONTROL_REPLY = "Reply with compact JSON only, containing the next action."


def fast_delta_reply(text, *, view, arms):
    prefix, obj = _split(text)
    if not prefix:
        raise ValueError("SPAR supervision requires a fenced JSON block")
    sparse = _map_actions(obj, view, tuple(arms), pack=True)
    return json.dumps(sparse, separators=(",", ":"), allow_nan=False)


@lru_cache(maxsize=1)
def _protocol():
    return read_config(ROOT / "action/eef_delta_cm_rad_v2/prompt.yaml")


def render_fast_delta_system(*, view, tag, robot, width, cameras, task, camera=None):
    rules = robot["camera_rules"]
    if view == "grounding_2d3d":
        if camera not in ("ext1", "ext2"):
            raise ValueError("Grounding requires one exterior view")
        cameras = next((line for line in cameras.splitlines() if line.startswith(f"- {camera}:")), None)
        if not cameras:
            raise ValueError("Missing grounding camera")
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
