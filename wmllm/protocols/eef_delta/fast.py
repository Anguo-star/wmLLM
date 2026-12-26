"""V5 compact action JSON with instruction-conditioned control stages."""

import json
import re
from functools import lru_cache

from ..action_primitives import exact, strict_json
from ..robot_profile import ROOT, SINGLE, read_config
from . import _map_actions, _split

EMPTY_THINK = "<think>\n\n</think>\n\n"
CONTROL_SUBTASK_REPLY = 'Reply with compact JSON only, containing "subtask" and "action".'
CONTROL_ACTION_REPLY = 'Reply with compact JSON only, containing "action" only.'
CONTROL_REPLY = CONTROL_SUBTASK_REPLY
FUTURE_ACTION_REPLY = 'Plan the next 4 actions. Reply with compact JSON only, containing "actions".'
IDM_REPLY = 'Reply with compact JSON only, containing "action" for the BEFORE to AFTER transition.'


def subtask_update(text):
    """Return a new stage, None to continue, or "" for an unusable annotation."""
    prefix = text.partition("```json\n")[0].strip()
    if not prefix.startswith("<think>") or not prefix.endswith("</think>"):
        return ""
    inner = prefix[len("<think>"):-len("</think>")].strip()
    if not inner or "<think>" in inner or "</think>" in inner:
        return ""
    if "Subtask:" not in inner:
        return None if "Action plan:" in inner else ""
    if inner.count("Subtask:") != 1 or inner.count("Action plan:") != 1:
        return ""
    label, marker, _ = inner.partition("Subtask:")[2].partition("Action plan:")
    label = " ".join(label.strip().split()).rstrip(".").strip()
    if (not marker or not 0 < len(label) <= 240 or not label.isprintable()
            or any(token in label for token in ("<", ">", "`", "Subtask:", "Action plan:"))
            or label.casefold() == "done"):
        return ""
    return label


def fast_delta_reply(text, *, view, arms, subtask=None):
    prefix, obj = _split(text)
    if not prefix:
        raise ValueError("SPAR supervision requires a fenced JSON block")
    sparse = _map_actions(obj, view, tuple(arms), pack=True)
    if view == "control" and subtask is not None:
        reply = {"subtask": subtask, "action": sparse}
    elif view in ("control", "idm"):
        reply = {"action": sparse}
    elif view == "future_action":
        reply = {"actions": sparse}
    elif view == "grounding_2d3d":
        reply = sparse
    else:
        raise ValueError("Unknown SPAR V5 view")
    return json.dumps(reply, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def bare_reply(text):
    return re.sub(r"^<think>\s*</think>", "", text.strip(), count=1).strip()


def parse_fast_delta_reply(text, *, view="control", arms, require_subtask=True):
    """Validate the requested JSON format and return only the physical action."""
    obj = strict_json(bare_reply(text))
    if not isinstance(obj, dict):
        raise ValueError("Expected a SPAR V5 JSON object")
    if view == "control" and require_subtask:
        exact(obj, "subtask", "action")
        label = obj["subtask"]
        if (not isinstance(label, str) or not label.strip() or len(label) > 240
                or not label.isprintable() or any(t in label for t in ("<think>", "</think>", "```"))):
            raise ValueError("Invalid control subtask")
        payload = obj["action"]
    elif view in ("control", "idm"):
        payload = exact(obj, "action")["action"]
    elif view == "future_action":
        payload = exact(obj, "actions")["actions"]
    elif view == "grounding_2d3d":
        payload = obj
    else:
        raise ValueError("Unknown SPAR V5 view")
    return _map_actions(payload, view, tuple(arms), pack=False)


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
