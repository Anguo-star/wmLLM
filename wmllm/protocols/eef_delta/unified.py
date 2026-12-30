"""Shared physical delta contract for single actions, event segments and rollouts."""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

from ..action_primitives import exact, finite, strict_json
from ..robot_profile import ARMS, ROOT, SINGLE, read_config
from . import _step
from .fast import EMPTY_THINK, parse_fast_delta_reply
from .rollout import _fields

UNIFIED_PROTOCOL_ID = "eef_delta_cm_rad_v4"
THINK_MODES = ("fast", "cot")
CONTROL_ACTION_REPLY = 'Return one step as "action".'
ADAPTIVE_REPLY = 'Return one "action" or an event segment of 1 to {max_actions} steps as "actions".'
ACTIONS_REPLY = 'Return an "actions" array of 1 to {max_actions} steps.'
ROLLOUT_REPLY = 'Return a "rollout" array of 1 to {max_actions} action and outcome pairs.'
_CONTROL_MODES = {
    "fast": (CONTROL_ACTION_REPLY, ("action",)),
    "adaptive": (ADAPTIVE_REPLY, ("action", "actions")),
    "actions": (ACTIONS_REPLY, ("actions",)),
    "rollout": (ROLLOUT_REPLY, ("rollout",)),
}


@dataclass(frozen=True)
class UnifiedControlReply:
    subtask: str | None
    steps: tuple[dict, ...]
    reasoning: str
    payload_kind: str
    outcomes: tuple[dict, ...] | None
    canonical_json: str


def _compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _check_limit(max_actions):
    if type(max_actions) is not int or not 1 <= max_actions <= 4:
        raise ValueError("Expected a step limit between 1 and 4")


def control_request(mode, include_subtask, max_actions):
    """Return matching prompt and parser options for the API and benchmark clients."""
    _check_limit(max_actions)
    if mode not in _CONTROL_MODES or not isinstance(include_subtask, bool):
        raise ValueError("Invalid control mode or subtask option")
    prompt, kinds = _CONTROL_MODES[mode]
    stage = 'Write "subtask" first.' if include_subtask else 'Omit "subtask".'
    return f"{stage} {prompt.format(max_actions=max_actions)}", kinds


def snap_closed(measured_cm, change_cm):
    """A close to the displayed endpoint must retain the actuator's closing preload."""
    target = measured_cm + change_cm
    return change_cm < 0 and (target <= 0.05 or (round(measured_cm, 1) + change_cm <= 0 and target <= 0.06))


def _outcome(obj, arms):
    fields = dict(_fields(arms))
    if not isinstance(obj, dict) or obj.keys() - fields.keys():
        raise ValueError("Invalid outcome parts")
    for part, values in obj.items():
        if (not isinstance(values, dict) or not values or values.keys() - set(fields[part])
                or not all(finite(v) and v != 0 and round(v, 1) == v for v in values.values())):
            raise ValueError("Expected nonzero measured changes in tenths of a cm")
    return obj


def validate_feedback(feedback, *, arms=None) -> dict:
    if feedback is None or feedback == {}:
        return {}
    if not isinstance(feedback, dict) or "status" not in feedback:
        raise ValueError("Expected an execution receipt")
    counts = ("planned_steps", "executed_steps", "skipped_steps")
    optional = ("failed_arms", "measured_outcome")
    exact(feedback, "status", *counts, *(key for key in optional if key in feedback))
    if feedback["status"] not in ("ok", "partial", "stalled", "error"):
        raise ValueError("Unknown execution status")
    planned, executed, skipped = (feedback[key] for key in counts)
    _check_limit(planned)
    if (type(executed) is not int or type(skipped) is not int or min(executed, skipped) < 0
            or executed + skipped != planned or (feedback["status"] == "ok" and skipped)):
        raise ValueError("Inconsistent execution counts")
    sides = tuple(arms) if arms is not None else ARMS + SINGLE
    failed = feedback.get("failed_arms", [])
    if (not isinstance(failed, (list, tuple)) or any(side not in sides for side in failed)
            or len(set(failed)) != len(failed)):
        raise ValueError("Invalid failed arms")
    if "measured_outcome" in feedback:
        _outcome(feedback["measured_outcome"], sides)
    return strict_json(_compact(feedback))


@lru_cache(maxsize=1)
def _protocol():
    return read_config(ROOT / "action" / UNIFIED_PROTOCOL_ID / "prompt.yaml")


def render_unified_delta_system(*, view="control", tag="[ROBOT_CONTROL]", robot, width, cameras,
                                task, camera=None, think_mode="fast") -> str:
    spec = _protocol()
    if think_mode not in THINK_MODES or view not in spec["tasks"]:
        raise ValueError("Unknown thinking mode or view")
    if (view == "idm") != (not task) or any(token in task for token in ("<|", "<image>", "<think>")):
        raise ValueError("Unexpected task in SPAR dialogue")
    rules = robot["camera_rules"]
    if view == "grounding_2d3d":
        if camera not in ("ext1", "ext2"):
            raise ValueError("Grounding requires one exterior view")
        cameras = next((line for line in cameras.splitlines() if line.startswith(f"- {camera}:")), None)
        if not cameras:
            raise ValueError("Missing grounding camera")
        rules = "Use this exterior view only."
    parts = ("arm and gripper" if tuple(robot["arms"]) == SINGLE else
             "left_arm, right_arm, left_gripper and right_gripper")
    return spec["system"].format(
        tag=tag, embodiment=robot["embodiment"], parts=parts, frame=robot["frame"],
        reference_point=robot["reference_point"], width=width, cameras=cameras, camera_rules=rules,
        instruction=spec["tasks"][view], thinking=spec["thinking"][think_mode],
        goal=f"\n\n## TASK\n{task}" if task else "",
    )


def render_unified_user_prefix(state_obj: dict, *, instruction: str, feedback: dict | None = None, arms=None) -> str:
    text = _compact(state_obj)
    receipt = validate_feedback(feedback, arms=arms)
    if receipt:
        text += "\nFeedback: " + _compact(receipt)
    return text + "\n\nThe current camera frames follow. " + instruction


def _subtask(label):
    if (not isinstance(label, str) or not label.strip() or len(label) > 240 or not label.isprintable()
            or any(token in label for token in ("<think>", "</think>", "```"))):
        raise ValueError("Invalid control subtask")
    return label


def _split_reply(text, think_mode):
    if think_mode not in THINK_MODES or not isinstance(text, str) or "```" in text:
        raise ValueError("Expected an unfenced delta reply")
    body = text.strip()
    reasoning = ""
    if body.startswith("<think>"):
        reasoning, close, body = body[len("<think>"):].partition("</think>")
        if not close or "<think>" in reasoning:
            raise ValueError("Unclosed or nested thinking block")
        reasoning = reasoning.strip()
        body = body.strip()
    if bool(reasoning) != (think_mode == "cot") or "<think>" in body or "</think>" in body:
        raise ValueError("Unexpected or missing reasoning for this thinking mode")
    return reasoning, body


def parse_unified_delta_reply(text: str, *, view="control", arms, require_subtask: bool = True,
                              think_mode: str = "fast", allowed_kinds=("action", "actions", "rollout"),
                              max_actions: int = 4):
    """Return an expanded control plan or the V5-compatible auxiliary task value."""
    reasoning, body = _split_reply(text, think_mode)
    arms = tuple(arms)
    if view != "control":
        return parse_fast_delta_reply(body, view=view, arms=arms)
    _check_limit(max_actions)
    obj = strict_json(body)
    if not isinstance(obj, dict) or not obj:
        raise ValueError("Expected a control object")
    # Only text inside a JSON string may contain whitespace.
    if re.search(r'\s', re.sub(r'"(?:[^"\\]|\\.)*"', "", body)):
        raise ValueError("Expected compact control JSON")
    keys = list(obj)
    kind = keys[-1]
    if (kind not in ("action", "actions", "rollout") or kind not in allowed_kinds
            or keys != (["subtask", kind] if require_subtask else [kind])):
        raise ValueError("Unexpected control keys or order")
    label = _subtask(obj["subtask"]) if require_subtask else None
    items = [obj[kind]] if kind == "action" else obj[kind]
    if not isinstance(items, list) or not 1 <= len(items) <= max_actions:
        raise ValueError("Invalid plan length")
    outcomes = None
    if kind == "rollout":
        outcomes = tuple(_outcome(exact(item, "action", "outcome")["outcome"], arms) for item in items)
        items = [item["action"] for item in items]
    steps = tuple(_step(item, arms, pack=False) for item in items)
    sparse = [_step(step, arms, pack=True) for step in steps]
    if outcomes is not None:
        obj[kind] = [{"action": a, "outcome": o} for a, o in zip(sparse, outcomes, strict=True)]
    else:
        obj[kind] = sparse[0] if kind == "action" else sparse
    return UnifiedControlReply(label, steps, reasoning, kind, outcomes, _compact(obj))


def canonical_executed_reply(*, subtask: str | None, executed_steps: Sequence[dict], arms,
                             include_subtask: bool = True, prefer_actions: bool = False) -> str:
    """Discard unexecuted commands and predicted outcomes before adding history."""
    arms = tuple(arms)
    obj = {"subtask": _subtask(subtask)} if include_subtask else {}
    actions = [_step(_step(step, arms, pack=False), arms, pack=True) for step in executed_steps]
    if len(actions) > 4:
        raise ValueError("Too many executed steps")
    if len(actions) > 1 or (prefer_actions and actions):
        obj["actions"] = actions
    else:
        obj["action"] = actions[0] if actions else {}
    return _compact(obj)


def format_assistant_turn(canonical_json: str, *, think_mode: str = "fast", reasoning: str = "",
                          explicit_empty_think: bool = False) -> dict:
    reasoning = reasoning.strip()
    if (think_mode not in THINK_MODES or bool(reasoning) != (think_mode == "cot")
            or re.search(r"</?think>|```", reasoning)):
        raise ValueError("Invalid assistant reasoning")
    answer = {"role": "assistant", "content": canonical_json}
    if reasoning or explicit_empty_think:
        prefix = f"<think>\n{reasoning}\n</think>\n\n" if reasoning else EMPTY_THINK
        answer.update(content=prefix + canonical_json, reasoning_content=reasoning)
    return answer
