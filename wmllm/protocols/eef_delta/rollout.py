"""V6 adds a two-step measured outcome to the compact control interface."""

import json
from decimal import ROUND_HALF_UP, Decimal
from functools import lru_cache

from ..action_primitives import exact, finite, strict_json
from ..robot_profile import ROOT, read_config, source_part_keys
from . import _step
from .fast import (
    CONTROL_ACTION_REPLY,
    CONTROL_SUBTASK_REPLY,
    _protocol,
    bare_reply,
    parse_fast_delta_reply,
)

ROLLOUT_SUBTASK_REPLY = 'Predict a 2-step rollout. Reply with compact JSON only, containing "subtask" and "rollout".'
ROLLOUT_ONLY_REPLY = 'Predict a 2-step rollout. Reply with compact JSON only, containing "rollout" only.'


@lru_cache(maxsize=1)
def _instruction():
    return read_config(ROOT / "action/eef_delta_cm_rad_v3/prompt.yaml")["control"]


def rollout_system(fast_system):
    """Change just the control instruction, preserving the complete physical profile."""
    old = _protocol()["tasks"]["control"]
    if fast_system.count(old) != 1:
        raise ValueError("Missing or ambiguous control instruction")
    return fast_system.replace(old, _instruction())


def rollout_user(text, include_subtask):
    if include_subtask:
        return text.replace(CONTROL_SUBTASK_REPLY, ROLLOUT_SUBTASK_REPLY, 1)
    return text.replace(CONTROL_ACTION_REPLY, ROLLOUT_ONLY_REPLY, 1)


def _fields(arms):
    for side in arms:
        arm, gripper = source_part_keys(side)
        yield arm, ("x", "y", "z")
        yield gripper, ("width",)


def measured_outcome(before, after, arms):
    """Round differences of decimal measurements, including half-tenths, symmetrically."""
    result = {}
    for part, keys in _fields(arms):
        changes = {}
        for key in keys:
            a, b = before[part][key], after[part][key]
            if not finite(a) or not finite(b):
                raise ValueError("Invalid SPAR measurement")
            delta = (Decimal(str(b)) - Decimal(str(a))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
            if delta:
                changes[key] = int(delta) if delta == int(delta) else float(delta)
        if changes:
            result[part] = changes
    return result


def parse_rollout_delta_reply(text, *, arms, require_subtask=True):
    """Validate both transitions. Return the executable delta and its Fast history."""
    obj = strict_json(bare_reply(text))
    keys = ("subtask", "rollout") if require_subtask else ("rollout",)
    exact(obj, *keys)
    steps = obj["rollout"]
    if not isinstance(steps, list) or len(steps) != 2:
        raise ValueError("Expected two rollout steps")
    schema = dict(_fields(arms))
    for step in steps:
        exact(step, "action", "outcome")
        outcome = step["outcome"]
        if not isinstance(outcome, dict) or outcome.keys() - schema.keys():
            raise ValueError("Invalid outcome parts")
        for part, values in outcome.items():
            if (not isinstance(values, dict) or not values or values.keys() - set(schema[part])
                    or not all(finite(v) and v != 0 and round(v, 1) == v for v in values.values())):
                raise ValueError("Invalid outcome fields or precision")
    _step(steps[1]["action"], tuple(arms), pack=False)
    history = {"subtask": obj["subtask"]} if require_subtask else {}
    history["action"] = steps[0]["action"]
    reply = json.dumps(history, ensure_ascii=False, separators=(",", ":"))
    delta = parse_fast_delta_reply(reply, arms=arms, require_subtask=require_subtask)
    # V5 also accepts explicit zeros. Store the sparse form used in training.
    history["action"] = _step(delta, tuple(arms), pack=True)
    return delta, json.dumps(history, ensure_ascii=False, separators=(",", ":"))
