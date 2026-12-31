"""Causal adapter for ordered agent steps and groups of simultaneous tool calls."""

from __future__ import annotations

from collections.abc import Mapping

from ..core.contracts import freeze, require
from .profiles import guard_droid_prompt, strip_annotations

_BARRIERS = ("reset", "external_intervention")


def freeze_pre_state(observations, cut):
    """Detach only observations visible before a call group. Never read its reply."""
    require(type(cut) is int and cut >= 0, "Invalid observation cutoff")
    prefix = []
    for item in observations:
        frame = item.get("frame", item.get("step", cut))
        require(type(frame) is int and frame >= 0, "Invalid observation step")
        if frame > cut:
            continue
        require(not prefix or prefix[-1]["frame"] < frame, "Unordered observations")
        visible = {k: item[k] for k in ("text", "images", "state") if k in item}
        guard_droid_prompt("", visible.get("text", ""))
        prefix.append(dict(frame=frame, **strip_annotations(visible)))
    return freeze(prefix)


def bind_discrete_turn(before, call, *, step, group=0, index=0, concurrent=False):
    """Attach execution evidence after freezing the shared prefix. No implicit next-step join."""
    require(
        type(step) is int and step >= 0 and all(o["frame"] <= step for o in before),
        "Invalid call cutoff",
    )
    command = call.get("command", call.get("action"))
    require(command is not None, "Missing command")
    call_id = call.get("call_id", call.get("id"))
    feedback = call.get("feedback", call.get("receipt", {}))
    require(isinstance(feedback, Mapping), "Expected a call receipt")
    if "call_id" in feedback:
        require(feedback["call_id"] == call_id, "Wrong call receipt")
    after = call.get("after")
    if after is not None:
        verified = (
            call.get("post_verified", after.get("verified")) is True
            and after.get("verified", True) is True
        )
        matches = after.get("call_id", None if concurrent else call_id) == call_id
        if not (verified and matches and (not concurrent or call_id is not None)):
            after = None
        else:
            end = after.get("frame", after.get("step", step))
            require(type(end) is int and end >= step, "Post-observation precedes call")
            after = freeze_pre_state([after], end)[0]
    return freeze(
        {
            "step": step,
            "group": group,
            "index": index,
            "call_id": call_id,
            "observations": before,
            "command": strip_annotations(command),
            "feedback": strip_annotations(feedback),
            "after": after,
            **{
                key: call[key]
                for key in (
                    "executed",
                    "call_executed",
                    "local_recovery",
                    "task_completed",
                    *_BARRIERS,
                )
                if key in call
            },
        }
    )


def _prefix(group, step, visible):
    if "observations" in group:
        return freeze_pre_state(group["observations"], step)
    before = group.get("before", group.get("observation"))
    return freeze_pre_state([before], step) if before is not None else visible


def iter_discrete_turns(steps):
    """Yield calls in native order. Context can update a prefix without producing an action."""
    last = -1
    visible = ()
    barriers = {}
    for item in steps:
        step = item["step"]
        require(type(step) is int and step > last, "Expected increasing native steps")
        last = step
        if "groups" in item:
            visible = _prefix(item, step, visible)
        for number, group in enumerate(item.get("groups", [item])):
            visible = _prefix(group, step, visible)
            for key in _BARRIERS:
                if item.get(key) or group.get(key):
                    barriers[key] = True
            calls = group.get("tool_calls")
            if calls is None:
                calls = [group] if "command" in group or "action" in group else []
            if not calls:
                continue
            ids = [c.get("call_id", c.get("id")) for c in calls]
            known = [i for i in ids if i is not None]
            require(len(set(known)) == len(known), "Duplicate call ID")
            for i, call in enumerate(calls):
                yield bind_discrete_turn(
                    visible,
                    {**call, **barriers},
                    step=step,
                    group=number,
                    index=i,
                    concurrent=len(calls) > 1,
                )
            # A subsequent group needs its own pre-state. A sibling's after image
            # is never an observation of the next call by implication.
            visible = ()
            barriers = {}


def evaluate_recovery_tiers(turns):
    """Latest explicit receipt or verifier evidence for each tier, without cross-tier inference."""
    tiers = {"call_executed": None, "local_recovery": None, "task_completed": None}
    evidence = {}
    reset = intervention = False
    for i, turn in enumerate(turns):
        feedback = turn.get("feedback", turn.get("receipt", {}))
        require(isinstance(feedback, Mapping), "Invalid execution receipt")
        location = {
            "turn": i,
            **{k: turn[k] for k in ("step", "group", "index", "call_id") if k in turn},
        }
        for key in _BARRIERS:
            if turn.get(key) or feedback.get(key):
                evidence.setdefault(key, []).append(location)
                reset |= key == "reset"
                intervention |= key == "external_intervention"
        for tier in tiers:
            keys = (tier, "executed") if tier == "call_executed" else (tier,)
            values = {
                obj[key]
                for obj in (feedback, turn)
                for key in keys
                if type(obj.get(key)) is bool
            }
            if values:
                tiers[tier] = next(iter(values)) if len(values) == 1 else None
                evidence[tier] = location
    if reset or intervention:
        tiers.update(local_recovery=None, task_completed=None)
    return {
        **tiers,
        "reset": reset,
        "external_intervention": intervention,
        "evidence": evidence,
    }
