"""Whole-episode invariants. All measurements and visual comparisons are supplied by the caller."""

from __future__ import annotations

import math
import re

from wmllm.agent.backends.invoke import validate_stdlib_schema

from ..core.contracts import action_indices, freeze, require, thaw
from ..core.schema import build_episode_draft_schema, build_episode_plan_schema
from .causality import (
    ACTION_OUTCOME_SPOILER_RE,
    CAMERA_NARRATION_RE,
    STATE_BEFORE_SPOILER_RE,
)
from .episode_motion import motion_findings
from .jaw_grammar import mask_nominal_jaw_objects, strip_negated_jaw_claims

VALIDATION_VERSION = 2


def validate_plan(plan, n, *, lo=0, hi=None, window=False):
    hi = n if hi is None else hi
    require(0 <= lo < hi <= n, "Invalid plan range")
    schema = build_episode_plan_schema(window=window)
    validate_stdlib_schema(thaw(plan), schema, root=schema)
    inventory = {}
    for item in plan["inventory"]:
        oid = item["id"]
        require(
            oid not in inventory
            and not re.search(
                r"^(?:obj(?:ect)?|item|thing|entity|target|prop)s?(?:_?\d+)?$|_(?:in_hand|in_gripper|in_left_hand|in_right_hand)$",
                oid,
            ),
            f"Duplicate or unstable object ID {oid}",
        )
        require(
            lo <= item["first_visible_frame"] < hi, "Object visibility outside window"
        )
        inventory[oid] = item["first_visible_frame"]
    intervals = []
    for group in ("spans", "other_ranges"):
        end = lo
        for item in plan[group]:
            s, e = item["start"], item["end"]
            _, _, c = action_indices(n, s, e, item.get("confirm"))
            require(end <= s < e <= hi, "Overlapping or unsorted intervals")
            if group == "spans":
                require(
                    all(
                        oid in inventory and inventory[oid] <= c
                        for oid in item["object_ids"]
                    ),
                    "Unknown or future object in span",
                )
            end = e
            intervals.append((s, e))
    cursor = lo
    for start, end in sorted(intervals):
        require(start == cursor, f"Gap or overlap at frame {cursor}")
        cursor = end
    require(cursor == hi, "Incomplete coverage")
    require(window or plan["spans"], "Episode has no actions")
    return freeze(plan)


def validate_unit_patch(profile, unit, patch):
    require(patch.start_action == unit.start_action, "Wrong action owner")
    require(
        set(patch.states) == set(map(str, unit.required_states)),
        "State ownership violation",
    )
    schema = build_episode_draft_schema(profile, unit.required_states, len(unit.spans))
    validate_stdlib_schema(
        thaw({"states": patch.states, "actions": patch.actions}), schema, root=schema
    )


_DISPLACEMENT = re.compile(
    r"\b(?:slid(?:e[sd]?|ing)?|slip\w*|roll\w*|shift\w*|tip(?:s|ped|ping)?|bump\w*|drift\w*|nudge\w*|skew\w*|fall\w*|fell)\b",
    re.IGNORECASE,
)
_HELD = re.compile(
    r"\b(?:hold(?:s|ing)?|grasp\w*|retain\w*|support\w*|clamp\w*|stabili[zs]\w*)\b",
    re.IGNORECASE,
)
_STILL = re.compile(
    r"\b(?:stationary|motionless|idle|remains? still|does not move|stays? still)\b",
    re.IGNORECASE,
)
_SPOILER = re.compile(
    r"\b(?:success(?:ful(?:ly)?)?|succeed\w*|fail\w*|unsuccessful\w*|attempt\w*|tr(?:y|ies|ying) to)\b",
    re.IGNORECASE,
)
_UNCERTAIN = re.compile(
    r"\b(?:may|might|possibly|perhaps|uncertain|appears?|seems?|slight(?:ly)?|"
    r"small|minor|subtle|barely|almost|not|never|without)\b",
    re.IGNORECASE,
)
_TABLE = re.compile(r"\b(?:table(?:top)?|work surface)\b")
_ON = r"\b(?:on(?: top of)?|atop|inside|in|supported by) (?:the |a |an )?"
_DISPLACEMENT_VERB = re.compile(
    r"\b(?:slides|slid|slips|slipped|rolls|rolled|shifts|shifted|tips|tipped|"
    r"bumps|bumped|drifts|drifted|nudges|nudged|skews|skewed|falls|fell)\b",
    re.IGNORECASE,
)


def _idle_contradiction(old, new):
    """Only opposing, explicit descriptions of the object itself block an idle gap."""

    def pose(text):
        if _UNCERTAIN.search(text):
            return None
        text = re.sub(r"^(?:now |still |remains? |is )+", "", text.lower().strip())
        for pair in (("upright", "lying"), ("open", "closed"), ("empty", "full")):
            for word in pair:
                if re.match(rf"{word}\b", text):
                    return pair, word
        return None

    a, b = pose(old), pose(new)
    return a and b and a[0] == b[0] and a[1] != b[1]


def _state_change(errors, issues, blocking, rule, oid, t, message):
    item = {"path": f'states["{t}"].objects.{oid}', "frame": t, "message": message}
    if blocking:
        errors.append(dict(item, rule=rule))
    else:
        issues.append(dict(item, code=rule))


def _motion(packet, name, s, o):
    limits = packet.profile.config["motion"]
    poses = [r["state"][name] for r in packet.trajectory[s : o + 1]]
    joint = "joints_rad" in poses[0]
    coord = "joints_rad" if joint else "position_mm"
    base = name == "mobile_base"
    aux = (
        "yaw_rad"
        if base
        else "carriage_mm"
        if packet.profile.embodiment["calibrated_aperture"]
        else "relative_opening"
    )
    amplitude = max(math.dist(poses[0][coord], p[coord]) for p in poses)
    values = [p[aux] for p in poses]
    spread = max(values) - min(values)
    turn = limits["turn_joint_rad" if joint else "actor_mm"]
    aux_limit = limits["turn_yaw_rad" if base else "actor_grip"]
    peak = trough = values[0]
    opening = closing = 0
    for value in values:
        peak, trough = max(peak, value), min(trough, value)
        closing, opening = max(closing, peak - value), max(opening, value - trough)
    return {
        "active": amplitude >= turn or spread >= aux_limit,
        "clear_motion": math.dist(poses[0][coord], poses[-1][coord]) >= turn
        or abs(values[-1] - values[0]) >= aux_limit
        or amplitude >= max(turn, limits["error_joint_rad" if joint else "drift_mm"])
        or spread >= max(aux_limit, limits["error_yaw_rad" if base else "error_grip"]),
        "translation": amplitude > (turn if joint else limits["drift_mm"]),
        "large": amplitude > (turn if joint else limits["drift_mm"])
        or spread >= aux_limit,
        "open": opening >= aux_limit,
        "close": closing >= aux_limit,
    }


def _check_text(values, *, causal=False, minimum=1):
    for value in values:
        require(len(value.split()) >= minimum, f"Degenerate description {value!r}")
        require(
            not CAMERA_NARRATION_RE.search(value)
            and not re.search(
                r"\b(?:frames?\s*#?\s*|f)\d+\b|\[\s*[-+.\d]+\s*,\s*[-+.\d]+\s*,\s*[-+.\d]+\s*\]",
                value,
                re.IGNORECASE,
            ),
            "Camera, frame or raw coordinate narration",
        )
        if causal:
            require(
                not STATE_BEFORE_SPOILER_RE.search(value),
                "Future information in state or memory",
            )


def _check_states(packet, plan, states, required, errors):
    require(
        set(states) == set(map(str, required)), "Incomplete or unowned shared state"
    )
    inventory = {i["id"]: i for i in plan["inventory"]}
    lineage = {key: [] for key in inventory}
    for t in sorted(required):
        try:
            _check_state(packet, inventory, states[str(t)], t, lineage)
        except ValueError as exc:
            errors.append(
                {
                    "rule": "invalid_state",
                    "path": f'states["{t}"]',
                    "frame": t,
                    "message": str(exc),
                }
            )
    return lineage


def _check_state(packet, inventory, state, t, lineage):
    require(state["objects"], f"No object evidence at {t}")
    _check_text((state[k] for k in packet.profile.effectors), causal=True, minimum=3)
    _check_text(state["relations"], causal=True, minimum=4)
    _check_text(state["objects"].values(), causal=True, minimum=3)
    text = " ".join(
        [
            *(state[k] for k in packet.profile.effectors),
            *state["objects"].values(),
            *state["relations"],
        ]
    )
    for key in re.findall(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b", text):
        if key in inventory:
            require(
                inventory[key]["first_visible_frame"] <= t,
                f"Future object {key} at {t}",
            )
    for oid, desc in state["objects"].items():
        require(
            oid in inventory and inventory[oid]["first_visible_frame"] <= t,
            f"Unknown or future object {oid} at {t}",
        )
        require(desc not in state["relations"], "Relation copies object description")
        for arm in packet.profile.embodiment["arms"]:
            if re.search(r"(?<!not )\bempty\b", state[arm], re.IGNORECASE):
                who = r"(?:the )?" + (re.escape(arm) + r" " if arm != "arm" else "")
                require(
                    not re.search(
                        r"(?<!not )\b(?:held|grasped|gripped|clamped) by "
                        + who
                        + r"(?:hand|gripper|arm)",
                        desc,
                        re.IGNORECASE,
                    ),
                    f"Empty {arm} contradicts holding {oid} at {t}",
                )
        lineage[oid].append({"frame": t, "description": desc})


def _check_action(packet, i, action, before, issues):
    s, e = action["start"], action["end"]
    _, o, _ = action_indices(packet.n, s, e, action["confirm"])
    frames = action["process_frames"]
    require(
        list(frames) == sorted(set(frames))
        and all(type(t) is int and s < t < e for t in frames),
        "Invalid process frames",
    )
    _check_text([action["description"]], minimum=4)
    _check_text([action["transition_reasoning"]], minimum=6)
    _check_text(action["memory_update"], minimum=3, causal=True)
    _check_text((v for v in action["changes"] if v.lower() != "unknown"), minimum=3)
    _check_text([action["name"], *action["motion"].values()])
    require(
        action["transition_reasoning"]
        not in (action["description"], *action["motion"].values()),
        "Transition copies motion",
    )
    require(
        not set(action["changes"]) & set(before["objects"].values()),
        "Changes copy static facts",
    )
    for value in (action["name"], action["description"], *action["motion"].values()):
        require(
            not (ACTION_OUTCOME_SPOILER_RE.search(value) or _SPOILER.search(value)),
            f"Action {i} outcome spoiler",
        )
    actors = action["actors"]
    for name, motion in action["motion"].items():
        activity = _motion(packet, name, s, o)
        loaded = _HELD.search(motion)
        require(
            not re.search(
                r"\b(?:paus\w*|wait\w*|stops?) to (?:plan|think|decide|observe|consider|inspect)\b",
                motion,
                re.IGNORECASE,
            ),
            f"Action {i} infers intent from pause",
        )
        idle = _STILL.search(motion) and not re.search(
            r"\b(?:then|until|initially|briefly|before|after|to a stationary|comes? to|ends?|finishes?)\b",
            motion,
            re.IGNORECASE,
        )
        require(
            not (idle and activity["translation"]),
            f"Action {i} contradicts measured {name} motion",
        )
        if name in actors and len(actors) > 1 and not loaded:
            require(
                activity["active"]
                and not (idle and not (activity["open"] or activity["close"]))
                and not re.search(r"does not interact", motion, re.IGNORECASE),
                f"Action {i} idle principal effector {name}",
            )
        if name not in actors and activity["large"]:
            issues.append(
                {"code": "active_non_principal_effector", "action": i, "effector": name}
            )
        if name != "mobile_base":
            clause = strip_negated_jaw_claims(mask_nominal_jaw_objects(motion))
            for direction, verb in (("open", "open|widen"), ("close", "close|narrow")):
                # Distinguish an action ("opens its jaws") from a pose ("partly open jaws").
                if re.search(
                    rf"\b(?:(?:{verb})s (?:its |the )?|(?:{verb}) (?:its |the ))(?:jaws|gripper|fingers)\b",
                    clause,
                    re.IGNORECASE,
                ):
                    require(
                        activity[direction],
                        f"Action {i} contradicts {name} jaw {direction}",
                    )
    evidence = " ".join([*action["changes"], *action["memory_update"]])
    if _DISPLACEMENT.search(
        action["transition_reasoning"]
    ) and not _DISPLACEMENT.search(evidence):
        issues.append({"code": "unrecorded_displacement", "action": i})
    if action["outcome"] == "uncertain":
        issues.append({"code": "uncertain_outcome", "action": i})


def collect_episode_issues(
    packet,
    plan,
    draft,
    *,
    events=(),
    visual_changes=(),
    validation_version=VALIDATION_VERSION,
):
    """Hard conflicts stop sealing. Motion proposals remain review findings, never physical labels."""
    require(
        type(validation_version) is int
        and validation_version in (1, VALIDATION_VERSION),
        "Unknown episode validation version",
    )
    legacy = validation_version == 1
    validate_plan(plan, packet.n)
    states, actions = draft["states"], draft["actions"]
    require(
        set(draft) == {"states", "actions"} and len(actions) == len(plan["spans"]),
        "Wrong draft shape",
    )
    required = set()
    writable = []
    for action, span in zip(actions, plan["spans"], strict=True):
        s, e = span["start"], span["end"]
        _, o, c = action_indices(packet.n, s, e, span["confirm"])
        require(
            all(type(action[k]) is int for k in ("start", "end", "confirm"))
            and (action["start"], action["end"], action["confirm"]) == (s, e, c),
            "Edited timeline",
        )
        required.update((s, o, c))
        writable.append(
            {
                k: v
                for k, v in action.items()
                if k not in ("start", "end", "confirm", "process_frames")
            }
        )
    schema = build_episode_draft_schema(packet.profile, sorted(required), len(actions))
    validate_stdlib_schema(
        thaw({"states": states, "actions": writable}), schema, root=schema
    )
    errors = []
    lineage = _check_states(packet, plan, states, required, errors)
    issues = []
    supports = {v["id"] for v in plan["inventory"] if v["role"] == "support"}
    structural = {(v["start"], v["end"]) for v in visual_changes if v.get("structural")}
    for i, action in enumerate(actions):
        s, e, c = action["start"], action["end"], action["confirm"]
        before, after = states[str(s)], states[str(c)]
        try:
            _check_action(packet, i, action, before, issues)
        except ValueError as exc:
            errors.append(
                {
                    "rule": "invalid_action",
                    "path": f"actions[{i}]",
                    "action_index": i,
                    "message": str(exc),
                }
            )
        crossed = [j for j in range(i + 1, len(actions)) if actions[j]["start"] < c]
        if crossed:
            issues.append(
                {
                    "code": "delayed_confirmation_causal_checkpoint",
                    "action": i,
                    "confirmed_frame": c,
                    "crossed_actions": crossed,
                }
            )
        if i and actions[i - 1]["end"] < s and actions[i - 1]["confirm"] <= s:
            old = states[str(actions[i - 1]["confirm"])]["objects"]
            shared = old.keys() & before["objects"].keys()
            for oid in shared if legacy else sorted(shared):
                if old[oid] != before["objects"][oid]:
                    blocking = legacy or _idle_contradiction(
                        old[oid], before["objects"][oid]
                    )
                    _state_change(
                        errors,
                        issues,
                        blocking,
                        "idle_gap",
                        oid,
                        s,
                        f"State mutation across idle gap for {oid} at {s}"
                        if blocking
                        else f"Different descriptions across idle gap for {oid} at {s}",
                    )
        unchanged = sorted(
            k
            for k in supports & before["objects"].keys()
            if before["objects"][k] == after["objects"].get(k)
        )
        if unchanged and (s, c) in structural:
            issues.append(
                {
                    "code": "unrecorded_support_or_collateral_shift",
                    "action": i,
                    "objects": unchanged,
                }
            )
        for event in events:
            if s <= event["frame"] < e and "fixed_view.change" in event["cues"]:
                issues.append(
                    {
                        "code": "possible_passive_or_collateral_motion",
                        "action": i,
                        "frame": event["frame"],
                    }
                )
    for oid, track in lineage.items():
        on_support = False
        explicit_support = False
        names = [k.replace("_", " ") for k in supports - {oid}]
        for entry in track:
            desc = entry["description"].lower().replace("_", " ")
            supported = any(k in desc for k in names)
            on_table = bool(_TABLE.search(desc))
            if on_support and on_table and not supported:
                touched = any(
                    a["start"] < entry["frame"] <= a["confirm"]
                    and oid.replace("_", " ")
                    in " ".join([a["name"], *a["changes"]]).lower().replace("_", " ")
                    for a in actions
                )
                if not touched:
                    t = entry["frame"]
                    blocking = legacy or (
                        explicit_support
                        and not _UNCERTAIN.search(desc)
                        and re.search(_ON + _TABLE.pattern, desc)
                    )
                    _state_change(
                        errors,
                        issues,
                        blocking,
                        "support_regression",
                        oid,
                        t,
                        f"Unexplained support regression for {oid} at {t}"
                        if blocking
                        else f"Possible change of support for {oid} at {t}",
                    )
            # "wood_table" followed by "tabletop" need not be a transfer.
            explicit_support = (
                supported
                and not _UNCERTAIN.search(desc)
                and any(
                    not _TABLE.search(name)
                    and re.search(_ON + re.escape(name) + r"\b", desc)
                    for name in names
                )
            )
            on_support = supported or (
                on_support
                and not on_table
                and not re.search(r"\b(?:held|lifted|suspended)\b", desc)
            )
    issues.extend(
        scan_idle_ranges(
            packet, plan, events=events, visual_changes=visual_changes, legacy=legacy
        )
    )
    for item in issues:
        i = item.get("action")
        item.update(
            rule=item["code"],
            severity="warning",
            action_index=i,
        )
        if "path" not in item:
            item["path"] = (
                f"actions[{i}]" if i is not None else f"idle[{item['start']}]"
            )
    for item in errors:
        item["severity"] = "error"
    for item in motion_findings(packet, draft, legacy=legacy):
        item["code"] = item["rule"]
        (errors if item["severity"] == "error" else issues).append(item)
    return {
        **({} if legacy else {"validation_version": validation_version}),
        "errors": errors,
        "lineage": lineage,
        "findings": issues,
        "visual_changes": thaw(visual_changes),
    }


def scan_idle_ranges(packet, plan, *, events=(), visual_changes=(), legacy=False):
    """Check a validated plan. Only definite conflicts require a new timeline."""
    issues = []
    changed = {(v["start"], v["end"]) for v in visual_changes if v.get("changed")}
    for item in plan["other_ranges"]:
        s, e = item["start"], item["end"]
        for name in packet.profile.effectors:
            movement = _motion(packet, name, s, e - 1)
            if movement["active"]:
                require(
                    not legacy and not movement["clear_motion"],
                    f"Active {name} in idle range [{s},{e})",
                )
                issues.append(
                    {
                        "code": "minor_idle_motion",
                        "effector": name,
                        "start": s,
                        "end": e,
                    }
                )
        if not s:
            continue
        reason = item["reason"]
        passive = _DISPLACEMENT.search(reason) and not re.search(
            r"\b(?:no|without)\b", reason, re.IGNORECASE
        )
        if any(
            s <= event["frame"] < e and "fixed_view.change" in event["cues"]
            for event in events
        ):
            issues.append({"code": "possible_idle_displacement", "start": s, "end": e})
        if (passive or (s, e - 1) in changed) and not any(
            a["end"] <= s
            and action_indices(packet.n, a["start"], a["end"], a["confirm"])[2] >= e - 1
            for a in plan["spans"]
        ):
            # A pixel difference alone cannot establish that an object moved.
            definite = (
                passive
                and _DISPLACEMENT_VERB.search(reason)
                and not _UNCERTAIN.search(reason)
            )
            require(
                not legacy and not definite,
                f"Unconfirmed passive motion in idle range [{s},{e})",
            )
            issues.append({"code": "unconfirmed_idle_change", "start": s, "end": e})
    return issues


def scan_episode(packet, plan, draft, **kwargs):
    scan = collect_episode_issues(packet, plan, draft, **kwargs)
    if scan["errors"]:
        first = scan["errors"][0]
        raise ValueError(first.get("message", f"{first['rule']} at {first['path']}"))
    return scan


def unit_notes(unit, issues):
    end = unit.start_action + len(unit.spans)
    return [
        v
        for v in issues
        if (
            v.get("action_index") is not None
            and unit.start_action <= v["action_index"] < end
            or v.get("frame") in unit.required_states
            or "start" in v
            and unit.spans[0]["span"][0] <= v["start"] <= unit.spans[-1]["span"][1]
        )
    ]


def unit_candidate(unit, draft, *, include_shared=True):
    """Review both sides of a boundary, but give just one unit write access."""
    times = set(unit.required_states)
    if include_shared:
        for span in unit.spans:
            times.update((span["span"][0], span["observed_end"], span["confirm"]))
    return {
        "states": {str(t): draft["states"][str(t)] for t in sorted(times)},
        "actions": {
            str(i): {
                k: v
                for k, v in draft["actions"][i].items()
                if k not in {"start", "end", "confirm", "process_frames"}
            }
            for i in range(unit.start_action, unit.start_action + len(unit.spans))
        },
    }


def apply_edits(profile, draft, edits):
    """Apply disjoint sparse edits against one snapshot, never exposing measured fields."""
    from ..core.contracts import UnitPatch

    updated = thaw(draft)
    written = set()
    for unit, patch in edits:
        candidate = thaw(unit_candidate(unit, draft, include_shared=False))
        require(set(patch) == set(candidate), "Unexpected patch fields")
        for key, items in patch.items():
            require(
                isinstance(items, dict) and items.keys() <= candidate[key].keys(),
                "Unowned patch",
            )
            for idx, changes in items.items():
                require((key, idx) not in written, "Repeated edit")
                written.add((key, idx))
                candidate[key][idx].update(changes)
                if key == "actions":
                    updated[key][int(idx)].update(changes)
                else:
                    updated[key][idx].update(changes)
        validate_unit_patch(
            profile,
            unit,
            UnitPatch(
                unit.start_action,
                candidate["states"],
                tuple(candidate["actions"].values()),
            ),
        )
    return freeze(updated)
