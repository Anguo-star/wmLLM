"""B2. A decision boundary is indexed by the number of expert steps already executed."""

from __future__ import annotations

import itertools
import json
import math
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace

from wmllm.api.types import TaskSpec
from wmllm.protocols.robot_profile import ARMS

from ..metrics import track_metric
from .action_adapter import (
    EEF,
    arm_errors,
    command_target,
    decode_action,
    encode_state,
    exact,
    finite,
    to_native,
)
from .forward import mean, ratio
from .prompting import ControlPromptInput, PublicObservation, render_prompt
from .replay import (
    SCHEMA,
    ReplayMismatch,
    VerifiedReplay,
    _execute,
    _hash,
    _raw_images,
    _steps,
    anchored40_tasks,
    canonical,
    evaluate_reach,
    postgrasp_roster,
)

MODES = ("offline1", "offline3", "closed_loop")
STANDARD_MAX_TURNS = 45
HOLD_TASKS = {
    "pick_dual_bottles",
    "pick_diverse_bottles",
    "place_bread_skillet",
    "adjust_bottle",
    "beat_block_hammer",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_mic",
    "lift_pot",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
}
DUAL_OBJECT_TASKS = {
    "pick_dual_bottles",
    "pick_diverse_bottles",
    "place_bread_skillet",
    "place_dual_shoes",
    "place_cans_plasticbox",
    "place_burger_fries",
    "scan_object",
}
BIMANUAL_SINGLE_OBJECT_TASKS = {"grab_roller", "lift_pot"}
DUAL_TASKS = DUAL_OBJECT_TASKS | BIMANUAL_SINGLE_OBJECT_TASKS
RELEASE = ("in_zone_release", "settled_placement", "premature_release")


def process_metrics(task):
    return (
        "carry_toward_goal",
        *(("hold_at_goal",) if task in HOLD_TASKS else RELEASE),
    )


def _first_hold(boundaries, targets, task):
    """Use only stable holds measured up to this boundary, never a later success.

    targets maps each required hand to its task object. A concurrent two-object
    grasp (including a dual bread layout) requires both holds simultaneously.
    """
    if not targets or not targets.keys() <= set(ARMS) or not all(targets.values()):
        raise ValueError("missing target assignment")
    if task in DUAL_OBJECT_TASKS and (len(targets) != 2 or len(set(targets.values())) != 2):
        raise ValueError("dual grasp requires two targets")
    if task in BIMANUAL_SINGLE_OBJECT_TASKS and (
        len(targets) != 2 or len(set(targets.values())) != 1
    ):
        raise ValueError("bimanual grasp requires both hands on one target")
    for index, boundary in enumerate(boundaries):
        if boundary["success"] is not False:
            break
        if all(boundary["stable_holds"].get(hand) == obj for hand, obj in targets.items()):
            return index, boundary
    return None, None


def select_cut(boundaries, targets, *, task):
    return _first_hold(boundaries, targets, task)[0]


def record_expert_step(step, *, protocol=EEF, observation=None):
    """Record one executed command in task coordinates, normalizing delta units."""
    batch = decode_action(json.dumps({"steps": [step]}), protocol=protocol)
    if protocol == EEF:
        return deepcopy(step)
    state = encode_state(observation, "robotwin")
    target = command_target(batch, state, "robotwin", observation.extra["joint_limits_mm"])
    result = {}
    for hand, commands in batch.steps[0].items():
        items = []
        for c in commands:
            if c.kind == "grip":
                items.append(f"gripper {target[hand]['measured_opening']:.12f}")
            elif c.kind in ("move", "rotate") and c.value:
                value = c.value / 10 if c.kind == "move" else c.value
                items.append(f"{c.kind} {c.axis} {value:+.12f}")
        result[hand] = items or ["wait"]
    _steps([result])
    return result


def expert_trace(boundaries, targets, *, task):
    """Each boundary holds an optional outgoing action. Never bridge a missing action."""
    trace = iter(boundaries)
    cut, current = _first_hold(trace, targets, task)
    steps = []
    if cut is not None:
        for row in itertools.islice(itertools.chain((current,), trace), 3):
            if row.get("step") is None or row.get("success") is not False:
                break
            steps.append(
                record_expert_step(
                    row["step"],
                    protocol=row.get("protocol", EEF),
                    observation=row.get("observation"),
                )
            )
    return {"cut_index": cut, "reference_steps": steps}


def exclusions(before, judge):
    missing = None
    if judge["cut_index"] is None:
        missing = "no_stable_grasp"
    elif before is None:
        missing = "missing_observation"
    steps = len(judge["reference_steps"])
    snapshot = judge["snapshot"]
    closed = None
    if snapshot is None:
        closed = "missing_snapshot"
    elif not judge["restore_verified"]:
        closed = "restore_failed"
    elif snapshot["remaining_budget"] <= 0:
        closed = "budget_exhausted"
    return {
        "offline1": missing or (None if steps >= 1 else "missing_reference_step"),
        "offline3": missing or (None if steps >= 3 else "insufficient_reference_steps"),
        "closed_loop": missing or closed,
    }


def validate_judge(row, judge, version, *, metadata_only=False):
    exact(
        judge,
        "schema_version",
        "version",
        "postgrasp_id",
        "snapshot",
        "cut_index",
        "reference_steps",
        "restore_verified",
        "exclusion_reasons",
        "applicable_process_metrics",
    )
    if (judge["schema_version"], judge["version"], judge["postgrasp_id"]) != (
        SCHEMA,
        version,
        row["id"],
    ):
        raise ValueError("postgrasp evidence mismatch")
    cut, steps, snapshot = (
        judge["cut_index"],
        judge["reference_steps"],
        judge["snapshot"],
    )
    if cut is not None and (type(cut) is not int or cut < 0):
        raise ValueError("invalid cut index")
    if (
        type(steps) is not list
        or len(steps) > 3
        or (cut is None and (steps or snapshot is not None))
    ):
        raise ValueError("invalid reference steps")
    if steps:
        _steps(steps, metadata_only=metadata_only)
    verified = judge["restore_verified"]
    if type(verified) is not bool or (verified and (snapshot is None or row["before"] is None)):
        raise ValueError("invalid restore flag")
    names = judge["applicable_process_metrics"]
    if (
        type(names) is not list
        or len(set(names)) != len(names)
        or not set(names) <= set(process_metrics(row["task"]))
    ):
        raise ValueError("inapplicable process metric")
    if snapshot is not None:
        exact(
            snapshot,
            "prefix",
            "before_digest",
            "remaining_budget",
            *(["targets"] if "targets" in snapshot else []),
        )
        _hash(snapshot["before_digest"])
        prefix, budget = snapshot["prefix"], snapshot["remaining_budget"]
        if type(budget) is not int or budget < 0 or type(prefix) is not list or len(prefix) != cut:
            raise ValueError("invalid snapshot budget or prefix")
        for step in prefix:
            _steps([step], metadata_only=metadata_only)
        targets = snapshot.get("targets", {})
        if not isinstance(targets, dict):
            raise ValueError("invalid targets")
        for actor, target in targets.items():
            exact(target, "goal_mm", "radius_mm")
            xyz, radius = target["goal_mm"], target["radius_mm"]
            if (
                not actor
                or type(xyz) is not list
                or len(xyz) != 3
                or not all(map(finite, xyz))
                or not finite(radius)
                or radius <= 0
            ):
                raise ValueError("invalid process goal")
    reasons = exact(judge["exclusion_reasons"], *MODES)
    for mode, cause in exclusions(row["before"], judge).items():
        reason = reasons[mode]
        if cause is None:
            if reason is not None:
                raise ValueError("cannot exclude eligible case")
        elif not isinstance(reason, str) or not reason.strip():
            raise ValueError("missing exclusion reason")


@dataclass(frozen=True)
class Postgrasp:
    roster: dict
    before: PublicObservation | None
    judge: dict
    thresholds: dict
    task_instruction: str | None = None
    profile = "robotwin"

    @property
    def id(self):
        return self.roster["id"]

    @property
    def task(self):
        return self.roster["task"]

    @property
    def instruction(self):
        return self.task_instruction or self.task.replace("_", " ")


def audit(cases):
    cases = list(cases)
    if canonical([case.roster for case in cases]) != canonical(postgrasp_roster()):
        raise ValueError("postgrasp roster mismatch")
    reasons = {}
    for mode in MODES:
        counts = Counter(case.judge["exclusion_reasons"][mode] for case in cases)
        counts.pop(None, None)
        reasons[mode] = dict(counts)
    return {
        "snapshot_coverage": sum(c.judge["restore_verified"] for c in cases) / len(cases),
        "exclusion_reasons": reasons,
    }


def _offline(case, predict, horizon):
    response = predict(render_prompt(ControlPromptInput(case.before, case.instruction, horizon)))
    try:
        predicted = decode_action(response, horizon=horizon)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return False, False, "invalid_action", {}
    actual = expected = case.before.state
    diagnostics = []
    for i, step in enumerate(predicted.steps):
        ref = _steps([case.judge["reference_steps"][i]])
        actual = command_target(replace(predicted, steps=(step,)), actual, case.profile)
        expected = command_target(ref, expected, case.profile)
        errors = [arm_errors(actual[s], expected[s]) for s in ARMS]
        wrong_hand = any(
            (step[s][0].kind == "wait") != (ref.steps[0][s][0].kind == "wait") for s in ARMS
        )
        diagnostics.append(
            dict(
                **{k: mean(e[k] for e in errors) for k in errors[0]},
                hand_error=wrong_hand,
                match=not wrong_hand and evaluate_reach(actual, expected, case.thresholds),
            )
        )
    return True, all(d["match"] for d in diagnostics), None, {"steps": diagnostics}


def _restore(case, backend):
    env, key = backend if isinstance(backend, tuple) else (backend, None)
    snapshot = case.judge["snapshot"]
    try:
        if key is None:
            env.reset(
                TaskSpec(
                    case.task,
                    case.instruction,
                    "robotwin",
                    seed=case.roster["seed"],
                    layout_index=case.roster["episode"],
                    init_kwargs={
                        "interactive": True,
                        "task_config": "demo_randomized",
                        "takeover": True,
                    },
                )
            )
            for step in snapshot["prefix"]:
                _execute(env, case.profile, env.raw_observation(), _steps([step]))
            key = env.snapshot()
        replay = VerifiedReplay(env, case, key)
        obs = replay.restore()
        physical = env.physical_state()
        if physical["budget"] != snapshot["remaining_budget"] or physical["success"]:
            raise ReplayMismatch("restore_budget_or_success_mismatch")
        return env, obs, physical
    except ReplayMismatch:
        raise
    except Exception as exc:
        raise ReplayMismatch("restore_failed") from exc


def _process(trace, targets, names):
    """Judge-only actor poses are in metres. Score only measured, applicable signals."""
    if not targets or not names:
        return {}
    records = []
    for name, goal in targets.items():
        states = []
        for frame in trace:
            actors = [obj for obj in frame["objects"] if obj["name"] == name]
            if len(actors) != 1 or "held" not in actors[0]:
                return {}
            actor = actors[0]
            distance = math.dist([1000 * x for x in actor["position"]], goal["goal_mm"])
            velocity = actor.get("velocity")
            settled = velocity is not None and math.hypot(*velocity) < 0.01
            states.append((distance, actor["held"], distance <= goal["radius_mm"], settled))
        releases = [b for a, b in itertools.pairwise(states) if a[1] and not b[1]]
        _, held, inside, settled = states[-1]
        records.append(
            {
                "carry_toward_goal": any(h and states[0][0] - d > 10 for d, h, _, _ in states),
                "in_zone_release": any(r[2] for r in releases),
                "premature_release": any(not r[2] for r in releases),
                "settled_placement": bool(releases) and not held and inside and settled,
                "hold_at_goal": held and inside,
            }
        )
    return {k: (any if k == "premature_release" else all)(r[k] for r in records) for k in names}


def _closed(case, predict, env_for, *, max_turns=STANDARD_MAX_TURNS):
    env, obs, physical = _restore(case, env_for(case))
    snapshot = case.judge["snapshot"]
    trace = [physical]
    history = []
    valid, success, reason = True, False, None
    remaining = snapshot["remaining_budget"]
    for _ in range(remaining if max_turns is None else min(max_turns, remaining)):
        public = PublicObservation(case.profile, _raw_images(obs), encode_state(obs, case.profile))
        prompt = render_prompt(ControlPromptInput(public, case.instruction))
        response = predict(replace(prompt, history=tuple(history)))
        try:
            batch = decode_action(response)
        except (ValueError, TypeError, RecursionError, OverflowError):
            valid, reason = False, "invalid_action"
            break
        history.append((prompt, response))
        outcome = env.step(to_native(batch, obs, case.profile))
        if outcome.executed_steps != 1 or outcome.execution_error or outcome.intervened:
            reason = "execution_failed"
            break
        physical = env.physical_state()
        trace.append(physical)
        success = physical["success"]
        if success or outcome.truncated or physical["budget"] <= 0:
            break
        obs = env.raw_observation()
    process = _process(trace, snapshot.get("targets"), case.judge["applicable_process_metrics"])
    return valid, success, reason, {"executed": len(trace) - 1, "process": process}


def _process_summary(rows):
    result = {}
    for key in ("carry_toward_goal", *RELEASE, "hold_at_goal"):
        values = [r["metrics"]["process"][key] for r in rows if key in r["metrics"]["process"]]
        if values:
            result[key] = {"count": len(values), "rate": mean(values)}
    return result


def evaluate_postgrasp_unit(case, predict, env_for=None, *, config, max_turns=STANDARD_MAX_TURNS):
    if config not in MODES:
        raise ValueError("unknown postgrasp config")
    judge = case.judge
    reason = judge["exclusion_reasons"][config]
    row = dict(
        case.roster,
        source_group=case.task,
        eligible=False,
        valid=False,
        correct=False,
        value=None,
        reason=reason,
        metrics={},
        cut_index=judge["cut_index"],
        restore_verified=judge["restore_verified"],
    )
    if reason:
        return row
    if config == "closed_loop":
        try:
            result = _closed(case, predict, env_for, max_turns=max_turns)
        except ReplayMismatch as exc:
            row.update(reason=str(exc), restore_verified=False)
            return row
    else:
        result = _offline(case, predict, 1 if config == "offline1" else 3)
    valid, hit, reason, details = result
    if config != "closed_loop":
        details["shared_cut"] = judge["exclusion_reasons"]["offline3"] is None
    row.update(
        eligible=True,
        valid=valid,
        correct=hit,
        value=int(hit),
        reason=reason,
        metrics=details,
    )
    return row


def _scores(rows, config):
    eligible = [r for r in rows if r["eligible"]]
    valid = sum(r["valid"] for r in eligible)
    return {
        "count": len(rows),
        "eligible": len(eligible),
        "valid": valid,
        "coverage": ratio(len(eligible), len(rows)),
        "valid_rate": ratio(valid, len(eligible)),
        track_metric("postgrasp", config): mean(r["correct"] for r in eligible) if valid else None,
    }


def reduce_postgrasp(cases, rows, *, config):
    if config not in MODES:
        raise ValueError("unknown postgrasp config")
    cases = list(cases)
    report = audit(cases)
    rows = list(rows)
    if [r["id"] for r in rows] != [case.id for case in cases]:
        raise ValueError("postgrasp row order mismatch")
    eligible = [r for r in rows if r["eligible"]]
    if config == "closed_loop":
        report["snapshot_coverage"] = sum(r["restore_verified"] for r in rows) / len(rows)
        report["process"] = _process_summary(eligible)
        report["process_by_task"] = {
            task: _process_summary([r for r in eligible if r["task"] == task])
            for task in sorted({r["task"] for r in eligible})
        }
    else:
        shared = [r for r in eligible if r["metrics"]["shared_cut"]]
        report["shared_cuts"] = {r["id"]: r["correct"] for r in shared}
        report["shared_cut_rate"] = mean(r["correct"] for r in shared)
    reasons = dict(Counter(r["reason"] for r in rows if not r["eligible"]))
    report["exclusion_reasons"][config] = reasons
    anchored = anchored40_tasks()
    report["anchored40_slice"] = _scores([r for r in rows if r["task"] in anchored], config)
    return dict(report, rows=rows, reasons=reasons, **_scores(rows, config))


def postgrasp(cases, predict, env_for=None, *, config, max_turns=STANDARD_MAX_TURNS):
    cases = list(cases)
    rows = (
        evaluate_postgrasp_unit(case, predict, env_for, config=config, max_turns=max_turns)
        for case in cases
    )
    return reduce_postgrasp(cases, rows, config=config)
