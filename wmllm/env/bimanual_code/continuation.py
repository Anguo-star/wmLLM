"""Opt-in paired rollouts. One recovery budget unit is one attempted grounded skill."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any

from wmllm.api.causal import compile_skill_chain_to_ee_delta_payload
from wmllm.api.forks import TROSSEN_PROFILE, ForkSegment
from wmllm.api.physical_facts import placement_failure, resolve_outcome
from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.dataset.cot.forks import (
    plan_id,
    summarize_continuations,
    trossen_snapshot_hash,
)

# Stage and execution interface are fixed for the entire comparison.
_SORT_CASES = {
    "grasp_offset": ("grasp", "skill"),
    "not_holding": ("place_left", "skill"),
    "retained_grasp": ("place_left", "ee_delta"),
    "unsupported_placement": ("place_left", "ee_delta"),
}


class StateRestoreMismatch(RuntimeError):
    pass


def restore_verified(engine, snapshot, expected_hash):
    engine.restore(snapshot)
    actual = engine.state_hash()
    if actual != expected_hash:
        raise StateRestoreMismatch(f"expected {expected_hash}, got {actual}")
    return actual


def _compile(engine, skills):
    return compile_skill_chain_to_ee_delta_payload(
        skills, engine.arm_states(), position_unit="cm", orientation_fn=engine.make_6dof_orientation_fn()
    )


def _execute_delta(engine, payload, *, ticks=None):
    batch = FineARTEeDeltaProtocol(position_unit="cm").parse_response(json.dumps(payload))
    _, error = engine.execute_ee_delta_batch(batch, waypoint_ticks=ticks)
    return error.split()[0] if error else None


def _execute(engine, plan, source):
    if source == "ee_delta":
        return _execute_delta(engine, plan)
    for skill in plan:
        result = engine.execute_skill(skill)
        if result.failure_code:
            return result.failure_code
    return None


def _intervene(engine, inst, case, *, before_retreat=False):
    grasp, place = inst.nominal_skills
    if case == "grasp_offset":
        branch = next(b for b in inst.counterfactual_branches if b.branch_id == "cf_visual_pose_misaligned")
        return _execute(engine, branch.skills, "skill")
    if case == "not_holding":
        return _execute(engine, (grasp.right, place.left), "skill")

    error = _execute_delta(engine, _compile(engine, (grasp,)))
    if error:
        return error
    payload = _compile(engine, (place.left,))
    steps = payload["steps"]
    release = next(i for i, step in enumerate(steps) if any(x.startswith("grip ") for x in step["left"]))
    if case == "retained_grasp":
        steps[release]["left"] = [x for x in steps[release]["left"] if not x.startswith("grip ")]
        if before_retreat:
            # Sample the missed release at insertion depth, before the reference retreats.
            payload["steps"] = steps[:release + 1]
        return _execute_delta(engine, payload)

    # Release at hover, then sample immediately, before gravity can seat the cube.
    opening = [x for x in steps[release]["left"] if x.startswith("grip ")]
    error = _execute_delta(engine, dict(payload, steps=steps[:release]))
    return error or _execute_delta(engine, {"steps": [{"left": opening, "right": ["wait"]}]}, ticks=1)


def capture_failure(engine, inst, adapter, case, *, before_retreat=False):
    """Shared physical intervention, before either continuation can change F."""
    stage, _ = _SORT_CASES[case]
    error = _intervene(engine, inst, case, before_retreat=before_retreat)
    failed = engine.canonical_snapshot()
    facts = engine.physical_facts(dict(adapter.bin_targets))
    facts = replace(facts, stage_goal_met=adapter.stage_goal_fn(stage, facts))
    if not error and not facts.stage_goal_met and stage == "place_left":
        error = placement_failure(facts.objects["blue_cube"])
    f_hash = trossen_snapshot_hash(failed)
    if engine.state_hash() != f_hash:
        raise StateRestoreMismatch("F changed during capture")
    return failed, f_hash, facts, error


def _grip_index(steps, side, sign):
    for index, step in enumerate(steps):
        if any(cmd.startswith(f"grip {sign}") for cmd in step[side]):
            return index
    raise ValueError(f"No {side} grip event for {sign}")


def _replace_grip(step, side, replacement=None):
    step[side] = [cmd for cmd in step[side] if not cmd.startswith("grip ")]
    if replacement:
        step[side].append(replacement)
    if not step[side]:
        step[side] = ["wait"]


def _objects(engine):
    return {obj.name: obj for obj in engine.build_world_state().objects}


def repair_goal(engine, inst, adapter):
    """Local repair predicate. Never infer a successful continuation from it."""
    family = inst.scenario_name
    if family == "dual_bin_sort":
        return adapter.stage_goal_fn("place_left", engine.physical_facts(dict(adapter.bin_targets)))
    objects = _objects(engine)
    if family == "simultaneous_lift":
        return objects["balance_beam"].held_by == "both" and engine.object_tilt_deg("balance_beam") < 12
    if family == "hold_and_pull":
        return objects["drawer_box"].stabilized_by == "left" and objects["drawer_handle"].held_by == "right"
    if family == "obstacle_deconfliction":
        return objects["green_cube"].held_by == "left" and _clear_tray(engine)
    if family == "handover_reorient":
        return objects["blue_rod"].held_by == "none"
    raise ValueError("Unknown recovery goal")


def _clear_tray(engine):
    return ("red_obstacle", "blocking", "yellow_tray") not in engine.build_world_state().relations


def _failure_prefix(engine, inst, case):
    """Change a single grasp/brace event, keeping a legal suffix for both branches."""
    steps = _compile(engine, inst.nominal_skills)["steps"]
    side = "left" if case == "underclosed_green_grasp" else "right"
    socket = case == "retained_socket_grasp"
    index = _grip_index(steps, side, "+" if socket else "-")
    event = steps[index]
    if case == "unbraced_handle_grasp":
        event["left"] = ["wait"]
    elif socket:
        _replace_grip(event, side)
        # Account for the vertical grasp offset while the rod is still supported.
        event[side] = ["move z -9.10" if cmd.startswith("move z ") else cmd for cmd in event[side]]
    else:
        # 7.2 -> 4.6 cm aperture. The uncorrected branch lifts empty.
        _replace_grip(event, "left", "grip -13.00")
        if case == "underclosed_grasp":
            _replace_grip(event, "right", "grip -13.00")
        else:
            # The same opening must be reachable from both 4.6 and 2.0 cm.
            _replace_grip(steps[_grip_index(steps, side, "+")], side, "grip +20.00")
    error = _execute_delta(engine, {"steps": steps[: index + 1]})
    if error:
        raise ValueError(f"Failure prefix rejected: {error}")
    objects = _objects(engine)
    if socket:
        rod, target = objects["blue_rod"], objects["target_socket"]
        from .scenarios import evaluate_scenario_goal

        valid = (
            rod.held_by == "right"
            and rod.grasp_part != "insert_tip"
            and evaluate_scenario_goal(engine, inst)[2]["tip_oriented"]
            and all(abs(a - b) < 3 for a, b in zip(rod.pos_cm[:2], target.pos_cm[:2]))
            and rod.pos_cm[2] <= target.pos_cm[2] + 1.2
        )
    elif case == "underclosed_green_grasp":
        valid = _clear_tray(engine) and objects["green_cube"].held_by == "none"
    elif case == "underclosed_grasp":
        valid = objects["balance_beam"].held_by == "none" and engine.object_tilt_deg("balance_beam") < 12
    else:
        valid = (
            objects["drawer_handle"].held_by == "right"
            and objects["drawer_box"].stabilized_by == "none"
            and engine.drawer_open_cm() < 1
        )
    if not valid:
        raise ValueError(f"Failed to reproduce {case}")
    return {"steps": steps[index + 1 :]}


def _negative_effect(case, facts):
    """Check why B failed, independently of the overall task verdict."""
    if case == "underclosed_grasp":
        return facts["held_by"] == "none" and facts["beam_z_cm"] < 3
    if case == "unbraced_handle_grasp":
        return facts["cabinet_slip_cm"] >= 3 and facts["drawer_open_cm"] < 7
    if case == "underclosed_green_grasp":
        return facts["obstacle_cleared"] and not facts["cube_inside"]
    if case == "retained_socket_grasp":
        return facts["rod_zone"] == "in_air" and not facts["in_socket"]
    return facts["orange_in_bin"] and not facts["blue_in_bin"]


def prepare_recovery(engine, inst, adapter, case):
    """Verify nominal A, perturb to F, run the negative control B and restore F exactly."""
    from wmllm.dataset.cot.validation.generate import INTERVENTIONS

    if case not in INTERVENTIONS.get(inst.scenario_name, ()):
        raise ValueError("Unsupported failure recovery")
    initial = engine.canonical_snapshot()
    nominal = execute_suffix(engine, inst, adapter, _compile(engine, inst.nominal_skills))
    restore_verified(engine, initial, nominal["start_state_hash"])
    if not nominal["task_success"]:
        raise ValueError("Nominal physical control failed")
    if inst.scenario_name == "dual_bin_sort":
        failed, f_hash, facts, error = capture_failure(engine, inst, adapter, case, before_retreat=True)
        if error != case.upper() or facts.stage_goal_met:
            raise ValueError(f"Requested intervention did not reproduce {case}: {error}")
        suffix = _compile(engine, adapter.continuation_plan_fn(inst, "place_left"))
    else:
        suffix = _failure_prefix(engine, inst, case)
        failed = engine.canonical_snapshot()
        f_hash = trossen_snapshot_hash(failed)
    baseline = execute_suffix(engine, inst, adapter, suffix)
    restore_verified(engine, failed, f_hash)
    if (
        baseline["start_state_hash"] != f_hash
        or baseline["error_code"] is not None
        or baseline["task_success"]
        or baseline["end_state_hash"] == f_hash
        or not _negative_effect(case, baseline["facts"])
    ):
        raise ValueError("Invalid physical negative control")
    return suffix, {
        "f_hash": f_hash,
        "canonical_snapshot": json.loads(json.dumps(failed, default=lambda x: x.tolist())),
        "failure_code": case.upper(),
        "A": nominal,
        "B": baseline,
        "R": {"start_state_hash": f_hash},
    }


def execute_suffix(engine, inst, adapter, suffix):
    from .scenarios import evaluate_scenario_goal

    if not suffix["steps"]:
        raise ValueError("Expected a nonempty physical continuation")
    start = engine.state_hash()
    error = _execute_delta(engine, suffix)
    evaluate = adapter.eval_fn if adapter else evaluate_scenario_goal
    success, _, facts = evaluate(engine, inst)
    return {
        "remaining_plan_id": plan_id(suffix["steps"]),
        "start_state_hash": start,
        "end_state_hash": engine.state_hash(),
        "error_code": error,
        "task_success": bool(not error and success),
        "facts": facts,
    }


def advance_checkpoint(engine, inst, checkpoint):
    """Stop at a physical skill boundary or just before a particular contact."""
    from wmllm.dataset.cot.validation.generate import CHECKPOINTS

    family = inst.scenario_name
    if checkpoint not in CHECKPOINTS.get(family, ()):
        raise ValueError("Unsupported checkpoint")
    skills = inst.nominal_skills
    if checkpoint in ("first_skill", "second_skill"):
        steps = _compile(engine, skills[: 1 if checkpoint == "first_skill" else 2])["steps"]
    else:
        steps = _compile(engine, skills)["steps"]
        side = "right" if family in ("hold_and_pull", "handover_reorient") else "left"
        if checkpoint == "before_place":
            steps = steps[: _grip_index(steps, side, "+")]
        else:
            index = _grip_index(steps, side, "-")
            if checkpoint == "before_grasp":
                steps = steps[:index]
            else:
                steps = steps[: index + 1]
                if checkpoint == "braced_pre_pull":
                    _replace_grip(steps[-1], "right")
                else:
                    # Lower both open hands together, stopping about 5 cm above the beam.
                    steps[-1] = {arm: ["move z -5.00"] for arm in ("left", "right")}
    error = _execute_delta(engine, {"steps": steps})
    if error:
        raise ValueError(f"Checkpoint failed: {error}")
    objects = _objects(engine)
    if checkpoint == "close_pre_grasp":
        valid = objects["balance_beam"].held_by == "none" and engine.object_tilt_deg("balance_beam") < 12
    elif checkpoint == "braced_pre_pull":
        valid = objects["drawer_box"].stabilized_by == "left" and engine.drawer_open_cm() < 1
    elif checkpoint == "before_grasp":
        valid = all(obj.held_by == "none" for obj in objects.values())
    elif family == "dual_bin_sort":
        valid = objects["blue_cube"].held_by == "left" and objects["orange_cube"].held_by == "right"
    elif family == "obstacle_deconfliction":
        valid = _clear_tray(engine) and (
            checkpoint == "first_skill" or objects["green_cube"].held_by == "left"
        )
    else:
        rod = objects["blue_rod"]
        valid = (
            rod.held_by == ("left" if checkpoint == "first_skill" else "right")
            and rod.grasp_part != "insert_tip"
        )
    if not valid:
        raise ValueError(f"Physical state does not match {checkpoint}")
    return len(steps)


def _compare(engine, inst, adapter, initial, case, budget, *, capture_evidence=False):
    stage, source = _SORT_CASES[case]
    scene = f"{inst.scenario_name}_s{inst.seed:04d}"
    comparison = f"{scene}:{case}"
    common = {
        "fork_group_id": f"{scene}_fork0",
        "comparison_id": comparison,
        "parent_episode_id": scene,
        "execution_source": source,
        "verification_level": "physical",
        "state_hash_profile": TROSSEN_PROFILE,
        "stage_id": stage,
    }
    segments = []
    evidence = {}
    rendered = {}
    repair_payloads = []

    def record(branch, role, start, *, parent=None, error=None, stage_facts=None, **kwargs):
        success = None
        if role in ("nominal", "continue", "recovered_continue"):
            success = bool(adapter.eval_fn(engine, inst)[0] and not error)
        facts = stage_facts or engine.physical_facts(dict(adapter.bin_targets), stage_goal_met=success)
        evidence[branch] = facts.to_dict()
        item = ForkSegment(
            **common,
            branch_id=branch,
            branch_role=role,
            parent_branch_id=parent,
            start_state_hash=start,
            end_state_hash=engine.state_hash(),
            failure_code=error,
            stage_goal_met=facts.stage_goal_met,
            continuation_success=success,
            **kwargs,
        )
        segments.append(item)
        if capture_evidence and role in ("failure", "recovery") and source == "ee_delta":
            before_render = engine.state_hash()
            rendered[role] = {
                "state_hash": before_render,
                "time_s": float(engine.data.time),
                "arms": {k: v.to_dict() for k, v in engine.arm_states().items()},
                "world_state": engine.build_world_state().to_dict(),
                "frames": [{"camera": f.camera, "data_b64": f.image_base64} for f in engine.render_cameras()],
            }
            if engine.state_hash() != before_render:
                raise StateRestoreMismatch("Rendering changed the physical branch state")
        return item

    def stage_facts():
        facts = engine.physical_facts(dict(adapter.bin_targets))
        return replace(facts, stage_goal_met=adapter.stage_goal_fn(stage, facts))

    s0 = trossen_snapshot_hash(initial)
    restore_verified(engine, initial, s0)
    nominal = inst.nominal_skills if source == "skill" else _compile(engine, inst.nominal_skills)
    record("A", "nominal", s0, error=_execute(engine, nominal, source))

    restore_verified(engine, initial, s0)
    failed, f_hash, facts, error = capture_failure(engine, inst, adapter, case)
    record("F", "failure", s0, error=error, stage_facts=facts, intervention={"kind": case})

    # Compile once. Even a failed or zero-budget repair gets the identical suffix.
    skills = adapter.continuation_plan_fn(inst, stage)
    suffix = skills if source == "skill" else _compile(engine, skills)
    remaining = plan_id([s.to_dict() for s in skills] if source == "skill" else suffix["steps"])
    b_start = engine.state_hash()
    record(
        "B",
        "continue",
        b_start,
        parent="F",
        error=_execute(engine, suffix, source),
        remaining_plan_id=remaining,
    )

    r_start = restore_verified(engine, failed, f_hash)
    recovery = adapter.recovery_plan_fn(inst, stage, facts)
    used = 0
    repair_error = None
    for skill in recovery[:budget]:
        used += 1
        plan = (skill,) if source == "skill" else _compile(engine, (skill,))
        if source == "ee_delta":
            repair_payloads.append(plan)
        repair_error = _execute(engine, plan, source)
        if repair_error:
            break
    recovered = stage_facts()
    reason = (
        "stage_goal_met"
        if recovered.stage_goal_met
        else ("budget_exhausted" if used == budget else "recovery_failed")
    )
    record(
        "R",
        "recovery",
        r_start,
        parent="F",
        error=repair_error,
        stage_facts=recovered,
        recovery_from_hash=f_hash,
        recovery_budget=budget,
        budget_used=used,
        termination_reason=reason,
    )
    c_start = engine.state_hash()
    record(
        "C",
        "recovered_continue",
        c_start,
        parent="R",
        error=_execute(engine, suffix, source),
        remaining_plan_id=remaining,
    )
    return segments, {
        "comparison_id": comparison,
        "physical_facts": evidence,
        "outcome_category": resolve_outcome(error, stage=stage, facts=facts),
        "failure_code": error,
        "rendered_evidence": rendered,
        "recovery_payloads": repair_payloads,
    }


def run_continuations(engine, inst, initial, options: dict[str, Any], *, adapter=None) -> dict[str, Any]:
    """Return only verified groups. Keep restore failures visible in a separate audit list."""
    if adapter is None:
        from .scenarios import get_scenario_adapter

        adapter = get_scenario_adapter(inst.scenario_name)
    if inst.scenario_name != "dual_bin_sort" or not adapter:
        raise ValueError(f"No continuation adapter for {inst.scenario_name}")
    if not isinstance(options, dict) or options.keys() - {"interventions", "recovery_budget", "capture_evidence"}:
        raise ValueError("Expected interventions and/or recovery_budget")
    if type(options.get("capture_evidence", False)) is not bool:
        raise ValueError("capture_evidence must be boolean")
    cases = options.get("interventions", list(_SORT_CASES))
    budget = options.get("recovery_budget", 2)
    if type(budget) is not int or budget < 0:
        raise ValueError("Expected nonnegative integer recovery_budget")
    if (
        not isinstance(cases, list)
        or not cases
        or any(not isinstance(k, str) or k not in _SORT_CASES for k in cases)
        or len(set(cases)) != len(cases)
    ):
        raise ValueError(f"Choose distinct interventions from {list(_SORT_CASES)}")
    segments, comparisons, quarantined = [], [], []
    for case in cases:
        try:
            group, evidence = _compare(engine, inst, adapter, initial, case, budget,
                                       capture_evidence=options.get("capture_evidence", False))
        except StateRestoreMismatch as exc:
            quarantined.append(
                {"intervention": case, "termination_reason": "state_restore_mismatch", "detail": str(exc)}
            )
            continue
        segments.extend(group)
        comparisons.append(evidence)
    return {
        "segments": [s.to_dict() for s in segments],
        "comparisons": comparisons,
        "quarantined": quarantined,
        "summary": summarize_continuations(segments),
    }
