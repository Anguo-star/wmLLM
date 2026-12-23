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


def _intervene(engine, inst, case):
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
        return _execute_delta(engine, payload)

    # Release at hover, then sample immediately, before gravity can seat the cube.
    opening = [x for x in steps[release]["left"] if x.startswith("grip ")]
    error = _execute_delta(engine, dict(payload, steps=steps[:release]))
    return error or _execute_delta(engine, {"steps": [{"left": opening, "right": ["wait"]}]}, ticks=1)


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
    error = _intervene(engine, inst, case)
    failed = engine.canonical_snapshot()
    facts = stage_facts()
    if not error and not facts.stage_goal_met and stage == "place_left":
        error = placement_failure(facts.objects["blue_cube"])
    failure = record("F", "failure", s0, error=error, stage_facts=facts, intervention={"kind": case})
    f_hash = trossen_snapshot_hash(failed)
    if failure.end_state_hash != f_hash:
        raise StateRestoreMismatch("F changed during capture")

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
