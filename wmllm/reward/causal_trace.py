"""Verifiable dual causal reward (`R_world` + `R_task` + `R_bridge`) for execution-trace internalization.

Evaluates a single-turn model response `<think>{CausalTrace}</think>{ee_delta ActionBatch}`
against the headless Trossen MuJoCo physics engine (`wmllm/env/bimanual_code/`), with zero
camera rendering and zero PyTorch dependency:
- `R_world` : Step-by-step fidelity between language-predicted `WorldState`s and true physics
              states, with a hard anti-hallucination penalty when the model predicts `"progressed"`
              on a physically failing skill (`IK_UNREACHABLE`, `BASE_SLIPPED`, `TORQUE_TOPPLED`, etc.).
- `R_task`  : Physical goal achievement, collision safety, and step efficiency.
- `R_bridge`: Consistency between the System-2 first planned skill and the System-1 `ee_delta` action chunk.
"""

from __future__ import annotations

import atexit
import math
import os
import statistics
import threading
from collections.abc import Mapping, Sequence
from typing import Any

from wmllm.api.causal import (
    BimanualSkill,
    ParsedCausalResponse,
    SimProbe,
    build_arm_delta_anchors,
    compile_skill_chain_to_ee_delta_payload,
    compile_skill_to_ee_delta_payload,
    parse_causal_response,
)
from wmllm.api.protocol import FineARTEeDeltaProtocol, ParseError, compose_arm_step, partial_format_score
from wmllm.api.types import ActionBatch, ArmState, ObjectAnchor, TaskSpec, ThinkMode, WorldState
from wmllm.env.bimanual_code.env import BimanualCodeEnvBackend

_WORKER_LOCK = threading.Lock()
_SHARED_WORKER: BimanualCodeEnvBackend | None = None
_SHARED_WORKER_PID: int | None = None


def _reset_shared_worker_after_fork() -> None:
    """Reinitialize module lock and drop inherited worker reference in forked child processes."""
    global _WORKER_LOCK, _SHARED_WORKER, _SHARED_WORKER_PID
    _WORKER_LOCK = threading.Lock()
    _SHARED_WORKER = None
    _SHARED_WORKER_PID = None


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_reset_shared_worker_after_fork)


def _get_shared_worker() -> BimanualCodeEnvBackend:
    global _SHARED_WORKER, _SHARED_WORKER_PID
    cur_pid = os.getpid()
    if _SHARED_WORKER is not None and _SHARED_WORKER_PID != cur_pid:
        # Never share inherited pipe FDs across forked child processes!
        _SHARED_WORKER = None
    if _SHARED_WORKER is None:
        _SHARED_WORKER = BimanualCodeEnvBackend()
        _SHARED_WORKER_PID = cur_pid
        atexit.register(_close_shared_worker)
    return _SHARED_WORKER


def _close_shared_worker() -> None:
    global _SHARED_WORKER, _SHARED_WORKER_PID
    if _SHARED_WORKER is not None:
        if _SHARED_WORKER_PID == os.getpid():
            try:
                _SHARED_WORKER.close()
            except Exception:
                pass
        _SHARED_WORKER = None
        _SHARED_WORKER_PID = None


def _eval_trace_threadsafe(scenario_name: str, trace_dict: dict[str, Any], seed: int) -> dict[str, Any]:
    with _WORKER_LOCK:
        worker = _get_shared_worker()
        try:
            return worker.eval_trace(scenario_name, trace_dict, seed=seed)
        except Exception:
            _close_shared_worker()
            worker = _get_shared_worker()
            return worker.eval_trace(scenario_name, trace_dict, seed=seed)


def _eval_response_threadsafe(
    scenario_name: str,
    action_dict: dict[str, Any],
    seed: int,
    probes: list[dict[str, Any]],
    trace_dict: dict[str, Any] | None,
    *,
    arms_0: dict[str, Any] | None = None,
    observation_state_14d: list[float] | None = None,
    track_orientation: bool = False,
    table_z_m: float = 0.0,
) -> dict[str, Any]:
    with _WORKER_LOCK:
        worker = _get_shared_worker()
        try:
            return worker.eval_response(
                scenario_name,
                action_dict,
                seed=seed,
                probes=probes,
                trace=trace_dict,
                arms_0=arms_0,
                observation_state_14d=observation_state_14d,
                track_orientation=track_orientation,
                table_z_m=table_z_m,
            )
        except Exception:
            _close_shared_worker()
            worker = _get_shared_worker()
            return worker.eval_response(
                scenario_name,
                action_dict,
                seed=seed,
                probes=probes,
                trace=trace_dict,
                arms_0=arms_0,
                observation_state_14d=observation_state_14d,
                track_orientation=track_orientation,
                table_z_m=table_z_m,
            )


def match_object_anchor(pred: ObjectAnchor, truth: ObjectAnchor) -> float:
    """Compute `[0.0, 1.0]` geometric & topological match between one predicted and ground-truth object."""
    scores: list[float] = []
    # 1) Workspace zone match
    scores.append(1.0 if pred.zone == truth.zone else 0.0)
    # 2) Quantized 3D position match (full credit within 2.0 cm, linear decay to 0 at 10.0 cm)
    if pred.pos_cm is not None and truth.pos_cm is not None:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(pred.pos_cm, truth.pos_cm)))
        pos_score = 1.0 if dist <= 2.0 else max(0.0, 1.0 - (dist - 2.0) / 8.0)
        scores.append(pos_score)
    elif pred.pos_cm is None and truth.pos_cm is None:
        scores.append(1.0)
    else:
        scores.append(0.0)
    # 3) Major axis / drawer open-closed state
    scores.append(1.0 if pred.major_axis == truth.major_axis else 0.0)
    # 4) Gripper holding topology + affordance part
    if pred.held_by == truth.held_by:
        if truth.held_by == "none" or pred.grasp_part == truth.grasp_part:
            scores.append(1.0)
        else:
            scores.append(0.4)
    else:
        scores.append(0.0)
    # 5) Stabilization lock
    scores.append(1.0 if pred.stabilized_by == truth.stabilized_by else 0.0)
    return sum(scores) / len(scores)


def match_world_states(pred: WorldState, truth: WorldState) -> float:
    """Compute `[0.0, 1.0]` agreement between predicted and true `WorldState` snapshots."""
    truth_objs = {o.name: o for o in truth.objects}
    pred_objs = {o.name: o for o in pred.objects}
    if not truth_objs:
        return 1.0 if pred.held_by == truth.held_by else 0.0

    obj_scores: list[float] = []
    for name, t_obj in truth_objs.items():
        p_obj = pred_objs.get(name)
        if p_obj is None:
            obj_scores.append(0.0)
        else:
            obj_scores.append(match_object_anchor(p_obj, t_obj))
    mean_obj = sum(obj_scores) / len(obj_scores)

    t_rels = set(truth.relations)
    p_rels = set(pred.relations)
    if not t_rels and not p_rels:
        rel_f1 = 1.0
    elif not t_rels or not p_rels:
        rel_f1 = 0.0
    else:
        inter = len(t_rels & p_rels)
        rel_f1 = (2.0 * inter) / (len(t_rels) + len(p_rels))
    return 0.80 * mean_obj + 0.20 * rel_f1


def _check_carriage_bounds(batch: ActionBatch, initial_arms: dict[str, ArmState]) -> bool:
    arms = dict(initial_arms)
    for step_cmds in batch.steps:
        for side in ("left", "right"):
            if side not in arms:
                continue
            cmds = step_cmds.get(side, ())
            dgrip = sum(c.value for c in cmds if c.kind == "grip")
            raw_next_carr = arms[side].carriage_mm + dgrip
            # Check raw pre-floor carriage [0, 44] mm BEFORE `compose_arm_step` floors < 0 to 0.0 (1e-6 parity with EnvGuard!).
            if raw_next_carr < -1e-6 or raw_next_carr > 44.0 + 1e-6:
                return False
            arms[side] = compose_arm_step(arms[side], cmds)
    return True


def _score_skill_action_bridge(
    first_skill: BimanualSkill,
    batch: ActionBatch,
    initial_arms: dict[str, ArmState],
) -> float:
    """Verify that the System-1 `ee_delta` prefix executing `first_skill` moves the active arm(s) toward `first_skill`."""
    expected_anchors = build_arm_delta_anchors(first_skill, initial_arms)
    if not expected_anchors:
        return 1.0

    try:
        ref_first_steps = len(
            compile_skill_to_ee_delta_payload(
                first_skill,
                initial_arms,
                position_unit=batch.position_unit,
            )["steps"]
        )
    except Exception:
        ref_first_steps = len(batch.steps)
    prefix_steps = batch.steps[: max(1, min(len(batch.steps), ref_first_steps))]

    # Roll forward the first-stage prefix of ActionBatch to avoid penalizing subsequent stages on the other arm!
    end_arms = dict(initial_arms)
    active_in_prefix: set[str] = set()
    for step_cmds in prefix_steps:
        for side in ("left", "right"):
            cmds = step_cmds.get(side, ())
            if any(c.kind != "wait" for c in cmds):
                active_in_prefix.add(side)
            if side in end_arms:
                end_arms[side] = compose_arm_step(end_arms[side], cmds)

    expected_active = set(expected_anchors.keys())
    if active_in_prefix != expected_active:
        # Wrong arm moved or lazy all-wait!
        if not (active_in_prefix & expected_active):
            return 0.0
        arm_match_factor = 0.5
    else:
        arm_match_factor = 1.0

    dir_scores: list[float] = []
    for side, anc in expected_anchors.items():
        if side not in initial_arms:
            continue
        actual_d_cm = tuple(
            (end_arms[side].position_mm[i] - initial_arms[side].position_mm[i]) / 10.0
            for i in range(3)
        )
        exp_xy = (anc.delta_cm[0], anc.delta_cm[1])
        act_xy = (actual_d_cm[0], actual_d_cm[1])
        exp_norm = math.hypot(*exp_xy)
        act_norm = math.hypot(*act_xy)
        if exp_norm < 1.0:
            dir_scores.append(1.0 if act_norm < 4.0 else 0.5)
        elif act_norm < 0.2:
            dir_scores.append(0.0)
        else:
            cos_xy = (exp_xy[0] * act_xy[0] + exp_xy[1] * act_xy[1]) / (exp_norm * act_norm)
            dir_scores.append(max(0.0, (cos_xy + 1.0) * 0.5))

    mean_dir = sum(dir_scores) / len(dir_scores) if dir_scores else 1.0
    return round(arm_match_factor * mean_dir, 4)


def _extract_task_eval_params(task_or_row: TaskSpec | Mapping[str, Any]) -> tuple[str, int, dict[str, Any]]:
    kw: Mapping[str, Any] = {}
    if isinstance(task_or_row, TaskSpec):
        kw = task_or_row.init_kwargs or {}
        sc = str(kw.get("scenario_name") or task_or_row.metadata.get("scenario_name") or "handover_reorient")
        seed = int(kw.get("seed", task_or_row.seed))
    else:
        d = dict(task_or_row)
        if "init_kwargs" in d and isinstance(d["init_kwargs"], Mapping):
            kw = d["init_kwargs"]
            sc = str(kw.get("scenario_name") or d.get("scenario_name") or "handover_reorient")
            seed = int(kw.get("seed", d.get("seed", 0)))
        else:
            sc = str(d.get("scenario_name") or "handover_reorient")
            seed = int(d.get("seed", 0))

    raw_q14 = kw.get("observation_state_14d")
    q14 = [float(v) for v in raw_q14] if isinstance(raw_q14, list | tuple) and len(raw_q14) == 14 else None
    raw_arms = kw.get("arms_0") or kw.get("initial_arms")
    use_arms_override = bool(
        isinstance(raw_arms, Mapping)
        and {"left", "right"} <= set(raw_arms)
        and (kw.get("sync_arms_0") or kw.get("track_orientation") or kw.get("visual_domain") == "real")
    )
    overrides = {
        "arms_0": dict(raw_arms) if use_arms_override else None,
        "observation_state_14d": q14,
        "track_orientation": bool(kw.get("track_orientation", True)) if (q14 is not None or use_arms_override) else False,
        "table_z_m": float(kw.get("table_z_m", 0.0)),
    }
    return sc, seed, overrides


def _extract_scenario_and_seed(task_or_row: TaskSpec | Mapping[str, Any]) -> tuple[str, int]:
    sc, seed, _ = _extract_task_eval_params(task_or_row)
    return sc, seed


def compute_causal_scores(
    trace: Any,
    action: ActionBatch,
    sim_out: Mapping[str, Any],
    *,
    exec_info: Mapping[str, Any] | None = None,
    world_weight: float = 0.45,
    task_weight: float = 0.45,
    bridge_weight: float = 0.10,
) -> dict[str, Any]:
    """Pure-Python dual causal reward (`R_world` + `R_task` + `R_bridge`) grounded on actual `ActionBatch` execution."""
    init_arms = {k: ArmState.from_dict(v) for k, v in sim_out["initial_arms"].items()}
    if not _check_carriage_bounds(action, init_arms):
        return {
            "reward": -0.20,
            "tier": "carriage_out_of_bounds",
            "parse_error": None,
            "carriage_in_bounds": False,
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "task_success": False,
            "final_progress": 0.0,
        }

    if exec_info is not None and exec_info.get("execution_error") is not None:
        return {
            "reward": -0.20,
            "tier": "controller_execution_error",
            "parse_error": None,
            "carriage_in_bounds": True,
            "execution_error": str(exec_info["execution_error"]),
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "task_success": False,
            "final_progress": 0.0,
            "any_collision": bool(exec_info.get("any_collision")),
        }

    # 1) R_world: initial state perception + step-wise transition fidelity with anti-hallucination gate!
    true_s0 = WorldState.from_dict(sim_out["true_state_0"])
    s0_match = match_world_states(trace.state, true_s0)

    step_fidelities: list[float] = []
    hallucinated_steps = 0
    for pred_node, true_step in zip(trace.plan, sim_out["steps"]):
        true_st = WorldState.from_dict(true_step["true_state"])
        st_match = match_world_states(pred_node.pred_state, true_st)
        true_outcome = str(true_step["true_outcome"])
        outcome_match = 1.0 if pred_node.expected_outcome == true_outcome else 0.0
        raw_fid = 0.75 * st_match + 0.25 * outcome_match
        if pred_node.expected_outcome == "progressed" and true_outcome != "progressed":
            # Anti-hallucination gate: model claimed success on a physically failing action!
            raw_fid *= 0.15
            hallucinated_steps += 1
        step_fidelities.append(raw_fid)

    mean_step_fid = sum(step_fidelities) / len(step_fidelities) if step_fidelities else 0.0
    r_world = round(0.20 * s0_match + 0.80 * mean_step_fid, 4)

    # 2) R_bridge: alignment between planned skill chain and output `ee_delta` chunk!
    base_bridge = _score_skill_action_bridge(trace.plan[0].skill, action, init_arms)
    try:
        planned_chain_len = len(
            compile_skill_chain_to_ee_delta_payload(
                [n.skill for n in trace.plan],
                init_arms,
                position_unit=action.position_unit,
            )["steps"]
        )
    except Exception:
        planned_chain_len = len(action.steps)

    # 3) R_task: ALWAYS derived from actual `ActionBatch` physical execution (`exec_info`), NEVER from imagined skills!
    plan_goal_ok = bool(sim_out.get("task_success", False))
    plan_prog = float(sim_out.get("final_progress", 0.0))
    if exec_info is not None:
        task_ok = bool(exec_info["task_success"])
        final_prog = float(exec_info["final_progress"])
        nom_ee = max(1, int(exec_info.get("nominal_ee_steps", 4)))
        extra_ee = max(0, len(action.steps) - nom_ee)
        efficiency = max(0.65, 1.0 - 0.04 * extra_ee)
        approach_prog = float((exec_info.get("extra") or {}).get("approach_progress", 0.0))
        base_task = (1.0 * efficiency) if task_ok else (0.45 * final_prog + 0.08 * approach_prog * (1.0 - final_prog))
        any_col = bool(exec_info.get("any_collision"))

        has_prog_plan = any(n.expected_outcome == "progressed" for n in trace.plan)
        if not has_prog_plan or (not task_ok and final_prog <= 0.0):
            r_world = round(min(r_world, 0.12), 4)
            r_bridge = 0.0
        elif not plan_goal_ok:
            # Incomplete 1-stage `CausalTrace` on a multi-stage task cannot claim full world or bridge credit!
            r_world = round(min(r_world, 0.15 * max(0.0, min(1.0, plan_prog))), 4)
            r_bridge = 0.0 if (task_ok or len(action.steps) > planned_chain_len + 2) else round(base_bridge * 0.25, 4)
        else:
            horizon_match = (
                max(0.25, planned_chain_len / float(len(action.steps)))
                if (len(action.steps) > planned_chain_len + 2 and planned_chain_len > 0)
                else 1.0
            )
            r_bridge = round(base_bridge * horizon_match, 4)
    else:
        # Fallback for isolated unit callers passing only `eval_trace` dict: block all-wait free-riding (`r_bridge == 0`).
        r_bridge = base_bridge
        has_motion = any(c.kind != "wait" for st in action.steps for cmds in st.values() for c in cmds)
        task_ok = bool(sim_out["task_success"]) and has_motion and (r_bridge > 0.0)
        final_prog = float(sim_out["final_progress"]) if has_motion else 0.0
        if not has_motion:
            r_world = round(min(r_world, 0.12), 4)
            r_bridge = 0.0
        elif not plan_goal_ok and len(action.steps) > planned_chain_len + 2:
            r_world = round(min(r_world, 0.15 * max(0.0, min(1.0, plan_prog))), 4)
            r_bridge = 0.0
        nom_h = max(1, int(sim_out["nominal_horizon"]))
        extra_steps = max(0, len(trace.plan) - nom_h)
        efficiency = max(0.60, 1.0 - 0.08 * extra_steps)
        base_task = (1.0 * efficiency) if task_ok else (0.35 * final_prog)
        any_col = bool(sim_out.get("any_collision"))

    if any_col:
        base_task = max(0.0, base_task - 0.25)
    r_task = round(min(1.0, max(0.0, base_task)), 4)

    total = world_weight * r_world + task_weight * r_task + bridge_weight * r_bridge
    reward = round(min(1.0, max(0.0, total)), 6)
    return {
        "reward": reward,
        "tier": "task_succeeded" if task_ok else "partial_causal",
        "parse_error": None,
        "carriage_in_bounds": True,
        "r_world": r_world,
        "r_task": r_task,
        "r_bridge": r_bridge,
        "s0_match": round(s0_match, 4),
        "hallucinated_steps": hallucinated_steps,
        "task_success": task_ok,
        "final_progress": final_prog,
        "any_collision": any_col,
    }


def _score_single_sim_probe(probe: SimProbe, true_res: Mapping[str, Any]) -> tuple[float, bool]:
    true_outcome = str(true_res["true_outcome"])
    true_failure = true_res.get("true_failure")
    outcome_ok = 1.0 if probe.pred_outcome == true_outcome else 0.0
    if probe.pred_failure is None and true_failure is None:
        fail_ok = 1.0
    elif probe.pred_failure is not None and probe.pred_failure == true_failure:
        fail_ok = 1.0
    else:
        fail_ok = 0.0

    sub_scores = [outcome_ok, fail_ok]

    true_st = WorldState.from_dict(true_res["true_state"])
    true_obj_map = {o.name: o for o in true_st.objects}
    for oname, pred_fields in probe.pred_objects.items():
        t_obj = true_obj_map.get(oname)
        if t_obj is None:
            sub_scores.append(0.0)
            continue
        field_hits: list[float] = []
        if "zone" in pred_fields:
            field_hits.append(1.0 if pred_fields["zone"] == t_obj.zone else 0.0)
        if "held_by" in pred_fields:
            field_hits.append(1.0 if str(pred_fields["held_by"]) == t_obj.held_by else 0.0)
        if "stabilized_by" in pred_fields:
            field_hits.append(1.0 if str(pred_fields["stabilized_by"]) == t_obj.stabilized_by else 0.0)
        if "pos_cm" in pred_fields and isinstance(pred_fields["pos_cm"], list | tuple) and len(pred_fields["pos_cm"]) == 3 and t_obj.pos_cm is not None:
            dist = math.sqrt(sum((float(a) - b) ** 2 for a, b in zip(pred_fields["pos_cm"], t_obj.pos_cm)))
            field_hits.append(1.0 if dist <= 2.5 else max(0.0, 1.0 - (dist - 2.5) / 8.0))
        if field_hits:
            sub_scores.append(sum(field_hits) / len(field_hits))

    true_arms_cm = true_res.get("true_arms_cm") or {}
    for arm_k, p_cm in probe.pred_arms_cm.items():
        t_cm = true_arms_cm.get(arm_k)
        if isinstance(t_cm, list | tuple) and len(t_cm) == 3:
            dist = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(p_cm, t_cm)))
            sub_scores.append(1.0 if dist <= 3.5 else max(0.0, 1.0 - (dist - 3.5) / 10.0))

    raw = sum(sub_scores) / len(sub_scores)
    if probe.verdict == "commit":
        # Committing a skill predicted to fail (or that physically fails) is an invalid causal commitment!
        if probe.pred_outcome != "progressed" or probe.pred_failure is not None or true_outcome != "progressed":
            return 0.0, True
        # Full credit for committed forward probes requires explicit state/arm grounding (`pred.obj` and `pred.arm_cm`).
        grounding = 0.72 + (0.16 if probe.pred_objects else 0.0) + (0.12 if probe.pred_arms_cm else 0.0)
        raw *= grounding
        return raw, False

    hallucinated = False
    if probe.pred_outcome == "progressed" or true_outcome == "progressed":
        raw *= 0.15
        hallucinated = True
    return raw, hallucinated


def compute_response_scores(
    *,
    batch: ActionBatch,
    sim_out: Mapping[str, Any],
    probes: tuple[SimProbe, ...] = (),
    trace: Any = None,
    reward_style: str = "auto",
    world_weight: float = 0.45,
    task_weight: float = 0.45,
    bridge_weight: float = 0.10,
) -> dict[str, Any]:
    """Unified scorer supporting `outcome_only` (Free-CoT / Direct RL) and `world_and_outcome` (`<sim>` / `CausalTrace`)."""
    if reward_style not in {"auto", "outcome_only", "world_and_outcome"}:
        raise ValueError(f"Unsupported reward_style: {reward_style!r}")

    init_arms = {k: ArmState.from_dict(v) for k, v in sim_out["initial_arms"].items()}
    if not _check_carriage_bounds(batch, init_arms):
        return {
            "reward": -0.20,
            "tier": "carriage_out_of_bounds",
            "parse_error": None,
            "carriage_in_bounds": False,
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "task_success": False,
            "final_progress": 0.0,
        }

    # Structured JSON `CausalTrace` evaluation path (always using real `sim_out["exec"]` for `R_task`!)
    if trace is not None and sim_out.get("trace_out") is not None and reward_style != "outcome_only":
        return compute_causal_scores(
            trace,
            batch,
            sim_out["trace_out"],
            exec_info=sim_out.get("exec"),
            world_weight=world_weight,
            task_weight=task_weight,
            bridge_weight=bridge_weight,
        )

    exec_info = sim_out["exec"]
    if exec_info.get("execution_error") is not None:
        return {
            "reward": -0.20,
            "tier": "controller_execution_error",
            "parse_error": None,
            "carriage_in_bounds": True,
            "execution_error": str(exec_info["execution_error"]),
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "hallucinated_steps": 0,
            "task_success": False,
            "final_progress": 0.0,
            "any_collision": bool(exec_info.get("any_collision")),
            "reward_style": reward_style,
        }

    exec_ok = bool(exec_info["task_success"])
    exec_prog = float(exec_info["final_progress"])
    approach_prog = float((exec_info.get("extra") or {}).get("approach_progress", 0.0))

    # Pure outcome RLVR (`free_cot` / Direct RL, or `auto` when no `<sim>` probes were emitted):
    # strictly task-agnostic step budget (`<= 16` steps -> 1.0) with ZERO privileged `nominal_ee_steps` dependency!
    if reward_style == "outcome_only" or (reward_style == "auto" and not probes):
        direct_eff = 1.0 if len(batch.steps) <= 16 else max(0.72, 1.0 - 0.04 * (len(batch.steps) - 16))
        direct_base = (1.0 * direct_eff) if exec_ok else (0.45 * exec_prog + 0.08 * approach_prog * (1.0 - exec_prog))
        if exec_info.get("any_collision"):
            direct_base = max(0.0, direct_base - 0.25)
        r_task_direct = round(min(1.0, max(0.0, direct_base)), 4)
        return {
            "reward": round(r_task_direct, 6),
            "tier": "task_succeeded" if exec_ok else "partial_execution",
            "parse_error": None,
            "carriage_in_bounds": True,
            "r_world": 0.0,
            "r_task": r_task_direct,
            "r_bridge": 1.0 if exec_ok else 0.0,
            "hallucinated_steps": 0,
            "task_success": exec_ok,
            "final_progress": exec_prog,
            "any_collision": bool(exec_info.get("any_collision")),
            "reward_style": "outcome_only",
        }

    nom_ee_raw = exec_info.get("nominal_ee_steps")
    nom_ee = max(1, int(nom_ee_raw)) if nom_ee_raw is not None else 16
    extra_ee = max(0, len(batch.steps) - nom_ee)
    efficiency = max(0.65, 1.0 - 0.04 * extra_ee)

    base_task = (1.0 * efficiency) if exec_ok else (0.45 * exec_prog + 0.08 * approach_prog * (1.0 - exec_prog))
    if exec_info.get("any_collision"):
        base_task = max(0.0, base_task - 0.25)
    r_task = round(min(1.0, max(0.0, base_task)), 4)

    # `world_and_outcome` with `<sim>` probes (or smooth 0-world fallback if probes missing)
    probe_results = sim_out.get("probe_results") or []
    if not probes or not probe_results:
        scaled = round(task_weight * r_task, 6)
        return {
            "reward": scaled,
            "tier": "missing_sim_probes",
            "parse_error": None,
            "carriage_in_bounds": True,
            "r_world": 0.0,
            "r_task": r_task,
            "r_bridge": 0.0,
            "hallucinated_steps": 0,
            "task_success": exec_ok,
            "final_progress": exec_prog,
            "any_collision": bool(exec_info.get("any_collision")),
            "reward_style": "world_and_outcome",
        }

    p_scores: list[float] = []
    hallucinated = 0
    for sp, t_res in zip(probes, probe_results):
        sc, hal = _score_single_sim_probe(sp, t_res)
        p_scores.append(sc)
        if hal:
            hallucinated += 1
    mean_probe_score = sum(p_scores) / len(p_scores)

    valid_commits = [
        sp
        for sp, t_res in zip(probes, probe_results)
        if sp.verdict == "commit"
        and sp.pred_outcome == "progressed"
        and sp.pred_failure is None
        and str(t_res.get("true_outcome")) == "progressed"
    ]
    has_motion = any(c.kind != "wait" for st in batch.steps for cmds in st.values() for c in cmds)

    if not valid_commits or not has_motion or (not exec_ok and exec_prog <= 0.0):
        # Reject-only probes, invalid failure-commits, or zero-progress micro-motions cannot harvest process reward!
        r_world = round(min(0.12, 0.12 * mean_probe_score), 4)
        r_bridge = 0.0
    else:
        probe_chain_ok = bool(sim_out.get("probe_chain_goal_ok", True))
        probe_chain_prog = float(sim_out.get("probe_chain_progress", 1.0))
        first_sk = valid_commits[0].skill
        base_bridge = _score_skill_action_bridge(first_sk, batch, init_arms)
        try:
            committed_chain_len = len(
                compile_skill_chain_to_ee_delta_payload(
                    [sp.skill for sp in valid_commits],
                    init_arms,
                    position_unit=batch.position_unit,
                )["steps"]
            )
        except Exception:
            committed_chain_len = len(batch.steps)

        if not probe_chain_ok:
            # Incomplete 1-stage `<sim>` probe chain on a multi-stage task cannot claim full world or bridge credit!
            r_world = round(min(mean_probe_score, 0.15 * max(0.0, min(1.0, probe_chain_prog))), 4)
            r_bridge = 0.0 if (exec_ok or len(batch.steps) > committed_chain_len + 2) else round(base_bridge * 0.25, 4)
        else:
            r_world = round(mean_probe_score, 4)
            if len(batch.steps) > committed_chain_len + 2 and committed_chain_len > 0:
                horizon_match = max(0.25, committed_chain_len / float(len(batch.steps)))
            else:
                horizon_match = 1.0
            r_bridge = round(base_bridge * horizon_match, 4)

    total = world_weight * r_world + task_weight * r_task + bridge_weight * r_bridge
    reward = round(min(1.0, max(0.0, total)), 6)
    return {
        "reward": reward,
        "tier": "task_succeeded" if exec_ok else "partial_causal",
        "parse_error": None,
        "carriage_in_bounds": True,
        "r_world": r_world,
        "r_task": r_task,
        "r_bridge": r_bridge,
        "hallucinated_steps": hallucinated,
        "task_success": exec_ok,
        "final_progress": exec_prog,
        "any_collision": bool(exec_info.get("any_collision")),
        "reward_style": "world_and_outcome",
    }


def score_causal_trace(
    task_or_row: TaskSpec | Mapping[str, Any],
    raw_response: str,
    *,
    position_unit: str = "cm",
    reward_style: str = "auto",
    require_reasoning: bool = True,
    think_mode: str | ThinkMode | None = None,
    world_weight: float = 0.45,
    task_weight: float = 0.45,
    bridge_weight: float = 0.10,
) -> dict[str, Any]:
    """Score FAST, Free-CoT (`outcome_only`), inline `<sim>` CoT, or JSON `CausalTrace` responses in `[-0.50, +1.00]`."""
    proto = FineARTEeDeltaProtocol(position_unit=position_unit)
    resolved_mode: ThinkMode | None = None
    if think_mode is not None:
        resolved_mode = think_mode if isinstance(think_mode, ThinkMode) else ThinkMode(str(think_mode))
    elif not require_reasoning and reward_style == "outcome_only":
        resolved_mode = None

    try:
        if resolved_mode is not None:
            action = proto.parse_response(raw_response, think_mode=resolved_mode)
            if resolved_mode in {ThinkMode.FAST, ThinkMode.SLOW_FREE} or reward_style == "outcome_only":
                parsed = ParsedCausalResponse(
                    trace=None,
                    action=action,
                    sim_probes=(),
                    reasoning=action.reasoning.strip(),
                )
            else:
                parsed = parse_causal_response(
                    raw_response,
                    protocol=proto,
                    require_trace=False,
                    require_reasoning=require_reasoning,
                )
        elif reward_style == "outcome_only":
            p_mode = ThinkMode.SLOW_FREE if require_reasoning else ThinkMode.SLOW_SHORT
            action = proto.parse_response(raw_response, think_mode=p_mode)
            parsed = ParsedCausalResponse(
                trace=None,
                action=action,
                sim_probes=(),
                reasoning=action.reasoning.strip(),
            )
        else:
            parsed = parse_causal_response(
                raw_response,
                protocol=proto,
                require_trace=False,
                require_reasoning=require_reasoning,
            )
    except ParseError as exc:
        p_fmt = partial_format_score(raw_response)
        partial_ratio = max(0.0, min(1.0, float(p_fmt) / 0.85))
        return {
            "reward": round(-0.50 + 0.25 * partial_ratio, 6),
            "tier": "format_error",
            "parse_error": str(exc),
            "carriage_in_bounds": True,
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "task_success": False,
            "final_progress": 0.0,
        }

    scenario_name, seed, overrides = _extract_task_eval_params(task_or_row)
    act_dict = parsed.action.to_dict()
    act_dict["__kind__"] = "ActionBatch"
    act_dict["raw_text"] = parsed.action.raw_text
    probes_payload = [] if reward_style == "outcome_only" else [p.to_dict() for p in parsed.sim_probes]
    trace_payload = None if (parsed.trace is None or reward_style == "outcome_only") else parsed.trace.to_dict()
    sim_out = _eval_response_threadsafe(
        scenario_name,
        act_dict,
        seed,
        probes_payload,
        trace_payload,
        **overrides,
    )
    return compute_response_scores(
        batch=parsed.action,
        sim_out=sim_out,
        probes=() if reward_style == "outcome_only" else parsed.sim_probes,
        trace=None if reward_style == "outcome_only" else parsed.trace,
        reward_style=reward_style,
        world_weight=world_weight,
        task_weight=task_weight,
        bridge_weight=bridge_weight,
    )


def score_causal_trace_group(
    task_or_row: TaskSpec | Mapping[str, Any],
    responses: Sequence[str],
    *,
    position_unit: str = "cm",
    reward_style: str = "auto",
    require_reasoning: bool = True,
    think_mode: str | ThinkMode | None = None,
    eps: float = 1e-6,
) -> dict[str, Any]:
    """Score a GRPO completion group on `(I_0, G)` and compute normalized intra-group advantages."""
    items = [
        score_causal_trace(
            task_or_row,
            r,
            position_unit=position_unit,
            reward_style=reward_style,
            require_reasoning=require_reasoning,
            think_mode=think_mode,
        )
        for r in responses
    ]
    rewards = [float(x["reward"]) for x in items]
    if len(rewards) < 2:
        return {"rewards": rewards, "advantages": [0.0 for _ in rewards], "informative": False, "items": items}
    spread = max(rewards) - min(rewards)
    if spread <= eps:
        return {"rewards": rewards, "advantages": [0.0 for _ in rewards], "informative": False, "items": items}
    mean_r = statistics.fmean(rewards)
    std_r = statistics.pstdev(rewards)
    advs = [round((r - mean_r) / max(std_r, eps), 4) for r in rewards]
    return {"rewards": rewards, "advantages": advs, "informative": True, "items": items}
