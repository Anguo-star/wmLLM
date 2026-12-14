"""Verifiable dual causal reward (`R_world` + `R_task` + `R_bridge`) for execution-trace internalization.

Evaluates a single-turn model response `<think>{CausalTrace or <sim> probes}</think>{ee_delta ActionBatch}`
against the headless Trossen MuJoCo physics engine (`wmllm/env/bimanual_code/`), with zero
camera rendering and zero PyTorch dependency:
- Strictly enforces a **Success-First Reward Hierarchy** (`[-0.50..-0.25]` format < `-0.20` exec/collision error
  < `[0.00..0.45]` failed physical execution < `[0.50..1.00]` succeeded physical execution, with `0.60` for
  clean probe-free success and `0.95..1.00` for execution-correspondent grounded `<sim>` success).
- Thread-safe bounded warm worker pool (`WM_BIMANUAL_POOL_SIZE`) for multi-completion GRPO throughput.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import json
import math
import os
import queue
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

_MAX_EVAL_PROBES = 12


def _default_pool_size() -> int:
    raw = os.environ.get("WM_BIMANUAL_POOL_SIZE")
    if raw:
        try:
            return max(1, min(16, int(raw)))
        except ValueError:
            pass
    return max(1, min(4, os.cpu_count() or 1))


class _BimanualWorkerPool:
    """Fork-safe, bounded warm pool of `BimanualCodeEnvBackend` subprocess workers."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pid: int | None = None
        self._idle: queue.Queue[BimanualCodeEnvBackend] = queue.Queue()
        self._all: list[BimanualCodeEnvBackend] = []
        self._created = 0
        self._max_size = _default_pool_size()

    def reset_after_fork(self) -> None:
        self._lock = threading.Lock()
        self._pid = None
        self._idle = queue.Queue()
        self._all = []
        self._created = 0
        self._max_size = _default_pool_size()

    def _ensure_pid(self) -> None:
        cur = os.getpid()
        if self._pid != cur:
            self._pid = cur
            self._idle = queue.Queue()
            self._all = []
            self._created = 0
            self._max_size = _default_pool_size()
            atexit.register(self.close_all)

    def acquire(self) -> BimanualCodeEnvBackend:
        with self._lock:
            self._ensure_pid()
            try:
                return self._idle.get_nowait()
            except queue.Empty:
                pass
            if self._created < self._max_size:
                self._created += 1
                create_new = True
            else:
                create_new = False
        if create_new:
            try:
                worker = BimanualCodeEnvBackend()
            except Exception:
                with self._lock:
                    self._created = max(0, self._created - 1)
                raise
            with self._lock:
                self._all.append(worker)
            return worker
        return self._idle.get()

    def release(self, worker: BimanualCodeEnvBackend, *, broken: bool = False) -> None:
        if not broken:
            self._idle.put(worker)
            return
        try:
            worker.close()
        except Exception:
            pass
        replacement: BimanualCodeEnvBackend | None = None
        try:
            replacement = BimanualCodeEnvBackend()
        except Exception:
            with self._lock:
                if worker in self._all:
                    self._all.remove(worker)
                self._created = max(0, self._created - 1)
            return
        with self._lock:
            if worker in self._all:
                self._all.remove(worker)
            self._all.append(replacement)
        self._idle.put(replacement)

    def peek_primary(self) -> BimanualCodeEnvBackend:
        with self._lock:
            self._ensure_pid()
            if self._all:
                return self._all[0]
        w = self.acquire()
        self.release(w, broken=False)
        return w

    def close_all(self) -> None:
        with self._lock:
            if self._pid != os.getpid():
                self._all = []
                self._created = 0
                return
            workers = list(self._all)
            self._all = []
            self._created = 0
            self._idle = queue.Queue()
        for w in workers:
            try:
                w.close()
            except Exception:
                pass


_POOL = _BimanualWorkerPool()

if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_POOL.reset_after_fork)


def _get_shared_worker() -> BimanualCodeEnvBackend:
    return _POOL.peek_primary()


def _close_shared_worker() -> None:
    _POOL.close_all()


def _eval_trace_threadsafe(
    scenario_name: str,
    trace_dict: dict[str, Any],
    seed: int,
    *,
    controller_mode: str = "pose_6dof",
) -> dict[str, Any]:
    worker = _POOL.acquire()
    try:
        res = worker.eval_trace(scenario_name, trace_dict, seed=seed, controller_mode=controller_mode)
        _POOL.release(worker, broken=False)
        return res
    except Exception:
        _POOL.release(worker, broken=True)
        worker2 = _POOL.acquire()
        try:
            res2 = worker2.eval_trace(scenario_name, trace_dict, seed=seed, controller_mode=controller_mode)
            _POOL.release(worker2, broken=False)
            return res2
        except Exception:
            _POOL.release(worker2, broken=True)
            raise


def _eval_response_threadsafe(
    scenario_name: str,
    action_dict: dict[str, Any],
    seed: int,
    probes: list[dict[str, Any]],
    trace_dict: dict[str, Any] | None,
    *,
    arms_0: dict[str, Any] | None = None,
    observation_state_14d: list[float] | None = None,
    track_orientation: bool = True,
    table_z_m: float = 0.0,
    controller_mode: str = "pose_6dof",
) -> dict[str, Any]:
    call_kw = {
        "seed": seed,
        "probes": probes,
        "trace": trace_dict,
        "arms_0": arms_0,
        "observation_state_14d": observation_state_14d,
        "track_orientation": track_orientation,
        "table_z_m": table_z_m,
        "controller_mode": controller_mode,
    }
    worker = _POOL.acquire()
    try:
        res = worker.eval_response(scenario_name, action_dict, **call_kw)
        _POOL.release(worker, broken=False)
        return res
    except Exception:
        _POOL.release(worker, broken=True)
        worker2 = _POOL.acquire()
        try:
            res2 = worker2.eval_response(scenario_name, action_dict, **call_kw)
            _POOL.release(worker2, broken=False)
            return res2
        except Exception:
            _POOL.release(worker2, broken=True)
            raise


def match_object_anchor(pred: ObjectAnchor, truth: ObjectAnchor) -> float:
    """Compute `[0.0, 1.0]` geometric & topological match between one predicted and ground-truth object."""
    scores: list[float] = []
    scores.append(1.0 if pred.zone == truth.zone else 0.0)
    if pred.pos_cm is not None and truth.pos_cm is not None:
        dist = math.sqrt(sum((a - b) ** 2 for a, b in zip(pred.pos_cm, truth.pos_cm)))
        pos_score = 1.0 if dist <= 2.0 else max(0.0, 1.0 - (dist - 2.0) / 8.0)
        scores.append(pos_score)
    elif pred.pos_cm is None and truth.pos_cm is None:
        scores.append(1.0)
    else:
        scores.append(0.0)
    scores.append(1.0 if pred.major_axis == truth.major_axis else 0.0)
    if pred.held_by == truth.held_by:
        if truth.held_by == "none" or pred.grasp_part == truth.grasp_part:
            scores.append(1.0)
        else:
            scores.append(0.4)
    else:
        scores.append(0.0)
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


def _skill_target_names(skill: BimanualSkill) -> list[str]:
    if skill.kind == "simultaneous":
        names: list[str] = []
        if skill.left is not None:
            names.extend(_skill_target_names(skill.left))
        if skill.right is not None:
            names.extend(_skill_target_names(skill.right))
        return list(dict.fromkeys(names))
    return [skill.target] if skill.target else []


def _skill_movable_targets(skill: BimanualSkill) -> list[str]:
    if skill.kind == "simultaneous":
        names: list[str] = []
        if skill.left is not None:
            names.extend(_skill_movable_targets(skill.left))
        if skill.right is not None:
            names.extend(_skill_movable_targets(skill.right))
        return list(dict.fromkeys(names))
    if skill.kind in {"grasp", "handover", "articulate", "push_clear", "hold_stabilize"} and skill.target:
        return [skill.target]
    return []


def _score_execution_correspondence(
    committed_skills: Sequence[BimanualSkill],
    batch: ActionBatch,
    initial_arms: dict[str, ArmState],
    exec_info: Mapping[str, Any] | None,
) -> float:
    """Verify committed `<sim>` / `CausalTrace` skills correspond to actual executed `ActionBatch` milestones."""
    if not committed_skills:
        return 0.0
    first_bridge = _score_skill_action_bridge(committed_skills[0], batch, initial_arms)
    try:
        committed_chain_len = len(
            compile_skill_chain_to_ee_delta_payload(
                committed_skills,
                initial_arms,
                position_unit=batch.position_unit,
                allow_truncate=True,
            )["steps"]
        )
    except Exception:
        committed_chain_len = len(batch.steps)

    horizon_match = (
        max(0.25, committed_chain_len / float(len(batch.steps)))
        if (len(batch.steps) > committed_chain_len + 3 and committed_chain_len > 0)
        else 1.0
    )

    if exec_info is None:
        return round(first_bridge * horizon_match, 4)

    step_arms_cm = exec_info.get("step_arms_cm") or []
    interacted = set(exec_info.get("interacted_objects") or [])
    if not step_arms_cm:
        return round(first_bridge * horizon_match, 4)

    milestone_hits: list[float] = []
    for sk in committed_skills:
        anchors = build_arm_delta_anchors(sk, initial_arms)
        for side, anc in anchors.items():
            best_d = min(
                (
                    math.dist(st[side], anc.target_pos_cm)
                    for st in step_arms_cm
                    if isinstance(st, Mapping) and side in st and len(st[side]) == 3
                ),
                default=99.0,
            )
            wp_hit = 1.0 if best_d <= 8.0 else max(0.0, 1.0 - (best_d - 8.0) / 14.0)
            milestone_hits.append(wp_hit)
        for t_obj in _skill_movable_targets(sk):
            milestone_hits.append(1.0 if t_obj in interacted else 0.0)

    milestone_score = sum(milestone_hits) / len(milestone_hits) if milestone_hits else first_bridge
    if first_bridge <= 0.05:
        return 0.0
    return round(min(1.0, max(0.0, (0.45 * first_bridge + 0.55 * milestone_score) * horizon_match)), 4)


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
    ctrl_mode = str(
        kw.get("controller_mode")
        or ("xyz_nullspace" if kw.get("track_orientation") is False else "pose_6dof")
    )
    if q14 is not None:
        ctrl_mode = "pose_6dof"
    track_ori = ctrl_mode == "pose_6dof"
    overrides = {
        "arms_0": dict(raw_arms) if use_arms_override else None,
        "observation_state_14d": q14,
        "track_orientation": track_ori,
        "table_z_m": float(kw.get("table_z_m", 0.0)),
        "controller_mode": ctrl_mode,
    }
    return sc, seed, overrides


def _extract_scenario_and_seed(task_or_row: TaskSpec | Mapping[str, Any]) -> tuple[str, int]:
    sc, seed, _ = _extract_task_eval_params(task_or_row)
    return sc, seed


def _task_agnostic_efficiency(num_steps: int) -> float:
    return 1.0 if num_steps <= 16 else max(0.72, 1.0 - 0.04 * (num_steps - 16))


def _finalize_success_first_reward(
    *,
    exec_ok: bool,
    exec_prog: float,
    approach_prog: float,
    efficiency: float,
    has_motion: bool,
    mean_world_score: float,
    has_valid_commits: bool,
    submitted_commit: bool,
    plan_goal_ok: bool,
    plan_prog: float,
    correspondence: float,
    hallucinated: int,
    extra_meta: dict[str, Any],
) -> dict[str, Any]:
    """Single shared Success-First reward combiner across `<sim>` probes and structured `CausalTrace`."""
    exec_prog_c = max(0.0, min(1.0, float(exec_prog)))
    approach_c = max(0.0, min(1.0, float(approach_prog)))
    world_c = max(0.0, min(1.0, float(mean_world_score)))
    corr_c = max(0.0, min(1.0, float(correspondence)))
    plan_prog_c = max(0.0, min(1.0, float(plan_prog)))

    if exec_ok:
        # Plan completion and prediction quality are independent. A complete ungrounded
        # chain earns only task credit. A truncated chain still counts as a submitted plan.
        if submitted_commit and not plan_goal_ok:
            # Incomplete `<sim>` / `CausalTrace` plan that fails to solve the task goal (e.g., 1-stage stripped probe
            # on a 3-stage task): stays >= 0.50 (above any failed execution <= 0.45) but <= 0.52 (< 0.60 probe-free).
            r_task = round(max(0.50, 0.50 * efficiency), 4)
            r_world = round(min(0.12, 0.35 * plan_prog_c * world_c), 4) if corr_c > 0.15 else 0.0
            r_bridge = 0.0
            total = min(0.52, max(0.50, r_task + 0.15 * r_world))
            tier_lbl = "incomplete_sim_plan"
        else:
            r_task = round(max(0.50, 0.60 * efficiency), 4)
            if has_valid_commits and plan_goal_ok and corr_c > 0.15:
                r_world = round(world_c * (0.25 + 0.75 * corr_c), 4)
                r_bridge = round(corr_c, 4)
            else:
                r_world = 0.0
                r_bridge = 0.0
            total = min(1.0, max(0.50, r_task + 0.30 * r_world + 0.10 * r_bridge))
            tier_lbl = "task_succeeded" if has_valid_commits else "missing_sim_probes"
        return {
            "reward": round(total, 6),
            "tier": tier_lbl,
            "parse_error": None,
            "carriage_in_bounds": True,
            "r_world": r_world,
            "r_task": r_task,
            "r_bridge": r_bridge,
            "hallucinated_steps": hallucinated,
            "task_success": True,
            "final_progress": exec_prog_c,
            "any_collision": False,
            **extra_meta,
        }

    # Physical execution failed: total reward is STRICTLY bounded in [0.00, 0.45] (< 0.50 success floor!).
    raw_fail_exec = 0.35 * exec_prog_c + 0.05 * approach_c * (1.0 - exec_prog_c)
    if hallucinated > 0:
        raw_fail_exec *= 0.35
    r_task = round(min(0.35, max(0.0, raw_fail_exec)), 4)

    if not has_motion or (exec_prog_c <= 0.0 and approach_c <= 0.08):
        r_world = 0.0
        r_bridge = 0.0
    else:
        if hallucinated == 0 and world_c > 0.0:
            # Genuine physical progress or physical approach + honest counterfactual reject probe earns bounded diagnostic shaping.
            honest_diag = 0.025 if (not has_valid_commits and approach_c > 0.08) else 0.0
            r_world = round(min(0.10, (0.10 * exec_prog_c + honest_diag) * world_c), 4)
        else:
            r_world = 0.0
        r_bridge = round(0.25 * corr_c, 4) if (has_valid_commits and exec_prog_c > 0.0) else 0.0

    total_fail = min(0.45, max(0.0, r_task + r_world))
    return {
        "reward": round(total_fail, 6),
        "tier": "partial_causal",
        "parse_error": None,
        "carriage_in_bounds": True,
        "r_world": r_world,
        "r_task": r_task,
        "r_bridge": r_bridge,
        "hallucinated_steps": hallucinated,
        "task_success": False,
        "final_progress": exec_prog_c,
        "any_collision": False,
        **extra_meta,
    }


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
    del world_weight, task_weight, bridge_weight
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

    any_col = bool(exec_info.get("any_collision")) if exec_info is not None else bool(sim_out.get("any_collision"))
    if (exec_info is not None and exec_info.get("execution_error") is not None) or any_col:
        err_msg = (
            str(exec_info["execution_error"])
            if (exec_info is not None and exec_info.get("execution_error") is not None)
            else "ARM_ARM_COLLISION"
        )
        return {
            "reward": -0.20,
            "tier": "controller_execution_error",
            "parse_error": None,
            "carriage_in_bounds": True,
            "execution_error": err_msg,
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "task_success": False,
            "final_progress": 0.0,
            "any_collision": any_col,
        }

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
            raw_fid *= 0.15
            hallucinated_steps += 1
        step_fidelities.append(raw_fid)

    mean_step_fid = sum(step_fidelities) / len(step_fidelities) if step_fidelities else 0.0
    mean_world = round(0.20 * s0_match + 0.80 * mean_step_fid, 4)

    committed_skills = [n.skill for n in trace.plan if n.expected_outcome == "progressed"]
    has_motion = any(c.kind != "wait" for st in action.steps for cmds in st.values() for c in cmds)
    correspondence = _score_execution_correspondence(committed_skills, action, init_arms, exec_info)

    plan_goal_ok = bool(sim_out.get("task_success", False))
    plan_prog = float(sim_out.get("final_progress", 0.0))
    if exec_info is not None:
        exec_ok = bool(exec_info["task_success"])
        exec_prog = float(exec_info["final_progress"])
        approach_prog = float((exec_info.get("extra") or {}).get("approach_progress", 0.0))
    else:
        exec_ok = bool(sim_out["task_success"]) and has_motion and (correspondence > 0.0)
        exec_prog = float(sim_out["final_progress"]) if has_motion else 0.0
        approach_prog = float((sim_out.get("extra") or {}).get("approach_progress", 0.0)) if has_motion else 0.0

    return _finalize_success_first_reward(
        exec_ok=exec_ok,
        exec_prog=exec_prog,
        approach_prog=approach_prog,
        efficiency=_task_agnostic_efficiency(len(action.steps)),
        has_motion=has_motion,
        mean_world_score=mean_world,
        has_valid_commits=bool(committed_skills and hallucinated_steps == 0),
        submitted_commit=bool(committed_skills),
        plan_goal_ok=plan_goal_ok,
        plan_prog=plan_prog,
        correspondence=correspondence,
        hallucinated=hallucinated_steps,
        extra_meta={"s0_match": round(s0_match, 4), "reward_style": "world_and_outcome"},
    )


def _has_grounded_target_fields(probe: SimProbe, true_obj_map: Mapping[str, ObjectAnchor]) -> bool:
    if not probe.pred_objects:
        return False
    req_targets = [t for t in _skill_target_names(probe.skill) if t in true_obj_map]
    check_names = req_targets if req_targets else [k for k in probe.pred_objects if k in true_obj_map]
    if not check_names:
        return False
    for tname in check_names:
        p_dict = probe.pred_objects.get(tname)
        if not isinstance(p_dict, Mapping):
            return False
        pos = p_dict.get("pos_cm")
        has_pos = (
            isinstance(pos, list | tuple)
            and len(pos) == 3
            and all(isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(float(v)) for v in pos)
        )
        has_state = any(k in p_dict and p_dict[k] is not None for k in ("held_by", "zone", "stabilized_by"))
        if not (has_pos and has_state):
            return False
    return True


def _score_single_sim_probe(probe: SimProbe, true_res: Mapping[str, Any]) -> tuple[float, bool]:
    if bool(true_res.get("invalid_ancestry")):
        return 0.0, True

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
        if t_obj is None or not isinstance(pred_fields, Mapping) or not pred_fields:
            sub_scores.append(0.0)
            continue
        field_hits: list[float] = []
        if "zone" in pred_fields:
            field_hits.append(1.0 if pred_fields["zone"] == t_obj.zone else 0.0)
        if "held_by" in pred_fields:
            field_hits.append(1.0 if str(pred_fields["held_by"]) == t_obj.held_by else 0.0)
        if "stabilized_by" in pred_fields:
            field_hits.append(1.0 if str(pred_fields["stabilized_by"]) == t_obj.stabilized_by else 0.0)
        if (
            "pos_cm" in pred_fields
            and isinstance(pred_fields["pos_cm"], list | tuple)
            and len(pred_fields["pos_cm"]) == 3
            and t_obj.pos_cm is not None
        ):
            try:
                dist = math.sqrt(sum((float(a) - b) ** 2 for a, b in zip(pred_fields["pos_cm"], t_obj.pos_cm)))
                if math.isfinite(dist):
                    field_hits.append(1.0 if dist <= 2.5 else max(0.0, 1.0 - (dist - 2.5) / 8.0))
                else:
                    field_hits.append(0.0)
            except (TypeError, ValueError):
                field_hits.append(0.0)
        if field_hits:
            sub_scores.append(sum(field_hits) / len(field_hits))
        else:
            sub_scores.append(0.0)

    true_arms_cm = true_res.get("true_arms_cm") or {}
    for arm_k, p_cm in probe.pred_arms_cm.items():
        t_cm = true_arms_cm.get(arm_k)
        if isinstance(t_cm, list | tuple) and len(t_cm) == 3:
            try:
                dist = math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(p_cm, t_cm)))
                sub_scores.append(1.0 if dist <= 3.5 else max(0.0, 1.0 - (dist - 3.5) / 10.0))
            except (TypeError, ValueError):
                sub_scores.append(0.0)

    raw = sum(sub_scores) / len(sub_scores)
    if probe.verdict == "commit":
        if probe.pred_outcome != "progressed" or probe.pred_failure is not None or true_outcome != "progressed":
            return 0.0, True
        target_grounded = _has_grounded_target_fields(probe, true_obj_map)
        if not target_grounded:
            return 0.0, False
        arm_grounded = bool(probe.pred_arms_cm)
        grounding = 0.85 + (0.15 if arm_grounded else 0.0)
        return raw * grounding, False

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
    any_col = bool(exec_info.get("any_collision"))
    if exec_info.get("execution_error") is not None or any_col:
        err_str = str(exec_info.get("execution_error") or "ARM_ARM_COLLISION")
        return {
            "reward": -0.20,
            "tier": "controller_execution_error",
            "parse_error": None,
            "carriage_in_bounds": True,
            "execution_error": err_str,
            "r_world": 0.0,
            "r_task": 0.0,
            "r_bridge": 0.0,
            "hallucinated_steps": 0,
            "task_success": False,
            "final_progress": 0.0,
            "any_collision": any_col,
            "reward_style": reward_style,
        }

    exec_ok = bool(exec_info["task_success"])
    exec_prog = max(0.0, min(1.0, float(exec_info["final_progress"])))
    approach_prog = max(0.0, min(1.0, float((exec_info.get("extra") or {}).get("approach_progress", 0.0))))
    efficiency = _task_agnostic_efficiency(len(batch.steps))

    if reward_style == "outcome_only" or (reward_style == "auto" and not probes):
        direct_base = (1.0 * efficiency) if exec_ok else min(0.45, 0.45 * exec_prog + 0.08 * approach_prog * (1.0 - exec_prog))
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
            "any_collision": False,
            "reward_style": "outcome_only",
        }

    probe_results = sim_out.get("probe_results") or []
    has_motion = any(c.kind != "wait" for st in batch.steps for cmds in st.values() for c in cmds)
    submitted_commit = any(probe.verdict == "commit" for probe in probes or ())
    if not probes or not probe_results:
        return _finalize_success_first_reward(
            exec_ok=exec_ok,
            exec_prog=exec_prog,
            approach_prog=approach_prog,
            efficiency=efficiency,
            has_motion=has_motion,
            mean_world_score=0.0,
            has_valid_commits=False,
            submitted_commit=submitted_commit,
            plan_goal_ok=False,
            plan_prog=0.0,
            correspondence=0.0,
            hallucinated=0,
            extra_meta={"reward_style": "world_and_outcome"},
        )

    p_scores: list[float] = []
    hallucinated = 0
    seen_keys: set[str] = set()
    valid_commits: list[SimProbe] = []
    for idx, (sp, t_res) in enumerate(zip(probes, probe_results)):
        if idx >= _MAX_EVAL_PROBES:
            p_scores.append(0.0)
            continue
        dedup_key = json.dumps(
            {"v": sp.verdict, "f": sp.from_step, "sk": sp.skill.to_dict()},
            sort_keys=True,
        )
        if dedup_key in seen_keys:
            p_scores.append(0.0)
            continue
        seen_keys.add(dedup_key)
        sc, hal = _score_single_sim_probe(sp, t_res)
        p_scores.append(sc)
        if hal:
            hallucinated += 1
        elif (
            sc > 0.0
            and sp.verdict == "commit"
            and sp.pred_outcome == "progressed"
            and sp.pred_failure is None
            and str(t_res.get("true_outcome")) == "progressed"
            and not bool(t_res.get("invalid_ancestry"))
        ):
            valid_commits.append(sp)

    mean_probe_score = sum(p_scores) / len(p_scores) if p_scores else 0.0
    committed_skills = [sp.skill for sp in valid_commits]
    correspondence = _score_execution_correspondence(committed_skills, batch, init_arms, exec_info)
    probe_chain_ok = bool(sim_out.get("probe_chain_goal_ok", False))
    probe_chain_prog = float(sim_out.get("probe_chain_progress", 0.0))

    return _finalize_success_first_reward(
        exec_ok=exec_ok,
        exec_prog=exec_prog,
        approach_prog=approach_prog,
        efficiency=efficiency,
        has_motion=has_motion,
        mean_world_score=mean_probe_score,
        has_valid_commits=bool(valid_commits),
        submitted_commit=submitted_commit,
        plan_goal_ok=probe_chain_ok,
        plan_prog=probe_chain_prog,
        correspondence=correspondence,
        hallucinated=hallucinated,
        extra_meta={"reward_style": "world_and_outcome"},
    )


def _format_error_result(raw_response: str, exc: Exception) -> dict[str, Any]:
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

    strict_probes = reward_style != "outcome_only"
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
                if strict_probes and "<sim>" in parsed.reasoning:
                    from wmllm.api.causal import extract_sim_probes

                    extract_sim_probes(parsed.reasoning, strict=True)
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
            if strict_probes and "<sim>" in parsed.reasoning:
                from wmllm.api.causal import extract_sim_probes

                extract_sim_probes(parsed.reasoning, strict=True)
    except (ParseError, ValueError, TypeError) as exc:
        return _format_error_result(raw_response, exc)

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
    """Score a GRPO completion group on `(I_0, G)` concurrently across the warm worker pool."""
    pool_n = min(len(responses), _default_pool_size())
    if pool_n > 1:
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_n) as ex:
            futures = [
                ex.submit(
                    score_causal_trace,
                    task_or_row,
                    r,
                    position_unit=position_unit,
                    reward_style=reward_style,
                    require_reasoning=require_reasoning,
                    think_mode=think_mode,
                )
                for r in responses
            ]
            items = [f.result() for f in futures]
    else:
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
