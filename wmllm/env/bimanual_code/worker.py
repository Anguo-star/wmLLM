"""Isolated stdio JSON-RPC worker for `wmllm/env/bimanual_code/` (runs in `fineart-mujoco-py310`).

Supports both:
1. Standard `EnvBackend` closed-loop execution (`reset`, `step`, `privileged_state`, `snapshot`, `restore`)
   accepting either `ee_delta_mm_deg_v3` `ActionBatch` or grounded `BimanualSkill` payloads;
2. Fast batch causal-trace physical verification (`eval_trace`) for `wmllm/reward/causal_trace.py`
   (0 camera rendering, < 5 ms per multi-step rollout!).
"""

from __future__ import annotations

import sys
from copy import deepcopy
from pathlib import Path
from typing import Any

_WM_ROOT = Path(__file__).resolve().parents[3]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.api.causal import (
    BimanualSkill,
    CausalTrace,
    SimProbe,
    compile_skill_chain_to_ee_delta_payload,
    extract_sim_probes,
)
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    CameraFrame,
    Observation,
    StepOutcome,
    TaskSpec,
)
from wmllm.env.rpc.client import deserialize_action
from wmllm.env.rpc.server import StdioJsonRpcServer, isolate_stdout_for_rpc
from wmllm.reward.causal_trace import compute_response_scores

from .engine import CAMERA_ORDER, HeadlessTrossenEngine
from .judges import DRAWER_TERMINAL_V1, DrawerJudgeState
from .scenarios import (
    ScenarioInstance,
    build_recovery_skills_from_world_state,
    build_scenario_instance,
    evaluate_scenario_goal,
    get_scenario_adapter,
)


class BimanualCodeWorkerBackend:
    """In-worker backend wrapping `HeadlessTrossenEngine` inside `fineart-mujoco-py310`."""

    name = "bimanual_code"

    def __init__(self) -> None:
        self._engine: HeadlessTrossenEngine | None = None
        self._instance: ScenarioInstance | None = None
        self._seed: int = 0
        self._render_steps: bool = False
        self._causal_trace_eval: bool = False
        self._reward_style: str = "auto"
        self._init_q14: list[float] | None = None
        self._init_arms_0: dict[str, Any] | None = None
        self._controller_mode: str = "pose_6dof"
        self._track_orientation: bool = True
        self._table_z_m: float = 0.0
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._judge: DrawerJudgeState | None = None
        self._snap_seq: int = 0
        self._last_info: dict[str, Any] = {}

    def reset(self, task: TaskSpec) -> Observation:
        self.close()
        kw = dict(task.init_kwargs or {})
        if task.env_name == "fineart_replay" or "q14_start" in kw:
            raise ValueError("Recorded scenes require create_env('fineart_replay')")
        scenario_name = str(kw.get("scenario_name") or kw.get("task_name") or "handover_reorient")
        judge = kw.get("judge_ref")
        if judge is not None:
            if judge != DRAWER_TERMINAL_V1.ref or scenario_name != "hold_and_pull" or kw.get("causal_trace_eval"):
                raise ValueError("Unsupported judge or scenario")
            if type(task.seed) is not int or type(kw.get("seed")) is not int or task.seed != kw["seed"]:
                raise ValueError("TaskSpec.seed must match init_kwargs.seed")
        self._seed = int(kw.get("seed", task.seed))
        render_init = bool(kw.get("render_init", True))
        self._render_steps = bool(kw.get("render_steps", False))
        self._causal_trace_eval = bool(kw.get("causal_trace_eval", False))
        default_rs = "world_and_outcome" if self._causal_trace_eval else "auto"
        self._reward_style = str(kw.get("reward_style", default_rs))
        width = int(kw.get("render_width", 640))
        height = int(kw.get("render_height", 360))
        table_z_m = float(kw.get("table_z_m", 0.0))
        ctrl_mode = str(kw.get("controller_mode") or ("xyz_nullspace" if kw.get("track_orientation") is False else "pose_6dof"))

        self._instance = build_scenario_instance(scenario_name, seed=self._seed)
        if task.metadata.get("split") and (
            task.seed != self._seed or task.instruction != self._instance.instruction
        ):
            raise ValueError("Task goal or seed disagrees with the bimanual scene")
        self._engine = HeadlessTrossenEngine(
            list(self._instance.objects),
            table_rgba=self._instance.table_rgba,
            table_z_m=table_z_m,
            render_width=width,
            render_height=height,
            controller_mode=ctrl_mode,
        )
        raw_q14 = kw.get("observation_state_14d")
        raw_arms_0 = kw.get("arms_0") or kw.get("initial_arms")
        self._init_q14 = None
        self._init_arms_0 = None
        self._controller_mode = ctrl_mode
        self._track_orientation = ctrl_mode == "pose_6dof"
        self._table_z_m = table_z_m
        if isinstance(raw_q14, list | tuple) and len(raw_q14) == 14:
            self._init_q14 = [float(v) for v in raw_q14]
            self._controller_mode = "pose_6dof"
            self._track_orientation = True
            self._engine.set_joint_state_14d(self._init_q14)
        elif (
            isinstance(raw_arms_0, dict)
            and {"left", "right"} <= set(raw_arms_0)
            and bool(kw.get("sync_arms_0") or kw.get("track_orientation") or kw.get("visual_domain") == "real")
        ):
            track_ori = bool(kw.get("track_orientation", True))
            self._init_arms_0 = dict(raw_arms_0)
            self._controller_mode = "pose_6dof" if track_ori else "xyz_nullspace"
            self._track_orientation = track_ori
            self._engine.set_arm_states(raw_arms_0, track_orientation=track_ori)
        if judge is not None:
            self._judge = DrawerJudgeState(self._engine.cabinet_xy_m(), judge)
        ok, prog, extra = evaluate_scenario_goal(self._engine, self._instance)
        self._last_info = {
            "task_success": ok,
            "stage_progress": prog,
            "scenario_name": scenario_name,
            "world_state": self._engine.build_world_state().to_dict(),
            **extra,
        }
        # Zero-rendering fast path when pre-saved t=0 frames are already provided on disk!
        saved_images = kw.get("images")
        if (
            isinstance(saved_images, list)
            and len(saved_images) == len(CAMERA_ORDER)
            and all(Path(p).is_file() for p in saved_images)
        ):
            frames = tuple(
                CameraFrame(camera=cam, path=str(Path(p).resolve()))
                for cam, p in zip(CAMERA_ORDER, saved_images)
            )
            return Observation(
                step_index=0,
                frames=frames,
                arms=self._engine.arm_states(),
                control=None,
            )
        return self._engine.observation(render=render_init)

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        if self._engine is None or self._instance is None:
            raise RuntimeError("Call reset() before step()")

        if self._judge and self._judge.finalized:
            raise RuntimeError("Episode already finalized")
        skill_dict = None
        if isinstance(action, ActionChunk) and isinstance(action.metadata.get("skill"), dict):
            skill_dict = action.metadata["skill"]

        feedback: str | None = None
        exec_err: str | None = None
        executed_steps = 0
        causal_eval: dict[str, Any] | None = None

        batch = action.batch if isinstance(action, ActionChunk) else action
        sim_out: dict[str, Any] | None = None
        if not self._judge and batch is not None and (self._causal_trace_eval or "<sim>" in batch.reasoning or batch.reasoning.strip().startswith("{")):
            probes_list: list[dict[str, Any]] = []
            trace_dict: dict[str, Any] | None = None
            cleaned_r = batch.reasoning.strip()
            if self._reward_style != "outcome_only":
                if "<sim>" in cleaned_r:
                    probes_list = [p.to_dict() for p in extract_sim_probes(cleaned_r, strict=False)]
                elif cleaned_r.startswith(("{", "```")):
                    try:
                        trace_dict = CausalTrace.from_json(cleaned_r).to_dict()
                    except Exception:  # noqa: BLE001 - tolerate invalid optional model traces
                        trace_dict = None
            act_dict = batch.to_dict()
            act_dict["__kind__"] = "ActionBatch"
            act_dict["raw_text"] = batch.raw_text
            sim_out = self._eval_response_impl(
                scenario_name=self._instance.scenario_name,
                seed=self._seed,
                action=act_dict,
                probes=probes_list,
                trace=trace_dict,
                arms_0=self._init_arms_0,
                observation_state_14d=self._init_q14,
                track_orientation=self._track_orientation,
                table_z_m=self._table_z_m,
                controller_mode=self._controller_mode,
                include_final_snap=self._causal_trace_eval,
            )
            final_exec_snap = sim_out.pop("_final_exec_snap", None)
            causal_eval = compute_response_scores(
                batch=batch,
                sim_out=sim_out,
                probes=tuple(SimProbe.from_dict(p) for p in probes_list),
                trace=None if trace_dict is None else CausalTrace.from_dict(trace_dict),
                reward_style=self._reward_style,
            )

        if self._causal_trace_eval and causal_eval is not None and batch is not None:
            # Reuse the evaluated final snapshot directly instead of re-running 140xN MuJoCo steps a second time!
            if not bool(causal_eval.get("carriage_in_bounds", True)):
                executed_steps = 0
                exec_err = "Gripper carriage out of [0, 44] mm bounds"
                feedback = f"[CONTROLLER_ERROR] {exec_err}"
            else:
                exec_block = (sim_out or {}).get("exec") or {}
                executed_steps = int(exec_block.get("executed_steps", 0))
                exec_err = exec_block.get("execution_error")
                if final_exec_snap is not None:
                    self._engine.restore(final_exec_snap)
                else:
                    executed_steps, exec_err = self._engine.execute_ee_delta_batch(batch)
                if exec_err:
                    feedback = f"[CONTROLLER_ERROR] {exec_err}"
            ok = bool(causal_eval["task_success"])
            prog = float(causal_eval["final_progress"])
            self._last_info = {
                "task_success": ok,
                "stage_progress": prog,
                "scenario_name": self._instance.scenario_name,
                "world_state": self._engine.build_world_state().to_dict(),
                "causal_eval": causal_eval,
            }
            return StepOutcome(
                observation=self._engine.observation(render=self._render_steps),
                executed_steps=executed_steps,
                terminated=True,
                truncated=False,
                success=ok,
                execution_error=exec_err,
                feedback=feedback,
                info=dict(self._last_info),
            )

        if skill_dict is not None:
            sk = BimanualSkill.from_dict(skill_dict)
            res = self._engine.execute_skill(sk)
            executed_steps = 1
            if res.failure_code:
                feedback = f"[{res.failure_code}] {res.failure_detail or res.outcome_category}"
        else:
            if batch is None:
                raise ValueError("BimanualCodeWorkerBackend expects an ActionBatch or skill ActionChunk")
            executed_steps, exec_err = self._engine.execute_ee_delta_batch(batch)
            if exec_err:
                feedback = f"[CONTROLLER_ERROR] {exec_err}"

        ok, prog, extra = evaluate_scenario_goal(self._engine, self._instance)
        if exec_err is not None:
            ok = False
            prog = 0.0
        ws = self._engine.build_world_state()
        self._last_info = {
            "task_success": ok,
            "stage_progress": prog,
            "scenario_name": self._instance.scenario_name,
            "world_state": ws.to_dict(),
            **extra,
        }
        if causal_eval is not None:
            self._last_info["causal_eval"] = causal_eval
        return StepOutcome(
            observation=self._engine.observation(render=self._render_steps),
            executed_steps=executed_steps,
            terminated=ok and self._judge is None,
            truncated=False,
            success=ok and self._judge is None,
            execution_error=exec_err,
            feedback=feedback,
            info=dict(self._last_info),
        )

    def privileged_state(self) -> dict[str, Any]:
        if self._judge is not None:
            data = self._engine.data
            return dict(
                self._last_info,
                time=float(data.time),
                origin_xy_m=self._judge.origin_xy_m,
                qpos=data.qpos.tolist(),
                qvel=data.qvel.tolist(),
                ctrl=data.ctrl.tolist(),
                task_success=self._judge.task_success,
            )
        return dict(self._last_info)

    def rpc_finalize(self) -> dict[str, Any]:
        if self._judge is None or self._engine is None:
            raise RuntimeError("No terminal judge configured")
        result = self._judge.finalize(self._engine)
        result["time_s"] = float(self._engine.data.time)
        self._last_info["world_state"] = self._engine.build_world_state().to_dict()
        return result

    def rpc_physical_state_summary(self) -> dict[str, Any]:
        from wmllm.api.forks import TROSSEN_PROFILE

        if self._engine is None or self._instance is None or self._judge is not None:
            raise RuntimeError("Expected an ordinary Trossen scenario")
        return {
            "state_hash_profile": TROSSEN_PROFILE,
            "state_hash": self._engine.state_hash(),
            "task_success": bool(evaluate_scenario_goal(self._engine, self._instance)[0]),
        }

    def rpc_snapshot(self, **_kwargs: Any) -> dict[str, Any]:
        if self._engine is None:
            raise RuntimeError("Engine not initialized")
        self._snap_seq += 1
        sid = f"mj_snap_{self._snap_seq}"
        self._snapshots[sid] = {"engine": self._engine.snapshot(), "judge": deepcopy(self._judge)}
        return {"snapshot_id": sid}

    def rpc_restore(self, *, snapshot_id: str, **_kwargs: Any) -> dict[str, Any]:
        if self._engine is None or self._instance is None:
            raise RuntimeError("Engine not initialized")
        sid = str(snapshot_id)
        snap = self._snapshots.pop(sid)
        self._engine.restore(snap["engine"])
        self._judge = snap["judge"]
        ok, prog, extra = evaluate_scenario_goal(self._engine, self._instance)
        self._last_info = {
            "task_success": ok,
            "stage_progress": prog,
            "scenario_name": self._instance.scenario_name,
            "world_state": self._engine.build_world_state().to_dict(),
            **extra,
        }
        return {"restored": True, "privileged_state": self.privileged_state()}

    @staticmethod
    def _apply_initial_arm_override(
        eng: HeadlessTrossenEngine,
        *,
        observation_state_14d: list[float] | None,
        arms_0: dict[str, Any] | None,
        track_orientation: bool,
    ) -> None:
        if isinstance(observation_state_14d, list) and len(observation_state_14d) == 14:
            eng.set_joint_state_14d(observation_state_14d)
        elif isinstance(arms_0, dict) and {"left", "right"} <= set(arms_0):
            eng.set_arm_states(arms_0, track_orientation=bool(track_orientation))

    def rpc_eval_trace(
        self,
        *,
        scenario_name: str,
        trace: dict[str, Any],
        seed: int = 0,
        arms_0: dict[str, Any] | None = None,
        observation_state_14d: list[float] | None = None,
        track_orientation: bool = True,
        table_z_m: float = 0.0,
        controller_mode: str = "pose_6dof",
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Headless multi-step physical rollout of a `CausalTrace` (0 camera rendering, < 5 ms)."""
        parsed_trace = CausalTrace.from_dict(trace)
        ctrl_mode = "xyz_nullspace" if (controller_mode == "xyz_nullspace" or track_orientation is False) else "pose_6dof"

        inst = build_scenario_instance(str(scenario_name), seed=int(seed))
        eng = HeadlessTrossenEngine(
            list(inst.objects),
            table_rgba=inst.table_rgba,
            table_z_m=float(table_z_m),
            controller_mode=ctrl_mode,
        )
        try:
            self._apply_initial_arm_override(
                eng,
                observation_state_14d=observation_state_14d,
                arms_0=arms_0,
                track_orientation=track_orientation,
            )
            true_s0 = eng.build_world_state().to_dict()
            init_arms = {k: v.to_dict() for k, v in eng.arm_states().items()}
            step_results: list[dict[str, Any]] = []
            any_collision = False
            for step_node in parsed_trace.plan:
                res = eng.execute_skill(step_node.skill)
                any_collision = any_collision or res.arm_arm_collision or res.object_collision
                step_results.append(
                    {
                        "true_state": res.world_state.to_dict(),
                        "true_outcome": res.outcome_category,
                        "failure_code": res.failure_code,
                        "failure_detail": res.failure_detail,
                        "collision": res.arm_arm_collision or res.object_collision,
                    }
                )
            task_ok, final_prog, extra = evaluate_scenario_goal(eng, inst)
            return {
                "true_state_0": true_s0,
                "initial_arms": init_arms,
                "steps": step_results,
                "task_success": task_ok,
                "final_progress": final_prog,
                "nominal_horizon": len(inst.nominal_skills),
                "any_collision": any_collision,
                "extra": extra,
            }
        finally:
            eng.close()

    def rpc_eval_response(
        self,
        *,
        scenario_name: str,
        action: dict[str, Any],
        seed: int = 0,
        probes: list[dict[str, Any]] | None = None,
        trace: dict[str, Any] | None = None,
        arms_0: dict[str, Any] | None = None,
        observation_state_14d: list[float] | None = None,
        track_orientation: bool = True,
        table_z_m: float = 0.0,
        controller_mode: str = "pose_6dof",
        **_kwargs: Any,
    ) -> dict[str, Any]:
        return self._eval_response_impl(
            scenario_name=scenario_name,
            action=action,
            seed=seed,
            probes=probes,
            trace=trace,
            arms_0=arms_0,
            observation_state_14d=observation_state_14d,
            track_orientation=track_orientation,
            table_z_m=table_z_m,
            controller_mode=controller_mode,
            include_final_snap=False,
        )

    def _eval_response_impl(
        self,
        *,
        scenario_name: str,
        action: dict[str, Any],
        seed: int = 0,
        probes: list[dict[str, Any]] | None = None,
        trace: dict[str, Any] | None = None,
        arms_0: dict[str, Any] | None = None,
        observation_state_14d: list[float] | None = None,
        track_orientation: bool = True,
        table_z_m: float = 0.0,
        controller_mode: str = "pose_6dof",
        include_final_snap: bool = False,
    ) -> dict[str, Any]:
        """Evaluate pure `ee_delta` physical execution AND optional `<sim>` probes / `CausalTrace` in < 15 ms."""
        inst = build_scenario_instance(str(scenario_name), seed=int(seed))
        parsed_action = deserialize_action(action)
        batch = parsed_action.batch if isinstance(parsed_action, ActionChunk) else parsed_action
        assert isinstance(batch, ActionBatch)
        ctrl_mode = "xyz_nullspace" if (controller_mode == "xyz_nullspace" or track_orientation is False) else "pose_6dof"

        # Single shared engine instance with snapshot/restore across `exec`, `probes`, and `trace` (3x less memory/compile overhead!)
        eng = HeadlessTrossenEngine(
            list(inst.objects),
            table_rgba=inst.table_rgba,
            table_z_m=float(table_z_m),
            controller_mode=ctrl_mode,
        )
        final_exec_snap: dict[str, Any] | None = None
        try:
            self._apply_initial_arm_override(
                eng,
                observation_state_14d=observation_state_14d,
                arms_0=arms_0,
                track_orientation=(ctrl_mode == "pose_6dof"),
            )
            base_snap = eng.snapshot()
            true_s0 = eng.build_world_state().to_dict()
            init_arms_obj = eng.arm_states()
            init_arms = {k: v.to_dict() for k, v in init_arms_obj.items()}

            # 1) Pure `ee_delta` physical execution rollout (0 privileged skills, probe-independent efficiency!)
            exec_n, exec_err = eng.execute_ee_delta_batch(batch)
            exec_ok, exec_prog, exec_extra = evaluate_scenario_goal(eng, inst)
            if exec_err is not None:
                exec_ok = False
                exec_prog = 0.0
            exec_collision = bool(exec_err and "COLLISION" in exec_err)
            exec_final_state = eng.build_world_state().to_dict()
            exec_step_arms_cm = list(eng.last_exec_trace.get("step_arms_cm") or [])
            exec_interacted_objs = list(eng.last_exec_trace.get("interacted_objects") or [])
            if include_final_snap:
                final_exec_snap = eng.snapshot()

            # 2) Optional tree-branching `<sim>` probe verification via strict snapshot ancestry!
            probe_results: list[dict[str, Any]] = []
            probe_chain_goal_ok = False
            probe_chain_progress = 0.0
            if probes:
                committed_snaps: dict[int, dict[str, Any]] = {0: base_snap}
                curr_idx = 0
                for raw_p in list(probes)[:12]:
                    sp = SimProbe.from_dict(raw_p)
                    if sp.from_step is not None and sp.from_step not in committed_snaps:
                        probe_results.append(
                            {
                                "invalid_ancestry": True,
                                "true_outcome": "invalid_ancestry",
                                "true_failure": "INVALID_FROM_STEP",
                                "true_state": true_s0,
                                "true_arms_cm": {},
                                "collision": False,
                            }
                        )
                        continue
                    src_idx = sp.from_step if sp.from_step is not None else curr_idx
                    eng.restore(committed_snaps[src_idx])
                    res = eng.execute_skill(sp.skill)
                    arms_after = eng.arm_states()
                    probe_results.append(
                        {
                            "invalid_ancestry": False,
                            "true_outcome": res.outcome_category,
                            "true_failure": res.failure_code,
                            "true_state": res.world_state.to_dict(),
                            "true_arms_cm": {
                                side: [round(v / 10.0, 1) for v in arms_after[side].position_mm]
                                for side in ("left", "right")
                            },
                            "collision": res.arm_arm_collision or res.object_collision,
                        }
                    )
                    if sp.verdict == "commit" and res.outcome_category == "progressed" and res.failure_code is None:
                        curr_idx = src_idx + 1
                        committed_snaps[curr_idx] = eng.snapshot()
                if curr_idx > 0 and curr_idx in committed_snaps:
                    eng.restore(committed_snaps[curr_idx])
                    probe_chain_goal_ok, probe_chain_progress, _ = evaluate_scenario_goal(eng, inst)

            # 3) Optional structured JSON `CausalTrace` rollout
            trace_out: dict[str, Any] | None = None
            if trace is not None:
                eng.restore(base_snap)
                parsed_trace = CausalTrace.from_dict(trace)
                step_results: list[dict[str, Any]] = []
                any_collision = False
                for step_node in parsed_trace.plan:
                    res = eng.execute_skill(step_node.skill)
                    any_collision = any_collision or res.arm_arm_collision or res.object_collision
                    step_results.append(
                        {
                            "true_state": res.world_state.to_dict(),
                            "true_outcome": res.outcome_category,
                            "failure_code": res.failure_code,
                            "failure_detail": res.failure_detail,
                            "collision": res.arm_arm_collision or res.object_collision,
                        }
                    )
                t_ok, t_prog, t_extra = evaluate_scenario_goal(eng, inst)
                trace_out = {
                    "true_state_0": true_s0,
                    "initial_arms": init_arms,
                    "steps": step_results,
                    "task_success": t_ok,
                    "final_progress": t_prog,
                    "nominal_horizon": len(inst.nominal_skills),
                    "any_collision": any_collision,
                    "extra": t_extra,
                }
        finally:
            eng.close()

        out_payload: dict[str, Any] = {
            "true_state_0": true_s0,
            "initial_arms": init_arms,
            "exec": {
                "executed_steps": exec_n,
                "execution_error": exec_err,
                "task_success": exec_ok,
                "final_progress": exec_prog,
                "nominal_ee_steps": None,
                "any_collision": exec_collision,
                "final_state": exec_final_state,
                "step_arms_cm": exec_step_arms_cm,
                "interacted_objects": exec_interacted_objs,
                "extra": exec_extra,
            },
            "probe_results": probe_results,
            "probe_chain_goal_ok": probe_chain_goal_ok,
            "probe_chain_progress": probe_chain_progress,
            "trace_out": trace_out,
        }
        if include_final_snap and final_exec_snap is not None:
            out_payload["_final_exec_snap"] = final_exec_snap
        return out_payload

    def rpc_inspect_scenario(
        self,
        *,
        scenario_name: str,
        seed: int = 0,
        render_init: bool = True,
        render_perturbation: bool = False,
        render_checkpoint: bool = False,
        render_outcomes: bool = False,
        render_width: int = 640,
        render_height: int = 360,
        continuation: dict[str, Any] | None = None,
        label_profile: str = "legacy",
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Return initial state, optional $t=0$ / checkpoint / perturbation 4-camera frames, nominal rollout, and counterfactuals."""
        inst = build_scenario_instance(str(scenario_name), seed=int(seed))
        eng = HeadlessTrossenEngine(
            list(inst.objects),
            table_rgba=inst.table_rgba,
            render_width=int(render_width),
            render_height=int(render_height),
        )

        def step_labels(skill, result):
            if label_profile == "legacy":
                return {}
            from wmllm.api.physical_facts import FACTS_VERSION

            if label_profile != FACTS_VERSION:
                raise ValueError(f"Unknown label_profile {label_profile!r}")
            stage = skill.kind
            if stage == "simultaneous" and skill.left and skill.right and skill.left.kind == skill.right.kind:
                stage = skill.left.kind
            adapter = get_scenario_adapter(inst.scenario_name)
            facts = eng.physical_facts(dict(adapter.bin_targets) if adapter else None)
            labels = facts.to_dict()
            if result.failure_code:
                labels["stage_goal_met"] = False
            elif stage == "grasp" and skill.arm and skill.target in facts.objects:
                labels["stage_goal_met"] = facts.objects[skill.target].held_by == skill.arm
            elif adapter and adapter.stage_goal_fn:
                labels["stage_goal_met"] = adapter.stage_goal_fn(stage, facts)
            # Leave unmeasured stages absent on adapters without a stage judge.
            return {"stage_id": stage, "physical_facts": labels}

        def outcome_frames() -> list[dict[str, str]]:
            if not render_outcomes:
                return []
            return [
                {"camera": frame.camera, "data_b64": frame.image_base64 or ""}
                for frame in eng.observation(render=True).frames
            ]

        try:
            init_obs = eng.observation(render=render_init)
            s0 = eng.build_world_state().to_dict()
            snap0 = eng.snapshot() if continuation is None else eng.canonical_snapshot()

            # 1) Nominal trajectory rollout (with optional sparse checkpoint & settled perturbation rendering!)
            nominal_trace: list[dict[str, Any]] = []
            checkpoint_payload: dict[str, Any] | None = None
            perturb_payload: dict[str, Any] | None = None
            n_nom = len(inst.nominal_skills)
            for idx, sk in enumerate(inst.nominal_skills):
                arms_before = {k: v.to_dict() for k, v in eng.arm_states().items()}
                if n_nom >= 2 and idx == n_nom - 1:
                    chk_obs = eng.observation(render=render_checkpoint)
                    checkpoint_payload = {
                        "step_idx": idx,
                        "state": eng.build_world_state().to_dict(),
                        "arms": {k: v.to_dict() for k, v in chk_obs.arms.items()},
                        "remaining_skill": sk.to_dict(),
                        "frames": [
                            {
                                "camera": f.camera,
                                "mime_type": f.mime_type,
                                "width": f.width,
                                "height": f.height,
                                "data_b64": f.image_base64 or "",
                            }
                            for f in chk_obs.frames
                        ],
                    }
                res = eng.execute_skill(sk)
                nom_arms_after = eng.arm_states()
                nominal_trace.append(
                    {
                        "skill": sk.to_dict(),
                        "arms_before": arms_before,
                        "arms_after_cm": {
                            s_k: [round(v / 10.0, 1) for v in nom_arms_after[s_k].position_mm]
                            for s_k in ("left", "right")
                        },
                        "after_state": res.world_state.to_dict(),
                        "outcome_category": res.outcome_category,
                        "failure_code": res.failure_code,
                        **step_labels(sk, res),
                    }
                )
                if idx == inst.perturbation_step_idx:
                    snap_mid = eng.snapshot()
                    eng.inject_object_perturbation_cm(inst.perturbation_obj, inst.perturbation_delta_cm)
                    p_obs = eng.observation(render=render_perturbation)
                    p_state = eng.build_world_state().to_dict()
                    p_arms_obj = p_obs.arms
                    rec_skills = build_recovery_skills_from_world_state(inst, p_state)
                    # Roll forward grounded skills from settled perturbed state to record exact probe ground truth & verify pure ee_delta!
                    snap_p_settled = eng.snapshot()
                    rec_trace: list[dict[str, Any]] = []
                    for r_sk in rec_skills:
                        r_arms_before = {k: v.to_dict() for k, v in eng.arm_states().items()}
                        r_res = eng.execute_skill(r_sk)
                        r_arms_after = eng.arm_states()
                        rec_trace.append(
                            {
                                "skill": r_sk.to_dict(),
                                "arms_before": r_arms_before,
                                "arms_after_cm": {
                                    s_k: [round(v / 10.0, 1) for v in r_arms_after[s_k].position_mm]
                                    for s_k in ("left", "right")
                                },
                                "after_state": r_res.world_state.to_dict(),
                                "outcome_category": r_res.outcome_category,
                                "failure_code": r_res.failure_code,
                            }
                        )
                    rec_skill_ok, _, _ = evaluate_scenario_goal(eng, inst)

                    # Hard physical pure-ee_delta replay verification from the exact settled perturbed snapshot (6-DoF orientation-aware)!
                    eng.restore(snap_p_settled)
                    rec_ee_payload = compile_skill_chain_to_ee_delta_payload(
                        rec_skills,
                        p_arms_obj,
                        position_unit="cm",
                        orientation_fn=eng.make_6dof_orientation_fn(),
                    )
                    import json as _json

                    from wmllm.api.protocol import FineARTEeDeltaProtocol

                    rec_batch = FineARTEeDeltaProtocol(position_unit="cm").parse_response(
                        _json.dumps(rec_ee_payload, ensure_ascii=False)
                    )
                    rec_exec_n, rec_exec_err = eng.execute_ee_delta_batch(rec_batch)
                    rec_ee_ok, rec_ee_prog, _ = evaluate_scenario_goal(eng, inst)

                    perturb_payload = {
                        "after_step_idx": idx,
                        "perturbed_object": inst.perturbation_obj,
                        "delta_cm": list(inst.perturbation_delta_cm),
                        "actual_state": p_state,
                        "arms": {k: v.to_dict() for k, v in p_arms_obj.items()},
                        "recovery_steps": rec_trace,
                        "recovery_skill_success": rec_skill_ok,
                        "recovery_ee_delta_payload": rec_ee_payload,
                        "recovery_ee_delta_verified": bool(rec_ee_ok and rec_exec_err is None),
                        "recovery_ee_delta_error": rec_exec_err,
                        "recovery_ee_delta_executed_steps": rec_exec_n,
                        "recovery_ee_delta_progress": rec_ee_prog,
                        "frames": [
                            {
                                "camera": f.camera,
                                "mime_type": f.mime_type,
                                "width": f.width,
                                "height": f.height,
                                "data_b64": f.image_base64 or "",
                            }
                            for f in p_obs.frames
                        ],
                    }
                    eng.restore(snap_mid)

            nom_ok, nom_prog, _ = evaluate_scenario_goal(eng, inst)

            # Also verify nominal & checkpoint pure-ee_delta physical execution from their exact starting snapshots!
            import json as _json

            from wmllm.api.protocol import FineARTEeDeltaProtocol

            proto_cm = FineARTEeDeltaProtocol(position_unit="cm")
            eng.restore(snap0)
            nom_ee_payload = compile_skill_chain_to_ee_delta_payload(
                inst.nominal_skills,
                init_obs.arms,
                position_unit="cm",
                orientation_fn=eng.make_6dof_orientation_fn(),
            )
            nom_batch = proto_cm.parse_response(_json.dumps(nom_ee_payload, ensure_ascii=False))
            nom_ee_start_hash = eng.state_hash()
            nom_exec_n, nom_exec_err = eng.execute_ee_delta_batch(nom_batch)
            nom_ee_end_hash = eng.state_hash()
            nom_ee_ok, nom_ee_prog, _ = evaluate_scenario_goal(eng, inst)
            if nom_exec_err is not None:
                nom_ee_ok = False
                nom_ee_prog = 0.0
            nom_ee_after_state = eng.build_world_state().to_dict()
            nom_ee_frames = outcome_frames()

            if checkpoint_payload is not None:
                eng.restore(snap0)
                for sk in inst.nominal_skills[:-1]:
                    eng.execute_skill(sk)
                chk_arms_live = eng.arm_states()
                chk_ee_payload = compile_skill_chain_to_ee_delta_payload(
                    (inst.nominal_skills[-1],),
                    chk_arms_live,
                    position_unit="cm",
                    orientation_fn=eng.make_6dof_orientation_fn(),
                )
                chk_batch = proto_cm.parse_response(_json.dumps(chk_ee_payload, ensure_ascii=False))
                chk_exec_n, chk_exec_err = eng.execute_ee_delta_batch(chk_batch)
                chk_ee_ok, chk_ee_prog, _ = evaluate_scenario_goal(eng, inst)
                checkpoint_payload["ee_delta_payload"] = chk_ee_payload
                checkpoint_payload["ee_delta_verified"] = bool(chk_ee_ok and chk_exec_err is None)
                checkpoint_payload["ee_delta_error"] = chk_exec_err
                checkpoint_payload["ee_delta_executed_steps"] = chk_exec_n
                checkpoint_payload["ee_delta_progress"] = chk_ee_prog

            # 2) Counterfactual branches from s0 (both skill rollout AND compiled 6-DoF pure ee_delta verification!)
            cf_results: list[dict[str, Any]] = []
            for cf in inst.counterfactual_branches:
                eng.restore(snap0)
                cf_steps = []
                first_failure_code: str | None = None
                for sk in cf.skills:
                    r_cf = eng.execute_skill(sk)
                    if first_failure_code is None and r_cf.failure_code is not None:
                        first_failure_code = str(r_cf.failure_code)
                    cf_steps.append(
                        {
                            "skill": sk.to_dict(),
                            "after_state": r_cf.world_state.to_dict(),
                            "outcome_category": r_cf.outcome_category,
                            "failure_code": r_cf.failure_code,
                            "failure_detail": r_cf.failure_detail,
                            **step_labels(sk, r_cf),
                        }
                    )
                cf_ok, cf_prog, _ = evaluate_scenario_goal(eng, inst)

                eng.restore(snap0)
                cf_ee_payload = compile_skill_chain_to_ee_delta_payload(
                    cf.skills,
                    init_obs.arms,
                    position_unit="cm",
                    orientation_fn=eng.make_6dof_orientation_fn(),
                )
                cf_batch = proto_cm.parse_response(_json.dumps(cf_ee_payload, ensure_ascii=False))
                cf_ee_start_hash = eng.state_hash()
                if cf_ee_start_hash != nom_ee_start_hash:
                    raise RuntimeError("EE counterfactual start_state_mismatch")
                cf_ee_steps, cf_ee_err = eng.execute_ee_delta_batch(cf_batch)
                cf_ee_end_hash = eng.state_hash()
                cf_ee_ok, cf_ee_prog, _ = evaluate_scenario_goal(eng, inst)
                if cf_ee_err is not None:
                    cf_ee_ok = False
                    cf_ee_prog = 0.0
                cf_ee_after_state = eng.build_world_state().to_dict()
                cf_results.append(
                    {
                        "branch_id": cf.branch_id,
                        "category": cf.category,
                        "expected_failure_code": cf.expected_failure_code,
                        "first_failure_code": first_failure_code,
                        "intended_failure_matched": (first_failure_code == cf.expected_failure_code),
                        "steps": cf_steps,
                        "task_success": cf_ok,
                        "final_progress": cf_prog,
                        "ee_delta_payload": cf_ee_payload,
                        "ee_delta_executed_steps": cf_ee_steps,
                        "ee_delta_task_success": cf_ee_ok,
                        "ee_delta_progress": cf_ee_prog,
                        "ee_delta_error": cf_ee_err,
                        "ee_delta_after_state": cf_ee_after_state,
                        "start_state_hash": cf_ee_start_hash,
                        "end_state_hash": cf_ee_end_hash,
                        "ee_delta_frames_after": outcome_frames(),
                    }
                )

            extra = {}
            if continuation is not None:
                from .continuation import run_continuations

                extra["continuation"] = run_continuations(eng, inst, snap0, continuation)
            return {
                **extra,
                "scenario_name": inst.scenario_name,
                "seed": inst.seed,
                "instruction": inst.instruction,
                "state_0": s0,
                "arms_0": {k: v.to_dict() for k, v in init_obs.arms.items()},
                "frames_0": [
                    {
                        "camera": f.camera,
                        "mime_type": f.mime_type,
                        "width": f.width,
                        "height": f.height,
                        "data_b64": f.image_base64 or "",
                    }
                    for f in init_obs.frames
                ],
                "nominal": {
                    "steps": nominal_trace,
                    "task_success": nom_ok,
                    "final_progress": nom_prog,
                    "ee_delta_payload": nom_ee_payload,
                    "ee_delta_verified": bool(nom_ee_ok and nom_exec_err is None),
                    "ee_delta_error": nom_exec_err,
                    "ee_delta_executed_steps": nom_exec_n,
                    "ee_delta_progress": nom_ee_prog,
                    "ee_delta_after_state": nom_ee_after_state,
                    "start_state_hash": nom_ee_start_hash,
                    "end_state_hash": nom_ee_end_hash,
                    "ee_delta_frames_after": nom_ee_frames,
                },
                "checkpoint": checkpoint_payload,
                "counterfactuals": cf_results,
                "perturbation": perturb_payload,
            }
        finally:
            eng.close()

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        self._judge = None
        self._snapshots.clear()


def main() -> int:
    rpc_out = isolate_stdout_for_rpc()
    server = StdioJsonRpcServer(BimanualCodeWorkerBackend, out_stream=rpc_out)
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
