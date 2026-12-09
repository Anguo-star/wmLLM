"""Isolated stdio JSON-RPC worker for `wmllm/env/bimanual_code/` (runs in `fineart-mujoco-py310`).

Supports both:
1. Standard `EnvBackend` closed-loop execution (`reset`, `step`, `privileged_state`, `snapshot`, `restore`)
   accepting either `ee_delta_mm_deg_v3` `ActionBatch` or grounded `BimanualSkill` payloads;
2. Fast batch causal-trace physical verification (`eval_trace`) for `wmllm/reward/causal_trace.py`
   (0 camera rendering, < 5 ms per multi-step rollout!).
"""

from __future__ import annotations

import base64
import sys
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
from wmllm.api.types import ActionBatch, ActionChunk, CameraFrame, Observation, StepOutcome, TaskSpec
from wmllm.env.rpc.client import deserialize_action
from wmllm.env.rpc.server import StdioJsonRpcServer, isolate_stdout_for_rpc
from wmllm.reward.causal_trace import compute_response_scores

from .engine import CAMERA_ORDER, HeadlessTrossenEngine
from .scenarios import ScenarioInstance, build_scenario_instance, evaluate_scenario_goal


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
        self._snapshots: dict[str, dict[str, Any]] = {}
        self._snap_seq: int = 0
        self._last_info: dict[str, Any] = {}

    def reset(self, task: TaskSpec) -> Observation:
        self.close()
        kw = dict(task.init_kwargs or {})
        scenario_name = str(kw.get("scenario_name") or kw.get("task_name") or "handover_reorient")
        self._seed = int(kw.get("seed", task.seed))
        render_init = bool(kw.get("render_init", True))
        self._render_steps = bool(kw.get("render_steps", False))
        self._causal_trace_eval = bool(kw.get("causal_trace_eval", False))
        self._reward_style = str(kw.get("reward_style", "auto"))
        width = int(kw.get("render_width", 320))
        height = int(kw.get("render_height", 180))

        self._instance = build_scenario_instance(scenario_name, seed=self._seed)
        self._engine = HeadlessTrossenEngine(
            list(self._instance.objects),
            table_rgba=self._instance.table_rgba,
            render_width=width,
            render_height=height,
        )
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
                control={"source_fps": 30, "step_ticks": [2, 2, 2]},
            )
        return self._engine.observation(render=render_init)

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        if self._engine is None or self._instance is None:
            raise RuntimeError("Call reset() before step()")

        skill_dict = None
        if isinstance(action, ActionChunk) and isinstance(action.metadata.get("skill"), dict):
            skill_dict = action.metadata["skill"]

        feedback: str | None = None
        exec_err: str | None = None
        executed_steps = 0
        causal_eval: dict[str, Any] | None = None

        batch = action.batch if isinstance(action, ActionChunk) else action
        if batch is not None and (self._causal_trace_eval or "<sim>" in batch.reasoning or batch.reasoning.strip().startswith("{")):
            probes_list: list[dict[str, Any]] = []
            trace_dict: dict[str, Any] | None = None
            cleaned_r = batch.reasoning.strip()
            if "<sim>" in cleaned_r:
                probes_list = [p.to_dict() for p in extract_sim_probes(cleaned_r, strict=False)]
            elif cleaned_r.startswith("{") or cleaned_r.startswith("```"):
                try:
                    trace_dict = CausalTrace.from_json(cleaned_r).to_dict()
                except Exception:
                    trace_dict = None
            act_dict = batch.to_dict()
            act_dict["__kind__"] = "ActionBatch"
            act_dict["raw_text"] = batch.raw_text
            sim_out = self.rpc_eval_response(
                scenario_name=self._instance.scenario_name,
                seed=self._seed,
                action=act_dict,
                probes=probes_list,
                trace=trace_dict,
            )
            causal_eval = compute_response_scores(
                batch=batch,
                sim_out=sim_out,
                probes=tuple(SimProbe.from_dict(p) for p in probes_list),
                trace=None if trace_dict is None else CausalTrace.from_dict(trace_dict),
                reward_style=self._reward_style,
            )

        if self._causal_trace_eval and causal_eval is not None:
            executed_steps = len(batch.steps) if batch is not None else 1
            if not bool(causal_eval.get("carriage_in_bounds", True)):
                exec_err = "Gripper carriage out of [0, 44] mm bounds"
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
                observation=self._engine.observation(render=False),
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
            terminated=ok,
            truncated=False,
            success=ok,
            execution_error=exec_err,
            feedback=feedback,
            info=dict(self._last_info),
        )

    def privileged_state(self) -> dict[str, Any]:
        return dict(self._last_info)

    def rpc_snapshot(self, **_kwargs: Any) -> dict[str, Any]:
        if self._engine is None:
            raise RuntimeError("Engine not initialized")
        self._snap_seq += 1
        sid = f"mj_snap_{self._snap_seq}"
        self._snapshots[sid] = self._engine.snapshot()
        return {"snapshot_id": sid}

    def rpc_restore(self, *, snapshot_id: str, **_kwargs: Any) -> dict[str, Any]:
        if self._engine is None or self._instance is None:
            raise RuntimeError("Engine not initialized")
        sid = str(snapshot_id)
        snap = self._snapshots.pop(sid)
        self._engine.restore(snap)
        ok, prog, extra = evaluate_scenario_goal(self._engine, self._instance)
        self._last_info = {
            "task_success": ok,
            "stage_progress": prog,
            "scenario_name": self._instance.scenario_name,
            "world_state": self._engine.build_world_state().to_dict(),
            **extra,
        }
        return {"restored": True, "privileged_state": dict(self._last_info)}

    def rpc_eval_trace(
        self,
        *,
        scenario_name: str,
        trace: dict[str, Any],
        seed: int = 0,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Headless multi-step physical rollout of a `CausalTrace` (0 camera rendering, < 5 ms)."""
        parsed_trace = CausalTrace.from_dict(trace)

        inst = build_scenario_instance(str(scenario_name), seed=int(seed))
        eng = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba)
        try:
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
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Evaluate pure `ee_delta` physical execution AND optional `<sim>` probes / `CausalTrace` in < 15 ms."""
        inst = build_scenario_instance(str(scenario_name), seed=int(seed))
        parsed_action = deserialize_action(action)
        batch = parsed_action.batch if isinstance(parsed_action, ActionChunk) else parsed_action
        assert isinstance(batch, ActionBatch)

        # 1) Pure `ee_delta` physical execution rollout (0 privileged skills!)
        eng_exec = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba)
        try:
            true_s0 = eng_exec.build_world_state().to_dict()
            init_arms_obj = eng_exec.arm_states()
            init_arms = {k: v.to_dict() for k, v in init_arms_obj.items()}
            nom_payload = compile_skill_chain_to_ee_delta_payload(inst.nominal_skills, init_arms_obj, position_unit="cm")
            nom_ee_steps = len(nom_payload["steps"])
            exec_n, exec_err = eng_exec.execute_ee_delta_batch(batch)
            exec_ok, exec_prog, exec_extra = evaluate_scenario_goal(eng_exec, inst)
            exec_collision = bool(exec_err and "COLLISION" in exec_err)
            exec_final_state = eng_exec.build_world_state().to_dict()
        finally:
            eng_exec.close()

        # 2) Optional tree-branching `<sim>` probe verification via snapshot/restore
        probe_results: list[dict[str, Any]] = []
        if probes:
            eng_p = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba)
            try:
                committed_snaps: dict[int, dict[str, Any]] = {0: eng_p.snapshot()}
                curr_idx = 0
                for raw_p in probes:
                    sp = SimProbe.from_dict(raw_p)
                    src_idx = sp.from_step if (sp.from_step is not None and sp.from_step in committed_snaps) else curr_idx
                    eng_p.restore(committed_snaps[src_idx])
                    res = eng_p.execute_skill(sp.skill)
                    arms_after = eng_p.arm_states()
                    probe_results.append(
                        {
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
                    if sp.verdict == "commit":
                        curr_idx = src_idx + 1
                        committed_snaps[curr_idx] = eng_p.snapshot()
            finally:
                eng_p.close()

        # 3) Optional structured JSON `CausalTrace` rollout
        trace_out: dict[str, Any] | None = None
        if trace is not None:
            trace_out = self.rpc_eval_trace(scenario_name=scenario_name, trace=trace, seed=seed)

        return {
            "true_state_0": true_s0,
            "initial_arms": init_arms,
            "exec": {
                "executed_steps": exec_n,
                "execution_error": exec_err,
                "task_success": exec_ok,
                "final_progress": exec_prog,
                "nominal_ee_steps": nom_ee_steps,
                "any_collision": exec_collision,
                "final_state": exec_final_state,
                "extra": exec_extra,
            },
            "probe_results": probe_results,
            "trace_out": trace_out,
        }

    def rpc_inspect_scenario(
        self,
        *,
        scenario_name: str,
        seed: int = 0,
        render_init: bool = True,
        render_perturbation: bool = False,
        render_width: int = 320,
        render_height: int = 180,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        """Return initial state, optional $t=0$ 4-camera frames, nominal rollout, and counterfactual outcomes."""
        inst = build_scenario_instance(str(scenario_name), seed=int(seed))
        eng = HeadlessTrossenEngine(
            list(inst.objects),
            table_rgba=inst.table_rgba,
            render_width=int(render_width),
            render_height=int(render_height),
        )
        try:
            init_obs = eng.observation(render=render_init)
            s0 = eng.build_world_state().to_dict()
            snap0 = eng.snapshot()

            # 1) Nominal trajectory rollout (0 intermediate rendering!)
            nominal_trace: list[dict[str, Any]] = []
            perturb_payload: dict[str, Any] | None = None
            for idx, sk in enumerate(inst.nominal_skills):
                arms_before = {k: v.to_dict() for k, v in eng.arm_states().items()}
                res = eng.execute_skill(sk)
                nominal_trace.append(
                    {
                        "skill": sk.to_dict(),
                        "arms_before": arms_before,
                        "after_state": res.world_state.to_dict(),
                        "outcome_category": res.outcome_category,
                        "failure_code": res.failure_code,
                    }
                )
                if render_perturbation and idx == inst.perturbation_step_idx:
                    snap_mid = eng.snapshot()
                    eng.inject_object_perturbation_cm(inst.perturbation_obj, inst.perturbation_delta_cm)
                    p_obs = eng.observation(render=True)
                    p_state = eng.build_world_state().to_dict()
                    perturb_payload = {
                        "after_step_idx": idx,
                        "perturbed_object": inst.perturbation_obj,
                        "delta_cm": list(inst.perturbation_delta_cm),
                        "actual_state": p_state,
                        "arms": {k: v.to_dict() for k, v in p_obs.arms.items()},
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

            # 2) Counterfactual branches from s0 (0 rendering, sub-millisecond snapshot restore!)
            cf_results: list[dict[str, Any]] = []
            for cf in inst.counterfactual_branches:
                eng.restore(snap0)
                cf_steps = []
                for sk in cf.skills:
                    r_cf = eng.execute_skill(sk)
                    cf_steps.append(
                        {
                            "skill": sk.to_dict(),
                            "after_state": r_cf.world_state.to_dict(),
                            "outcome_category": r_cf.outcome_category,
                            "failure_code": r_cf.failure_code,
                            "failure_detail": r_cf.failure_detail,
                        }
                    )
                cf_ok, cf_prog, _ = evaluate_scenario_goal(eng, inst)
                cf_results.append(
                    {
                        "branch_id": cf.branch_id,
                        "category": cf.category,
                        "expected_failure_code": cf.expected_failure_code,
                        "steps": cf_steps,
                        "task_success": cf_ok,
                        "final_progress": cf_prog,
                    }
                )

            return {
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
                },
                "counterfactuals": cf_results,
                "perturbation": perturb_payload,
            }
        finally:
            eng.close()

    def close(self) -> None:
        if self._engine is not None:
            self._engine.close()
            self._engine = None
        self._snapshots.clear()


def main() -> int:
    rpc_out = isolate_stdout_for_rpc()
    server = StdioJsonRpcServer(BimanualCodeWorkerBackend, out_stream=rpc_out)
    return server.serve_forever()


if __name__ == "__main__":
    raise SystemExit(main())
