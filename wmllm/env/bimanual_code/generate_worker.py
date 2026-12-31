"""Isolated Trossen collection RPCs. Ordinary evaluation has no reference access."""

from __future__ import annotations

import json
import math
from copy import deepcopy
from dataclasses import replace

from wmllm.api.protocol import (
    EefDeltaProtocol,
    compose_arm_step,
    quat_xyzw_to_euler_xyz,
)
from wmllm.dataset.cot.core.codec import canonical_json, sha256_hex
from wmllm.dataset.cot.validation.generate import (
    STARTS,
    measured_outcome,
    validate_feedback,
)
from wmllm.env.bimanual_code.continuation import (
    advance_checkpoint,
    execute_suffix,
    prepare_recovery,
    repair_goal,
)
from wmllm.env.bimanual_code.env import layout_key


def _state(arms):
    data = {}
    for side, arm in arms.items():
        data[side + "_arm"] = dict(
            zip(
                ("x", "y", "z", "roll", "pitch", "yaw"),
                [*(v / 10 for v in arm.position_mm), *quat_xyzw_to_euler_xyz(arm.quaternion_xyzw)],
            )
        )
        data[side + "_gripper"] = {"width": arm.carriage_mm / 5}
    return data


def _stalled(before, target, after, action):
    """Detect a significant command with no progress. A loaded clamp can remain shut."""
    failed = []
    for part, fields in action.items():
        for key, delta in fields.items():
            if key == "width" and delta < 0:
                continue
            angular = key in ("roll", "pitch", "yaw")
            threshold = 0.1 if angular else 0.5
            if abs(delta) < threshold:
                continue
            error = target[part][key] - after[part][key]
            if angular:
                error = math.remainder(error, math.tau)
            if abs(error) >= 0.95 * abs(delta) and abs(after[part][key] - before[part][key]) < threshold / 5:
                failed.append(part.split("_")[0])
    return sorted(set(failed))


class GenerateWorker:
    def __init__(self):
        self.engine = None
        self.protocol = EefDeltaProtocol(action_mode="actions", include_subtask=False, max_steps_per_turn=24)

    def close(self):
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    def _reset(self, scenario, seed):
        from .engine import HeadlessTrossenEngine
        from .scenarios import build_scenario_instance

        self.close()
        self.inst = build_scenario_instance(scenario, seed)
        self.engine = HeadlessTrossenEngine(
            list(self.inst.objects),
            table_rgba=self.inst.table_rgba,
            controller_mode="pose_6dof",
            physics_profile="assisted_v1",
        )
        self.pair = None
        self.suffix = None
        state = self.engine.build_world_state().to_dict()
        return sha256_hex(canonical_json(layout_key(scenario, state)))

    def rpc_layouts(self, *, scenario, seeds):
        return {str(seed): self._reset(scenario, seed) for seed in seeds}

    def _observe(self):
        engine = self.engine
        digest = engine.state_hash()
        frames = {f.camera: f.image_base64 for f in engine.render_cameras()}
        if digest != engine.state_hash():
            raise RuntimeError("Rendering changed physical state")
        return {"state": _state(engine.arm_states()), "frames": frames, "state_hash": digest}

    def rpc_start(self, *, scenario, seed, start="autonomous", checkpoint=None, intervention=None):
        from .scenarios import get_scenario_adapter

        if start not in STARTS:
            raise ValueError("Unknown start")
        layout = self._reset(scenario, seed)
        engine = self.engine
        prefix_steps = 0
        injected = None
        if start == "checkpoint_takeover":
            default = "first_skill" if len(self.inst.nominal_skills) > 1 else "before_grasp"
            prefix_steps = advance_checkpoint(engine, self.inst, checkpoint or default)
        if start == "failure_recovery":
            self.adapter = get_scenario_adapter(scenario)
            self.suffix, self.pair = prepare_recovery(engine, self.inst, self.adapter, intervention)
            self.suffix_origins = {
                side: tuple(arm.position_mm)
                for side, arm in engine.arm_states().items()
                if any(step[side] != ["wait"] for step in self.suffix["steps"])
            }
        initial = engine.state_hash()
        if start == "feedback_self_correction":
            # A legal delta from the open initial state exceeds physical travel.
            injected = self._execute([{"left_gripper": {"width": 8.8}}], final=False)
            if injected["feedback"]["status"] != "error" or initial != engine.state_hash():
                raise RuntimeError("Expected atomic physical rejection")
        return {
            "instruction": self.inst.instruction,
            "layout_hash": layout,
            "start_state_hash": initial,
            "observation": self._observe(),
            "prefix_steps": prefix_steps,
            "pair": deepcopy(self.pair),
            "injected": injected,
        }

    def _execute(self, actions, final):
        from .scenarios import evaluate_scenario_goal

        engine = self.engine
        if self.pair and "C" in self.pair:
            raise ValueError("Recovery comparison already finalized")
        batch = self.protocol.parse_response(json.dumps({"actions": actions}, separators=(",", ":")))
        records, failed = [], []
        status = "ok"
        for action, step in zip(actions, batch.steps):
            measured = engine.arm_states()
            before = _state(measured)
            target = _state(
                {
                    side: compose_arm_step(
                        arm, step[side], commanded_carriage_mm=engine._commanded_arms[side].carriage_mm
                    )
                    for side, arm in measured.items()
                }
            )
            t0 = engine.data.time
            start_hash = engine.state_hash()
            advanced, error = engine.execute_ee_delta_batch(replace(batch, steps=(step,)))
            ticks = round((engine.data.time - t0) / engine.model.opt.timestep)
            after = _state(engine.arm_states())
            if error:
                status = "error"
                failed = [error.split()[0]] if error.startswith(("left ", "right ")) else ["left", "right"]
            elif failed := _stalled(before, target, after, action):
                status = "stalled"
                error = "NO_PROGRESS"
            records.append(
                {
                    "action": action,
                    "before_state": before,
                    "target_state": target,
                    "after_state": after,
                    "measured_outcome": measured_outcome(before, after),
                    "physics_ticks": ticks,
                    "attempted": True,
                    "advanced": bool(advanced),
                    "completed": bool(advanced and not error),
                    "error_code": error,
                    "start_state_hash": start_hash,
                    "end_state_hash": engine.state_hash(),
                    "commanded_state": _state(engine._commanded_arms),
                }
            )
            if error:
                break
        # A release can satisfy the goal before a planned retreat or hold.
        success, progress, _ = evaluate_scenario_goal(engine, self.inst)
        executed = sum(r["advanced"] for r in records)
        feedback = {
            "status": status,
            "planned_steps": len(actions),
            "executed_steps": executed,
            "skipped_steps": len(actions) - executed,
            "measured_outcome": records[-1]["measured_outcome"],
        }
        if failed:
            feedback["failed_arms"] = failed
        result = {
            "step_records": records,
            "feedback": validate_feedback(feedback),
            "measured_outcomes": [r["measured_outcome"] for r in records if r["advanced"]],
            "stop_state_hash": engine.state_hash(),
            "stage_progress": float(progress),
        }
        if self.pair:
            stop = result["stop_state_hash"]
            stage_met = success or repair_goal(engine, self.inst, self.adapter)
            self.pair["R"].update(stage_goal_met=bool(stage_met), end_state_hash=stop)
            # Relative waypoints only remain applicable while the relevant wrists
            # are near their original anchors. Otherwise let the teacher continue.
            anchored = all(
                math.dist(position, engine.arm_states()[side].position_mm) <= 15
                for side, position in self.suffix_origins.items()
            )
            # In-place release seats a rod. Actually execute the frozen withdrawal
            # unless the teacher already withdrew the wrist.
            withdrawal = self.inst.scenario_name == "handover_reorient" and anchored
            if success and not withdrawal:
                self.pair["C"] = {
                    "mode": "teacher_end_to_end",
                    "remaining_plan_id": None,
                    "start_state_hash": stop,
                    "end_state_hash": stop,
                    "error_code": None,
                    "task_success": True,
                }
            elif anchored and stage_met and status == "ok":
                result["observation"] = self._observe()
                continuation = execute_suffix(engine, self.inst, self.adapter, self.suffix)
                self.pair["C"] = dict(continuation, mode="paired_recovery")
                result["c_observation"] = self._observe()
                success = continuation["task_success"]
            result["pair"] = deepcopy(self.pair)
        result["task_success"] = bool(success)
        return result

    def rpc_execute(self, *, actions, final=False):
        result = self._execute(actions, final)
        if "observation" not in result:
            result["observation"] = self._observe()
        return result


if __name__ == "__main__":
    from wmllm.env.rpc.server import StdioJsonRpcServer

    raise SystemExit(StdioJsonRpcServer(GenerateWorker).serve_forever())
