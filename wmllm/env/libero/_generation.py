"""Shared autonomous RPC boundary for the isolated P1 workers (no simulator imports)."""

from dataclasses import replace

from wmllm.api.protocol import compose_arm_step
from wmllm.dataset.cot.validation.generate import (
    compact,
    measured_outcome,
    validate_feedback,
)
from wmllm.env.bimanual_code.generate_worker import _stalled


class Rejected(ValueError):
    """A preflight rejection, before the controller advances either arm."""

    def __init__(self, code, sides):
        super().__init__(code)
        self.sides = list(sides)


class AutonomousWorker:
    active = False
    success = False

    def rpc_layouts(self, *, scenario, seeds, **binding):
        self.active = False
        if not isinstance(seeds, list) or not seeds:
            raise ValueError("Expected a nonempty list of seeds")
        for seed in seeds:
            self._bind(scenario, seed, "autonomous", **binding)
        return {str(seed): self._layout(scenario, seed) for seed in seeds}

    def _layout(self, scenario, seed):
        return self._reset(scenario, seed)

    def rpc_start(self, *, scenario, seed, start="autonomous", **binding):
        self.active = False
        self._bind(scenario, seed, start, **binding)
        layout = self._reset(scenario, seed)
        self.protocol = self.adapter.protocol("actions", 24, False)
        observation = self._observe()
        self.active = True
        self.success = False
        return {
            "instruction": self.instruction,
            "layout_hash": layout,
            "start_state_hash": observation["state_hash"],
            "observation": observation,
            "prefix_steps": 0,
            "pair": None,
            "injected": None,
        }

    def _observe(self):
        digest = self._hash()
        frames = self._frames()
        if digest != self._hash():
            raise RuntimeError("Rendering changed physical state")
        if frames.keys() != self.adapter.cameras.keys():
            raise RuntimeError("Missing camera evidence")
        return {
            "state": self.adapter.measurement(self._arms()),
            "frames": frames,
            "state_hash": digest,
        }

    def _targets(self, arms, step):
        targets = {}
        scale = self.adapter.gripper_width_scale
        for side, arm in arms.items():
            try:
                targets[side] = compose_arm_step(
                    arm,
                    step[side],
                    gripper_width_scale=scale,
                    max_carriage_mm=self.adapter.width_cm * 10 / scale,
                )
            except ValueError as exc:
                raise Rejected("OUT_OF_RANGE", [side]) from exc
        return targets

    def rpc_execute(self, *, actions, final=False):
        if not self.active or type(final) is not bool:
            raise ValueError("Expected an active episode and a boolean final flag")
        batch = self.protocol.parse_response(compact({"actions": actions}))
        records = []
        status = "ok"
        for index, (action, step) in enumerate(
            zip(actions, batch.steps, strict=True), 1
        ):
            start = self._hash()
            arms = self._arms()
            before = self.adapter.measurement(arms)
            target = before
            error = None
            try:
                targets = self._targets(arms, step)
                target = self.adapter.measurement(targets)
                ticks = self._advance(
                    replace(batch, steps=(step,)),
                    targets,
                    final and index == len(actions),
                )
            except Rejected as exc:
                ticks, status, error, failed = 0, "error", str(exc), exc.sides
            after = self.adapter.measurement(self._arms())
            if not error and (failed := _stalled(before, target, after, action)):
                if self.adapter.arms == ("arm",):
                    failed = ["arm"]
                status, error = "stalled", "NO_PROGRESS"
            records.append(
                {
                    "action": action,
                    "before_state": before,
                    "target_state": target,
                    "after_state": after,
                    "measured_outcome": measured_outcome(before, after),
                    "physics_ticks": ticks,
                    "attempted": True,
                    "advanced": ticks > 0,
                    "completed": ticks > 0 and not error,
                    "error_code": error,
                    "start_state_hash": start,
                    "end_state_hash": self._hash(),
                    "commanded_state": target if ticks else before,
                }
            )
            if error:
                break
        outcomes = [r["measured_outcome"] for r in records if r["advanced"]]
        feedback = {
            "status": status,
            "planned_steps": len(actions),
            "executed_steps": len(outcomes),
            "skipped_steps": len(actions) - len(outcomes),
            "measured_outcome": records[-1]["measured_outcome"],
        }
        if status != "ok":
            feedback["failed_arms"] = failed
        observation = self._observe()
        self.active = not (self.success or final)
        return {
            "step_records": records,
            "feedback": validate_feedback(feedback, profile=self.adapter),
            "measured_outcomes": outcomes,
            "stop_state_hash": observation["state_hash"],
            "observation": observation,
            "task_success": bool(self.success),
            "stage_progress": float(self.success),
        }
