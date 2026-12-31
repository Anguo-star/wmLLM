"""Thin cross-backend safety guard & human-intervention decorator (`EnvGuard`).

Wraps any simulator or real-robot `EnvBackend` to:
  1. Intercept NaN/Inf or out-of-workspace commands before touching hardware/physics;
  2. Translate controller exceptions into concise natural-language `feedback` for replanning;
  3. Preserve human teleoperation `intervened` flags & `executed_action` for HIL-RL / DAgger.
"""

from __future__ import annotations

import math
from typing import Any, Literal

from wmllm.api.protocol import compose_arm_step, resolve_gripper_carriage_mm
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    EnvBackend,
    Observation,
    ParsedCommand,
    StepOutcome,
    TaskSpec,
)


class EnvGuard:
    """Lightweight safety and feedback wrapper around any `EnvBackend`."""

    def __init__(
        self,
        backend: EnvBackend,
        *,
        position_bounds_mm: dict[str, tuple[float, float]] | None = None,
        carriage_bounds_mm: tuple[float, float] | None | Literal["auto"] = "auto",
        max_step_move_mm: float = 300.0,
        max_horizon: int = 32,
        clamp_gripper: bool = False,
        catch_step_errors: bool = True,
    ) -> None:
        self.backend = backend
        self.name = f"guarded:{backend.name}"
        self.position_bounds_mm = dict(position_bounds_mm) if position_bounds_mm else None
        self.carriage_bounds_mm = (
            getattr(backend, "carriage_bounds_mm", (0.0, 44.0))
            if carriage_bounds_mm == "auto" else carriage_bounds_mm
        )
        self.max_step_move_mm = float(max_step_move_mm)
        self.max_horizon = max(1, int(max_horizon))
        self.clamp_gripper = bool(clamp_gripper)
        self.catch_step_errors = bool(catch_step_errors)
        self._last_obs: Observation | None = None

    def reset(self, task: TaskSpec) -> Observation:
        obs = self.backend.reset(task)
        self._last_obs = obs
        return obs

    def _validate_batch(
        self,
        batch: ActionBatch,
    ) -> tuple[ActionBatch, str | None]:
        if len(batch.steps) > self.max_horizon:
            return batch, (
                f"Action horizon {len(batch.steps)} exceeds max_horizon={self.max_horizon}."
            )
        if self._last_obs is None:
            return batch, None

        curr_arms = dict(self._last_obs.arms)
        clamped_steps: list[dict[str, tuple[ParsedCommand, ...]]] = []
        did_clamp = False

        for step_idx, step in enumerate(batch.steps):
            new_step: dict[str, tuple[ParsedCommand, ...]] = {}
            for arm_name, cmds in step.items():
                for cmd in cmds:
                    if not math.isfinite(cmd.value):
                        return batch, f"Step {step_idx} arm {arm_name!r} has non-finite value."
                    if cmd.kind == "move" and abs(cmd.value) > self.max_step_move_mm:
                        return batch, (
                            f"Step {step_idx} arm {arm_name!r} move {cmd.value:.1f} mm "
                            f"exceeds safety limit {self.max_step_move_mm:.1f} mm."
                        )

                arm_state = curr_arms.get(arm_name)
                if arm_state is None:
                    new_step[arm_name] = cmds
                    continue

                try:
                    raw_next_grip = resolve_gripper_carriage_mm(
                        arm_state.carriage_mm, None, cmds, max_carriage_mm=None,
                    )
                except ValueError as exc:
                    return batch, f"Step {step_idx} arm {arm_name!r} {exc}"
                if self.carriage_bounds_mm is not None and raw_next_grip is not None:
                    g_min, g_max = self.carriage_bounds_mm
                    if raw_next_grip < g_min - 1e-6 or raw_next_grip > g_max + 1e-6:
                        if not self.clamp_gripper or any(c.unit == "width_cm" for c in cmds):
                            return batch, (
                                f"Step {step_idx} arm {arm_name!r} target gripper carriage "
                                f"{raw_next_grip:.2f} mm is outside [{g_min:.1f}, {g_max:.1f}] mm."
                            )
                        clamped_target = max(g_min, min(g_max, raw_next_grip))
                        allowed_delta = round(clamped_target - arm_state.carriage_mm, 4)
                        rebuilt: list[ParsedCommand] = []
                        for c in cmds:
                            if c.kind == "grip":
                                if abs(allowed_delta) > 1e-6:
                                    rebuilt.append(
                                        ParsedCommand(kind="grip", axis=None, value=allowed_delta, unit="mm")
                                    )
                            else:
                                rebuilt.append(c)
                        if not rebuilt:
                            rebuilt.append(ParsedCommand(kind="wait", axis=None, value=0.0, unit=""))
                        cmds = tuple(rebuilt)
                        did_clamp = True

                next_arm = compose_arm_step(arm_state, cmds)
                if self.position_bounds_mm is not None:
                    for axis_name, coord in zip(("x", "y", "z"), next_arm.position_mm):
                        bounds = self.position_bounds_mm.get(axis_name)
                        if bounds is not None and not (bounds[0] <= coord <= bounds[1]):
                            return batch, (
                                f"Step {step_idx} arm {arm_name!r} target {axis_name}={coord:.1f} mm "
                                f"exits workspace bounds [{bounds[0]:.1f}, {bounds[1]:.1f}] mm."
                            )
                curr_arms[arm_name] = next_arm
                new_step[arm_name] = cmds
            clamped_steps.append(new_step)

        if did_clamp:
            batch = ActionBatch(
                raw_text=batch.raw_text,
                progress=batch.progress,
                steps=tuple(clamped_steps),
                reasoning=batch.reasoning,
                protocol_id=batch.protocol_id,
                position_unit=batch.position_unit,
            )
        return batch, None

    def _validate_chunk(
        self,
        chunk: ActionChunk,
    ) -> tuple[ActionChunk, str | None]:
        if chunk.horizon > self.max_horizon:
            return chunk, (
                f"ActionChunk horizon {chunk.horizon} exceeds max_horizon={self.max_horizon}."
            )
        if chunk.batch is not None:
            checked_batch, err = self._validate_batch(chunk.batch)
            if err is not None:
                return chunk, err
            if checked_batch is not chunk.batch:
                chunk = ActionChunk.from_batch(checked_batch, metadata=chunk.metadata)
            return chunk, None

        for idx, row in enumerate(chunk.vectors):
            if not all(math.isfinite(float(v)) for v in row):
                return chunk, f"ActionChunk vector at step {idx} contains NaN or Inf."
        return chunk, None

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        checked_action: ActionBatch | ActionChunk = action
        violation: str | None = None
        if isinstance(action, ActionChunk):
            checked_action, violation = self._validate_chunk(action)
        else:
            checked_action, violation = self._validate_batch(action)

        if violation is not None:
            if self._last_obs is None:
                raise RuntimeError(f"EnvGuard rejected action before reset(): {violation}")
            return StepOutcome(
                observation=self._last_obs,
                executed_steps=0,
                terminated=False,
                truncated=False,
                success=False,
                execution_error=f"SafetyGuardViolation: {violation}",
                feedback=f"Safety guard intercepted action: {violation} Propose a safe in-bounds action.",
                info={"guard_rejected": True, "reason": violation},
            )

        try:
            outcome = self.backend.step(checked_action)
        except Exception as exc:
            if not self.catch_step_errors or self._last_obs is None:
                raise
            err_msg = f"{type(exc).__name__}: {exc}"
            return StepOutcome(
                observation=self._last_obs,
                executed_steps=0,
                terminated=False,
                truncated=False,
                success=False,
                execution_error=err_msg,
                feedback=f"Environment execution error ({err_msg}). Adjust trajectory and retry.",
                info={"controller_exception": True},
            )

        self._last_obs = outcome.observation
        if outcome.intervened and (not outcome.feedback or "[HUMAN_INTERVENED]" not in outcome.feedback):
            note = "[HUMAN_INTERVENED] Operator adjusted the robot trajectory; continue from the updated state."
            fb = f"{outcome.feedback}\n{note}" if outcome.feedback else note
            outcome = StepOutcome(
                observation=outcome.observation,
                executed_steps=outcome.executed_steps,
                terminated=outcome.terminated,
                truncated=outcome.truncated,
                success=outcome.success,
                execution_error=outcome.execution_error,
                feedback=fb,
                info=dict(outcome.info),
                intervened=True,
                executed_action=outcome.executed_action,
            )
        return outcome

    def privileged_state(self) -> dict[str, Any]:
        return self.backend.privileged_state()

    @property
    def finalize(self):
        return getattr(self.backend, "finalize", None)

    def snapshot(self) -> Any:
        snap_fn = getattr(self.backend, "snapshot", None)
        if not callable(snap_fn):
            raise NotImplementedError(f"Backend {self.backend.name!r} does not support snapshot()")
        return (snap_fn(), self._last_obs)

    def restore(self, snap: Any) -> None:
        restore_fn = getattr(self.backend, "restore", None)
        if not callable(restore_fn):
            raise NotImplementedError(f"Backend {self.backend.name!r} does not support restore()")
        inner_snap, prev_obs = snap
        restore_fn(inner_snap)
        self._last_obs = prev_obs

    def close(self) -> None:
        self.backend.close()
