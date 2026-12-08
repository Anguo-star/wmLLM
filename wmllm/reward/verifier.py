"""Privileged verification interfaces: terminal 0/1 and staged progress."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from wmllm.api.types import StepOutcome, VerifyResult


class Verifier(Protocol):
    """Evaluates episode progress/success from privileged environment state."""

    def reset(self, initial_privileged_state: dict[str, Any]) -> None: ...

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult: ...


class TerminalBinaryVerifier:
    """Fast-RUA style sparse terminal 0/1 verifier."""

    def __init__(self, success_key: str = "task_success") -> None:
        self.success_key = success_key
        self._last_progress = 0.0

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        self._last_progress = 1.0 if bool(initial_privileged_state.get(self.success_key)) else 0.0

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state
        succeeded = bool(outcome.success) or bool(curr_privileged_state.get(self.success_key))
        progress = 1.0 if succeeded else 0.0
        delta = progress - self._last_progress
        self._last_progress = progress
        return VerifyResult(
            progress=progress,
            progress_delta=delta,
            terminal_success=succeeded,
            stage_scores={"terminal": progress},
            reason="task_completed" if succeeded else "in_progress",
        )


@dataclass(frozen=True)
class StageSpec:
    """One weighted verifiable stage in a staged progress graph."""

    name: str
    weight: float
    scorer: Callable[[dict[str, Any]], float]


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


class StagedProgressVerifier:
    """Neso-RL style privileged staged progress verifier with net-delta scoring.

    Because turn-level progress deltas sum strictly to the net progress change
    across the episode, oscillatory reward hacking cancels out automatically.
    """

    def __init__(
        self,
        stages: Sequence[StageSpec],
        *,
        success_key: str = "task_success",
    ) -> None:
        if not stages:
            raise ValueError("StagedProgressVerifier requires at least one StageSpec")
        total_weight = sum(stage.weight for stage in stages)
        if total_weight <= 0 or any(stage.weight < 0 for stage in stages):
            raise ValueError("Stage weights must be nonnegative with positive sum")
        self.stages = tuple(
            StageSpec(stage.name, stage.weight / total_weight, stage.scorer)
            for stage in stages
        )
        self.success_key = success_key
        self._last_progress = 0.0

    def _compute(self, state: dict[str, Any], explicit_success: bool | None = None) -> tuple[float, dict[str, float], bool]:
        succeeded = bool(explicit_success) or bool(state.get(self.success_key))
        scores = {stage.name: _clamp01(stage.scorer(state)) for stage in self.stages}
        if succeeded:
            return 1.0, scores, True
        progress = sum(stage.weight * scores[stage.name] for stage in self.stages)
        return _clamp01(progress), scores, False

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        progress, _, _ = self._compute(initial_privileged_state)
        self._last_progress = progress

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state
        progress, scores, succeeded = self._compute(curr_privileged_state, outcome.success)
        delta = progress - self._last_progress
        self._last_progress = progress
        return VerifyResult(
            progress=progress,
            progress_delta=delta,
            terminal_success=succeeded,
            stage_scores=scores,
            reason="task_completed" if succeeded else f"progress={progress:.3f}",
        )


def default_pick_place_stages() -> tuple[StageSpec, ...]:
    """Standard 4-stage pick-and-place progress breakdown (0.2 / 0.2 / 0.2 / 0.4)."""
    return (
        StageSpec("approaching", 0.2, lambda s: float(s.get("approach_score", 0.0))),
        StageSpec("grasping", 0.2, lambda s: 1.0 if s.get("grasped") else 0.0),
        StageSpec("lifting", 0.2, lambda s: 1.0 if s.get("lifted") else 0.0),
        StageSpec("placing", 0.4, lambda s: 1.0 if s.get("placed") else 0.0),
    )


class OfflineFineARTVerifier:
    """Track A deterministic offline verifier for FineART FAST action responses."""

    def __init__(
        self,
        *,
        position_weight: float = 0.40,
        rotation_weight: float = 0.15,
        gripper_weight: float = 0.20,
        activity_weight: float = 0.10,
        step_count_weight: float = 0.10,
        safety_weight: float = 0.05,
        progress_text_weight: float = 0.10,
    ) -> None:
        self.action_weights = {
            "position": position_weight,
            "rotation": rotation_weight,
            "gripper": gripper_weight,
            "activity": activity_weight,
            "step_count": step_count_weight,
            "safety": safety_weight,
        }
        total = sum(self.action_weights.values())
        if total <= 0:
            raise ValueError("OfflineFineARTVerifier weights must sum to a positive value")
        self.action_weights = {k: v / total for k, v in self.action_weights.items()}
        self.progress_text_weight = _clamp01(progress_text_weight)
        self._last_progress = 0.0

    def reset(self, initial_privileged_state: dict[str, Any]) -> None:
        del initial_privileged_state
        self._last_progress = 0.0

    def evaluate(
        self,
        prev_privileged_state: dict[str, Any],
        curr_privileged_state: dict[str, Any],
        outcome: StepOutcome,
    ) -> VerifyResult:
        del prev_privileged_state
        if not curr_privileged_state.get("evaluated"):
            return VerifyResult(
                progress=self._last_progress,
                progress_delta=0.0,
                terminal_success=False,
                stage_scores={},
                reason="not_evaluated",
            )
        scores = {
            "position": _clamp01(curr_privileged_state.get("position_score", 0.0)),
            "rotation": _clamp01(curr_privileged_state.get("rotation_score", 0.0)),
            "gripper": _clamp01(curr_privileged_state.get("gripper_score", 0.0)),
            "activity": _clamp01(curr_privileged_state.get("activity_score", 0.0)),
            "step_count": _clamp01(curr_privileged_state.get("step_count_score", 0.0)),
            "safety": _clamp01(curr_privileged_state.get("safety_score", 1.0)),
        }
        action_score = sum(self.action_weights[k] * scores[k] for k in self.action_weights)
        raw_progress_text = curr_privileged_state.get("progress_score")
        if raw_progress_text is not None and self.progress_text_weight > 0.0:
            scores["progress_text"] = _clamp01(raw_progress_text)
            progress = (
                (1.0 - self.progress_text_weight) * action_score
                + self.progress_text_weight * scores["progress_text"]
            )
        else:
            progress = action_score

        if scores["safety"] < 1.0:
            progress *= 0.5
        progress = _clamp01(progress)
        succeeded = bool(outcome.success) or bool(curr_privileged_state.get("task_success"))
        delta = progress - self._last_progress
        self._last_progress = progress
        reason = (
            "offline_verified_pass"
            if succeeded
            else (
                f"pos={curr_privileged_state.get('pos_err_mm', -1):.1f}mm "
                f"rot={curr_privileged_state.get('rot_err_deg', -1):.1f}deg "
                f"grip={curr_privileged_state.get('grip_err_mm', -1):.2f}mm"
            )
        )
        return VerifyResult(
            progress=round(progress, 6),
            progress_delta=round(delta, 6),
            terminal_success=succeeded,
            stage_scores=scores,
            reason=reason,
        )


def create_verifier(kind: str = "terminal_binary") -> Verifier:
    """Instantiate a built-in verifier by config name."""
    if kind == "terminal_binary":
        return TerminalBinaryVerifier()
    if kind == "staged_pick_place":
        return StagedProgressVerifier(default_pick_place_stages())
    if kind == "offline_fineart":
        return OfflineFineARTVerifier()
    raise ValueError(f"Unknown verifier kind: {kind!r}")
