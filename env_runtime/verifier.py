"""Privileged verification interfaces: terminal 0/1 and staged progress."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from .types import StepOutcome, VerifyResult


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


def create_verifier(kind: str = "terminal_binary") -> Verifier:
    """Instantiate a built-in verifier by config name."""
    if kind == "terminal_binary":
        return TerminalBinaryVerifier()
    if kind == "staged_pick_place":
        return StagedProgressVerifier(default_pick_place_stages())
    raise ValueError(f"Unknown verifier kind: {kind!r}")
