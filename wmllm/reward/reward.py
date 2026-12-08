"""Composable RL reward shaping and rollout-group filtering rules."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from wmllm.api.types import VerifyResult


@dataclass(frozen=True)
class RewardConfig:
    """Configures terminal binary (Fast-RUA) or progress-delta (Neso-RL) rewards."""

    mode: str = "terminal_binary"  # terminal_binary | progress_delta | hybrid
    terminal_success_reward: float = 1.0
    progress_delta_weight: float = 1.0
    parse_error_penalty: float = -0.50
    execution_error_penalty: float = -0.20
    step_cost: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in {"terminal_binary", "progress_delta", "hybrid"}:
            raise ValueError(f"Unsupported reward mode: {self.mode!r}")


class RewardComposer:
    """Computes per-turn RL rewards from privileged VerifyResults and errors."""

    def __init__(self, config: RewardConfig | None = None) -> None:
        self.config = config or RewardConfig()

    def score_turn(
        self,
        verify: VerifyResult,
        *,
        parse_error: str | None = None,
        execution_error: str | None = None,
        is_terminal: bool = False,
        format_partial_score: float = 0.0,
    ) -> float:
        cfg = self.config
        reward = -cfg.step_cost
        if parse_error is not None:
            partial_ratio = max(0.0, min(1.0, float(format_partial_score) / 0.85))
            # Keeps Tier 1 [-0.50, -0.25] strictly below Tier 2 execution/safety penalty (-0.20)
            reward += cfg.parse_error_penalty * (1.0 - 0.50 * partial_ratio)
        elif execution_error is not None:
            reward += cfg.execution_error_penalty

        if cfg.mode == "terminal_binary":
            if is_terminal and verify.terminal_success:
                reward += cfg.terminal_success_reward
        elif cfg.mode == "progress_delta":
            reward += cfg.progress_delta_weight * verify.progress_delta
        else:  # hybrid: net-progress delta + terminal success bonus
            reward += cfg.progress_delta_weight * verify.progress_delta
            if is_terminal and verify.terminal_success:
                reward += cfg.terminal_success_reward
        return round(reward, 6)


def is_group_informative(rewards: Sequence[float], *, eps: float = 1e-6) -> bool:
    """Return True iff a GRPO rollout group has nonzero reward variance."""
    if len(rewards) < 2:
        return False
    return (max(rewards) - min(rewards)) > eps
