"""Standalone post-inference RL reward & GRPO group scorer for FineART tasks.

Lives in `wmllm.reward` (never in `wmllm.eval`) so RL backends (`AReaL-v2`,
`ms-swift` GRPO ORM, `verl` `compute_score`, or custom RL loops) can score
policy outputs directly on CPU (~0.05 ms/sample) with zero evaluation-suite
coupling and zero heavy framework imports.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wmllm.api.protocol import FineARTEeDeltaProtocol, ParseError, partial_format_score
from wmllm.api.types import StepOutcome, TaskSpec, ThinkMode, VerifyResult
from wmllm.env.offline_fineart import (
    OfflineFineARTEnvBackend,
    discover_fineart_robot_prompt,
    task_spec_from_fineart_row,
)

from .reward import RewardComposer, RewardConfig, is_group_informative
from .verifier import OfflineFineARTVerifier


def coerce_fineart_task(
    task_or_row: TaskSpec | dict[str, Any],
    *,
    task_id: str = "fineart_sample",
    anchor_dir: str | Path | None = None,
) -> TaskSpec:
    """Convert a `TaskSpec`, serialized `TaskSpec` dict, or raw FineART JSONL row into `TaskSpec`."""
    if isinstance(task_or_row, TaskSpec):
        return task_or_row
    if not isinstance(task_or_row, dict):
        raise TypeError(f"Expected TaskSpec or dict, got {type(task_or_row).__name__}")
    if "task_id" in task_or_row and "init_kwargs" in task_or_row:
        return TaskSpec.from_dict(task_or_row)
    if "messages" in task_or_row and "images" in task_or_row:
        return task_spec_from_fineart_row(
            task_or_row, task_id=task_id, anchor_dir=anchor_dir
        )
    raise ValueError("Unrecognized FineART task/row dict schema")


class FineARTRLRewardScorer:
    """Stateless/reusable post-inference RL reward & GRPO group advantage calculator."""

    def __init__(
        self,
        *,
        position_unit: str = "cm",
        allow_null_progress: bool = True,
        robot_prompt: str | None = None,
        think_mode: ThinkMode | str = ThinkMode.FAST,
        reward_mode: str = "progress_delta",
        parse_error_penalty: float = -0.50,
        execution_error_penalty: float = -0.20,
        cold_start_format_shaping: bool = True,
        reward_config: RewardConfig | None = None,
        anchor_dir: str | Path | None = None,
    ) -> None:
        self.position_unit = position_unit
        self.allow_null_progress = allow_null_progress
        self.think_mode = ThinkMode(think_mode)
        self.cold_start_format_shaping = cold_start_format_shaping
        self.anchor_dir = anchor_dir
        self.robot_prompt = robot_prompt
        self.protocol = FineARTEeDeltaProtocol(
            position_unit=position_unit,
            allow_null_progress=allow_null_progress,
            robot_prompt=robot_prompt,
        )
        self.reward_composer = RewardComposer(
            reward_config
            or RewardConfig(
                mode=reward_mode,
                parse_error_penalty=parse_error_penalty,
                execution_error_penalty=execution_error_penalty,
            )
        )

    def _resolve_protocol(self, task: TaskSpec) -> FineARTEeDeltaProtocol:
        if self.robot_prompt is not None:
            return self.protocol
        discovered = discover_fineart_robot_prompt(tasks=(task,))
        if discovered is None:
            return self.protocol
        return FineARTEeDeltaProtocol(
            position_unit=self.position_unit,
            allow_null_progress=self.allow_null_progress,
            robot_prompt=discovered,
        )

    def score_response(
        self,
        task_or_row: TaskSpec | dict[str, Any],
        raw_response: str,
    ) -> dict[str, Any]:
        """Compute hierarchical RL reward for one model output string."""
        task = coerce_fineart_task(task_or_row, anchor_dir=self.anchor_dir)
        proto = self._resolve_protocol(task)
        backend = OfflineFineARTEnvBackend()
        verifier = OfflineFineARTVerifier()

        obs = backend.reset(task)
        prev_priv = backend.privileged_state()
        verifier.reset(prev_priv)

        parse_error: str | None = None
        action = None
        try:
            action = proto.parse_response(raw_response, think_mode=self.think_mode)
        except ParseError as exc:
            parse_error = str(exc)

        if action is None:
            fmt_score = partial_format_score(raw_response)
            verify = VerifyResult(
                progress=0.0,
                progress_delta=0.0,
                terminal_success=False,
                reason="parse_error",
            )
            reward = self.reward_composer.score_turn(
                verify,
                parse_error=parse_error,
                execution_error=None,
                is_terminal=True,
                format_partial_score=(
                    fmt_score if self.cold_start_format_shaping else 0.0
                ),
            )
            return {
                "reward": reward,
                "parse_ok": False,
                "parse_error": parse_error,
                "format_partial_score": fmt_score,
                "expert_matched": False,
                "verifier_progress": 0.0,
                "stage_scores": {},
                "reason": "parse_error",
                "metrics": None,
            }

        outcome: StepOutcome = backend.step(action)
        curr_priv = backend.privileged_state()
        verify = verifier.evaluate(prev_priv, curr_priv, outcome)
        reward = self.reward_composer.score_turn(
            verify,
            parse_error=None,
            execution_error=outcome.execution_error,
            is_terminal=True,
        )
        del obs
        return {
            "reward": reward,
            "parse_ok": True,
            "parse_error": None,
            "format_partial_score": 1.0,
            "expert_matched": verify.terminal_success,
            "verifier_progress": verify.progress,
            "stage_scores": dict(verify.stage_scores),
            "reason": verify.reason,
            "metrics": curr_priv,
        }

    def score_group(
        self,
        task_or_row: TaskSpec | dict[str, Any],
        raw_responses: Sequence[str],
    ) -> dict[str, Any]:
        """Score a GRPO rollout group of `G` responses and compute normalized advantages."""
        if not raw_responses:
            raise ValueError("score_group requires at least one response")
        task = coerce_fineart_task(task_or_row, anchor_dir=self.anchor_dir)
        items = [self.score_response(task, resp) for resp in raw_responses]
        rewards = [float(item["reward"]) for item in items]
        mean_r = sum(rewards) / len(rewards)
        variance = sum((r - mean_r) ** 2 for r in rewards) / len(rewards)
        std_r = math.sqrt(variance)
        advantages = (
            [round((r - mean_r) / std_r, 6) for r in rewards]
            if std_r > 1e-6
            else [0.0 for _ in rewards]
        )
        return {
            "task_id": task.task_id,
            "rewards": rewards,
            "advantages": advantages,
            "mean_reward": round(mean_r, 6),
            "std_reward": round(std_r, 6),
            "informative": is_group_informative(rewards),
            "items": items,
        }


def score_fineart_response(
    task_or_row: TaskSpec | dict[str, Any],
    raw_response: str,
    *,
    position_unit: str = "cm",
    think_mode: ThinkMode | str = ThinkMode.FAST,
    reward_mode: str = "progress_delta",
    cold_start_format_shaping: bool = True,
    anchor_dir: str | Path | None = None,
) -> dict[str, Any]:
    """One-call RL reward function for a single FineART response."""
    scorer = FineARTRLRewardScorer(
        position_unit=position_unit,
        think_mode=think_mode,
        reward_mode=reward_mode,
        cold_start_format_shaping=cold_start_format_shaping,
        anchor_dir=anchor_dir,
    )
    return scorer.score_response(task_or_row, raw_response)


def score_fineart_group(
    task_or_row: TaskSpec | dict[str, Any],
    raw_responses: Sequence[str],
    *,
    position_unit: str = "cm",
    think_mode: ThinkMode | str = ThinkMode.FAST,
    reward_mode: str = "progress_delta",
    cold_start_format_shaping: bool = True,
    anchor_dir: str | Path | None = None,
) -> dict[str, Any]:
    """One-call GRPO rollout-group scorer returning rewards, advantages, and DAPO variance gate."""
    scorer = FineARTRLRewardScorer(
        position_unit=position_unit,
        think_mode=think_mode,
        reward_mode=reward_mode,
        cold_start_format_shaping=cold_start_format_shaping,
        anchor_dir=anchor_dir,
    )
    return scorer.score_group(task_or_row, raw_responses)
