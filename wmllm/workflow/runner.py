"""Framework-agnostic closed-loop EpisodeRunner shared by eval and RL."""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

from wmllm.api.protocol import ActionProtocol, ParseError, partial_format_score
from wmllm.api.types import (
    CameraFrame,
    EnvBackend,
    EpisodeRecord,
    StepOutcome,
    TaskSpec,
    TurnRecord,
    VerifyResult,
)
from wmllm.reward.reward import RewardComposer
from wmllm.reward.verifier import TerminalBinaryVerifier, Verifier

from .context import ContextBudget, ContextWindow
from .sink import TrajectorySink

SyncPolicyFn = Callable[[list[dict[str, str]], list[CameraFrame], int], str]


class EpisodeRunner:
    """Runs one synchronous closed-loop episode with parsing, verification, and logging."""

    def __init__(
        self,
        backend: EnvBackend,
        protocol: ActionProtocol,
        *,
        verifier: Verifier | None = None,
        budget: ContextBudget | None = None,
        reward_composer: RewardComposer | None = None,
        sink: TrajectorySink | None = None,
    ) -> None:
        self.backend = backend
        self.protocol = protocol
        self.verifier = verifier or TerminalBinaryVerifier()
        self.budget = budget or ContextBudget()
        self.reward_composer = reward_composer
        self.sink = sink

    def run_episode(
        self,
        task: TaskSpec,
        policy_fn: SyncPolicyFn,
        *,
        episode_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EpisodeRecord:
        ep_id = episode_id or f"{task.task_id}-{uuid.uuid4().hex[:8]}"
        system_prompt = self.protocol.render_system(think_mode=self.budget.think_mode)
        window = ContextWindow(system_prompt, self.budget)

        obs = self.backend.reset(task)
        prev_priv = self.backend.privileged_state()
        self.verifier.reset(prev_priv)

        turns: list[TurnRecord] = []
        feedback: str | None = None
        terminated = False
        truncated = False
        succeeded = False
        final_progress = 0.0

        for turn_idx in range(1, self.budget.max_turns + 1):
            user_text = self.protocol.render_user(task, obs, turn=turn_idx, feedback=feedback)
            window.push_observation(user_text, obs.frames)
            messages, frames = window.build_model_inputs()

            raw_response = policy_fn(messages, frames, turn_idx)
            window.record_assistant(raw_response)

            parse_error: str | None = None
            action = None
            try:
                action = self.protocol.parse_response(
                    raw_response, think_mode=self.budget.think_mode
                )
            except ParseError as exc:
                parse_error = str(exc)

            if action is None:
                outcome = StepOutcome(
                    observation=obs,
                    executed_steps=0,
                    terminated=False,
                    truncated=False,
                    success=False,
                    execution_error=f"Action parse failed: {parse_error}",
                    feedback=f"Invalid action output ({parse_error}). Return valid JSON matching the schema.",
                )
                curr_priv = prev_priv
                verify = VerifyResult(
                    progress=final_progress,
                    progress_delta=0.0,
                    terminal_success=False,
                    reason="parse_error",
                )
            else:
                outcome = self.backend.step(action)
                curr_priv = self.backend.privileged_state()
                verify = self.verifier.evaluate(prev_priv, curr_priv, outcome)

            is_last = (
                outcome.terminated
                or verify.terminal_success
                or outcome.truncated
                or turn_idx == self.budget.max_turns
            )
            turn_reward = (
                self.reward_composer.score_turn(
                    verify,
                    parse_error=parse_error,
                    execution_error=outcome.execution_error if parse_error is None else None,
                    is_terminal=is_last,
                    format_partial_score=(
                        partial_format_score(raw_response) if parse_error is not None else 0.0
                    ),
                )
                if self.reward_composer is not None
                else 0.0
            )

            frame_dicts = (
                self.sink.persist_frames(ep_id, turn_idx, obs.frames)
                if self.sink is not None
                else tuple(frame.to_metadata_dict() for frame in obs.frames)
            )
            turns.append(
                TurnRecord(
                    turn_index=turn_idx,
                    user_text=user_text,
                    frames=frame_dicts,
                    raw_response=raw_response,
                    parse_error=parse_error,
                    action=action,
                    executed_steps=outcome.executed_steps,
                    execution_error=outcome.execution_error,
                    feedback=outcome.feedback,
                    verify=verify,
                    turn_reward=turn_reward,
                    metadata={
                        "intervened": outcome.intervened,
                        "info": dict(outcome.info),
                    },
                )
            )
            obs = outcome.observation
            prev_priv = curr_priv
            feedback = outcome.feedback or outcome.execution_error
            final_progress = verify.progress
            succeeded = verify.terminal_success
            terminated = outcome.terminated or succeeded
            truncated = outcome.truncated
            if terminated or truncated:
                break

        if not terminated and not truncated and len(turns) >= self.budget.max_turns:
            truncated = True

        record = EpisodeRecord(
            episode_id=ep_id,
            task=task,
            turns=tuple(turns),
            success=succeeded,
            final_progress=final_progress,
            total_reward=round(sum(turn.turn_reward for turn in turns), 6),
            terminated=terminated,
            truncated=truncated,
            metadata={**dict(metadata or {}), "system_prompt": system_prompt},
        )
        if self.sink is not None:
            self.sink.write(record)
        return record
