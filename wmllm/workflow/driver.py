"""Framework-agnostic asynchronous episode driver shared by eval, RL, and data collection."""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any

from wmllm.api.protocol import ActionProtocol, ParseError, partial_format_score
from wmllm.api.types import (
    CameraFrame,
    EnvBackend,
    EpisodeRecord,
    StepOutcome,
    TaskSpec,
    ThinkMode,
    TurnRecord,
    VerifyResult,
)
from wmllm.reward.reward import RewardComposer
from wmllm.reward.verifier import TerminalBinaryVerifier, Verifier

from .context import ContextBudget, ContextWindow
from .sink import TrajectorySink


@dataclass(frozen=True)
class ModelTurn:
    """Output of one asynchronous policy generation call.

    ``backend_payload`` carries opaque backend-native objects (for example,
    AReaL's InteractionWithTokenLogpReward inputs) without leaking backend
    types into wmllm.workflow.
    """

    text: str
    aborted: bool = False
    output_tokens: int = 0
    backend_payload: Any = None


PolicyGenerateFn = Callable[
    [list[dict[str, str]], list[CameraFrame], int],
    Awaitable[ModelTurn],
]


@dataclass(frozen=True)
class TurnTransition:
    """Pairs one TurnRecord with its generation payload and scalar turn reward."""

    turn: TurnRecord
    model_turn: ModelTurn
    reward: float


@dataclass(frozen=True)
class EpisodeRollout:
    """Complete asynchronous rollout result produced by AsyncEpisodeDriver."""

    record: EpisodeRecord
    transitions: tuple[TurnTransition, ...]
    aborted: bool = False


class AsyncEpisodeDriver:
    """Runs one multi-turn closed-loop episode against an async policy callback."""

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
        self.reward_composer = reward_composer or RewardComposer()
        self.sink = sink

    async def run_episode(
        self,
        task: TaskSpec,
        generate_fn: PolicyGenerateFn,
        *,
        episode_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> EpisodeRollout:
        ep_id = episode_id or f"{task.task_id}-{uuid.uuid4().hex[:8]}"
        system_prompt = self.protocol.render_system(think_mode=self.budget.think_mode)
        window = ContextWindow(system_prompt, self.budget)

        reset_task = task
        if (
            self.budget.think_mode in {ThinkMode.FAST, ThinkMode.SLOW_FREE}
            and isinstance(task.init_kwargs, dict)
            and task.init_kwargs.get("causal_trace_eval")
            and "reward_style" not in task.init_kwargs
        ):
            reset_task = replace(
                task,
                init_kwargs={**task.init_kwargs, "reward_style": "outcome_only"},
            )

        obs = await asyncio.to_thread(self.backend.reset, reset_task)
        prev_priv = await asyncio.to_thread(self.backend.privileged_state)
        self.verifier.reset(prev_priv)

        turns: list[TurnRecord] = []
        transitions: list[TurnTransition] = []
        feedback: str | None = None
        terminated = False
        truncated = False
        succeeded = False
        aborted = False
        final_progress = 0.0
        verify_progress_state = 0.0

        for turn_idx in range(1, self.budget.max_turns + 1):
            user_text = self.protocol.render_user(task, obs, turn=turn_idx, feedback=feedback)
            window.push_observation(user_text, obs.frames)
            messages, frames = window.build_model_inputs()

            model_turn = await generate_fn(messages, frames, turn_idx)
            if model_turn.aborted:
                aborted = True
                break
            window.record_assistant(model_turn.text)

            parse_error: str | None = None
            action = None
            try:
                action = self.protocol.parse_response(
                    model_turn.text, think_mode=self.budget.think_mode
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
                    feedback=(
                        f"Invalid action output ({parse_error}). "
                        "Return valid JSON matching the schema."
                    ),
                )
            else:
                outcome = await asyncio.to_thread(self.backend.step, action)

            # Some backends settle the scene once, even if the last reply could not be parsed.
            finalize = getattr(self.backend, "finalize", None)
            if turn_idx == self.budget.max_turns and callable(finalize) and not (outcome.terminated or outcome.truncated):
                curr_priv = await asyncio.to_thread(finalize)
                outcome = replace(
                    outcome, truncated=True, success=curr_priv["task_success"],
                    info={**outcome.info, "evaluated": True},
                )
                verify = self.verifier.evaluate(prev_priv, curr_priv, outcome)
            elif action is None:
                curr_priv = prev_priv
                verify = VerifyResult(
                    progress=verify_progress_state,
                    progress_delta=0.0,
                    terminal_success=False,
                    reason="parse_error",
                )
            else:
                curr_priv = await asyncio.to_thread(self.backend.privileged_state)
                verify = self.verifier.evaluate(prev_priv, curr_priv, outcome)

            is_last = (
                outcome.terminated
                or verify.terminal_success
                or outcome.truncated
                or turn_idx == self.budget.max_turns
            )
            turn_reward = self.reward_composer.score_turn(
                verify,
                parse_error=parse_error,
                execution_error=outcome.execution_error if parse_error is None else None,
                is_terminal=is_last,
                format_partial_score=(
                    partial_format_score(model_turn.text) if parse_error is not None else 0.0
                ),
            )

            frame_dicts = (
                self.sink.persist_frames(ep_id, turn_idx, obs.frames)
                if self.sink is not None
                else tuple(frame.to_metadata_dict() for frame in obs.frames)
            )
            turn_record = TurnRecord(
                turn_index=turn_idx,
                user_text=user_text,
                frames=frame_dicts,
                raw_response=model_turn.text,
                parse_error=parse_error,
                action=action,
                executed_steps=outcome.executed_steps,
                execution_error=outcome.execution_error,
                feedback=outcome.feedback,
                verify=verify,
                turn_reward=turn_reward,
                metadata={
                    "output_tokens": model_turn.output_tokens,
                    "intervened": outcome.intervened,
                    "info": dict(outcome.info),
                },
            )
            turns.append(turn_record)
            transitions.append(
                TurnTransition(turn=turn_record, model_turn=model_turn, reward=turn_reward)
            )

            obs = outcome.observation
            prev_priv = curr_priv
            feedback = outcome.feedback or outcome.execution_error
            verify_progress_state = verify.progress
            if isinstance(curr_priv, dict) and isinstance(curr_priv.get("causal_eval"), dict):
                final_progress = float(curr_priv["causal_eval"].get("final_progress", verify.progress))
            else:
                final_progress = verify.progress
            succeeded = verify.terminal_success
            terminated = outcome.terminated or succeeded
            truncated = outcome.truncated
            if terminated or truncated:
                break

        if not aborted and not terminated and not truncated and len(turns) >= self.budget.max_turns:
            truncated = True

        record = EpisodeRecord(
            episode_id=ep_id,
            task=task,
            turns=tuple(turns),
            success=succeeded,
            final_progress=final_progress,
            total_reward=round(sum(t.reward for t in transitions), 6),
            terminated=terminated,
            truncated=truncated,
            metadata={
                **dict(metadata or {}),
                "aborted": aborted,
                "system_prompt": system_prompt,
            },
        )
        if self.sink is not None and not aborted:
            self.sink.write(record)
        return EpisodeRollout(record=record, transitions=tuple(transitions), aborted=aborted)
