"""Lightweight embodied agent orchestrator (`direct` fast act, `predict_replan`, and `lookahead`).

Owns task understanding, structured `WorldState` memory, bounded multimodal context,
and single-shot format retry, while delegating inference to swappable backends.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from typing import Any

from wmllm.agent.backends.openai_api import PolicyClient
from wmllm.api.protocol import (
    ActionProtocol,
    FineARTEeDeltaProtocol,
    ParseError,
    split_think_and_body,
)
from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    AgentMode,
    FuturePrediction,
    FutureSimulator,
    Observation,
    TaskSpec,
    ThinkMode,
    WorldState,
)
from wmllm.workflow.context import ContextBudget, ContextWindow

WorldModelFn = Callable[[TaskSpec, Observation, str | None, WorldState], WorldState]

_WORLD_STATE_SYSTEM_PROMPT = """You are an embodied world-state and outcome predictor for a dual-arm robot.
Given the current camera views, task instruction, robot state, and optional execution feedback, output ONE strict JSON object with this schema:
{
  "subtask": "<current subtask or stage>",
  "held_by": {"left": "<object_name_or_null>", "right": "<object_name_or_null>"},
  "relations": [["<subject>", "<predicate>", "<object>"]],
  "predicted_outcome": "<expected physical transition or next milestone>",
  "failure_reason": "<detected error / risk or null>"
}
Return only valid JSON."""


def parse_world_state_response(raw_text: str, *, fallback: WorldState | None = None) -> WorldState:
    """Parse a structured DESCRIBE/PREDICT JSON response into a WorldState."""
    try:
        _, body = split_think_and_body(raw_text)
        cleaned = body.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()
            if len(lines) >= 3 and lines[-1].strip() == "```":
                cleaned = "\n".join(lines[1:-1]).strip()
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return WorldState.from_dict(data, raw_text=raw_text)
    except Exception:
        pass
    if fallback is not None:
        return fallback
    return WorldState(raw_text=raw_text)


class VlmWorldStatePredictor:
    """Default language-native DESCRIBE + PREDICT world-state estimator using a PolicyClient."""

    def __init__(
        self,
        client: PolicyClient,
        *,
        position_unit: str = "cm",
    ) -> None:
        self.client = client
        self.position_unit = position_unit

    def __call__(
        self,
        task: TaskSpec,
        observation: Observation,
        feedback: str | None,
        prev_state: WorldState,
    ) -> WorldState:
        lines = [
            "\n".join("<image>" for _ in observation.frames),
            f"TASK\n{task.instruction}",
            f"ROBOT STATE\n{json.dumps(observation.to_state_payload(self.position_unit), ensure_ascii=False)}",
        ]
        if prev_state.to_prompt_summary():
            lines.append(f"PREVIOUS WORLD STATE\n{prev_state.to_prompt_summary()}")
        if feedback:
            lines.append(f"EXECUTION FEEDBACK\n{feedback}")
        lines.append("Describe current object states/relations and predict the next transition.")

        messages = [
            {"role": "system", "content": _WORLD_STATE_SYSTEM_PROMPT},
            {"role": "user", "content": "\n\n".join(lines)},
        ]
        resp = self.client.generate(messages, observation.frames, turn_index=max(1, observation.step_index))
        return parse_world_state_response(resp.text, fallback=prev_state)


class EmbodiedAgent:
    """Unified embodied VLM agent supporting fast direct control and world-model replanning."""

    def __init__(
        self,
        client: PolicyClient,
        *,
        name: str | None = None,
        protocol: ActionProtocol | None = None,
        mode: AgentMode | str = AgentMode.DIRECT,
        think_mode: ThinkMode | str = ThinkMode.FAST,
        budget: ContextBudget | None = None,
        world_model: WorldModelFn | None = None,
        future_simulator: FutureSimulator | None = None,
        max_lookahead_trials: int = 2,
        predict_every_n_turns: int = 1,
        predict_on_feedback: bool = True,
        retry_on_parse_error: bool = True,
    ) -> None:
        self.client = client
        self.mode = AgentMode(mode)
        self.think_mode = ThinkMode(think_mode)
        self.protocol: ActionProtocol = protocol or FineARTEeDeltaProtocol()
        self.name = name or f"wmllm:{getattr(client, 'model_name', 'vlm')}:{self.mode.value}"
        self.budget = budget or ContextBudget(think_mode=self.think_mode)
        if self.budget.think_mode != self.think_mode:
            self.budget = dataclasses.replace(self.budget, think_mode=self.think_mode)
        self.world_model: WorldModelFn = world_model or VlmWorldStatePredictor(
            client, position_unit=self.protocol.position_unit
        )
        if future_simulator is not None:
            self.future_simulator: FutureSimulator | None = future_simulator
        elif self.mode == AgentMode.LOOKAHEAD:
            from wmllm.agent.world_model import VlmFutureSimulator

            self.future_simulator = VlmFutureSimulator(
                client, position_unit=self.protocol.position_unit
            )
        else:
            self.future_simulator = None
        self.max_lookahead_trials = max(1, int(max_lookahead_trials))
        self.predict_every_n_turns = max(1, int(predict_every_n_turns))
        self.predict_on_feedback = bool(predict_on_feedback)
        self.retry_on_parse_error = bool(retry_on_parse_error)

        self.turn_index: int = 0
        self.world_state: WorldState = WorldState()
        self.last_future_prediction: FuturePrediction | None = None
        self._window = ContextWindow(
            self.protocol.render_system(think_mode=self.think_mode),
            self.budget,
        )

    def reset(self, task: TaskSpec | None = None) -> None:
        del task
        self.turn_index = 0
        self.world_state = WorldState()
        self.last_future_prediction = None
        self._window = ContextWindow(
            self.protocol.render_system(think_mode=self.think_mode),
            self.budget,
        )

    def _should_run_world_model(self, feedback: str | None) -> bool:
        if self.mode != AgentMode.PREDICT_REPLAN:
            return False
        if self.turn_index == 1:
            return True
        if feedback and self.predict_on_feedback:
            return True
        return (self.turn_index - 1) % self.predict_every_n_turns == 0

    def _compose_feedback(self, feedback: str | None) -> str | None:
        pieces: list[str] = []
        if feedback:
            pieces.append(feedback)
        if self.mode == AgentMode.PREDICT_REPLAN:
            summary = self.world_state.to_prompt_summary()
            if summary:
                pieces.append(f"[WORLD_STATE] {summary}")
        return "\n".join(pieces) if pieces else None

    def _generate_and_parse(
        self,
        messages: list[dict[str, str]],
        frames: list[Any],
    ) -> tuple[ActionBatch, str, bool]:
        resp = self.client.generate(messages, frames, turn_index=self.turn_index)
        raw_text = resp.text
        try:
            return (
                self.protocol.parse_response(raw_text, think_mode=self.think_mode),
                raw_text,
                False,
            )
        except ParseError as first_err:
            if not self.retry_on_parse_error:
                raise
            retry_prompt = (
                f"Invalid action output ({first_err}). "
                "Return ONLY one valid JSON action object matching the required schema."
            )
            retry_messages = list(messages) + [
                {"role": "assistant", "content": raw_text},
                {"role": "user", "content": retry_prompt},
            ]
            retry_resp = self.client.generate(
                retry_messages, frames, turn_index=self.turn_index
            )
            raw_text = retry_resp.text
            batch = self.protocol.parse_response(raw_text, think_mode=self.think_mode)
            return batch, raw_text, True

    def act(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        feedback: str | None = None,
    ) -> ActionChunk:
        self.turn_index += 1
        if self._should_run_world_model(feedback):
            self.world_state = self.world_model(
                task, observation, feedback, self.world_state
            )

        effective_feedback = self._compose_feedback(feedback)
        user_text = self.protocol.render_user(
            task,
            observation,
            turn=self.turn_index,
            feedback=effective_feedback,
        )
        self._window.push_observation(user_text, observation.frames)
        base_messages, frames = self._window.build_model_inputs()

        working_messages = list(base_messages)
        try:
            batch, raw_text, format_retried = self._generate_and_parse(working_messages, frames)
        except Exception:
            self._window.discard_pending()
            raise
        lookahead_trials = 0
        future_pred: FuturePrediction | None = None

        if self.mode == AgentMode.LOOKAHEAD and self.future_simulator is not None:
            for trial in range(self.max_lookahead_trials):
                lookahead_trials = trial + 1
                candidate = ActionChunk.from_batch(batch)
                try:
                    future_pred = self.future_simulator.simulate(task, observation, candidate)
                except Exception:
                    self._window.discard_pending()
                    raise
                if future_pred.acceptable or trial + 1 >= self.max_lookahead_trials:
                    break
                reason = future_pred.critique or "Predicted unsafe or ineffective outcome."
                working_messages = working_messages + [
                    {"role": "assistant", "content": raw_text},
                    {
                        "role": "user",
                        "content": (
                            f"[FUTURE_LOOKAHEAD_REJECTED] {reason}\n"
                            "Propose a corrected JSON action object that avoids this issue."
                        ),
                    },
                ]
                try:
                    batch, raw_text, step_retried = self._generate_and_parse(working_messages, frames)
                except Exception:
                    self._window.discard_pending()
                    raise
                format_retried = format_retried or step_retried

        self._window.record_assistant(raw_text)
        self.last_future_prediction = future_pred

        if future_pred is not None and future_pred.next_state.to_prompt_summary():
            self.world_state = future_pred.next_state
        elif batch.progress:
            self.world_state = WorldState(
                subtask=batch.progress,
                held_by=dict(self.world_state.held_by),
                relations=self.world_state.relations,
                predicted_outcome=self.world_state.predicted_outcome,
                failure_reason=None,
                confidence=self.world_state.confidence,
                raw_text=self.world_state.raw_text,
            )

        meta: dict[str, Any] = {
            "turn_index": self.turn_index,
            "agent_mode": self.mode.value,
            "format_retried": format_retried,
            "world_state": self.world_state.to_dict(),
            "user_text": user_text,
            "system_prompt": self._window.system_prompt,
        }
        if future_pred is not None:
            meta["lookahead_trials"] = lookahead_trials
            meta["future_prediction"] = future_pred.to_dict()
        return ActionChunk.from_batch(batch, metadata=meta)
