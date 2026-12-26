"""Parse wmLLM Fast replies using the native EEF primitives, without a simulator dependency."""

from __future__ import annotations

import re
from dataclasses import dataclass

from wmllm.protocols.action_primitives import parse_step, strict_json
from wmllm.protocols.robot_profile import ARMS

from .protocol import ParseError
from .types import ActionBatch, ParsedCommand

Step = dict[str, tuple[ParsedCommand, ...]]


@dataclass(frozen=True)
class ActionResponse:
    """One subtask and the sequence of actions predicted from the current observation.

    Commands use mm, degrees and absolute normalized openings.
    """

    raw_text: str
    subtask: str
    actions: tuple[Step, ...]

    def to_action_batch(self) -> ActionBatch:
        """Only the current action crosses the execution boundary."""
        return ActionBatch(self.raw_text, self.subtask, self.actions[:1], protocol_id="eef_primitives_v1")


def _text(value, name):
    if not isinstance(value, str) or not value.strip() or not value.isprintable() or value.strip().lower() == "done":
        raise ParseError(f"Invalid {name}")
    return value


def parse_action_response(
    text: str, *, view: str = "control", arms=ARMS
) -> ActionResponse:
    """Parse one Fast JSON reply using the requested task and robot, without guessing either."""
    if view not in ("control", "rotation", "future_action"):
        raise ParseError("Expected control, rotation or future_action")
    if not isinstance(text, str):
        raise ParseError("Expected a JSON string")
    # The same configured arms are checked for every step, including iterator inputs.
    try:
        arms = tuple(arms)
    except TypeError as exc:
        raise ParseError("Expected robot arm names") from exc
    try:
        obj = strict_json(re.sub(r"^\s*<think>\s*</think>\s*", "", text))
    except (ValueError, RecursionError) as exc:
        raise ParseError(f"Invalid Fast JSON: {exc}") from exc
    if type(obj) is not dict or obj.keys() != {"subtask", "actions"}:
        raise ParseError("Expected subtask and actions")
    subtask = _text(obj["subtask"], "subtask")
    actions = obj["actions"]
    if type(actions) is not list or not actions:
        raise ParseError("Expected a nonempty actions array")
    parsed = []
    for i, step in enumerate(actions):
        try:
            commands = parse_step(step, arms)
        except (TypeError, ValueError) as exc:
            raise ParseError(f"Invalid action at step {i}: {exc}") from exc
        parsed.append(commands)
    return ActionResponse(text, subtask, tuple(parsed))
