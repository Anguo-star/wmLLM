"""Action protocol parsing, validation, and prompt rendering adapters.

Reuses dataset.fineart_fast rendering utilities so SFT, closed-loop evaluation,
and online RL share one prompt and action contract.
"""

from __future__ import annotations

import json
import math
import re
from decimal import Decimal
from typing import Protocol

from wmllm.dataset.fineart_fast import CAMERAS, render_fast_system, render_fast_user

from .types import ActionBatch, Observation, ParsedCommand, TaskSpec, ThinkMode

COMMAND_ORDER: tuple[tuple[str, str | None], ...] = (
    ("rotate", "roll"),
    ("rotate", "pitch"),
    ("rotate", "yaw"),
    ("move", "x"),
    ("move", "y"),
    ("move", "z"),
    ("grip", None),
)
_NUMBER_RE = r"[+-](?:0|[1-9][0-9]*)(?:\.[0-9]+)?"
_COMMAND_RE = re.compile(rf"(?:(move|rotate) (x|y|z|roll|pitch|yaw)|(grip)) ({_NUMBER_RE})")


class ParseError(ValueError):
    """Raised when a model turn violates the configured action protocol."""


class ActionProtocol(Protocol):
    """Protocol for rendering model prompts and parsing model outputs."""

    protocol_id: str
    position_unit: str

    def render_system(self, *, think_mode: ThinkMode = ThinkMode.FAST) -> str: ...

    def render_user(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        turn: int,
        feedback: str | None = None,
    ) -> str: ...

    def parse_response(
        self,
        raw_text: str,
        *,
        think_mode: ThinkMode = ThinkMode.FAST,
    ) -> ActionBatch: ...


def split_think_and_body(raw_text: str) -> tuple[str, str]:
    """Split optional <think>...</think> prefix from the JSON response body."""
    if not isinstance(raw_text, str):
        raise ParseError(f"Model response must be a string, got {type(raw_text).__name__}")
    text = raw_text.strip()
    if "</think>" in text:
        head, body = text.split("</think>", 1)
        head = head.strip()
        if head.startswith("<think>"):
            head = head[len("<think>") :].strip()
        return head, body.strip()
    if text.startswith("<think>"):
        raise ParseError("Unclosed <think> block in model response")
    return "", text


def _extract_json_object(body: str) -> dict:
    """Parse one strict JSON object, tolerating optional ```json code fences."""
    cleaned = body.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 3 and lines[-1].strip() == "```":
            cleaned = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ParseError(f"Response body is not valid JSON: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ParseError("Response body must be a JSON object")
    return parsed


def _is_valid_primitive_command(cmd: object) -> bool:
    if cmd == "wait":
        return True
    if not isinstance(cmd, str) or not (match := _COMMAND_RE.fullmatch(cmd.strip())):
        return False
    kind, axis, grip, raw_num = match.groups()
    kind = grip or kind
    if (kind, axis) not in COMMAND_ORDER:
        return False
    try:
        val = float(Decimal(raw_num))
    except Exception:
        return False
    return math.isfinite(val) and val != 0.0


def partial_format_score(raw_text: str) -> float:
    """Return a graduated format score in [0.0, 0.85] for invalid outputs.

    Awards 0.0..0.60 for JSON schema structure and 0.0..0.25 for the fraction of
    individual arm commands matching primitive syntax, giving cold-start GRPO
    fine-grained intra-group variance while remaining strictly < 1.0.
    """
    try:
        _, body = split_think_and_body(raw_text)
        payload = _extract_json_object(body)
    except ParseError:
        return 0.0
    score = 0.15
    if "progress" in payload and (
        payload["progress"] is None or isinstance(payload["progress"], str)
    ):
        score += 0.15
    steps = payload.get("steps")
    if isinstance(steps, list) and len(steps) >= 1:
        score += 0.15
        arm_dicts = [s for s in steps if isinstance(s, dict) and {"left", "right"} <= set(s)]
        if arm_dicts:
            score += 0.15 * (len(arm_dicts) / len(steps))
            total_cmds = 0
            valid_cmds = 0
            for step_obj in arm_dicts:
                for arm in ("left", "right"):
                    arm_cmds = step_obj.get(arm)
                    if not isinstance(arm_cmds, list) or not arm_cmds:
                        total_cmds += 1
                        continue
                    for cmd in arm_cmds:
                        total_cmds += 1
                        if _is_valid_primitive_command(cmd):
                            valid_cmds += 1
            if total_cmds > 0:
                score += 0.25 * (valid_cmds / total_cmds)
    return round(min(0.85, score), 4)


class FineARTEeDeltaProtocol:
    """ee_delta_mm_deg_v3 action protocol for dual-arm end-effector control."""

    protocol_id = "ee_delta_mm_deg_v3"

    def __init__(
        self,
        *,
        position_unit: str = "cm",
        allow_null_progress: bool = True,
        robot_prompt: str | None = None,
        arms: tuple[str, ...] = ("left", "right"),
        max_steps_per_turn: int = 12,
        max_move_mm: float = 300.0,
        max_rotate_deg: float = 90.0,
        max_grip_delta_mm: float = 80.0,
    ) -> None:
        if position_unit not in {"mm", "cm"}:
            raise ValueError(f"position_unit must be 'mm' or 'cm', got {position_unit!r}")
        if max_steps_per_turn < 1:
            raise ValueError("max_steps_per_turn must be >= 1")
        self.position_unit = position_unit
        self.allow_null_progress = allow_null_progress
        self.robot_prompt = robot_prompt
        self.arms = arms
        self.max_steps_per_turn = max_steps_per_turn
        self.max_move_mm = max_move_mm
        self.max_rotate_deg = max_rotate_deg
        self.max_grip_delta_mm = max_grip_delta_mm

    def render_system(self, *, think_mode: ThinkMode = ThinkMode.FAST) -> str:
        if self.robot_prompt is not None:
            base = render_fast_system(
                self.robot_prompt,
                allow_null_progress=self.allow_null_progress,
                position_unit=self.position_unit,
            )
        else:
            views = "\n".join(f"{idx}. {name}" for idx, (_, name) in enumerate(CAMERAS, 1))
            progress_rule = (
                'Set "progress" to a short description of the current subtask. Use null if unknown.'
                if self.allow_null_progress
                else 'Set "progress" to a short description of the current subtask.'
            )
            base = "\n\n".join(
                (
                    "Use the current images and robot state to choose the next executable steps.",
                    "ROBOT\nA dual-arm robot with an end effector and a symmetric gripper on each arm.",
                    f"IMAGES\nCamera views appear in this order:\n{views}",
                    f"ACTIONS\nUse move (x/y/z in {self.position_unit}), rotate (roll/pitch/yaw in deg), "
                    "grip (delta in mm), or wait.",
                    "RESPONSE FORMAT\n"
                    + progress_rule
                    + '\n{"progress":"<current subtask>","steps":[{"left":["<command>"],"right":["<command>"]}]}',
                )
            )
        if think_mode == ThinkMode.SLOW_SHORT:
            return (
                base
                + "\n\nTHINKING MODE\nYou may include a concise <think>...</think> block "
                "summarizing target object state, object relations, and verification checks "
                "before the JSON object."
            )
        return base

    def render_user(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        turn: int,
        feedback: str | None = None,
    ) -> str:
        payload: dict = {
            "task": task.instruction,
            "state": observation.to_state_payload(position_unit=self.position_unit),
        }
        if observation.control is not None:
            payload["control"] = observation.control
        return render_fast_user(payload, turn=turn, feedback=feedback)

    def _parse_command(self, command: str) -> ParsedCommand:
        if command == "wait":
            return ParsedCommand(kind="wait", axis=None, value=0.0, unit="")
        if not isinstance(command, str) or not (match := _COMMAND_RE.fullmatch(command.strip())):
            raise ParseError(f"Invalid command syntax: {command!r}")
        kind, axis, grip, raw_num = match.groups()
        kind = grip or kind
        if (kind, axis) not in COMMAND_ORDER:
            raise ParseError(f"Unsupported command/axis: ({kind!r}, {axis!r})")
        val_dec = Decimal(raw_num)
        val = float(val_dec)
        if not math.isfinite(val) or val == 0.0:
            raise ParseError(f"Command value must be finite and nonzero: {command!r}")

        if kind == "move":
            mm_val = val * 10.0 if self.position_unit == "cm" else val
            if abs(mm_val) > self.max_move_mm:
                raise ParseError(
                    f"Move magnitude {mm_val:.2f} mm exceeds safety limit {self.max_move_mm:.2f} mm"
                )
            return ParsedCommand(kind="move", axis=axis, value=mm_val, unit="mm")
        if kind == "rotate":
            if abs(val) > self.max_rotate_deg:
                raise ParseError(
                    f"Rotate magnitude {val:.2f} deg exceeds safety limit {self.max_rotate_deg:.2f} deg"
                )
            return ParsedCommand(kind="rotate", axis=axis, value=val, unit="deg")
        if abs(val) > self.max_grip_delta_mm:
            raise ParseError(
                f"Grip delta {val:.2f} mm exceeds safety limit {self.max_grip_delta_mm:.2f} mm"
            )
        return ParsedCommand(kind="grip", axis=None, value=val, unit="mm")

    def _parse_arm_commands(self, raw_commands: object, arm: str) -> tuple[ParsedCommand, ...]:
        if not isinstance(raw_commands, list) or not 1 <= len(raw_commands) <= len(COMMAND_ORDER):
            raise ParseError(f"Arm {arm!r} expects 1..{len(COMMAND_ORDER)} commands")
        parsed = tuple(self._parse_command(cmd) for cmd in raw_commands)
        if any(cmd.kind == "wait" for cmd in parsed):
            if len(parsed) != 1:
                raise ParseError(f"Arm {arm!r}: 'wait' must be the sole command")
            return parsed
        order = [COMMAND_ORDER.index((cmd.kind, cmd.axis)) for cmd in parsed]
        if order != sorted(set(order)):
            raise ParseError(
                f"Arm {arm!r}: commands must have unique axes in roll/pitch/yaw/x/y/z/grip order"
            )
        return parsed

    def parse_response(
        self,
        raw_text: str,
        *,
        think_mode: ThinkMode = ThinkMode.FAST,
    ) -> ActionBatch:
        reasoning, body = split_think_and_body(raw_text)
        if think_mode == ThinkMode.FAST and reasoning:
            raise ParseError("Non-empty <think> block is not allowed in FAST mode")
        payload = _extract_json_object(body)
        progress = payload.get("progress")
        if progress is not None and not isinstance(progress, str):
            raise ParseError("'progress' must be a string or null")
        if not self.allow_null_progress and (not progress or not progress.strip()):
            raise ParseError("'progress' must be a nonempty string")

        raw_steps = payload.get("steps")
        if not isinstance(raw_steps, list) or not 1 <= len(raw_steps) <= self.max_steps_per_turn:
            raise ParseError(
                f"'steps' must be a list of 1..{self.max_steps_per_turn} action steps"
            )

        parsed_steps: list[dict[str, tuple[ParsedCommand, ...]]] = []
        for idx, step in enumerate(raw_steps):
            if not isinstance(step, dict):
                raise ParseError(f"Step {idx} must be a JSON object")
            unknown_arms = set(step) - set(self.arms)
            if unknown_arms:
                raise ParseError(f"Step {idx} has unknown arm keys: {sorted(unknown_arms)}")
            missing_arms = set(self.arms) - set(step)
            if missing_arms:
                raise ParseError(f"Step {idx} is missing arm keys: {sorted(missing_arms)}")
            parsed_steps.append(
                {arm: self._parse_arm_commands(step[arm], arm) for arm in self.arms}
            )

        return ActionBatch(
            raw_text=raw_text,
            progress=progress,
            steps=tuple(parsed_steps),
            reasoning=reasoning,
            protocol_id=self.protocol_id,
            position_unit=self.position_unit,
        )
