"""SPAR V4 control turns for single- and dual-arm benchmark workers."""

import json
from collections import deque

from wmllm.protocols.action_primitives import exact, finite
from wmllm.protocols.eef_delta import parse_delta_reply, render_delta_system
from wmllm.protocols.robot_profile import ARMS, SINGLE, source_part_keys

# V4 supervises the suffix after <think>\n, including the closing tag and JSON.
DELTA_CHAT_KWARGS = {
    "enable_thinking": True,
    "preserve_thinking": False,
    "reasoning_effort": "medium",
}
_OBSERVE = "\n\nThe current camera frames follow. End your response with one json block containing the next action."
_POSE = ("x", "y", "z", "roll", "pitch", "yaw")


def with_execution_note(messages, note):
    """Annotate only the outgoing turn. The original observation becomes history."""
    if not note:
        return messages
    current = messages[-1]
    first, *rest_parts = current["content"]
    state_json, sep, rest = first["text"].partition("\n\n")
    if not sep:
        raise ValueError("Unexpected delta observation format")
    text = f"{state_json}\n\n{note}\n\n{rest}"
    return [*messages[:-1], dict(current, content=[dict(first, text=text), *rest_parts])]


def _number(value, digits):
    if not finite(value):
        raise ValueError("Expected finite measured coordinates")
    rounded = round(value, digits)
    return int(rounded) if rounded == int(rounded) else rounded


def _answer(reply):
    text = reply.strip()
    if text.startswith("<think>"):
        text = text[len("<think>") :]
        if "</think>" not in text:
            raise ValueError("Unclosed thinking block")
    reasoning, _, body = text.rpartition("</think>")
    if "<think>" in text or "</think>" in reasoning:
        raise ValueError("Ambiguous thinking block")
    return reasoning.strip(), body.strip()


class DeltaPolicy:
    """Retain only observed turns with valid control replies in this episode."""

    def __init__(
        self, *, task, embodiment, arms, frame, reference_point, width_cm, cameras
    ):
        self.arms = tuple(arms)
        if (
            self.arms not in (ARMS, SINGLE)
            or not finite(width_cm)
            or width_cm <= 0
            or not cameras
        ):
            raise ValueError("Invalid EEF control profile")
        self.width_cm = width_cm
        self.cameras = tuple(cameras)
        self.history = deque(maxlen=3)
        self.pending = None
        self.system = render_delta_system(
            view="control",
            tag="[ROBOT_CONTROL]",
            task=task,
            width=width_cm,
            robot={
                "arms": self.arms,
                "frame": frame,
                "reference_point": reference_point,
                "embodiment": embodiment,
                "camera_rules": "Use the listed camera order. Do not assume a fixed projection for wrist cameras.",
            },
            cameras="\n".join(
                f"- {name}: {description}" for name, description in cameras.items()
            ),
        )

    def _state(self, state):
        parts = [source_part_keys(side) for side in self.arms]
        exact(state, *(key for pair in parts for key in pair))
        measured = {}
        for pose, _ in parts:
            arm = exact(state[pose], *_POSE)
            measured[pose] = {
                key: _number(arm[key], 1 if key in ("x", "y", "z") else 2)
                for key in _POSE
            }
        for _, gripper in parts:
            width = exact(state[gripper], "width")["width"]
            if not finite(width) or not 0 <= width <= self.width_cm:
                raise ValueError("Measured width outside gripper range")
            measured[gripper] = {"width": _number(width, 1)}
        return measured

    def messages(self, state, images):
        self.pending = None
        exact(images, *self.cameras)
        prefix = json.dumps(self._state(state), allow_nan=False) + _OBSERVE
        content = []
        for name in self.cameras:
            content.extend(
                [{"type": "text", "text": prefix + f"[{name}]"}, images[name]]
            )
            prefix = ""
        self.pending = {"role": "user", "content": content}
        return [
            {"role": "system", "content": self.system},
            *(message for pair in self.history for message in pair),
            self.pending,
        ]

    def parse(self, reply):
        reasoning, body = _answer(reply)
        delta = parse_delta_reply(body, view="control", arms=self.arms)
        if self.pending is not None:
            if not body.startswith("```json\n"):
                body = f"```json\n{body}\n```"
            # Qwen3.5 drops past reasoning, Qwen3.8 inserts it. Store the exact
            # training turn once, disabling reinsertion for already formatted history.
            content = f"<think>\n{reasoning}\n</think>\n\n{body}"
            answer = {
                "role": "assistant",
                "content": content,
                "reasoning_content": reasoning,
            }
            self.history.append((self.pending, answer))
            self.pending = None
        return delta
