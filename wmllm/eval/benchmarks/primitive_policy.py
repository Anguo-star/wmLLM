"""SPAR V1/V2 one-step and V3 subtask interfaces for the same physical observations."""

import json
import math
import os
import re
from collections import deque
from pathlib import Path

from wmllm.api.action_response import parse_action_response
from wmllm.protocols.action_primitives import (
    describe_primitives,
    exact,
    parse_step,
    strict_json,
    validate_state,
)
from wmllm.protocols.robot_profile import SINGLE, source_part_keys
from wmllm.protocols.robot_system_prompt import PROTOCOL, _protocol

from .model_protocol import identify_family

PRIMITIVE_CHAT_KWARGS = {"enable_thinking": False}


def _system(protocol, embodiment, arms, frame, reference_point, width_cm, cameras):
    template, actions, tasks = _protocol()
    single = arms == SINGLE
    wording = actions["single"] if single else actions
    task = tasks["control"]
    prompt = template.format(
        embodiment=embodiment,
        arms="one arm" if single else "left and right arms",
        control_arm="the arm" if single else "each arm",
        state_arm="The arm" if single else "Each arm",
        pose_dof=6,
        frame=frame,
        reference_point=reference_point,
        max_width_cm=width_cm,
        feedback="A new observation does not prove success.",
        cameras="\n".join(
            f"- {name}: {description}" for name, description in cameras.items()
        ),
        camera_rules="Wrist views move with their grippers.",
        primitives=describe_primitives(actions["primitives"]),
        execution=wording["execution"],
        history=task["history"],
        instruction=task["instruction"].format(steps=1),
        response=wording["responses"]["action"].format(steps=1),
    )
    if protocol == "spar_steps_v1":
        return prompt
    if protocol != "spar_actions_v3":
        raise ValueError("Unknown SPAR primitive protocol")
    header, sep, _ = prompt.rpartition("\n## EXECUTION\n")
    if not sep:
        raise ValueError("Missing SPAR execution section")
    suffix = (
        (PROTOCOL / "fast_v3.txt")
        .read_text(encoding="utf-8")
        .strip()
        .format(
            motion=(
                "Combine the arm's motions into one target."
                if single
                else "Both arms act in parallel. Combine each arm's motions into one target."
            ),
            commands='one "arm" command array'
            if single
            else '"left" and "right" command arrays',
            history=(
                "Each prior reply describes one subtask. The following observation was recorded "
                "after its entire action sequence. Use it to decide the next subtask."
            ),
            instruction="Identify the current subtask and predict its complete action sequence.",
        )
    )
    return "[ROBOT_CONTROL]\n" + header + "\n" + suffix


class PrimitivePolicy:
    def __init__(
        self,
        model_protocol,
        *,
        task,
        embodiment,
        arms,
        frame,
        reference_point,
        width_cm,
        cameras,
    ):
        # Qwen3.5 omits the history prefix in its chat template. Qwen3.8
        # and Qwen4 insert their own (different) empty thinking blocks.
        folder = os.environ.get("MODEL_DIR")
        config = Path(os.path.expandvars(folder)) / "config.json" if folder else None
        self.explicit_prefix = bool(
            config
            and config.is_file()
            and identify_family(json.loads(config.read_bytes())) == "qwen3_5_9b"
        )
        self.protocol = model_protocol
        self.task = task
        self.arms = tuple(arms)
        self.cameras = tuple(cameras)
        self.width_cm = width_cm
        self.system = _system(
            model_protocol,
            embodiment,
            self.arms,
            frame,
            reference_point,
            width_cm,
            cameras,
        )
        self.history = deque(maxlen=3)
        self.pending = None

    def messages(self, state, images):
        self.pending = None
        exact(images, *self.cameras)
        raw = {}
        for side in self.arms:
            pose, jaw = source_part_keys(side)
            raw[side] = {
                "position_cm": [
                    round(float(state[pose][k]), 1) for k in ("x", "y", "z")
                ],
                "rpy_deg": [
                    round(math.degrees(state[pose][k]), 5)
                    for k in ("roll", "pitch", "yaw")
                ],
                "measured_opening": round(state[jaw]["width"] / self.width_cm, 5),
            }
        validate_state(raw, self.arms)
        content = []
        for name in self.cameras:
            content.extend([{"type": "text", "text": f"[{name}]"}, images[name]])
        measured = json.dumps(raw, separators=(",", ":"), allow_nan=False)
        content.append(
            {"type": "text", "text": f"\nTASK: {self.task}\nCURRENT STATE: {measured}"}
        )
        self.pending = {"role": "user", "content": content}
        return [
            {"role": "system", "content": self.system},
            *(message for pair in self.history for message in pair),
            self.pending,
        ]

    def parse(self, reply):
        text = re.sub(r"^\s*<think>\s*</think>\s*", "", reply).strip()
        if self.protocol == "spar_actions_v3":
            steps = parse_action_response(text, arms=self.arms).actions
        else:
            obj = exact(strict_json(text), "progress", "steps")
            if (
                not isinstance(obj["progress"], str)
                or not obj["progress"].strip()
                or not isinstance(obj["steps"], list)
                or len(obj["steps"]) != 1
            ):
                raise ValueError("SPAR control requires progress and one step")
            try:
                steps = (parse_step(obj["steps"][0], self.arms),)
            except TypeError as exc:
                raise ValueError("Invalid SPAR primitive") from exc
        if self.pending is not None:
            answer = {"role": "assistant", "content": text}
            if self.explicit_prefix:
                answer.update(
                    content="<think>\n\n</think>\n\n" + text, reasoning_content=""
                )
            self.history.append((self.pending, answer))
            self.pending = None
        return steps
