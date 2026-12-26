"""Direct compact-JSON SPAR V5 control with non-thinking Qwen history."""

import json
import os
from collections import deque
from pathlib import Path

from wmllm.protocols.action_primitives import exact, finite
from wmllm.protocols.eef_delta.fast import (
    CONTROL_SUBTASK_REPLY, EMPTY_THINK, bare_reply, parse_fast_delta_reply, render_fast_delta_system,
)
from wmllm.protocols.robot_profile import ARMS, SINGLE

from .delta_policy import DeltaPolicy
from .model_protocol import identify_family

FAST_DELTA_CHAT_KWARGS = {"enable_thinking": False}
_OBSERVE = "\n\nThe current camera frames follow. " + CONTROL_SUBTASK_REPLY


class FastDeltaPolicy(DeltaPolicy):
    """Use the V4 measured state with V5 prompts and reply validation."""

    def __init__(
        self, *, task, embodiment, arms, frame, reference_point, width_cm, cameras,
        model_family=None,
        camera_rules="Use the listed camera order. Do not assume a fixed projection for wrist cameras.",
    ):
        self.arms = tuple(arms)
        if self.arms not in (ARMS, SINGLE) or not finite(width_cm) or width_cm <= 0 or not cameras:
            raise ValueError("Invalid EEF control profile")
        folder = os.environ.get("MODEL_DIR")
        if model_family is None and folder:
            config = Path(os.path.expandvars(folder)) / "config.json"
            if config.is_file():
                model_family = identify_family(json.loads(config.read_bytes()))
        self.explicit_prefix = model_family == "qwen3_5_9b"
        self.width_cm = width_cm
        self.cameras = tuple(cameras)
        self.history = deque(maxlen=3)
        self.pending = None
        self.system = render_fast_delta_system(
            view="control", tag="[ROBOT_CONTROL]", task=task, width=width_cm,
            robot={"arms": self.arms, "frame": frame, "reference_point": reference_point,
                   "embodiment": embodiment, "camera_rules": camera_rules},
            cameras="\n".join(f"- {name}: {description}" for name, description in cameras.items()),
        )

    def messages(self, state, images):
        self.pending = None
        exact(images, *self.cameras)
        prefix = json.dumps(self._state(state), allow_nan=False) + _OBSERVE
        content = []
        for name in self.cameras:
            content.extend([{"type": "text", "text": prefix + f"[{name}]"}, images[name]])
            prefix = ""
        self.pending = {"role": "user", "content": content}
        return [
            {"role": "system", "content": self.system},
            *(message for pair in self.history for message in pair),
            self.pending,
        ]

    def parse(self, reply):
        delta = parse_fast_delta_reply(reply, view="control", arms=self.arms, require_subtask=True)
        if self.pending is not None:
            text = bare_reply(reply)
            answer = {"role": "assistant", "content": text}
            if self.explicit_prefix:
                answer.update(content=EMPTY_THINK + text, reasoning_content="")
            self.history.append((self.pending, answer))
            self.pending = None
        return delta
