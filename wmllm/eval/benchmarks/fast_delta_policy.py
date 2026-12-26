"""Direct compact-JSON SPAR V5 control with non-thinking Qwen history."""

import json
import os
import re
from collections import deque
from pathlib import Path

from wmllm.protocols.action_primitives import exact, finite, strict_json
from wmllm.protocols.eef_delta import parse_delta_reply
from wmllm.protocols.eef_delta.fast import CONTROL_REPLY, EMPTY_THINK, render_fast_delta_system
from wmllm.protocols.robot_profile import ARMS, SINGLE

from .delta_policy import DeltaPolicy
from .model_protocol import identify_family

FAST_DELTA_CHAT_KWARGS = {"enable_thinking": False}
_OBSERVE = "\n\nThe current camera frames follow. " + CONTROL_REPLY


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
        text = re.sub(r"^<think>\s*</think>", "", reply.strip(), count=1).strip()
        # The shared delta parser also accepts fenced V4 replies. Require bare JSON first.
        strict_json(text)
        delta = parse_delta_reply(text, view="control", arms=self.arms)
        if self.pending is not None:
            answer = {"role": "assistant", "content": text}
            if self.explicit_prefix:
                answer.update(content=EMPTY_THINK + text, reasoning_content="")
            self.history.append((self.pending, answer))
            self.pending = None
        return delta
