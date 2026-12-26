"""Direct compact-JSON SPAR V5 control with non-thinking Qwen history."""

import json
import os
from collections import deque
from pathlib import Path

from wmllm.protocols.action_primitives import exact, finite
from wmllm.protocols.eef_delta.fast import (
    CONTROL_ACTION_REPLY, CONTROL_SUBTASK_REPLY, EMPTY_THINK, bare_reply, parse_fast_delta_reply,
    render_fast_delta_system,
)
from wmllm.protocols.robot_profile import ARMS, SINGLE

from .delta_policy import DeltaPolicy
from .model_protocol import identify_family

FAST_DELTA_CHAT_KWARGS = {"enable_thinking": False}
_OBSERVE = "\n\nThe current camera frames follow. "


class FastDeltaPolicy(DeltaPolicy):
    """Use the V4 measured state with V5 prompts and reply validation."""

    def __init__(
        self, *, task, embodiment, arms, frame, reference_point, width_cm, cameras,
        model_family=None, include_subtask: bool = True,
        camera_rules="Use the listed camera order. Do not assume a fixed projection for wrist cameras.",
    ):
        if not isinstance(include_subtask, bool):
            raise ValueError("include_subtask must be a bool")
        self.include_subtask = bool(include_subtask)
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
        instruction = CONTROL_SUBTASK_REPLY if self.include_subtask else CONTROL_ACTION_REPLY
        prefix = json.dumps(self._state(state), allow_nan=False) + _OBSERVE + instruction
        content = []
        for name in self.cameras:
            content.extend([{"type": "text", "text": prefix + f"[{name}]"}, images[name]])
            prefix = ""
        self.pending = {"role": "user", "content": content}
        messages = [{"role": "system", "content": self.system}]
        for user, answer in self.history:
            # Only the 27B template inserts the empty thinking prefix for past turns.
            if self.explicit_prefix:
                answer = dict(answer, content=EMPTY_THINK + answer["content"], reasoning_content="")
            messages.extend((user, answer))
        messages.append(self.pending)
        return messages

    def parse(self, reply):
        delta = parse_fast_delta_reply(reply, view="control", arms=self.arms, require_subtask=self.include_subtask)
        if self.pending is not None:
            answer = {"role": "assistant", "content": bare_reply(reply)}
            self.history.append((self.pending, answer))
            self.pending = None
        return delta
