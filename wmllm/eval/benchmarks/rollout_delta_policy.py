"""V6 closed-loop control. Only the first action enters the executed history."""

from wmllm.protocols.eef_delta.rollout import (
    parse_rollout_delta_reply,
    rollout_system,
    rollout_user,
)

from .fast_delta_policy import FastDeltaPolicy


class RolloutDeltaPolicy(FastDeltaPolicy):
    def __init__(self, *, mode: str = "fast", include_subtask: bool = True, **profile):
        if mode not in ("fast", "rollout"):
            raise ValueError("Expected fast or rollout mode")
        super().__init__(include_subtask=include_subtask, **profile)
        self.mode = mode
        self.system = rollout_system(self.system)

    def messages(self, state, images):
        messages = super().messages(state, images)
        if self.mode == "rollout":
            # Keep the original Fast request in self.pending for the next observation.
            first, *rest = self.pending["content"]
            prompt = dict(first, text=rollout_user(first["text"], self.include_subtask))
            messages[-1] = dict(self.pending, content=[prompt, *rest])
        return messages

    def parse(self, reply):
        if self.mode == "fast":
            return super().parse(reply)
        delta, fast = parse_rollout_delta_reply(reply, arms=self.arms, require_subtask=self.include_subtask)
        if self.pending is not None:
            self.history.append((self.pending, {"role": "assistant", "content": fast}))
            self.pending = None
        return delta
