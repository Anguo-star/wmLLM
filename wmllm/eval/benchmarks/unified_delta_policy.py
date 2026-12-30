"""Closed-loop control with one history entry per executed decision."""

from collections.abc import Sequence

from wmllm.protocols.action_primitives import exact
from wmllm.protocols.eef_delta.unified import (
    UnifiedControlReply,
    canonical_executed_reply,
    control_request,
    format_assistant_turn,
    parse_unified_delta_reply,
    render_unified_delta_system,
    render_unified_user_prefix,
    validate_feedback,
)

from .fast_delta_policy import FastDeltaPolicy

UNIFIED_FAST_CHAT_KWARGS = {"enable_thinking": False}
UNIFIED_COT_CHAT_KWARGS = {"enable_thinking": True, "reasoning_effort": "medium"}


class UnifiedDeltaPolicy(FastDeltaPolicy):
    """Share DeltaPolicy measurements and FastDeltaPolicy's Qwen template detection."""

    def __init__(
        self, *, task, embodiment, arms, frame, reference_point, width_cm, cameras,
        model_family=None, include_subtask: bool = True, think_mode: str = "fast",
        mode: str = "adaptive", include_feedback: bool = True, max_actions: int = 4,
        camera_rules="Use the listed camera order. Do not assume a fixed projection for wrist cameras.",
    ):
        super().__init__(
            task=task, embodiment=embodiment, arms=arms, frame=frame, reference_point=reference_point,
            width_cm=width_cm, cameras=cameras, model_family=model_family, include_subtask=include_subtask,
            camera_rules=camera_rules,
        )
        if type(include_feedback) is not bool:
            raise ValueError("include_feedback must be a bool")
        self.mode = mode
        self.think_mode = think_mode
        self.include_feedback = include_feedback
        self.next_feedback = None
        self.max_actions = max_actions
        self.instruction, self.allowed_kinds = control_request(mode, include_subtask, max_actions)
        self.system = render_unified_delta_system(
            task=task, width=width_cm, think_mode=think_mode,
            robot={"arms": self.arms, "frame": frame, "reference_point": reference_point,
                   "embodiment": embodiment, "camera_rules": camera_rules},
            cameras="\n".join(f"- {name}: {description}" for name, description in cameras.items()),
        )

    @property
    def chat_kwargs(self):
        return UNIFIED_COT_CHAT_KWARGS if self.think_mode == "cot" else UNIFIED_FAST_CHAT_KWARGS

    def messages(self, state, images, *, feedback=None):
        self.pending = None
        exact(images, *self.cameras)
        receipt = feedback if feedback is not None else self.next_feedback
        prefix = render_unified_user_prefix(
            self._state(state), instruction=self.instruction,
            feedback=receipt if self.include_feedback else None, arms=self.arms,
        )
        content = []
        for name in self.cameras:
            content.extend([{"type": "text", "text": prefix + f"[{name}]"}, images[name]])
            prefix = ""
        self.next_feedback = None
        self.pending = {"role": "user", "content": content}
        return [
            {"role": "system", "content": self.system},
            *(message for pair in self.history for message in pair),
            self.pending,
        ]

    def parse_plan(self, reply) -> UnifiedControlReply:
        return parse_unified_delta_reply(
            reply, arms=self.arms, require_subtask=self.include_subtask, think_mode=self.think_mode,
            allowed_kinds=self.allowed_kinds, max_actions=self.max_actions,
        )

    def record_execution(self, parsed: UnifiedControlReply, executed_steps: Sequence[dict],
                         *, feedback: dict | None = None) -> None:
        if tuple(executed_steps) != parsed.steps[:len(executed_steps)]:
            raise ValueError("Executed steps must be a prefix of the plan")
        receipt = validate_feedback(feedback, arms=self.arms) if self.include_feedback else None
        if receipt and (receipt["planned_steps"] != len(parsed.steps)
                        or receipt["executed_steps"] != len(executed_steps)):
            raise ValueError("Receipt does not match the executed plan")
        if self.pending is not None:
            canonical = canonical_executed_reply(
                subtask=parsed.subtask, executed_steps=executed_steps, arms=self.arms,
                include_subtask=self.include_subtask, prefer_actions=self.mode == "actions",
            )
            answer = format_assistant_turn(
                canonical, think_mode=self.think_mode, reasoning=parsed.reasoning,
                explicit_empty_think=self.explicit_prefix,
            )
            self.history.append((self.pending, answer))
        self.next_feedback = receipt or None
        self.pending = None

    def parse(self, reply):
        """Convenience for callers that execute the entire plan without interruption."""
        parsed = self.parse_plan(reply)
        self.record_execution(parsed, parsed.steps)
        if len(parsed.steps) == 1 and self.mode in ("fast", "rollout"):
            return parsed.steps[0]
        return parsed.steps
