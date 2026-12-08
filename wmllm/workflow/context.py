"""Multi-turn conversation and visual-history budget controller."""

from __future__ import annotations

from dataclasses import dataclass

from wmllm.api.types import CameraFrame, ThinkMode


@dataclass(frozen=True)
class ContextBudget:
    """Explicit multi-turn context bounds to keep RL/eval rollouts tractable."""

    max_turns: int = 8
    max_history_turns: int = 2
    keep_images_for_last_k_turns: int = 1
    think_mode: ThinkMode = ThinkMode.FAST

    def __post_init__(self) -> None:
        if self.max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if self.max_history_turns < 0:
            raise ValueError("max_history_turns must be >= 0")
        if self.keep_images_for_last_k_turns < 1:
            raise ValueError("keep_images_for_last_k_turns must be >= 1")


@dataclass(frozen=True)
class _StoredTurn:
    user_text: str
    frames: tuple[CameraFrame, ...]
    assistant_text: str | None = None


class ContextWindow:
    """Maintains a bounded multi-turn message + image window for one episode."""

    def __init__(self, system_prompt: str, budget: ContextBudget) -> None:
        self.system_prompt = system_prompt
        self.budget = budget
        self._turns: list[_StoredTurn] = []

    @property
    def num_completed_turns(self) -> int:
        return sum(1 for turn in self._turns if turn.assistant_text is not None)

    def push_observation(self, user_text: str, frames: tuple[CameraFrame, ...]) -> None:
        if self._turns and self._turns[-1].assistant_text is None:
            raise RuntimeError("Cannot push a new observation before recording assistant output")
        self._turns.append(_StoredTurn(user_text=user_text, frames=frames))

    def record_assistant(self, assistant_text: str) -> None:
        if not self._turns or self._turns[-1].assistant_text is not None:
            raise RuntimeError("No pending user observation to pair with assistant output")
        last = self._turns[-1]
        self._turns[-1] = _StoredTurn(
            user_text=last.user_text,
            frames=last.frames,
            assistant_text=assistant_text,
        )

    def discard_pending(self) -> None:
        """Remove an unpaired user observation if generation failed before an assistant reply."""
        if self._turns and self._turns[-1].assistant_text is None:
            self._turns.pop()

    def build_model_inputs(self) -> tuple[list[dict[str, str]], list[CameraFrame]]:
        """Build bounded chat messages and ordered CameraFrames for the current turn."""
        if not self._turns:
            raise RuntimeError("ContextWindow has no turns")
        window_size = 1 + self.budget.max_history_turns
        active_turns = self._turns[-window_size:]
        image_cutoff = len(active_turns) - self.budget.keep_images_for_last_k_turns

        messages: list[dict[str, str]] = [{"role": "system", "content": self.system_prompt}]
        ordered_frames: list[CameraFrame] = []
        for idx, turn in enumerate(active_turns):
            keep_images = idx >= image_cutoff
            if keep_images:
                messages.append({"role": "user", "content": turn.user_text})
                ordered_frames.extend(turn.frames)
            else:
                stripped = "\n".join(
                    line for line in turn.user_text.splitlines() if line.strip() != "<image>"
                ).strip()
                messages.append(
                    {
                        "role": "user",
                        "content": "[Earlier images omitted to fit context budget]\n" + stripped,
                    }
                )
            if turn.assistant_text is not None:
                messages.append({"role": "assistant", "content": turn.assistant_text})
        return messages, ordered_frames
