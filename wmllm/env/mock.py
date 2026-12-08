"""Deterministic zero-dependency mock environment for CPU tests and dry runs."""

from __future__ import annotations

import base64
import math
from typing import Any

from wmllm.api.types import (
    ActionBatch,
    ActionChunk,
    ArmState,
    CameraFrame,
    Observation,
    StepOutcome,
    TaskSpec,
)
from wmllm.dataset.fineart_fast import CAMERAS

from .registry import register_env_backend

# Minimal valid 1x1 RGB PNG (inline base64) so image pipelines work with zero disk assets.
_TINY_PNG_B64 = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010802000000907753de"
        "0000000c4944415408d763f8cfc000000301010018dd8db00000000049454e44ae426082"
    )
).decode("ascii")


class MockEnvBackend:
    """Simulates a deterministic dual-arm pick-and-place state machine.

    Right arm starts at (0, 0, 100) mm with gripper open at 40 mm.
    Target object sits at (100, 0, 20) mm; target bin sits at (100, 100, 20) mm.
    - Approach: right arm within 30 mm of object
    - Grasp: close gripper <= 15 mm while approached
    - Lift: raise right arm z >= 80 mm while grasped
    - Place: move within 30 mm of bin and open gripper >= 30 mm
    """

    name = "mock"

    def __init__(self, *, max_steps: int = 20) -> None:
        self.max_steps = max_steps
        self._step_index = 0
        self._left = [0.0, -100.0, 100.0]
        self._right = [0.0, 0.0, 100.0]
        self._left_grip = 40.0
        self._right_grip = 40.0
        self._object_pos = [100.0, 0.0, 20.0]
        self._bin_pos = [100.0, 100.0, 20.0]
        self._initial_dist = self._dist(self._right, self._object_pos)
        self._grasped = False
        self._lifted = False
        self._placed = False

    def _dist(self, a: list[float], b: list[float]) -> float:
        return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))

    def _make_observation(self) -> Observation:
        frames = tuple(
            CameraFrame(
                camera=cam_id,
                image_base64=_TINY_PNG_B64,
                mime_type="image/png",
                width=1,
                height=1,
                timestamp_s=round(self._step_index * 0.5, 3),
            )
            for cam_id, _ in CAMERAS
        )
        return Observation(
            step_index=self._step_index,
            frames=frames,
            arms={
                "left": ArmState(tuple(self._left), (0.0, 0.0, 0.0, 1.0), self._left_grip),
                "right": ArmState(tuple(self._right), (0.0, 0.0, 0.0, 1.0), self._right_grip),
            },
            timestamp_s=round(self._step_index * 0.5, 3),
        )

    def reset(self, task: TaskSpec) -> Observation:
        del task
        self._step_index = 0
        self._left = [0.0, -100.0, 100.0]
        self._right = [0.0, 0.0, 100.0]
        self._left_grip = 40.0
        self._right_grip = 40.0
        self._object_pos = [100.0, 0.0, 20.0]
        self._bin_pos = [100.0, 100.0, 20.0]
        self._initial_dist = self._dist(self._right, self._object_pos)
        self._grasped = False
        self._lifted = False
        self._placed = False
        return self._make_observation()

    def _apply_arm(self, pos: list[float], grip: float, commands: tuple) -> float:
        axis_idx = {"x": 0, "y": 1, "z": 2}
        for cmd in commands:
            if cmd.kind == "move" and cmd.axis in axis_idx:
                pos[axis_idx[cmd.axis]] += cmd.value
            elif cmd.kind == "grip":
                grip = max(0.0, min(50.0, grip + cmd.value))
        return grip

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        if isinstance(action, ActionChunk):
            if action.batch is None:
                raise ValueError("MockEnvBackend expects an EE_DELTA ActionChunk with batch")
            batch = action.batch
        else:
            batch = action
        executed = 0
        for step in batch.steps:
            self._left_grip = self._apply_arm(self._left, self._left_grip, step["left"])
            self._right_grip = self._apply_arm(self._right, self._right_grip, step["right"])
            executed += 1
            self._step_index += 1

            if not self._grasped:
                if self._dist(self._right, self._object_pos) <= 30.0 and self._right_grip <= 15.0:
                    self._grasped = True
            if self._grasped:
                self._object_pos = list(self._right)
                if self._right[2] >= 80.0:
                    self._lifted = True
                if self._right_grip >= 30.0:
                    self._grasped = False
                    if self._dist(self._object_pos, self._bin_pos) <= 35.0:
                        self._placed = True

        succeeded = self._placed
        truncated = not succeeded and self._step_index >= self.max_steps
        feedback = (
            "Object placed in target bin."
            if succeeded
            else f"Executed {executed} step(s); grasped={self._grasped}, lifted={self._lifted}."
        )
        return StepOutcome(
            observation=self._make_observation(),
            executed_steps=executed,
            terminated=succeeded,
            truncated=truncated,
            success=succeeded,
            feedback=feedback,
        )

    def privileged_state(self) -> dict[str, Any]:
        dist = self._dist(self._right, self._object_pos)
        span = max(1e-6, self._initial_dist - 30.0)
        approach_score = (
            1.0 if (self._grasped or self._placed) else max(0.0, min(1.0, (self._initial_dist - dist) / span))
        )
        return {
            "approach_score": round(approach_score, 4),
            "grasped": self._grasped or self._placed,
            "lifted": self._lifted or self._placed,
            "placed": self._placed,
            "task_success": self._placed,
            "object_pos_mm": list(self._object_pos),
            "bin_pos_mm": list(self._bin_pos),
        }

    def close(self) -> None:
        return None


register_env_backend("mock", MockEnvBackend)
