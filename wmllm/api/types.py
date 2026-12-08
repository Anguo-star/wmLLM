"""Immutable data contracts shared across closed-loop eval, RL, and logging."""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from enum import Enum
from typing import Any, Protocol


class ThinkMode(str, Enum):
    """Supported model reasoning modes during closed-loop execution."""

    FAST = "fast"
    SLOW_SHORT = "slow_short"


@dataclass(frozen=True)
class TaskSpec:
    """Identifies one episode task and deterministic reset configuration."""

    task_id: str
    instruction: str
    env_name: str = "mock"
    seed: int = 0
    layout_index: int = 0
    init_kwargs: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "instruction": self.instruction,
            "env_name": self.env_name,
            "seed": self.seed,
            "layout_index": self.layout_index,
            "init_kwargs": dict(self.init_kwargs),
            "metadata": dict(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TaskSpec:
        return cls(
            task_id=str(data["task_id"]),
            instruction=str(data["instruction"]),
            env_name=str(data.get("env_name", "mock")),
            seed=int(data.get("seed", 0)),
            layout_index=int(data.get("layout_index", 0)),
            init_kwargs=dict(data.get("init_kwargs") or {}),
            metadata=dict(data.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CameraFrame:
    """One camera observation frame stored either by file path or encoded bytes."""

    camera: str
    path: str | None = None
    image_base64: str | None = None
    mime_type: str = "image/jpeg"
    width: int | None = None
    height: int | None = None
    timestamp_s: float | None = None

    def __post_init__(self) -> None:
        if not self.camera:
            raise ValueError("CameraFrame.camera must be nonempty")
        if self.path is None and self.image_base64 is None:
            raise ValueError(
                f"CameraFrame({self.camera!r}) requires either path or image_base64"
            )

    def to_metadata_dict(self) -> dict[str, Any]:
        return {
            "camera": self.camera,
            "path": self.path,
            "mime_type": self.mime_type,
            "width": self.width,
            "height": self.height,
            "timestamp_s": self.timestamp_s,
            "has_inline_image": self.image_base64 is not None,
        }


@dataclass(frozen=True)
class ArmState:
    """Proprioceptive state for one arm in world coordinates."""

    position_mm: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    carriage_mm: float

    def to_payload_dict(self, position_unit: str = "mm") -> dict[str, Any]:
        if position_unit == "cm":
            pos = [
                float(Decimal(str(round(v, 2))) * Decimal("0.1"))
                for v in self.position_mm
            ]
            key = "position_cm"
        elif position_unit == "mm":
            pos = [round(v, 2) for v in self.position_mm]
            key = "position_mm"
        else:
            raise ValueError(f"Unsupported position_unit: {position_unit!r}")
        return {
            key: pos,
            "quaternion_xyzw": [round(v, 6) for v in self.quaternion_xyzw],
            "carriage_mm": round(self.carriage_mm, 2),
        }


@dataclass(frozen=True)
class Observation:
    """Policy-visible observation at a single decision turn."""

    step_index: int
    frames: tuple[CameraFrame, ...]
    arms: dict[str, ArmState]
    timestamp_s: float = 0.0
    control: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_state_payload(self, position_unit: str = "mm") -> dict[str, dict[str, Any]]:
        return {
            arm: state.to_payload_dict(position_unit=position_unit)
            for arm, state in self.arms.items()
        }


@dataclass(frozen=True)
class ParsedCommand:
    """One validated primitive command (move / rotate / grip / wait)."""

    kind: str
    axis: str | None
    value: float
    unit: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "axis": self.axis,
            "value": self.value,
            "unit": self.unit,
        }


@dataclass(frozen=True)
class ActionBatch:
    """Validated action response parsed from one model turn."""

    raw_text: str
    progress: str | None
    steps: tuple[dict[str, tuple[ParsedCommand, ...]], ...]
    reasoning: str = ""
    protocol_id: str = "ee_delta_mm_deg_v3"
    position_unit: str = "mm"

    def to_dict(self) -> dict[str, Any]:
        return {
            "progress": self.progress,
            "reasoning": self.reasoning,
            "protocol_id": self.protocol_id,
            "position_unit": self.position_unit,
            "steps": [
                {
                    arm: [cmd.to_dict() for cmd in commands]
                    for arm, commands in step.items()
                }
                for step in self.steps
            ],
        }


@dataclass(frozen=True)
class StepOutcome:
    """Execution result returned by an environment backend after one ActionBatch."""

    observation: Observation
    executed_steps: int
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None
    execution_error: str | None = None
    feedback: str | None = None
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VerifyResult:
    """Privileged verification outcome computed independently of the policy."""

    progress: float
    progress_delta: float
    terminal_success: bool
    stage_scores: dict[str, float] = field(default_factory=dict)
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "progress": self.progress,
            "progress_delta": self.progress_delta,
            "terminal_success": self.terminal_success,
            "stage_scores": dict(self.stage_scores),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class TurnRecord:
    """Complete auditable record of one closed-loop decision turn."""

    turn_index: int
    user_text: str
    frames: tuple[dict[str, Any], ...]
    raw_response: str
    parse_error: str | None
    action: ActionBatch | None
    executed_steps: int
    execution_error: str | None
    feedback: str | None
    verify: VerifyResult
    turn_reward: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "turn_index": self.turn_index,
            "user_text": self.user_text,
            "frames": list(self.frames),
            "raw_response": self.raw_response,
            "parse_error": self.parse_error,
            "action": None if self.action is None else self.action.to_dict(),
            "executed_steps": self.executed_steps,
            "execution_error": self.execution_error,
            "feedback": self.feedback,
            "verify": self.verify.to_dict(),
            "turn_reward": self.turn_reward,
            "metadata": dict(self.metadata),
        }


class EnvBackend(Protocol):
    """Minimal contract every simulator, offline, or robot execution environment implements."""

    name: str

    def reset(self, task: TaskSpec) -> Observation: ...

    def step(self, action: ActionBatch) -> StepOutcome: ...

    def privileged_state(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


@dataclass(frozen=True)
class EpisodeRecord:
    """Complete auditable record of one closed-loop rollout episode."""

    episode_id: str
    task: TaskSpec
    turns: tuple[TurnRecord, ...]
    success: bool
    final_progress: float
    total_reward: float
    terminated: bool
    truncated: bool
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task": self.task.to_dict(),
            "turns": [turn.to_dict() for turn in self.turns],
            "success": self.success,
            "final_progress": self.final_progress,
            "total_reward": self.total_reward,
            "terminated": self.terminated,
            "truncated": self.truncated,
            "metadata": dict(self.metadata),
        }
