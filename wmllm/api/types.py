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


class ActionSpace(str, Enum):
    """Canonical action space representations across VLM, VLA, and simulator backends."""

    EE_DELTA = "ee_delta"
    EE_POSE = "ee_pose"
    JOINT_POS = "joint_pos"


class AgentMode(str, Enum):
    """Embodied agent execution strategies."""

    DIRECT = "direct"
    PREDICT_REPLAN = "predict_replan"
    LOOKAHEAD = "lookahead"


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
    """Proprioceptive state for one arm in world coordinates (with optional joint positions)."""

    position_mm: tuple[float, float, float]
    quaternion_xyzw: tuple[float, float, float, float]
    carriage_mm: float
    qpos: tuple[float, ...] | None = None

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
class ActionChunk:
    """Unified multi-step action carrier bridging language ActionBatch and continuous VLA vectors."""

    space: ActionSpace = ActionSpace.EE_DELTA
    batch: ActionBatch | None = None
    vectors: tuple[tuple[float, ...], ...] = ()
    arm_targets: tuple[dict[str, dict[str, Any]], ...] = ()
    progress: str | None = None
    reasoning: str = ""
    raw_text: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def horizon(self) -> int:
        if self.batch is not None:
            return len(self.batch.steps)
        return max(len(self.vectors), len(self.arm_targets))

    @classmethod
    def from_batch(
        cls,
        batch: ActionBatch,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> ActionChunk:
        return cls(
            space=ActionSpace.EE_DELTA,
            batch=batch,
            progress=batch.progress,
            reasoning=batch.reasoning,
            raw_text=batch.raw_text,
            metadata=dict(metadata or {}),
        )

    @classmethod
    def from_vectors(
        cls,
        vectors: Any,
        *,
        space: ActionSpace = ActionSpace.JOINT_POS,
        progress: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ActionChunk:
        rows = tuple(tuple(float(x) for x in row) for row in vectors)
        return cls(
            space=space,
            vectors=rows,
            progress=progress,
            metadata=dict(metadata or {}),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "space": self.space.value,
            "horizon": self.horizon,
            "progress": self.progress,
            "reasoning": self.reasoning,
            "batch": None if self.batch is None else self.batch.to_dict(),
            "vectors": [list(row) for row in self.vectors],
            "arm_targets": [dict(step) for step in self.arm_targets],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class WorldState:
    """Lightweight structured world-state memory aligned with world_state_v1."""

    subtask: str | None = None
    held_by: dict[str, str | None] = field(default_factory=dict)
    relations: tuple[tuple[str, str, str], ...] = ()
    predicted_outcome: str | None = None
    failure_reason: str | None = None
    confidence: float | None = None
    raw_text: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "subtask": self.subtask,
            "held_by": dict(self.held_by),
            "relations": [list(rel) for rel in self.relations],
            "predicted_outcome": self.predicted_outcome,
            "failure_reason": self.failure_reason,
            "confidence": self.confidence,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any], *, raw_text: str = "") -> WorldState:
        raw_held = data.get("held_by")
        held_by = (
            {str(k): (None if v is None else str(v)) for k, v in raw_held.items()}
            if isinstance(raw_held, dict)
            else {}
        )
        raw_rels = data.get("relations") or ()
        relations: list[tuple[str, str, str]] = []
        if isinstance(raw_rels, list | tuple):
            for item in raw_rels:
                if isinstance(item, list | tuple) and len(item) == 3:
                    relations.append((str(item[0]), str(item[1]), str(item[2])))
        conf = data.get("confidence")
        return cls(
            subtask=None if data.get("subtask") is None else str(data["subtask"]),
            held_by=held_by,
            relations=tuple(relations),
            predicted_outcome=(
                None if data.get("predicted_outcome") is None else str(data["predicted_outcome"])
            ),
            failure_reason=(
                None if data.get("failure_reason") is None else str(data["failure_reason"])
            ),
            confidence=None if conf is None else float(conf),
            raw_text=raw_text,
        )

    def to_prompt_summary(self) -> str:
        parts: list[str] = []
        if self.subtask:
            parts.append(f"subtask={self.subtask}")
        if self.held_by:
            held_str = ", ".join(f"{arm}:{obj or 'empty'}" for arm, obj in sorted(self.held_by.items()))
            parts.append(f"held=[{held_str}]")
        if self.relations:
            rel_str = "; ".join(f"{s} {p} {o}" for s, p, o in self.relations[:6])
            parts.append(f"relations=[{rel_str}]")
        if self.predicted_outcome:
            parts.append(f"predicted={self.predicted_outcome}")
        if self.failure_reason:
            parts.append(f"risk={self.failure_reason}")
        return " | ".join(parts)


@dataclass(frozen=True)
class FuturePrediction:
    """Explicit action-conditioned future rollout result (from VLM, visual WM, or shadow sim)."""

    next_state: WorldState = field(default_factory=WorldState)
    predicted_frames: tuple[CameraFrame, ...] = ()
    acceptable: bool = True
    score: float | None = None
    critique: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_state": self.next_state.to_dict(),
            "predicted_frames": [f.to_metadata_dict() for f in self.predicted_frames],
            "acceptable": self.acceptable,
            "score": self.score,
            "critique": self.critique,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class StepOutcome:
    """Execution result returned by an environment backend after one ActionBatch or ActionChunk."""

    observation: Observation
    executed_steps: int
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None
    execution_error: str | None = None
    feedback: str | None = None
    info: dict[str, Any] = field(default_factory=dict)
    intervened: bool = False
    executed_action: ActionBatch | ActionChunk | dict[str, Any] | None = None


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

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome: ...

    def privileged_state(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


class AgentPolicy(Protocol):
    """Minimal contract implemented by wmLLM agents and swappable external VLA/WAM adapters."""

    name: str

    def reset(self, task: TaskSpec | None = None) -> None: ...

    def act(
        self,
        task: TaskSpec,
        observation: Observation,
        *,
        feedback: str | None = None,
    ) -> ActionChunk: ...


class FutureSimulator(Protocol):
    """Pluggable explicit future rollout backend (VLM PREDICT, visual/video WM, or shadow sim)."""

    def simulate(
        self,
        task: TaskSpec,
        observation: Observation,
        candidate: ActionChunk,
    ) -> FuturePrediction: ...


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
