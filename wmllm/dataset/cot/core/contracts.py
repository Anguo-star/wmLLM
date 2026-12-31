"""Shared exceptions, action issue format, calibrated grades and policy values."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType

FINEART_APERTURE_LIMITS_MM: tuple[float, ...] = (2.0, 10.0, 28.0, 38.0)
FINEART_APERTURE_GRADES: tuple[str, ...] = (
    "nearly_closed",
    "slightly_open",
    "partly_open",
    "widely_open",
    "nearly_fully_open",
)


def classify_fineart_aperture_grade(carriage_mm: float) -> str:
    """Calibrated 5-grade FineART single-slider scale (`2, 10, 28, 38 mm`) matching `ljx/cot-data/tools/aperture.py`."""
    if not math.isfinite(carriage_mm):
        raise ValueError("carriage_mm must be finite")
    clamped = max(0.0, float(carriage_mm))
    return FINEART_APERTURE_GRADES[
        bisect.bisect_right(FINEART_APERTURE_LIMITS_MM, clamped)
    ]


def classify_fineart_opening_state(carriage_mm: float) -> str:
    """Coarse 3-state physical opening bucket (`closed` < 2 mm, `partially_open` [2, 28) mm, `open` >= 28 mm) consistent with calibrated grades."""
    grade = classify_fineart_aperture_grade(carriage_mm)
    if grade == "nearly_closed":
        return "closed"
    if grade in ("slightly_open", "partly_open"):
        return "partially_open"
    return "open"


DEFAULT_SYNTHESIS_MODEL = "gpt-6.3-astra"


class MissingVisualEvidenceError(ValueError):
    """Raised before any LLM call when required start or confirmed visual frames are missing or invalid."""


class SessionConflict(ValueError):
    """Independent review requires a new, identifiable transport thread for every call."""


class ReplayError(RuntimeError):
    """An offline call cannot be reconstructed. Never retry with another transport."""


class BudgetExceededError(RuntimeError):
    """Raised before an LLM call when the configured batch token ceiling has been reached or exceeded."""


@dataclass(frozen=True, slots=True)
class CotIssue:
    code: str
    severity: str  # "error" or "warning"
    field: str
    detail: str

    def to_dict(self) -> dict[str, str]:
        return {
            "code": self.code,
            "severity": self.severity,
            "field": self.field,
            "detail": self.detail,
        }


DEFAULT_GATE_MODE = "audit_only"
VALID_GATE_MODES: frozenset[str] = frozenset({"audit_only", "strict"})
VALID_FRAME_PACKINGS: frozenset[str] = frozenset({"separate", "composite", "hybrid"})
VALID_MEMORY_POLICIES: frozenset[str] = frozenset({"full", "sliding_k_plus_active"})
OBJECTIVE_STRUCTURAL_ERROR_CODES: frozenset[str] = frozenset(
    {
        "missing_core_sections",
        "malformed_stage1_pre_state",
        "malformed_model_payload",
        "malformed_state_before",
        "malformed_action",
        "malformed_result",
        "malformed_object_inventory",
        "invalid_gripper_state",
        "invalid_prior_memory",
        "effector_set_mismatch",
        "time_order_invalid",
        "mistimed_or_missing_evidence",
        "empty_required_prose",
        "nonfinite_numeric_value",
        "invalid_utf8_surrogate",
        "unexpected_rationale_field",
        "invalid_usage_payload",
    }
)


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def freeze(value):
    """Detach a JSON tree from its producer, recursively including nested lists."""
    if isinstance(value, Mapping):
        return MappingProxyType({k: freeze(v) for k, v in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(map(freeze, value))
    if type(value) not in (int, float, str, bool, type(None)) or (
        type(value) is float and not math.isfinite(value)
    ):
        raise ValueError("Expected finite JSON data")
    return value


def thaw(value):
    if isinstance(value, Mapping):
        return {k: thaw(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return list(map(thaw, value))
    return value


def action_indices(
    n: int, s: int, e: int, c: int | None = None
) -> tuple[int, int, int]:
    """Return last control sample, end observation and confirmation, respectively."""
    require(all(type(i) is int for i in (s, e, n)) and 0 <= s < e <= n, "Invalid [s,e)")
    o = min(e, n - 1)
    c = o if c is None else c
    require(type(c) is int and o <= c < n, "Invalid confirmation")
    return e - 1, o, c


@dataclass(frozen=True, slots=True)
class EpisodeProfile:
    source: str
    config: Mapping
    fingerprint: str = field(init=False)

    def __post_init__(self):
        config = freeze(self.config)
        object.__setattr__(self, "config", config)
        data = json.dumps(
            [self.source, thaw(config)], sort_keys=True, separators=(",", ":")
        )
        object.__setattr__(
            self, "fingerprint", hashlib.sha256(data.encode()).hexdigest()
        )

    @property
    def embodiment(self):
        return self.config["embodiment"]

    @property
    def effectors(self):
        return self.embodiment["arms"] + (
            ("mobile_base",) if self.embodiment["has_mobile_base"] else ()
        )

    @property
    def cameras(self):
        return self.embodiment["fixed_cameras"] + self.embodiment["wrist_cameras"]


@dataclass(frozen=True, slots=True)
class EpisodeSourcePacket:
    profile: EpisodeProfile
    episode: int
    fps: float
    trajectory: tuple[Mapping, ...]
    events: tuple[Mapping, ...] = ()
    task: str = ""
    revision: str = ""
    subtasks: tuple[Mapping, ...] = ()
    table: str = ""
    locator: Mapping = field(default_factory=dict)

    @property
    def n(self):
        return len(self.trajectory)

    def __post_init__(self):
        for key in ("trajectory", "events", "subtasks", "locator"):
            object.__setattr__(self, key, freeze(getattr(self, key)))
        require(type(self.episode) is int and self.episode >= 0, "Invalid episode")
        require(
            self.n and type(self.fps) in (float, int) and 0 < self.fps < math.inf,
            "Invalid timeline",
        )
        require(
            all(isinstance(v, str) for v in (self.task, self.revision, self.table)),
            "Invalid source metadata",
        )
        require(isinstance(self.profile, EpisodeProfile), "Missing resolved profile")
        previous = -math.inf
        emb = self.profile.embodiment
        axes = self.profile.config["position_field"]
        for row in self.trajectory:
            require(
                type(row["timestamp"]) in (float, int) and row["timestamp"] > previous,
                "Invalid timestamp",
            )
            previous = row["timestamp"]
            require(
                set(row["state"]) == set(self.profile.effectors),
                "Wrong measured effectors",
            )
            for name, measurement in row["state"].items():
                base = name == "mobile_base"
                key = "position_mm" if base else axes
                aux = (
                    "yaw_rad"
                    if base
                    else "carriage_mm"
                    if emb["calibrated_aperture"]
                    else "relative_opening"
                )
                require(
                    set(measurement) == {key, aux}
                    and len(measurement[key]) == (3 if key == "position_mm" else 6)
                    and all(
                        type(x) in (int, float)
                        for x in (*measurement[key], measurement[aux])
                    ),
                    f"Invalid measured channels for {name}",
                )
        for event in self.events:
            require(
                type(event["frame"]) is int and 0 <= event["frame"] < self.n,
                "Invalid event",
            )
        for sub in self.subtasks:
            action_indices(self.n, sub["start_frame"], sub["end_frame_exclusive"])


@dataclass(frozen=True, slots=True)
class UnitPlanSnapshot:
    start_action: int
    spans: tuple[Mapping, ...]
    required_states: tuple[int, ...]
    frames: tuple[int, ...]
    details: tuple[int, ...]
    protected: bool

    def __post_init__(self):
        for key in ("spans", "required_states", "frames", "details"):
            object.__setattr__(self, key, freeze(getattr(self, key)))
        require(1 <= len(self.spans) <= 4, "Invalid unit size")


@dataclass(frozen=True, slots=True)
class UnitPatch:
    start_action: int
    states: Mapping
    actions: tuple[Mapping, ...]

    def __post_init__(self):
        require(
            type(self.start_action) is int and self.start_action >= 0,
            "Invalid unit index",
        )
        object.__setattr__(self, "states", freeze(self.states))
        object.__setattr__(self, "actions", freeze(self.actions))


@dataclass(frozen=True, slots=True)
class SealedEpisodeBundle:
    directory: Path
    digest: str
    episode: int
    action_count: int


@dataclass(frozen=True, slots=True)
class AuditReceipt:
    directory: Path
    sealed_digest: str
    version_digest: str
    facts_digest: str
    handoff_digest: str
    verdict: str
    reviewer: str
    digest: str


@dataclass(frozen=True, slots=True)
class CausalForwardView:
    kind: str
    cut: int
    payload: Mapping
    images: tuple[str, ...]
    provenance: str

    def __post_init__(self):
        require(type(self.cut) is int and self.cut >= 0, "Invalid observation cutoff")
        object.__setattr__(self, "payload", freeze(self.payload))
        object.__setattr__(self, "images", tuple(self.images))
        require(all(isinstance(v, str) for v in self.images), "Invalid image reference")

    def request_bytes(self):
        return json.dumps(
            [self.kind, self.cut, thaw(self.payload), self.images],
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
            separators=(",", ":"),
        ).encode()
