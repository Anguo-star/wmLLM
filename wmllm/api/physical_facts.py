"""Optional, measured physical labels separate from the world_state_v1 schema."""

from __future__ import annotations

import sys
from dataclasses import asdict, dataclass, field
from typing import Any

from .causal import OUTCOME_CATEGORIES, VALID_HELD_BY

FACTS_VERSION = "physical_facts_v1"
LABEL_PROFILES = ("legacy", FACTS_VERSION)
OBJECT_FLAGS = ("inside_bin_xy_extent", "inside_target", "supported_by_bin_floor", "supported")
FACTS_PROMPT = (
    " Also return physical_facts with schema_version physical_facts_v1, stage_goal_met and "
    "objects keyed by object name. Report held_by, pos_cm and applicable boolean fields "
    "inside_bin_xy_extent, inside_target, supported_by_bin_floor and supported."
)


def valid_position(value: Any) -> bool:
    return (
        isinstance(value, (list, tuple))
        and len(value) == 3
        and all(type(n) in (int, float) and abs(n) <= sys.float_info.max for n in value)
    )


@dataclass(frozen=True)
class ObjectFacts:
    held_by: str | None = None
    inside_bin_xy_extent: bool | None = None
    inside_target: bool | None = None
    supported_by_bin_floor: bool | None = None
    supported: bool | None = None
    pos_cm: tuple[float, float, float] | None = None

    def validate(self) -> None:
        if self.held_by is not None and (
            not isinstance(self.held_by, str) or self.held_by not in VALID_HELD_BY
        ):
            raise ValueError("Invalid held_by")
        for key in OBJECT_FLAGS:
            value = getattr(self, key)
            if value is not None and type(value) is not bool:
                raise ValueError(f"Invalid {key}")
        if self.pos_cm is not None and not valid_position(self.pos_cm):
            raise ValueError("Expected three finite coordinates in cm")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out = {k: v for k, v in asdict(self).items() if v is not None}
        if self.pos_cm is not None:
            out["pos_cm"] = list(self.pos_cm)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObjectFacts:
        if not isinstance(data, dict) or set(data) - {"held_by", *OBJECT_FLAGS, "pos_cm"}:
            raise ValueError("Invalid object facts")
        raw = dict(data)
        if raw.get("pos_cm") is not None:
            if not valid_position(raw["pos_cm"]):
                raise ValueError("Invalid pos_cm")
            raw["pos_cm"] = tuple(raw["pos_cm"])
        facts = cls(**raw)
        facts.validate()
        return facts


@dataclass(frozen=True)
class PhysicalFacts:
    stage_goal_met: bool | None = None
    objects: dict[str, ObjectFacts] = field(default_factory=dict)

    def validate(self) -> None:
        if self.stage_goal_met is not None and type(self.stage_goal_met) is not bool:
            raise ValueError("Invalid stage_goal_met")
        for name, obj in self.objects.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(obj, ObjectFacts):
                raise ValueError("Invalid object facts")
            obj.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        out = {"schema_version": FACTS_VERSION, "objects": {k: v.to_dict() for k, v in self.objects.items()}}
        if self.stage_goal_met is not None:
            out["stage_goal_met"] = self.stage_goal_met
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PhysicalFacts:
        if (
            not isinstance(data, dict)
            or data.get("schema_version", FACTS_VERSION) != FACTS_VERSION
            or set(data) - {"schema_version", "stage_goal_met", "objects"}
        ):
            raise ValueError("Expected physical_facts_v1")
        objects = data.get("objects", {})
        if not isinstance(objects, dict):
            raise TypeError("Expected object facts keyed by name")
        facts = cls(data.get("stage_goal_met"), {k: ObjectFacts.from_dict(v) for k, v in objects.items()})
        facts.validate()
        return facts


_OUTCOMES = {
    "IK_UNREACHABLE": "out_of_bounds",
    "MISSED_GRASP": "missed_grasp",
    "TORQUE_TOPPLED": "slipped_or_dropped",
    "ARM_ARM_COLLISION": "collision_or_knocked",
    "AFFORDANCE_BLOCKED": "collision_or_knocked",
    "TARGET_ZONE_OCCUPIED": "collision_or_knocked",
    "MISSED_HOLD": "misaligned",
    "NO_ARTICULATED_OBJECT": "wrong_target",
    "BASE_SLIPPED": "misaligned",
    "MISSED_PUSH": "no_visible_change",
    "RETAINED_GRASP": "no_visible_change",
    "UNSUPPORTED_PLACEMENT": "misaligned",
}


def normalize_external_outcome(value: str) -> str:
    if value == "stalled_or_noop":
        return "no_visible_change"
    return value if value in OUTCOME_CATEGORIES else "uncertain"


def placement_failure(obj: ObjectFacts) -> str | None:
    """Classify a failed release for the intended payload only."""
    if obj.held_by in ("left", "right", "both"):
        return "RETAINED_GRASP"
    if obj.held_by == "none" and obj.inside_bin_xy_extent and obj.supported_by_bin_floor is False:
        return "UNSUPPORTED_PLACEMENT"
    return None


def resolve_outcome(
    failure_code: str | None,
    *,
    stage: str,
    measured_outcome: str | None = None,
    facts: PhysicalFacts | dict | None = None,
) -> str:
    """Resolve only the coarse category. Store the original failure_code alongside it."""
    if failure_code and failure_code not in _OUTCOMES and failure_code != "NOT_HOLDING":
        return "uncertain"
    if measured_outcome in ("collision_or_knocked", "slipped_or_dropped", "wrong_target"):
        return measured_outcome
    if failure_code == "NOT_HOLDING":
        return "missed_grasp" if stage in ("handover", "grasp", "pick", "lift") else "no_visible_change"
    if failure_code:
        return _OUTCOMES[failure_code]
    goal = facts.stage_goal_met if isinstance(facts, PhysicalFacts) else (facts or {}).get("stage_goal_met")
    if measured_outcome in OUTCOME_CATEGORIES and not (goal is False and measured_outcome == "progressed"):
        return measured_outcome
    return "progressed" if goal is True else "uncertain"
