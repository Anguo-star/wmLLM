"""Portable fork_v1 provenance. A branch ID is local to one comparison."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from typing import Any

FORK_VERSION = "fork_v1"
TROSSEN_PROFILE = "trossen_snapshot_v1"
PARENT_ROLE = {
    "nominal": None,
    "failure": None,
    "continue": "failure",
    "recovery": "failure",
    "recovered_continue": "recovery",
}


def valid_state_hash(value: Any) -> bool:
    return isinstance(value, str) and bool(re.fullmatch("[0-9a-f]{64}", value))


@dataclass(frozen=True, kw_only=True)
class ForkSegment:
    fork_group_id: str
    comparison_id: str
    parent_episode_id: str
    branch_id: str
    branch_role: str
    stage_id: str
    execution_source: str
    verification_level: str
    parent_branch_id: str | None = None
    intervention: dict[str, Any] | None = None
    start_state_hash: str | None = None
    end_state_hash: str | None = None
    recovery_from_hash: str | None = None
    state_hash_profile: str | None = None
    stage_goal_met: bool | None = None
    failure_code: str | None = None
    continuation_success: bool | None = None
    recovery_budget: int | None = None
    budget_used: int | None = None
    remaining_plan_id: str | None = None
    termination_reason: str | None = None
    schema_version: str = FORK_VERSION
    physical_facts: dict[str, Any] | None = None

    @property
    def same_state_verified(self) -> bool:
        return self.verification_level == "physical"

    def validate(self) -> None:
        if self.schema_version != FORK_VERSION:
            raise ValueError("Expected fork_v1")
        for name in (
            "fork_group_id",
            "comparison_id",
            "parent_episode_id",
            "branch_id",
            "stage_id",
            "branch_role",
            "execution_source",
            "verification_level",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Invalid {name}")
        for name in (
            "parent_branch_id",
            "failure_code",
            "state_hash_profile",
            "remaining_plan_id",
            "termination_reason",
        ):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"Invalid {name}")
        if self.branch_role not in PARENT_ROLE:
            raise ValueError("Invalid branch_role")
        if self.execution_source not in ("skill", "ee_delta", "native"):
            raise ValueError("Invalid execution_source")
        if self.verification_level not in ("physical", "observed", "unverified"):
            raise ValueError("Invalid verification_level")
        if (self.parent_branch_id is None) != (
            PARENT_ROLE[self.branch_role] is None
        ) or self.parent_branch_id == self.branch_id:
            raise ValueError("Invalid parent_branch_id")
        for key in ("intervention", "physical_facts"):
            value = getattr(self, key)
            if value is not None:
                if not isinstance(value, dict):
                    raise ValueError(f"Invalid {key}")
                json.dumps(value, allow_nan=False)
        for value in (self.stage_goal_met, self.continuation_success):
            if value is not None and type(value) is not bool:
                raise ValueError("Expected boolean or null")
        for value in (self.start_state_hash, self.end_state_hash, self.recovery_from_hash):
            if value is not None and not valid_state_hash(value):
                raise ValueError("Expected lowercase SHA-256 digest")
        if self.same_state_verified and not (
            self.start_state_hash and self.end_state_hash and self.state_hash_profile
        ):
            raise ValueError("Physical verification requires both state hashes and a profile")
        if self.branch_role == "recovery":
            if self.recovery_from_hash != self.start_state_hash:
                raise ValueError("Invalid recovery_from_hash")
            if self.recovery_budget is None or self.budget_used is None:
                raise ValueError("Recovery requires a budget and usage")
        elif self.recovery_from_hash is not None:
            raise ValueError("Only recovery can specify recovery_from_hash")
        for value in (self.recovery_budget, self.budget_used):
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("Expected nonnegative integer budget")
        if self.budget_used is not None and (
            self.recovery_budget is None or self.budget_used > self.recovery_budget
        ):
            raise ValueError("Recovery budget exceeded")
        if self.branch_role in ("continue", "recovered_continue") and not self.remaining_plan_id:
            raise ValueError("Missing remaining_plan_id")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        row = asdict(self)
        if self.physical_facts is None:
            del row["physical_facts"]
        row["same_state_verified"] = self.same_state_verified
        return row

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ForkSegment:
        if not isinstance(data, dict) or data.get("schema_version") != FORK_VERSION:
            raise ValueError("Expected fork_v1")
        fields = dict(data)
        verified = fields.pop("same_state_verified", fields.get("verification_level") == "physical")
        try:
            segment = cls(**fields)
        except TypeError as exc:
            raise ValueError(f"Invalid fork_v1 fields: {exc}") from exc
        segment.validate()
        if verified is not segment.same_state_verified:
            raise ValueError("Inconsistent same_state_verified")
        return segment
