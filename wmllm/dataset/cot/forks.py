"""Canonical dynamics digests and checked fork_segments.jsonl sidecars."""

from __future__ import annotations

import json
import math
import struct
from collections import Counter
from collections.abc import Iterable, Mapping
from hashlib import sha256
from pathlib import Path
from typing import Any

from wmllm.api.forks import PARENT_ROLE, TROSSEN_PROFILE, ForkSegment
from wmllm.api.physical_facts import PhysicalFacts

# Only physical/controller inputs. commanded_arms is the rounded display copy.
_CORE = (
    "time",
    "step_count",
    "qpos",
    "qvel",
    "qacc_warmstart",
    "act",
    "ctrl",
    "held",
    "stabilized_by",
    "commanded_arms_exact",
)
_CONTEXT = (
    "invalid_socket_releases",
    "stretch_dropped_objects",
    "controller_mode",
    "physics_profile",
    "track_orientation",
    "cabinet_anchor_xy_m",
    "initial_arm_pos_cm",
    "home_rot_mat",
    "qfrc_applied",
    "xfrc_applied",
    "mocap_pos",
    "mocap_quat",
    "eq_active",
    "userdata",
    "plugin_state",
    "actuator_gainprm",
    "actuator_biasprm",
)


def _encode(value: Any) -> bytes:
    """Typed, length-prefixed big-endian encoding, identical for arrays and JSON lists."""
    if hasattr(value, "tolist"):
        value = value.tolist()
    if value is None:
        return b"n"
    if isinstance(value, bool):
        return b"t" if value else b"f"
    if isinstance(value, (float, int)):
        if not math.isfinite(value):
            raise ValueError("Non-finite dynamics state")
        return b"d" + struct.pack(">d", value)
    if isinstance(value, str):
        buf = value.encode("utf-8")
        return b"s" + struct.pack(">Q", len(buf)) + buf
    if isinstance(value, Mapping):
        if not all(isinstance(k, str) for k in value):
            raise ValueError("Expected string state keys")
        return (
            b"m"
            + struct.pack(">Q", len(value))
            + b"".join(_encode(k) + _encode(value[k]) for k in sorted(value))
        )
    if isinstance(value, (tuple, list)):
        return b"l" + struct.pack(">Q", len(value)) + b"".join(map(_encode, value))
    raise ValueError(f"Unsupported state type {type(value).__name__}")


def trossen_snapshot_hash(snapshot: Mapping[str, Any]) -> str:
    missing = set(_CORE).difference(snapshot)
    if missing:
        raise ValueError(f"Incomplete Trossen snapshot: {sorted(missing)}")
    if type(snapshot["time"]) not in (int, float):
        raise ValueError("Invalid time")
    for key in ("held", "stabilized_by", "commanded_arms_exact"):
        if not isinstance(snapshot[key], Mapping):
            raise TypeError(f"Invalid {key} state")
    for key in ("qpos", "qvel", "qacc_warmstart", "act", "ctrl"):
        vector = snapshot[key]
        if hasattr(vector, "tolist"):
            vector = vector.tolist()
        if not isinstance(vector, (list, tuple)) or not all(type(x) in (int, float) for x in vector):
            raise ValueError(f"Invalid {key} vector")
    step = snapshot["step_count"]
    if type(step) is not int or not 0 <= step < 2**64:
        raise ValueError("Invalid step_count")
    state = {k: snapshot[k] for k in (*_CORE, *_CONTEXT) if k in snapshot and k != "step_count"}
    for key in ("invalid_socket_releases", "stretch_dropped_objects"):
        if key in state:
            state[key] = sorted(state[key])
    return sha256(_encode(TROSSEN_PROFILE) + struct.pack(">Q", step) + _encode(state)).hexdigest()


def plan_id(plan: list) -> str:
    return sha256(
        json.dumps(plan, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def _comparisons(segments: Iterable[ForkSegment]) -> list[dict[str, ForkSegment]]:
    groups: dict[tuple[str, str], dict[str, ForkSegment]] = {}
    for item in segments:
        item.validate()
        if item.physical_facts is not None:
            facts = PhysicalFacts.from_dict(item.physical_facts)
            if facts.stage_goal_met != item.stage_goal_met:
                raise ValueError("Contradictory stage_goal_met in segment and physical facts")
        group = groups.setdefault((item.fork_group_id, item.comparison_id), {})
        if item.branch_role in group or any(x.branch_id == item.branch_id for x in group.values()):
            raise ValueError("Duplicate branch ID or role")
        group[item.branch_role] = item
    return list(groups.values())


def _validate_group(group: dict[str, ForkSegment]) -> None:
    # The two partial forms represent native comparison-only and correction-only evidence.
    complete = group.keys() == PARENT_ROLE.keys()
    if not complete and not (
        group.keys() in ({"nominal", "failure"}, {"failure", "recovery"})
        and (
            group["failure"].execution_source == "native"
            or (group.keys() == {"nominal", "failure"}
                and group["failure"].execution_source == "ee_delta"
                and all(item.same_state_verified for item in group.values()))
        )
    ):
        raise ValueError("Incomplete comparison or orphan branch")
    failure = group["failure"]
    for role, item in group.items():
        for key in (
            "parent_episode_id",
            "stage_id",
            "execution_source",
            "state_hash_profile",
            "verification_level",
        ):
            if getattr(item, key) != getattr(failure, key):
                raise ValueError(f"Mixed {key} in comparison")
        # The role graph has fixed depth, so these exact edges also exclude cycles.
        parent_role = PARENT_ROLE[role]
        if parent_role:
            parent = group[parent_role]
            if item.parent_branch_id != parent.branch_id or item.start_state_hash != parent.end_state_hash:
                raise ValueError(f"Invalid {role} parent or start_state_hash")
        if role == "nominal" and item.start_state_hash != failure.start_state_hash:
            raise ValueError("Mismatched nominal and failure starts")
    if complete and group["continue"].remaining_plan_id != group["recovered_continue"].remaining_plan_id:
        raise ValueError("Mismatched remaining_plan_id")


def validate_fork_segments(segments: Iterable[ForkSegment]) -> None:
    for group in _comparisons(segments):
        _validate_group(group)


def write_fork_segments(path: Path, segments: Iterable[ForkSegment]) -> Path:
    rows = list(segments)
    validate_fork_segments(rows)
    payload = "".join(json.dumps(s.to_dict(), ensure_ascii=False, allow_nan=False) + "\n" for s in rows)
    path = Path(path)
    path.write_text(payload, encoding="utf-8")
    return path


def read_fork_segments(path: Path) -> list[ForkSegment]:
    with Path(path).open(encoding="utf-8") as stream:
        rows = [ForkSegment.from_dict(json.loads(line)) for line in stream if line.strip()]
    validate_fork_segments(rows)
    return rows


def summarize_continuations(segments: Iterable[ForkSegment]) -> dict[str, Any]:
    """Paired rates use the same denominator. Never condition on A, R or C succeeding."""
    outcomes = Counter()
    levels = Counter()
    successes = Counter()
    pairs = {
        (True, True): "both_success",
        (False, False): "both_failed",
        (True, False): "b_only",
        (False, True): "c_only",
    }
    groups = _comparisons(segments)
    for group in groups:
        _validate_group(group)
        levels[group["failure"].verification_level] += 1
        if "continue" not in group:
            continue
        values = [group[k].continuation_success for k in ("nominal", "continue", "recovered_continue")]
        if None in values:
            continue
        for name, success in zip("ABC", values):
            successes[name] += int(success)
        _, b, c = values
        outcomes[pairs[b, c]] += 1
    n = sum(outcomes.values())
    return {
        "comparisons": len(groups),
        "paired": n,
        "unscored": len(groups) - n,
        "verification_levels": dict(levels),
        **{f"{k.lower()}_success_rate": successes[k] / n if n else None for k in "ABC"},
        **{k: outcomes[k] for k in pairs.values()},
        "recovery_lift": (successes["C"] - successes["B"]) / n if n else None,
    }
