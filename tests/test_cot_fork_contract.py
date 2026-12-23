import json
from dataclasses import FrozenInstanceError, replace

import pytest

from wmllm.api.forks import ForkSegment
from wmllm.dataset.cot.forks import (
    read_fork_segments,
    summarize_continuations,
    validate_fork_segments,
    write_fork_segments,
)


def group(key="first", b=False, c=True):
    f = ForkSegment(
        fork_group_id="scene",
        comparison_id=key,
        parent_episode_id="parent",
        stage_id="grasp",
        execution_source="skill",
        verification_level="physical",
        state_hash_profile="trossen_snapshot_v1",
        branch_role="failure",
        branch_id="F",
        start_state_hash="0" * 64,
        end_state_hash="1" * 64,
    )
    a = replace(f, branch_id="A", branch_role="nominal", end_state_hash="2" * 64, continuation_success=True)
    direct = replace(
        f,
        branch_id="B",
        parent_branch_id="F",
        branch_role="continue",
        start_state_hash=f.end_state_hash,
        remaining_plan_id="suffix",
        continuation_success=b,
    )
    r = replace(
        f,
        branch_id="R",
        parent_branch_id="F",
        branch_role="recovery",
        start_state_hash=f.end_state_hash,
        recovery_from_hash=f.end_state_hash,
        end_state_hash="3" * 64,
        recovery_budget=1,
        budget_used=1,
    )
    repaired = replace(
        direct,
        branch_id="C",
        branch_role="recovered_continue",
        parent_branch_id="R",
        start_state_hash=r.end_state_hash,
        continuation_success=c,
    )
    return [a, f, direct, r, repaired]


def test_round_trip_and_paired_denominator(tmp_path):
    rows = [s for b in (True, False) for c in (True, False) for s in group(f"{b}-{c}", b, c)]
    with pytest.raises(FrozenInstanceError):
        rows[0].branch_id = "other"
    path = write_fork_segments(tmp_path / "fork_segments.jsonl", rows)
    assert read_fork_segments(path) == rows
    summary = summarize_continuations(reversed(rows))
    assert summary["paired"] == 4
    assert summary["b_only"] == summary["c_only"] == summary["both_success"] == summary["both_failed"] == 1
    assert summary["b_success_rate"] == summary["c_success_rate"] == 0.5
    assert summary["recovery_lift"] == 0
    assert json.loads(path.read_text().splitlines()[0])["schema_version"] == "fork_v1"
    with path.open("a") as stream:
        stream.write(json.dumps(rows[0].to_dict()) + "\n")
    with pytest.raises(ValueError, match="Duplicate"):
        read_fork_segments(path)


@pytest.mark.parametrize(
    ("index", "change"),
    [
        (0, {"start_state_hash": "a" * 64}),
        (0, {"parent_branch_id": "C"}),
        (1, {"branch_role": "unknown"}),
        (1, {"verification_level": "unverified"}),
        (1, {"state_hash_profile": None}),
        (1, {"execution_source": "mock"}),
        (2, {"start_state_hash": "0" * 64}),
        (2, {"parent_branch_id": "A"}),
        (3, {"start_state_hash": "5" * 64, "recovery_from_hash": "5" * 64}),
        (3, {"recovery_from_hash": "5" * 64}),
        (3, {"parent_branch_id": "C"}),
        (3, {"budget_used": 2}),
        (3, {"budget_used": True}),
        (3, {"recovery_budget": -1}),
        (3, {"parent_episode_id": "another"}),
        (3, {"comparison_id": "another"}),
        (4, {"parent_branch_id": "F"}),
        (4, {"branch_id": "A"}),
        (4, {"remaining_plan_id": "other"}),
        (4, {"start_state_hash": "1" * 64}),
        (4, {"continuation_success": 1}),
    ],
)
def test_wrong_edges_cycles_and_types(index, change):
    rows = group()
    rows[index] = replace(rows[index], **change)
    with pytest.raises(ValueError):
        validate_fork_segments(rows)


def test_incomplete_or_wrong_schema():
    with pytest.raises(ValueError):
        validate_fork_segments(group()[:-1])
    with pytest.raises(ValueError):
        ForkSegment.from_dict(dict(group()[0].to_dict(), schema_version="fork_v2"))


def test_reject_false_verification_and_inconsistent_facts():
    rows = group()
    with pytest.raises(ValueError, match="same_state_verified"):
        ForkSegment.from_dict(dict(rows[0].to_dict(), verification_level="observed"))
    rows[1] = replace(rows[1], stage_goal_met=False, physical_facts={"stage_goal_met": True})
    with pytest.raises(ValueError, match="stage_goal_met"):
        validate_fork_segments(rows)
