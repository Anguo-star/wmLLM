import pytest

from wmllm.api.causal import OUTCOME_CATEGORIES
from wmllm.api.physical_facts import (
    ObjectFacts,
    PhysicalFacts,
    normalize_external_outcome,
    resolve_outcome,
)


@pytest.mark.parametrize(
    ("code", "stage", "expected"),
    [
        ("IK_UNREACHABLE", "place", "out_of_bounds"),
        ("TORQUE_TOPPLED", "lift", "slipped_or_dropped"),
        ("MISSED_GRASP", "grasp", "missed_grasp"),
        ("ARM_ARM_COLLISION", "place", "collision_or_knocked"),
        ("TARGET_ZONE_OCCUPIED", "place", "collision_or_knocked"),
        ("AFFORDANCE_BLOCKED", "handover", "collision_or_knocked"),
        ("BASE_SLIPPED", "articulate", "misaligned"),
        ("MISSED_HOLD", "hold_stabilize", "misaligned"),
        ("MISSED_PUSH", "push_clear", "no_visible_change"),
        ("NO_ARTICULATED_OBJECT", "articulate", "wrong_target"),
        ("NOT_HOLDING", "handover", "missed_grasp"),
        ("NOT_HOLDING", "place", "no_visible_change"),
        ("RETAINED_GRASP", "release", "no_visible_change"),
        ("NEW_FAILURE", "place", "uncertain"),
    ],
)
def test_stage_aware_codes(code, stage, expected):
    assert len(OUTCOME_CATEGORIES) == 9
    assert resolve_outcome(code, stage=stage) == expected
    assert expected in OUTCOME_CATEGORIES


def test_retained_grasp_does_not_erase_measured_harm():
    for event in ("collision_or_knocked", "slipped_or_dropped", "wrong_target"):
        assert resolve_outcome("RETAINED_GRASP", stage="release", measured_outcome=event) == event
    assert "stalled_or_noop" not in OUTCOME_CATEGORIES
    assert normalize_external_outcome("stalled_or_noop") == "no_visible_change"


def test_sparse_object_facts_round_trip():
    obj = ObjectFacts(
        held_by="none",
        inside_bin_xy_extent=True,
        inside_target=False,
        supported_by_bin_floor=False,
        pos_cm=(1, 2, 4.11),
    )
    facts = PhysicalFacts(False, {"cube": obj})
    raw = facts.to_dict()
    assert "supported" not in raw["objects"]["cube"]
    assert PhysicalFacts.from_dict(raw) == facts
    assert resolve_outcome(None, stage="place", facts=facts, measured_outcome="progressed") == "uncertain"
    for invalid in ({"pos_cm": [float("nan"), 1, 2]}, {"held_by": "unknown"}, {"supported": 0}):
        with pytest.raises(ValueError):
            ObjectFacts.from_dict(invalid)
