"""PiPER proposals, evidence isolation and the paired action targets need no model or engine."""

import json

import pytest

from tools.data.build_inspatio_cot import (
    PROTO,
    outcome,
    paired_rows,
    payload,
    select_pair,
)
from wmllm.api import parse_causal_response


def test_lift_requires_current_support():
    assert outcome(120, 112, True) == "progressed"
    assert outcome(120, 0, True) == "slipped_or_dropped"
    assert outcome(1, 0, False) == "missed_grasp"
    assert outcome(120, 110, False) == outcome(15, 10, False) == "uncertain"


@pytest.mark.parametrize("arm", ["left", "right"])
def test_action_and_label_isolation(arm):
    def trial(close, lift, state):
        return {
            "plan": [close, lift],
            "outcome": state,
            "action": payload(arm, close, lift),
            "half_step": {"outcome": state},
        }

    trials = [
        trial(75, "vertical", "slipped_or_dropped"),
        trial(75, "tilt", "progressed"),
        trial(10, "tilt", "missed_grasp"),
    ]
    assert select_pair(trials) == (1, 0)
    assert select_pair(trials[1:]) == (0, 1)
    assert select_pair([trials[0], trial(25, "tilt", "progressed")]) is None
    assert select_pair([trials[0], trial(75, "tilt", "uncertain")]) is None
    record = {
        "task_id": "trial",
        "arm": arm,
        "split": "train",
        "pinch_cm": [1.0, 2.0, 3.0],
        "trials": trials,
        "win": 1,
        "lose": 0,
        "review": {"object": "red_can"},
        "user": "<image> 请抓稳商品",
        "image": "before.png",
    }
    rows = dict(paired_rows(record))
    assert set(rows) == {"free", "sim"}
    for style, row in rows.items():
        assert row["images"] == ["before.png"]
        assert row["messages"][1]["content"] == record["user"]
        parsed = parse_causal_response(
            row["messages"][-1]["content"], protocol=PROTO, require_reasoning=True
        )
        assert parsed.action.steps == PROTO.parse_response(json.dumps(trials[1]["action"])).steps
        assert [p.verdict for p in parsed.sim_probes] == (["reject", "commit"] if style == "sim" else [])
        if style == "sim":
            rejected, committed = parsed.sim_probes
            assert rejected.steps_mm == trials[0]["action"]["steps"]
            assert committed.steps_mm == trials[1]["action"]["steps"]
    for option in ({"split": "validation"}, {"rejected": "disagree_on_lift"}):
        assert not list(paired_rows({**record, **option}))
    for check in ({}, {"outcome": "progressed"}):
        trials[0]["half_step"] = check
        with pytest.raises(ValueError, match="half-step"):
            list(paired_rows(record))


def test_lift_proposal_bounds():
    for spec in [
        ("left", 81, "tilt"),
        ("right", True, "vertical"),
        ("right", 0, "tilt"),
        ("other", 40, "tilt"),
        ("left", 40, "jump"),
    ]:
        with pytest.raises(ValueError):
            payload(*spec)
