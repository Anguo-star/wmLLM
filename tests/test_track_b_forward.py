import json
from dataclasses import replace

import pytest
from test_track_b_replay import step, transition

from wmllm.eval.benchmarks.track_b.forward import Pair, counterfactual, next_state


def test_per_arm_baselines_and_invalid_not_zero():
    case = transition(35)
    case.reference["step"] = step(4)
    outputs = iter([json.dumps(case.before.state), "not json", '{"left":NaN}', "1e999"])

    def predict(prompt):
        assert "COMMAND:" in prompt.user and "3.5" not in prompt.user and len(prompt.images) == 3
        return next(outputs)

    result = next_state([replace(case, id=f"i{i}") for i in range(4)], predict)
    assert result["valid_rate"] == 0.25 and result["coverage"] == 1
    assert result["pos_l2_mm"] == 17.5
    assert result["rot_deg"] == result["opening_mae"] == 0
    details = result["breakdown"]
    assert details["stay_put"]["pos_l2_mm"] == 17.5
    assert details["command_target"]["pos_l2_mm"] == 2.5
    assert details["by_profile"]["piper"]["pos_l2_mm"] == 17.5
    assert details["by_arm"]["active"]["pos_l2_mm"] == 35
    assert details["by_arm"]["stationary"]["pos_l2_mm"] == 0
    assert all(r["eligible"] and not r["valid"] and "pos_l2_mm" not in r for r in result["rows"][1:])
    assert next_state([case], lambda _: "{}")["pos_l2_mm"] is None


def outcome(goal):
    return {
        "physical_facts": {
            "stage_goal_met": goal,
            "objects": {"cup": {"supported": goal}},
        },
        "events": {"released": True, "slipped": not goal},
    }


def pair(i, a, b):
    return Pair(
        str(i),
        str(i),
        "grasp_timing",
        transition().before,
        "pick",
        ([step()], [step(-4)]),
        (outcome(a), outcome(b)),
    )


def test_ties_brier_metrics_and_actual_image_ablation():
    pairs = [pair(0, True, True), pair(1, False, False), pair(2, True, False)]
    images = []

    def predict(prompt):
        assert "physical_facts" in prompt.system and "A:" in prompt.user and "B:" in prompt.user
        images.append(len(prompt.images))
        answers = pairs[len(images) // 2].outcomes if prompt.images else (outcome(False), outcome(False))
        return json.dumps({k: dict(a, probability=0.5) for k, a in zip("AB", answers)})

    report = counterfactual(pairs, predict)
    assert images == [3, 0] * 3
    assert report["pair_accuracy"] == report["preference_accuracy"] == 1
    assert [r["preference"] for r in report["rows"]] == ["tie", "tie", "A"]
    assert report["brier"] == 0.25 and report["brier_coverage"] == 1
    assert report["physical"]["supported_accuracy"] == report["physical"]["coverage"]["supported"] == 1
    assert report["events"]["slipped"]["accuracy"] == 1
    assert report["blind"]["pair_accuracy"] == pytest.approx(1 / 3)
    assert report["visual_gain"] == pytest.approx(2 / 3)
    assert report["blind_gate"]["sample_count"] == 6
    assert report["blind_gate"]["independent_parent_count"] == 3
    assert not report["freeze_allowed"]


def test_shortcut_gate_and_missing_label():
    pairs = [pair(i, True, False) for i in range(100)]
    result = counterfactual(pairs, lambda _: json.dumps({"A": outcome(True), "B": {}}))
    assert result["blind_gate"]["status"] == "fail" and not result["freeze_allowed"]
    assert result["pair_accuracy"] == 0
    assert result["physical"]["coverage"]["stage_goal_met"] == 0.5
    assert result["brier"] is None


def test_seeded_assignment_keeps_outcomes_bound():
    case = transition()
    case.judge["outcomes"] = [outcome(True), outcome(False)]
    branch = {
        "kind": "release_position",
        "id": "b",
        "candidates": [[step()], [step(-4)]],
    }
    assignments = [Pair.shuffled(case, branch, i) for i in range(20)]
    assert assignments[5] == Pair.shuffled(case, branch, 5)
    assert {p.candidates[0][0]["left"][0] for p in assignments} == {
        "move x +4.0",
        "move x -4.0",
    }
    for p in assignments:
        assert (p.candidates[0] == [step()]) == p.outcomes[0]["physical_facts"]["stage_goal_met"]
