import io
import json

import pytest
from PIL import Image
from test_track_b_replay import CPUWorker, png, step, transition

from wmllm.eval.benchmarks.track_b.idm import idm


def response(x):
    return json.dumps({"progress": "infer", "steps": [step(x)]})


def test_multisolution_and_three_controls():
    case = transition()
    env = CPUWorker()
    seen = []

    def predict(prompt):
        assert (
            "secret" not in prompt.user and "TASK:" not in prompt.user and "COMMAND:" not in prompt.user
        )
        assert "4.0" not in prompt.user and not hasattr(prompt, "judge")
        assert env.x == 0 and env.calls >= 3
        assert prompt.images[:3] == (png(0),) * 3
        seen.append(len(prompt.images))
        if len(prompt.images) == 3:
            assert "after:" not in prompt.user
            return response(0)
        if prompt.images[-1] == png(40):
            return response(4.3)
        if prompt.images[-1] == png(-40):
            return response(-4.3)
        for image in prompt.images[3:]:
            with Image.open(io.BytesIO(image)) as frame:
                assert frame.size == (9, 7) and frame.getpixel((0, 0)) == (
                    128,
                    128,
                    128,
                )
        return response(0)

    result = idm([case], predict, lambda _: (env, "k"))
    assert seen == [6, 6, 6, 3]
    assert result["reach_rate"] == result["coverage"] == 1
    assert result["command_errors"]["pos_l2_mm"] == pytest.approx(1.5)
    assert result["wait_baseline"] == result["wait_share"] == 0
    assert result["visual_dependence_passed"]
    assert all(r["delta"] == r["coverage"] == 1 for r in result["controls"].values())
    swapped = result["controls"]["swapped_after"]
    assert swapped["original_residual_rate"] == 0
    assert swapped["switch_rate"] == swapped["alternative_reach_rate"] == 1


def test_no_visual_evidence_and_wait():
    case = transition(0)
    result = idm([case], lambda _: response(0), lambda _: (CPUWorker(), "k"))
    assert (
        result["reach_rate"]
        == result["wait_share"]
        == result["wait_hit_rate"]
        == result["wait_baseline"]
        == 1
    )
    assert result["controls"]["swapped_after"]["original_residual_rate"] == 1
    assert not result["visual_dependence_passed"]


def test_reference_quarantine_denominator():
    workers = [CPUWorker("reference"), CPUWorker("hidden"), CPUWorker()]
    envs = iter(workers)
    calls = []

    def predict(prompt):
        calls.append(prompt)
        return response(4)

    result = idm([transition() for _ in workers], predict, lambda _: (next(envs), "k"))
    assert len(calls) == 4 and workers[0].calls == 1 and workers[1].calls == 0
    assert result["coverage"] == pytest.approx(1 / 3)
    assert result["reasons"] == {
        "restore_state_mismatch": 1,
        "reference_replay_mismatch": 1,
    }
    assert result["reach_rate"] == 1 and not result["visual_dependence_passed"]


def test_bad_swapped_evidence_and_invalid_model_output():
    case = transition()
    case.judge["alternative"]["digest"] = "0" * 64
    result = idm([case], lambda _: pytest.fail("must quarantine"), lambda _: (CPUWorker(), "k"))
    assert result["reasons"] == {"reference_replay_mismatch": 1}
    case.judge["alternative"] = None
    result = idm([case], lambda _: "oops", lambda _: (CPUWorker(), "k"))
    assert result["eligible"] == 1 and result["reach_rate"] == result["valid_rate"] == 0
    assert result["controls"]["swapped_after"]["coverage"] == 0
    assert not result["visual_dependence_passed"]


def test_reach_requires_applicable_facts_and_reports_command_errors():
    case = transition()
    case.reference["facts"] = {"stage_goal_met": True}
    result = idm(
        [case],
        lambda _: response(4.3),
        lambda _: (CPUWorker(), "k"),
        read_facts=lambda env: {"stage_goal_met": env.x == 40},
    )
    assert result["eligible"] == 1 and result["reach_rate"] == 0
    wrong = json.dumps({"steps": [{"left": ["wait"], "right": ["move x -4", "gripper open"]}]})
    result = idm([transition()], lambda _: wrong, lambda _: (CPUWorker(), "k"))
    errors = result["command_errors"]
    assert errors["hand_error"] == errors["direction_error"] == errors["grip_command_error"] == 1
    assert errors["opening_mae"] > 0
