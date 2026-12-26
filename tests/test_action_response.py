"""The forecast is available in full, but an execution batch contains only its first action."""

import json

import pytest

from wmllm.api.action_response import parse_action_response
from wmllm.api.protocol import ParseError
from wmllm.protocols.robot_profile import SINGLE

DOWN = {"left": ["wait"], "right": ["move z -2.0"]}
CLOSE = {"left": ["wait"], "right": ["gripper close"]}


def reply(actions, **overrides):
    data = {"subtask": "Pick up the pen", "actions": actions}
    return json.dumps({**data, **overrides})


def test_parse_plan_and_execute_only_the_first_action():
    text = reply([DOWN, CLOSE])
    plan = parse_action_response(text, view="future_action")
    assert plan.subtask == "Pick up the pen"
    assert len(plan.actions) == 2
    assert plan.actions[0]["right"][0].value == -20
    assert plan.actions[1]["right"][0].kind == "gripper"
    assert plan.actions[1]["right"][0].value == 0
    batch = plan.to_action_batch()
    assert batch.steps == (plan.actions[0],)
    assert batch.position_unit == "mm"
    assert parse_action_response(text).actions == plan.actions


def test_single_arm_parallel_commands_do_not_create_an_extra_step():
    combined = {"arm": ["move z -2", "gripper 0.35"]}
    text = reply([combined])
    plan = parse_action_response("<think>\n</think>\n" + text, arms=SINGLE)
    assert len(plan.actions) == 1
    assert [cmd.value for cmd in plan.actions[0]["arm"]] == [-20, 0.35]
    with pytest.raises(ParseError):
        parse_action_response(text)


@pytest.mark.parametrize("view", ["control", "future_action"])
def test_unbounded_plan_includes_actions_after_gripper(view):
    for n in (1, 2, 3, 4, 10, 15):
        plan = parse_action_response(reply([DOWN] * n), view=view)
        assert len(plan.actions) == n
    plan = parse_action_response(reply([DOWN, CLOSE, DOWN]), view=view)
    assert len(plan.actions) == 3
    assert len(plan.to_action_batch().steps) == 1


def test_robot_names_are_checked_even_with_a_one_shot_iterator():
    arms = ("left", "right")
    plan = parse_action_response(reply([DOWN, CLOSE]), arms=iter(arms), view="future_action")
    assert all(set(step) == set(arms) for step in plan.actions)
    with pytest.raises(ParseError):
        parse_action_response(reply([{}]), arms=iter(arms))


@pytest.mark.parametrize("bad", [
    reply([]), reply([DOWN, CLOSE, {"left": ["wait"], "right": ["move z -99"]}]), reply([DOWN], next="Reobserve."),
    reply([CLOSE], next=None), reply([DOWN], subtask="done"),
    reply([DOWN], future_actions=[CLOSE]), reply([DOWN], subtask=" "),
    reply([DOWN], expected_change="right closing"), reply([DOWN], result=None),
    reply([DOWN], success=True), reply([DOWN]) + " done",
    reply([DOWN, {"left": ["wait"], "right": ["move z +31"]}]),
    reply([{"left": ["wait"], "right": ["wait", "move z +1"]}]),
    reply([{"arm": ["wait"]}]), reply([{"right": ["wait"]}]),
    reply([DOWN]).replace('"actions":', '"actions": [], "actions":'),
    reply([DOWN]).replace('"right":', '"right": ["wait"], "right":'),
    '<think>extra text</think>' + reply([DOWN]),
    '{"progress":"Pick up the pen","steps":[{"left":["wait"],"right":["wait"]}]}',
])
def test_invalid_forecasts_are_never_partially_accepted(bad):
    with pytest.raises(ParseError):
        parse_action_response(bad, view="future_action")
