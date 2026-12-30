"""Control API unit conversions, cold-start reward and reasoning modes."""

import json

import pytest
from scipy.spatial.transform import Rotation

from wmllm.api.protocol import (
    EefDeltaProtocol,
    ParseError,
    compose_arm_step,
    partial_format_score,
)
from wmllm.api.types import ArmState, CameraFrame, Observation, TaskSpec, ThinkMode

BODY = '{"subtask":"Lift","action":{"left_arm":{"x":1.2,"pitch":0.4,"yaw":-0.2},"left_gripper":{"width":-4.7}}}'
PROBE = ('<sim>{"skill":{"kind":"grasp","arm":"left","pos_cm":[1,2,3]},'
         '"pred":{"outcome":"progressed"},"verdict":"commit"}</sim>')


def arm():
    q = Rotation.from_euler("xyz", [0.5, 0.2, -0.6]).as_quat()
    return ArmState((20, 40, 60), tuple(q), 23.7, (0.2,))


@pytest.mark.parametrize("mode", list(ThinkMode))
def test_api_modes_units_and_composition(mode):
    protocol = EefDeltaProtocol()
    system = protocol.render_system(think_mode=mode)
    text = ""
    if mode != ThinkMode.FAST:
        text = "Closing will secure the object." + (PROBE if mode == ThinkMode.SLOW else "")
    assert ("<sim>" in system) == (mode == ThinkMode.SLOW)
    assert ("<think>" in system) == (mode != ThinkMode.FAST)
    raw = (f"<think>{text}</think>\n\n" if text else "") + BODY
    batch = protocol.parse_response(raw, think_mode=mode)
    assert batch.reasoning == text and batch.raw_text == raw and batch.progress == "Lift"
    assert batch.protocol_id == "eef_delta_cm_rad_v4" and batch.position_unit == "cm"
    assert batch.steps[0]["right"][0].kind == "wait"
    commands = batch.steps[0]["left"]
    assert [(cmd.unit, cmd.value) for cmd in commands] == [
        ("rad", 0.4), ("rad", -0.2), ("mm", 12), ("width_cm", -4.7),
    ]
    target = compose_arm_step(arm(), commands)
    assert target.position_mm == (32, 40, 60) and target.qpos == (0.2,)
    assert target.carriage_mm == 0
    assert Rotation.from_quat(target.quaternion_xyzw).as_euler("xyz") == pytest.approx([0.5, 0.6, -0.8])
    partial = protocol.parse_response(BODY.replace("-4.7", "-2"))
    assert compose_arm_step(arm(), partial.steps[0]["left"]).carriage_mm == pytest.approx(13.7)
    assert compose_arm_step(arm(), partial.steps[0]["left"], gripper_width_scale=1).carriage_mm == pytest.approx(3.7)


@pytest.mark.parametrize("mode,text", [
    (ThinkMode.FAST, "<think>Wait</think>"), (ThinkMode.SLOW_FREE, ""),
    (ThinkMode.SLOW, "<think>Grasp it</think>"), (ThinkMode.SLOW, "<think><sim>{}</sim></think>"),
    (ThinkMode.SLOW, "<think>" + PROBE + "<sim></think>"),
])
def test_api_rejects_invalid_reasoning(mode, text):
    with pytest.raises(ParseError):
        EefDeltaProtocol().parse_response(text + BODY, think_mode=mode)


@pytest.mark.parametrize("limit", [{"max_move_cm": 1}, {"max_rotate_rad": 0.3}, {"max_width_delta_cm": 4}])
def test_api_rejects_unsafe_commands(limit):
    with pytest.raises(ParseError, match="safety"):
        EefDeltaProtocol(**limit).parse_response(BODY)


def test_measurement_override_images_and_feedback():
    protocol = EefDeltaProtocol(embodiment="Panda", arms=("arm",), cameras={"ext1": "fixed", "wrist": "moving"},
                                include_subtask=False, action_mode="actions", max_steps_per_turn=2)
    assert protocol.width_cm == 8 and EefDeltaProtocol().width_cm == 8.8
    assert EefDeltaProtocol(embodiment="dualarm3cam_aloha_agilex").width_cm == 9
    task = TaskSpec("id", "Lift the cup")
    frames = tuple(CameraFrame(k, path=k) for k in protocol.cameras)
    obs = Observation(0, frames, {"arm": arm()}, extra={"gripper_width_cm": {"arm": 5.2}})
    feedback = {"status": "partial", "planned_steps": 2, "executed_steps": 1, "skipped_steps": 1}
    user = protocol.render_user(task, obs, turn=2, feedback=feedback)
    state, receipt = user.splitlines()[4:6]
    assert json.loads(state) == {"arm": {'x': 2, 'y': 4, 'z': 6, 'roll': 0.5, 'pitch': 0.2, 'yaw': -0.6},
                                 "gripper": {"width": 5.2}}
    assert task.instruction in user and user.endswith("[ext1]<image>[wrist]<image>")
    assert json.loads(receipt.removeprefix("Feedback: ")) == feedback and 'Omit "subtask"' in user
    user = protocol.render_user(task, Observation(0, (), obs.arms), turn=3, feedback="Blocked")
    assert "Blocked" in user and '"width":4.7' in user
    parsed = protocol.parse_response('{"actions":[{},{"arm":{"z":-0.5}}]}')
    assert parsed.steps[1]["arm"][0].value == -5 and parsed.progress is None
    with pytest.raises(ParseError):
        protocol.parse_response('{"actions":[{},{},{}]}')
    rollout = EefDeltaProtocol(action_mode="rollout").parse_response(
        '{"subtask":"Check","rollout":[{"action":{},"outcome":{"right_arm":{"z":2}}}]}'
    )
    assert rollout.steps[0]["right"][0].kind == "wait"


@pytest.mark.parametrize("body", [
    BODY, '{"subtask":"Lift","actions":[{},{"arm":{"z":1}}]}',
    '{"subtask":"Check","rollout":[{"action":{},"outcome":{}}]}',
    '{"progress":"Lift","steps":[{"left":["move z +1"],"right":["wait"]}]}',
])
def test_graduated_format_rewards(body):
    assert partial_format_score("bad") == 0
    assert 0 < partial_format_score("{}") < partial_format_score('{"subtask":"Lift","actions":[]}')
    partial = partial_format_score('{"subtask":"Lift","action":{"arm":{"z":1,"width":2}}}')
    assert 0.45 < partial < partial_format_score(body) <= 0.85
