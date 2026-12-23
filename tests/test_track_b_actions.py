import json

import pytest

from wmllm.api.protocol import compose_arm_step
from wmllm.api.types import ArmState, Observation
from wmllm.eval.benchmarks.track_b.action_adapter import (
    DELTA,
    arm_errors,
    command_target,
    decode_action,
    encode_state,
    relative_rpy,
    rotation,
    to_native,
)


def obs(width=22, rpy=(0, 0, 90)):
    arm = ArmState((10, 20, 30), tuple(rotation(rpy).as_quat()), width)
    return Observation(
        0,
        (),
        {"left": arm, "right": arm},
        extra={"joint_limits_mm": dict.fromkeys(("left", "right"), (0, 44))},
    )


def action(*commands, protocol="eef_primitives_v1"):
    return decode_action(
        json.dumps({"steps": [{"left": commands, "right": ["wait"]}]}),
        protocol=protocol,
    )


@pytest.mark.parametrize("robot", ["piper", "trossen", "robotwin"])
def test_roundtrip(robot):
    before = obs(rpy=(25, 31, -76))
    state = encode_state(before, robot)
    batch = action(
        "rotate roll +20",
        "rotate pitch -16",
        "rotate yaw +10",
        "move z +1.4",
        "gripper 0.6",
    )
    native = to_native(batch, before, robot)
    arm = compose_arm_step(before.arms["left"], native.steps[0]["left"])
    if robot == "robotwin":
        grip = native.steps[0]["left"][-1]
        assert grip.unit == "target_01"
        arm = ArmState(arm.position_mm, arm.quaternion_xyzw, grip.value * 44)
    after = Observation(1, (), dict(before.arms, left=arm), extra=before.extra)
    errors = arm_errors(encode_state(after, robot)["left"], command_target(batch, state, robot)["left"])
    assert errors["pos_l2_mm"] <= 1 and errors["rot_deg"] <= 0.2 and errors["opening_mae"] <= 0.01
    assert native.steps[0]["right"][0].kind == "wait"


def test_noncommuting_rotation():
    # With yaw 90°, local roll becomes fixed-axis pitch, followed by 0.53° of yaw.
    before = obs(rpy=(0, 0, 90))
    rpy = [0, 0, 90]
    angles = relative_rpy(rpy, [10, 0, 0.53])
    batch = action(
        *(f"rotate {a} {v:+.3f}" for a, v in zip(("roll", "pitch", "yaw"), angles) if round(v, 3))
    )
    state = encode_state(before, "piper")
    actual = command_target(batch, state, "piper")["left"]
    expected = dict(actual, rpy_deg=[10, 0, 90.53])
    assert arm_errors(actual, expected)["rot_deg"] < 0.002
    naive = command_target(action("rotate roll +10", "rotate yaw +0.53"), state, "piper")["left"]
    assert arm_errors(naive, expected)["rot_deg"] == pytest.approx(14, abs=0.2)


def test_grasp_point_and_width_semantics():
    assert encode_state(obs(), "robotwin")["left"]["position_cm"] == pytest.approx([79, -1, 3])
    assert encode_state(obs(100), "piper")["left"]["measured_opening"] == pytest.approx(100 / 105)
    for robot, width in [("piper", 89), ("trossen", 44)]:
        assert to_native(action("gripper open"), obs(width), robot).steps[0]["left"][0].value == 0
        assert to_native(action("gripper open"), obs(width), robot).steps[0]["left"][0].kind == "grip"
        assert to_native(action("wait"), obs(width), robot).steps[0]["left"][0].kind == "wait"
        with pytest.raises(ValueError):
            to_native(action("grip +1", protocol=DELTA), obs(width), robot)
    assert to_native(action("gripper open"), obs(105), "piper").steps[0]["left"][0].value == -16
    assert (
        to_native(action("move x +1", protocol=DELTA), obs(), "trossen").steps[0]["left"][0].value == 1
    )


@pytest.mark.parametrize(
    "items",
    [
        [],
        ["move x +1", "move x -1"],
        ["rotate yaw +91"],
        ["wait", "gripper open"],
        ["gripper 1.01"],
        ["gripper NaN"],
        ["move y 1"],
        ["move y +31"],
        ["done"],
        ["point down"],
        ["home"],
        ["move x +inf"],
        ["rotate x +2"],
    ],
)
def test_strict_commands(items):
    with pytest.raises(ValueError):
        action(*items)


@pytest.mark.parametrize(
    "text",
    [
        '{"steps":[],"steps":[{"left":["wait"],"right":["wait"]}]}',
        '{"steps":[{"left":["wait"],"right":["wait"]}],"answer":1}',
        '{"steps":[{"left":["wait"],"right":["wait"],"other":[]}]}',
        '{"steps":[{"left":["wait"]}]}',
        '{"steps":[]}',
        '{"progress":NaN}',
        '{"progress":"done","steps":[{"left":["wait"],"right":["wait"]}]}',
    ],
)
def test_strict_structure(text):
    for protocol in (DELTA, "eef_primitives_v1"):
        with pytest.raises(ValueError):
            decode_action(text, protocol=protocol)
        with pytest.raises(ValueError):
            decode_action(action("wait").raw_text, protocol=protocol, horizon=2)
