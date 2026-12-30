"""CPU checks for the calibrated SPAR runner. No RoboTwin, network or renderer required."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from scipy.spatial.transform import Rotation

from wmllm.eval.benchmarks.adapters import nanoastra
from wmllm.eval.benchmarks.types import BenchmarkError, RunRequest

PROTOCOL = "eef_delta_cm_rad_v1"
DELTA_PROTOCOLS = (PROTOCOL, "eef_delta_cm_rad_v2", "eef_delta_cm_rad_v3")


@pytest.fixture
def runner(monkeypatch):
    monkeypatch.syspath_prepend(str(nanoastra.root()))
    pytest.importorskip("nanoastra.agent")
    from wmllm.eval.benchmarks import robotwin_delta

    return robotwin_delta


@pytest.mark.parametrize("protocol", nanoastra.SPAR_PROTOCOLS)
def test_request_and_result_must_match_policy(tmp_path, monkeypatch, protocol):
    request = RunRequest("robotwin", "nanoastra", model_protocol=protocol)
    for config in ("blocking", "streaming"):
        with pytest.raises(BenchmarkError, match="paused"):
            nanoastra.normalize(replace(request, config=config))
    monkeypatch.setattr(nanoastra, "models", lambda *args: {"test": {}})
    monkeypatch.setattr(nanoastra, "seed_files", lambda: {"click_bell": None})
    normalized, _ = nanoastra.normalize(request)
    assert normalized.config == "paused" and normalized.model_protocol == protocol
    record = {
        "task": "test",
        "episode": 0,
        "seed": 9,
        "mode": "paused",
        "success": True,
    }
    path = tmp_path / "episode_000/result.json"
    path.parent.mkdir()
    path.write_text(json.dumps(record))
    with pytest.raises(BenchmarkError):
        list(nanoastra.samples(tmp_path, "test", "paused", [9], model_protocol=protocol))
    path.write_text(json.dumps(dict(record, model_protocol=protocol)))
    assert next(nanoastra.samples(tmp_path, "test", "paused", [9], model_protocol=protocol))[
        "correct"
    ]
    with pytest.raises(BenchmarkError):
        list(nanoastra.samples(tmp_path, "test", "paused", [9]))


def robot():
    joint = SimpleNamespace(get_limits=lambda: [[0, 0.04765]])
    return SimpleNamespace(
        left_gripper=[(joint,)],
        right_gripper=[(joint,)],
        left_gripper_scale=(-0.01, 0.045),
        right_gripper_scale=(-0.01, 0.045),
    )


def observation(x=25.0):
    wrist = Rotation.from_euler("xyz", [0.6, -0.5, 1.2]).as_matrix()
    arm = {
        "position_cm": [x, -1.5, 30],
        "approach": wrist[:, 0],
        "finger_axis": wrist[:, 1],
        "gripper_measured": 3.0 / 9.53,
        "gripper_commanded": 1.0,
    }
    return {"left": arm, "right": arm}


def test_euler_target_and_measured_grip(runner):
    grip = runner.Gripper.calibrated(robot(), "left")
    state = runner.measured_state(observation(), grip)
    assert list(state["left_arm"].values()) == pytest.approx([25, -1.5, 30, 0.6, -0.5, 1.2])
    assert state["left_gripper"]["width"] == pytest.approx(3.0)
    assert grip.width_cm == pytest.approx(9.0)
    assert grip.command(3, -4) == 0
    assert grip.command(3, 8) == 1
    assert grip.command(3, 0) is None


def test_base_and_home_poses(runner):
    grip = runner.Gripper.calibrated(robot(), "left")
    np.testing.assert_array_equal(runner.BASE_ORIGIN_CM, [23.10, -0.465, 78.15])
    joints = [[23.05, 29.70, 78.20], [23.15, -30.63, 78.10]]
    np.testing.assert_allclose(runner.BASE_ORIGIN_CM, np.mean(joints, axis=0), atol=1e-13, rtol=0)
    arms = {}
    for side, position, yaw in [
        ("left", [45.6172, 30.0323, 94.1998], 0.02),
        ("right", [45.7194, -30.5233, 94.0998], 0.01),
    ]:
        wrist = Rotation.from_euler("z", yaw).as_matrix()
        arms[side] = {
            "position_cm": position, "approach": wrist[:, 0], "finger_axis": wrist[:, 1],
            "gripper_measured": 8.847 / 9.53,
        }
    state = runner.calibrated_state(arms, grip)
    for side, xyz, yaw in [
        ("left", [26.0165, 30.5673, 16.0498], 0.02 - np.pi),
        ("right", [26.1192, -30.0233, 15.9498], 0.01 - np.pi),
    ]:
        pose = list(state[side + "_arm"].values())
        assert pose[:3] == pytest.approx(xyz, abs=1e-4)
        assert pose[3:] == pytest.approx([np.pi, np.pi / 2, yaw], abs=1e-12)
        assert state[side + "_gripper"]["width"] == pytest.approx(8.847)


@pytest.mark.parametrize("axis,yaw", [
    ([0, -1, 0], 0),
    ([0, 1, 0], np.pi),
    ([1, 0, 0], np.pi / 2),
    ([-1, 0, 0], -np.pi / 2),
])
def test_downward_wrist_convention(runner, axis, yaw):
    np.testing.assert_array_equal(runner._WRIST_BASIS, [[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    arms = observation()
    arms["left"].update(approach=[0, 0, -1], finger_axis=axis)
    state = runner.calibrated_state(arms, runner.Gripper.calibrated(robot(), "left"))
    r, p, y = list(state["left_arm"].values())[3:]
    assert abs(r) == pytest.approx(np.pi)
    assert p == pytest.approx(0)
    assert np.exp(1j * y) == pytest.approx(np.exp(1j * yaw))
    wrist = Rotation.from_euler("xyz", [r, p, y]).as_matrix()
    np.testing.assert_allclose(wrist[:, 1], axis, atol=1e-12)
    np.testing.assert_allclose(wrist[:, 2], [0, 0, -1], atol=1e-12)


def _command(runner, grip, state, xyz=(0, 0, 0), rpy=(0, 0, 0), width=0):
    delta = {
        "left_arm": dict(zip(("x", "y", "z", "roll", "pitch", "yaw"), [*xyz, *rpy], strict=True)),
        "left_gripper": {"width": width},
    }
    return runner.delta_arm("left", state, delta, grip)


def test_tip_compensation_and_preload(runner):
    grip = runner.Gripper.calibrated(robot(), "left")
    arms = observation()
    arms["left"].update(approach=[1, 0, 0], finger_axis=[0, 1, 0])
    state = runner.calibrated_state(arms, grip)
    assert _command(runner, grip, state) is None
    close = _command(runner, grip, state, width=-4)
    assert close.gripper == 0 and not close.motions
    move = _command(runner, grip, state, xyz=[2, 0, -4], width=1.5)
    assert move.gripper == pytest.approx((0.0225 + 0.01) / 0.055)
    assert move.motions == [runner.Command("move", "x", 2), runner.Command("move", "z", -4)]
    down = _command(runner, grip, state, rpy=[0, -np.pi / 2, 0])
    assert down.gripper is None
    assert [(c.kind, c.axis) for c in down.motions] == [("rotate", "pitch"), ("move", "x"), ("move", "z")]
    assert [c.value for c in down.motions] == pytest.approx([90, 3.5, 3.5])


def _replay(arms, wrist, step):
    # Replay fixed-axis commands at the original grasp point, independently
    # reconstructing the tip and wrist axes from the final physical pose.
    grasp = np.array(arms["left"]["position_cm"])
    for command in step.motions:
        if command.kind == "rotate":
            axis = {"roll": "x", "pitch": "y", "yaw": "z"}[command.axis]
            wrist = Rotation.from_euler(axis, command.value, degrees=True).as_matrix() @ wrist
        else:
            grasp["xyz".index(command.axis)] += command.value
    actual_tip = grasp + 3.5 * wrist[:, 0] - [23.10, -0.465, 78.15]
    return actual_tip, np.column_stack((-wrist[:, 2], wrist[:, 1], wrist[:, 0]))


def _check_endpoint(runner, grip, wrist, xyz, drpy):
    arms = observation()
    arms["left"].update(approach=wrist[:, 0], finger_axis=wrist[:, 1])
    state = runner.calibrated_state(arms, grip)
    pose = list(state["left_arm"].values())
    step = _command(runner, grip, state, xyz, drpy)
    actual_tip, actual_rotation = _replay(arms, wrist, step)
    expected = Rotation.from_euler("xyz", np.array(pose[3:]) + drpy)
    np.testing.assert_allclose(actual_rotation, expected.as_matrix(), atol=1e-9, rtol=0)
    np.testing.assert_allclose(actual_tip, np.array(pose[:3]) + xyz, atol=1e-9, rtol=0)


def test_random_calibrated_endpoints_and_yaw_wrap(runner):
    rng = np.random.default_rng(790)
    grip = runner.Gripper.calibrated(robot(), "left")
    for wrist in Rotation.random(1000, random_state=rng).as_matrix():
        _check_endpoint(runner, grip, wrist, rng.normal(size=3), rng.normal(size=3))
    for yaw in (-3.13, 3.13):
        start = Rotation.from_euler("xyz", [0.2, -0.1, yaw]).as_matrix()
        wrist = np.column_stack((start[:, 2], start[:, 1], -start[:, 0]))
        _check_endpoint(runner, grip, wrist, [2, 0, -4], [0.4, 0.25, np.sign(yaw) * 0.2])


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [0, 1e-8, 5e-8, 2e-7])
def test_singular_relative_rotations(runner, sign, offset):
    grip = runner.Gripper.calibrated(robot(), "left")
    for pitch in [sign * np.pi / 2 - offset, sign * np.pi / 2 + offset]:
        angles = [0.6, pitch, -1.2]
        goal = Rotation.from_euler("xyz", angles)
        recovered = runner._fixed_xyz(goal)
        if offset == 0:
            assert recovered[2] == 0
        roundtrip = Rotation.from_euler("xyz", recovered).as_matrix()
        np.testing.assert_allclose(roundtrip, goal.as_matrix(), rtol=0, atol=1e-11)
        # A physical wrist with approach +z, opening +y starts at identity.
        wrist = np.array([[0, 0, -1], [0, 1, 0], [1, 0, 0]], dtype=float)
        _check_endpoint(runner, grip, wrist, [1, -1, 0], angles)


@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [0, 1.9e-5, 9.99e-4, 1.001e-3])
def test_measurement_poles_preserve_heading(runner, sign, offset):
    goal = Rotation.from_euler("xyz", [-0.89, sign * (np.pi / 2 - offset), -0.87])
    angles = runner._wrist_rpy(goal)
    if offset >= 1e-3:
        np.testing.assert_allclose(angles, runner._fixed_xyz(goal), atol=1e-12)
        return
    assert angles[:2] == pytest.approx([np.pi, sign * np.pi / 2])
    assert -np.pi <= angles[2] <= np.pi
    actual = Rotation.from_euler("xyz", angles)
    heading = goal.as_matrix()[:2, 2]
    np.testing.assert_allclose(actual.as_matrix()[:2, 2], heading / np.linalg.norm(heading), atol=1e-12)
    assert (actual * goal.inv()).magnitude() < 1e-3


@pytest.mark.parametrize("tilt", [-1.2e-5, 0, 1.2e-5])
def test_first_negative_pitch_lowers_fingers_without_tip_drift(runner, tilt):
    grip = runner.Gripper.calibrated(robot(), "left")
    # ALOHA's small initial tilt and twist used to flip the pitch response.
    wrist = Rotation.from_euler("xyz", [-1.5e-5, tilt, 0.02]).as_matrix()
    arms = observation()
    arms["left"].update(approach=wrist[:, 0], finger_axis=wrist[:, 1])
    state = runner.calibrated_state(arms, grip)
    pose = list(state["left_arm"].values())
    assert pose[3:] == pytest.approx([np.pi, np.pi / 2, 0.02 - np.pi], abs=1e-12)
    agent = runner.SparAgent(None, "paused", model_protocol=PROTOCOL)
    policy, _ = agent._policy(task="Lift", embodiment="ALOHA", arms=runner.ARMS,
                              width_cm=grip.width_cm, **runner._DELTA_PROFILE)
    assert agent._steps(policy.parse("{}"), state, grip, arms)[0].left is None
    for angle in (0.01, 0.25, np.pi / 2):
        parsed = policy.parse(json.dumps({"left_arm": {"pitch": -angle}}))
        step, = agent._steps(parsed, state, grip, arms)
        tip, rotated = _replay(arms, wrist, step.left)
        np.testing.assert_allclose(tip, pose[:3], rtol=0, atol=1e-11)
        assert rotated[2, 2] == pytest.approx(-np.sin(angle), abs=2e-5)
        np.testing.assert_allclose(rotated[:, 1], wrist[:, 1], atol=2e-5)
        angles = runner._wrist_rpy(Rotation.from_matrix(rotated))
        np.testing.assert_allclose(Rotation.from_euler("xyz", angles).as_matrix(), rotated, atol=1e-11)


class Environment:
    success = False
    step_limit = 12
    steps_used = 0

    def __init__(self):
        self.task = SimpleNamespace(robot=robot())
        self.views = [
            SimpleNamespace(name=k, image=Image.new("RGB", (8, 8), color))
            for k, color in zip(
                ("overview", "left_camera", "right_camera"),
                ("red", "blue", "green"),
                strict=True,
            )
        ]

    def observe(self):
        return {"views": self.views, "state": observation(25.0 + self.steps_used)}

    def wait(self):
        self.steps_used += 1
        return {"ok": True}

    def execute(self, actions):
        self.steps_used += 1
        assert list(actions) == ["right"]
        assert actions["right"].gripper == 0 and not actions["right"].motions
        self.success = True
        return [{"command": "grip", "ok": True}]

    @property
    def budget_exhausted(self):
        return self.steps_used >= self.step_limit


class Client:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.requests = []

    def chat(self, messages, extra):
        self.requests.append((messages, extra))
        text = next(self.replies)
        return SimpleNamespace(
            text=text or "",
            error=None if text else "service error",
            prompt_tokens=100,
            completion_tokens=20,
        )


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
def test_raw_overview_and_wrist_views(runner, tmp_path, protocol):
    class RawEnvironment(Environment):
        step_limit = 2

        def __init__(self):
            super().__init__()
            self.task.get_obs = self.get_obs
            self.calls = []
            self.frames = []

        def observe(self):
            pytest.fail("delta must bypass the guide overlay and contrast enhancement")

        def get_obs(self):
            self.calls.append("wrist")
            # Non-contiguous, asymmetric, low-contrast RGB exposes flips and enhancement.
            rgb = np.arange(480 * 640 * 3, dtype=np.uint8).reshape(480, 640, 3) % 43
            left = (rgb + 67 + self.steps_used)[:, ::-1]
            right = (rgb + 122 + self.steps_used)[::-1]
            self.frames.append([left, right])
            return {"observation": {"left_camera": {"rgb": left}, "right_camera": {"rgb": right}}}

        def _overview_rgb(self):
            self.calls.append("overview")
            head = np.arange(720 * 960 * 3, dtype=np.uint8).reshape(720, 960, 3) % 51
            head += 80 + self.steps_used
            self.frames[-1].insert(0, head)
            return head

        def state(self):
            self.calls.append("state")
            return observation(25.0 + self.steps_used)

    env = RawEnvironment()
    hold = "{}" if protocol == PROTOCOL else '{"subtask":"Hold","action":{}}'
    client = Client([hold] * 2)
    runner.SparAgent(client, "paused", model_protocol=protocol).run_episode(env, "Lift", tmp_path)
    assert env.calls == ["wrist", "overview", "state"] * 2
    assert len(client.requests) == 2
    assert not list(tmp_path.glob("*overview*"))
    system = client.requests[0][0][0]["content"]
    assert "dualarm3cam_aloha_agilex" in system and "midpoint between the fingertips" in system
    assert "+x points toward the top of the image and +y toward the left" in system
    assert "Wrist +z points along the fingers and wrist +y is the opening axis" in system
    assert all(x not in system for x in ("Guide ticks", "adding 1.57", "pinches along", "start pointing"))
    for i, frames in enumerate(env.frames, 1):
        parts = client.requests[i - 1][0][-1]["content"]
        for part, name, rgb in zip(parts[1::2], ("head", "left_camera", "right_camera"), frames, strict=True):
            image = Image.fromarray(rgb).resize((480, 360), Image.Resampling.LANCZOS)
            jpeg = runner.encode_image(image)
            assert (tmp_path / f"turn{i:03d}_{name}.jpg").read_bytes() == jpeg
            assert part == runner.image_part(jpeg)


@pytest.mark.parametrize("name", ["overview", "left_camera", "right_camera"])
@pytest.mark.parametrize("rgb", [
    None, [], np.zeros((8, 8)), np.zeros((8, 8, 4), np.uint8), np.zeros((8, 8, 3), float),
    np.zeros((0, 8, 3), np.uint8), np.zeros((8, 0, 3), np.uint8),
])
def test_missing_or_invalid_simulator_rgb_fails(runner, name, rgb):
    env = Environment()
    valid = np.zeros((12, 16, 3), np.uint8)
    cameras = {k: {"rgb": valid} for k in ("left_camera", "right_camera")}
    if name != "overview":
        cameras[name] = {} if rgb is None else {"rgb": rgb}
    env.task.get_obs = lambda: {"observation": cameras}
    env._overview_rgb = lambda: rgb if name == "overview" else valid
    env.state = observation
    with pytest.raises(ValueError, match=name):
        runner._observe(env, True)


def test_synthetic_observation_is_not_recaptured(runner):
    env = Environment()
    env.task.get_obs = lambda: pytest.fail("unexpected second observation")
    _, views = runner._observe(env, True)
    assert views["overview"] is env.views[0].image


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
def test_multiturn_uses_new_measurements_images_and_upstream_judge(runner, tmp_path, protocol):
    fence = "```"
    reply = "Close now.</think>\n\n" + fence + 'json\n{"right_gripper":{"width":-3.1}}\n' + fence
    hold = "{}"
    if protocol != PROTOCOL:
        hold = '{"subtask":"Reach the cup","action":{}}'
        reply = '{"subtask":"Grab the cup","action":{"right_gripper":{"width":-3.1}}}'
    client = Client([hold] * 4 + [reply])
    result = runner.SparAgent(client, "paused", model_protocol=protocol).run_episode(
        Environment(), "Test task", tmp_path
    )
    assert result.success and result.finished_reason == "success"
    assert result.model_protocol == protocol and result.steps_used == result.model_calls == 5
    assert (result.prompt_tokens, result.completion_tokens) == (500, 100)
    messages, extra = client.requests[-1]
    assert extra["chat_template_kwargs"]["enable_thinking"] is (protocol == PROTOCOL)
    assert extra["max_tokens"] == 512
    assert (extra["temperature"], extra["top_p"], extra["top_k"]) == (0, 1, -1)
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 3 + ["user"]
    assert "Test task" in messages[0]["content"]
    assert "radians" in messages[0]["content"]
    if protocol != PROTOCOL:
        assert all(m["content"].endswith(hold) for m in messages[2::2])
        assert all('containing "subtask" and "action".' in m["content"][0]["text"] for m in messages[1::2])
    for message in messages[1::2]:
        images = [p for p in message["content"] if p["type"] == "image_url"]
        assert len(images) == 3 and len({p["image_url"]["url"] for p in images}) == 3
    text = (tmp_path / "trace.json").read_text()
    assert "base64" not in text
    offset = -23.10 + 3.5 * observation()["left"]["approach"][0]
    assert [r["state"]["left_arm"]["x"] for r in json.loads(text)] == pytest.approx(
        [x + offset for x in range(25, 30)], abs=1e-12
    )
    assert len(list(tmp_path.glob("turn*.jpg"))) == 15


@pytest.mark.parametrize(
    "protocol,reply,reason",
    [
        (PROTOCOL, None, "model_error"),
        ("eef_delta_cm_rad_v2", "<think>go</think>{}", "parse_failure"),
        ("eef_delta_cm_rad_v2", "{}", "parse_failure"),
        ("eef_delta_cm_rad_v2", '{"subtask":"Hold"}', "parse_failure"),
        ("eef_delta_cm_rad_v2", '{"action":{}}', "parse_failure"),
        ("eef_delta_cm_rad_v2", '{"subtask":" ","action":{}}', "parse_failure"),
        (PROTOCOL, '{"steps":[{"left":["wait"],"right":["wait"]}]}', "parse_failure"),
        (
            "spar_steps_v1",
            '{"subtask":"Hold","actions":[{"left":["wait"],"right":["wait"]}]}',
            "parse_failure",
        ),
        ("spar_actions_v3", '{"left_arm":{"x":2}}', "parse_failure"),
    ],
)
def test_invalid_replies_do_not_act(runner, protocol, reply, reason):
    client = Client([reply] * 4)
    result = runner.SparAgent(client, "paused", model_protocol=protocol).run_episode(
        Environment(), "Test task"
    )
    assert result.finished_reason == reason and not result.success
    assert result.model_calls == 4 and result.steps_used == 0


@pytest.mark.parametrize(
    ("protocol", "scenario"),
    [
        ("spar_steps_v1", "single_step"),
        ("spar_actions_v3", "complete"),
        ("spar_actions_v3", "failed_step"),
        ("spar_actions_v3", "budget"),
    ],
)
def test_primitive_plan_respects_execution_and_budget(runner, protocol, scenario, tmp_path):
    class PlanEnvironment(Environment):
        def execute(self, actions):
            if self.steps_used:
                return super().execute(actions)
            self.steps_used += 1
            commands = actions["left"].motions
            assert {(c.kind, c.axis, c.value) for c in commands} == {
                ("move", "x", 2.5),
                ("rotate", "yaw", -24),
            }
            assert actions["right"].gripper == pytest.approx((0.0225 + 0.01) / 0.055)
            return [{"command": "move", "ok": scenario != "failed_step"}]

    def response(steps):
        if protocol == "spar_steps_v1":
            return json.dumps({"progress": "Move and close.", "steps": steps})
        return json.dumps({"subtask": "Move and close.", "actions": steps})

    first = {"left": ["move x +2.5", "rotate yaw -24"], "right": ["gripper 0.5"]}
    second = {"left": ["wait"], "right": ["gripper close"]}
    initial = [first] if scenario == "single_step" else [first, second]
    client = Client([response(initial), response([second])])
    env = PlanEnvironment()
    env.task.get_obs = lambda: pytest.fail("primitives must use env.observe()")
    env._overview_rgb = env.task.get_obs
    env.state = observation
    if scenario == "budget":
        env.step_limit = 1
    result = runner.SparAgent(client, "paused", model_protocol=protocol).run_episode(
        env, "Test task", tmp_path
    )
    messages = client.requests[0][0]
    assert "Guide ticks are 5 cm apart" in messages[0]["content"]
    assert "3.5 cm short of their tips" in messages[0]["content"]
    parts = messages[-1]["content"]
    guide = runner.encode_image(env.views[0].image)
    assert parts[1] == runner.image_part(guide)
    assert (tmp_path / "turn001_overview.jpg").read_bytes() == guide
    assert not (tmp_path / "turn001_head.jpg").exists()
    left = json.loads(parts[-1]["text"].split("CURRENT STATE: ")[1])["left"]
    assert left["position_cm"] == [25, -1.5, 30]
    assert left["rpy_deg"] == pytest.approx(np.degrees([0.6, -0.5, 1.2]), abs=1e-5)
    assert result.model_protocol == protocol
    assert result.model_calls == (2 if scenario in ("single_step", "failed_step") else 1)
    if scenario == "failed_step":
        assert [m["role"] for m in client.requests[-1][0]] == ["system", "user"]
    if scenario == "single_step":
        assert [m["role"] for m in client.requests[-1][0]] == [
            "system",
            "user",
            "assistant",
            "user",
        ]
    extra = client.requests[0][1]
    assert extra["chat_template_kwargs"]["enable_thinking"] is False
    assert extra["max_tokens"] == (512 if protocol == "spar_steps_v1" else 1536)
    assert (extra["temperature"], extra["top_p"], extra["top_k"]) == (0, 1, -1)
    if scenario == "budget":
        assert result.steps_used == 1 and result.finished_reason == "step_limit"
    else:
        assert result.steps_used == 2 and result.success


def test_child_uses_selected_agent_only(runner, tmp_path):
    script = tmp_path / "scripts/eval_robotwin.py"
    script.parent.mkdir()
    script.write_text(
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parents[1]))\n"
        "from nanoastra.agent import Agent\n"
        "assert '--model_protocol' not in sys.argv\n"
        "print(getattr(Agent, 'func', Agent).__module__, getattr(Agent, 'keywords', {}).get('model_protocol', 'native'))\n"
    )
    (tmp_path / "nanoastra").symlink_to(nanoastra.root() / "nanoastra", target_is_directory=True)
    env = dict(
        os.environ,
        NANOASTRA_ROOT=str(tmp_path),
        PYTHONPATH="",
        CUDA_VISIBLE_DEVICES="",
        PYTHONDONTWRITEBYTECODE="1",
    )
    env.pop("ROBOTWIN_ROOT", None)
    for mode in ("native", *nanoastra.SPAR_PROTOCOLS):
        module = "nanoastra.agent" if mode == "native" else runner.__name__
        output = subprocess.check_output(
            [
                sys.executable,
                str(nanoastra.CALIBRATED),
                "--model_protocol",
                mode,
                "--mode",
                "paused",
            ],
            cwd=tmp_path,
            env=env,
            text=True,
        )
        assert output.strip().splitlines()[-1] == f"{module} {mode}"


@pytest.mark.parametrize("protocol", ["eef_delta_cm_rad_v2", "eef_delta_cm_rad_v3"])
def test_compact_dispatch_without_simulator(monkeypatch, protocol):
    """Exercise the adapter on CPU when the optional nanoAstra checkout is absent."""
    import runpy
    from collections import namedtuple

    from wmllm.eval.benchmarks.fast_delta_policy import FastDeltaPolicy

    monkeypatch.setitem(sys.modules, "nanoastra.agent", SimpleNamespace(
        FAILED_REPLIES_ALLOWED=3, MAX_TURNS={"paused": 10}, EpisodeResult=object))
    monkeypatch.setitem(sys.modules, "nanoastra.client", SimpleNamespace(encode_image=None, image_part=None))
    monkeypatch.setitem(sys.modules, "nanoastra.steps", SimpleNamespace(
        ArmStep=namedtuple("ArmStep", "side motions gripper"), Command=namedtuple("Command", "kind axis value"),
        Step=namedtuple("Step", "left right"), execute_steps=None))
    monkeypatch.delitem(sys.modules, "wmllm.eval.benchmarks.robotwin_delta", raising=False)
    runner = SimpleNamespace(**runpy.run_module("wmllm.eval.benchmarks.robotwin_delta", alter_sys=True))
    agent = runner.SparAgent(None, "paused", model_protocol=protocol)
    grip = runner.Gripper.calibrated(robot(), "left")
    policy, kwargs = agent._policy(task="Lift.", embodiment="ALOHA", arms=runner.ARMS, frame="+z up",
                                   reference_point="EEF", width_cm=grip.width_cm, cameras={"head": "overview"})
    assert isinstance(policy, FastDeltaPolicy) and kwargs == {"enable_thinking": False}
    if protocol == "eef_delta_cm_rad_v3":
        assert policy.mode == "fast" and policy.include_subtask and "outcome" in policy.system
    state = runner.calibrated_state(observation(), grip)
    with pytest.raises(ValueError):
        policy.parse('{"left_arm":{"x":2}}')
    reply = '{"subtask":"Grab","action":{"left_arm":{"x":2},"right_gripper":{"width":-4}}}'
    step, = agent._steps(policy.parse(reply), state, grip, observation())
    assert step.left.motions == [("move", "x", 2)] and step.right.gripper == 0


@pytest.mark.parametrize("protocol", DELTA_PROTOCOLS)
@pytest.mark.parametrize("stalled", [("left",), ("right",), ("left", "right"), ()])
def test_stall_is_logged_without_model_advice(runner, protocol, stalled, tmp_path):
    class DualEnvironment(Environment):
        step_limit = 3

        def execute(self, actions):
            assert self.steps_used == 0 and list(actions) == ["left", "right"]
            self.steps_used += 1
            failure = "motion planner could not reach the target: the arm did NOT move"
            return [
                {
                    "command": part.text(), "kind": "motion", "arm": side,
                    "ok": side not in stalled, "note": failure if side in stalled else "",
                }
                for side, part in actions.items()
            ]

    def reply(action):
        return json.dumps(action if protocol == PROTOCOL else {"subtask": "Lift", "action": action})

    client = Client([reply({"left_arm": {"x": 3}, "right_arm": {"roll": 0.2}}), reply({}), reply({})])
    result = runner.SparAgent(client, "paused", model_protocol=protocol).run_episode(DualEnvironment(), "Lift", tmp_path)
    assert result.steps_used == result.model_calls == 3
    first, second, third = (messages for messages, _ in client.requests)
    assert second[:2] == first and len(third) == 6
    assert second[-1] == third[3]
    for messages in (first, second, third):
        text = json.dumps(messages)
        assert all(x not in text for x in ("barely changed", "smaller step", "did NOT move"))
        assert messages[-1]["content"][0]["text"].split("\n\n")[1].startswith("The current camera frames")
    trace = json.loads((tmp_path / "trace.json").read_text())
    assert [r["arm"] for r in trace[0]["results"] if "did NOT move" in r["note"]] == list(stalled)


class BlockedEnvironment(Environment):
    def execute(self, actions):
        command, = actions["left"].motions
        assert (command.kind, command.axis, command.value) == ("move", "x", 3)
        self.steps_used += 1
        return [{
            "command": "move", "kind": "motion", "arm": "left",
            "ok": False, "note": "the arm did NOT move",
        }]


@pytest.mark.parametrize("error", [None, "bad JSON"])
def test_stall_then_invalid_reply_does_not_execute_or_annotate(runner, error):
    env = BlockedEnvironment()
    env.step_limit = 2
    client = Client(['{"left_arm":{"x":3}}', error, "{}"])
    result = runner.SparAgent(client, "paused", model_protocol=PROTOCOL).run_episode(env, "Lift")
    assert result.steps_used == 2 and result.model_calls == 3
    assert client.requests[1] == client.requests[2]
    assert "barely changed" not in json.dumps(client.requests[2])


@pytest.mark.parametrize("limit,reason", [(1, "step_limit"), (100, "max_turns")])
def test_stall_never_retries_or_extends_budget(runner, limit, reason):
    env = BlockedEnvironment()
    env.step_limit = limit
    client = Client(['{"left_arm":{"x":3}}'] * 45)
    result = runner.SparAgent(client, "paused", model_protocol=PROTOCOL).run_episode(env, "Lift")
    assert result.steps_used == result.model_calls == min(limit, 45)
    assert result.finished_reason == reason


def test_v7_gripper_preload_and_hold(runner):
    grip = runner.Gripper.calibrated(robot(), "left")
    assert runner._v7_gripper_command(grip, 4.74, -4.7) == 0
    assert runner._v7_gripper_command(grip, 4.74, -2) == pytest.approx(grip.drive(2.74))
    assert runner._v7_gripper_command(grip, 4.74, 0) is None
    assert grip.command(4.74, -4.7) > 0


@pytest.mark.parametrize("thinking", [True, False])
def test_v7_stops_at_stall_and_reobserves_each_step(runner, monkeypatch, thinking):
    monkeypatch.setenv("WM_BENCHMARK_ENABLE_THINKING", str(thinking).lower())
    monkeypatch.delenv("MODEL_DIR", raising=False)
    openings = []

    class Blocked(Environment):
        def observe(self):
            obs = super().observe()
            obs["state"]["left"]["gripper_measured"] = (4.74 if self.steps_used else 8) / 9.53
            return obs

        def execute(self, actions):
            openings.append(actions["left"].gripper)
            self.steps_used += 1
            return [{"command": "test", "ok": self.steps_used == 1, "arm": "left"}]

        def wait(self):
            self.success = True
            return super().wait()

    prefix = "<think>The target is within reach.</think>\n\n" if thinking else ""
    client = Client([
        prefix + '{"subtask":"Reach","actions":[{"left_arm":{"x":3}},'
        '{"left_gripper":{"width":-4.7}},{"right_arm":{"z":9}}]}',
        prefix + '{"subtask":"Check","action":{}}',
    ])
    agent = runner.SparAgent(client, "paused", model_protocol="eef_delta_cm_rad_v4")
    result = agent.run_episode(Blocked(), "Lift")
    assert result.success and result.steps_used == 3 and openings == [None, 0.0]
    messages, extra = client.requests[1]
    assert extra["max_tokens"] == 1536 and extra["chat_template_kwargs"]["enable_thinking"] is thinking
    assert messages[-2]["content"].endswith('{"subtask":"Reach","action":{"left_arm":{"x":3}}}')
    receipt = messages[-1]["content"][0]["text"].splitlines()[1]
    assert json.loads(receipt.removeprefix("Feedback: ")) == {
        "status": "stalled", "planned_steps": 3, "executed_steps": 1, "skipped_steps": 2,
        "failed_arms": ["left"],
    }


@pytest.mark.parametrize("success", [False, True])
def test_v7_respects_episode_end_within_chunk(runner, monkeypatch, success):
    monkeypatch.delenv("WM_BENCHMARK_ENABLE_THINKING", raising=False)
    env = Environment()
    env.step_limit = 4 if success else 1
    first = {"right_gripper": {"width": -3}} if success else {}
    client = Client([json.dumps({"subtask": "Close", "actions": [first, {}]}, separators=(",", ":"))])
    agent = runner.SparAgent(client, "paused", model_protocol="eef_delta_cm_rad_v4")
    result = agent.run_episode(env, "Lift")
    assert result.steps_used == 1 and result.success is success
