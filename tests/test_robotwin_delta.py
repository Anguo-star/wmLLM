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
    delta = {
        "left_arm": {"x": 2, "y": 0, "z": -4, "roll": 0.4, "pitch": 0.25, "yaw": -0.2},
        "left_gripper": {"width": 1.5},
    }
    step = runner.delta_arm("left", state, delta, grip)
    assert step.gripper == pytest.approx((0.0225 + 0.01) / 0.055)
    rotations = [c for c in step.motions if c.kind == "rotate"]
    assert [(c.axis, c.value) for c in step.motions if c.kind == "move"] == [
        ("x", 2),
        ("z", -4),
    ]
    # Reproduce nanoAstra's fixed-axis left multiplications, not componentwise rotations.
    actual = Rotation.from_euler("xyz", [0.6, -0.5, 1.2])
    for command in rotations:
        axis = {"roll": "x", "pitch": "y", "yaw": "z"}[command.axis]
        actual = Rotation.from_euler(axis, command.value, degrees=True) * actual
    expected = Rotation.from_euler("xyz", [1, -0.25, 1])
    np.testing.assert_allclose(actual.as_matrix(), expected.as_matrix(), atol=1e-12)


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


@pytest.mark.parametrize("protocol", [PROTOCOL, "eef_delta_cm_rad_v2", "eef_delta_cm_rad_v3"])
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
    assert [r["state"]["left_arm"]["x"] for r in json.loads(text)] == [
        25,
        26,
        27,
        28,
        29,
    ]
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
def test_primitive_plan_respects_execution_and_budget(runner, protocol, scenario):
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
    if scenario == "budget":
        env.step_limit = 1
    result = runner.SparAgent(client, "paused", model_protocol=protocol).run_episode(
        env, "Test task"
    )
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
    runner = SimpleNamespace(**runpy.run_module("wmllm.eval.benchmarks.robotwin_delta", alter_sys=True))
    agent = runner.SparAgent(None, "paused", model_protocol=protocol)
    grip = runner.Gripper.calibrated(robot(), "left")
    policy, kwargs = agent._policy(task="Lift.", embodiment="ALOHA", arms=runner.ARMS, frame="+z up",
                                   reference_point="EEF", width_cm=grip.width_cm, cameras={"head": "overview"})
    assert isinstance(policy, FastDeltaPolicy) and kwargs == {"enable_thinking": False}
    if protocol == "eef_delta_cm_rad_v3":
        assert policy.mode == "fast" and policy.include_subtask and "outcome" in policy.system
    state = runner.measured_state(observation(), grip)
    with pytest.raises(ValueError):
        policy.parse('{"left_arm":{"x":2}}')
    reply = '{"subtask":"Grab","action":{"left_arm":{"x":2},"right_gripper":{"width":-4}}}'
    step, = agent._steps(policy.parse(reply), state, grip)
    assert step.left.motions == [("move", "x", 2)] and step.right.gripper == 0
