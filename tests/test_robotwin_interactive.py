"""RoboTwin interactive safety and feedback, without a simulator installation."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest

from wmllm.api.types import ActionBatch, ActionChunk, ParsedCommand, TaskSpec
from wmllm.env.robotwin.worker import RoboTwinWorkerBackend


def _plan(pose):
    if pose[0] > 1:
        return {"status": "Fail"}
    return {
        "status": "Success",
        "position": np.ones((2, 1)),
        "velocity": np.zeros((2, 1)),
    }


def _grip(start, end):
    return {
        "num_step": 3,
        "per_step": (end - start) / 3,
        "result": np.linspace(start, end, 3),
    }


@pytest.fixture
def worker(tmp_path, monkeypatch):
    # The simulator's public observation contains drive targets. Physical joints differ.
    entity = SimpleNamespace(
        get_active_joints=lambda: ["finger", "joint"], get_qpos=lambda: [0.034, 0.25]
    )
    robot = SimpleNamespace()
    raw = {"endpose": {}, "joint_action": {}}
    for side in ("left", "right"):
        raw["endpose"][side + "_endpose"] = [0, 0, 0, 1, 0, 0, 0]
        raw["endpose"][side + "_gripper"] = 1
        raw["joint_action"][side + "_arm"] = [1]
        setattr(robot, side + "_entity", entity)
        setattr(robot, side + "_arm_joints", ["joint"])
        setattr(robot, side + "_gripper", [("finger", 1, 0)])
        setattr(robot, side + "_gripper_scale", [-0.01, 0.045])
        setattr(robot, side + "_plan_path", _plan)
        setattr(robot, side + "_plan_grippers", _grip)
        setattr(robot, "get_" + side + "_gripper_val", lambda: 1)

    calls = []
    env = SimpleNamespace(
        robot=robot,
        setup_demo=lambda **kwargs: setattr(env, "step_lim", 5),
        take_action_cnt=0,
        get_obs=lambda: raw,
        check_success=lambda: True,
        scene=SimpleNamespace(step=lambda: calls.append("tick"), get_timestep=lambda: 0.004),
        take_dense_action=lambda controls, save_freq: calls.append(controls),
    )
    monkeypatch.setitem(sys.modules, "envs.synthetic", SimpleNamespace(synthetic=lambda: env))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    backend = RoboTwinWorkerBackend(tmp_path)
    monkeypatch.setattr(backend, "_load_task_args", lambda name, config: ({}, 10))
    return backend, env, calls


def _task(**kwargs):
    return TaskSpec("synthetic", "custom goal", "robotwin", init_kwargs=kwargs)


def _batch(*steps):
    return ActionBatch("", None, steps)


_LIFT = ParsedCommand("move", "z", 5, "mm")
_FAR = ParsedCommand("move", "x", 1500, "mm")
_CLOSE = ParsedCommand("grip", None, -5, "mm")


def test_default_benchmark_still_stops_on_success(worker):
    backend, _, calls = worker
    obs = backend.reset(_task())
    assert obs.arms["left"].carriage_mm == 44
    outcome = backend.step(_batch({"left": [_LIFT]}))
    assert outcome.terminated and outcome.success and not outcome.executed_steps
    assert "plans" not in outcome.info and not calls


def test_custom_goal_uses_measured_joints_and_stops_at_rejected_waypoint(worker):
    backend, _, calls = worker
    obs = backend.reset(_task(interactive=True))
    assert obs.arms["left"].carriage_mm == pytest.approx(34)
    assert obs.arms["left"].qpos == (0.25,)
    batch = _batch(
        {"left": [_LIFT, _CLOSE]},
        {"left": [_FAR], "right": [_LIFT, _CLOSE]},
        {"right": [_LIFT]},
    )
    outcome = backend.step(ActionChunk.from_batch(batch))
    assert not outcome.terminated and outcome.success is None
    assert outcome.executed_steps == 1 and len(calls) == 1
    assert calls[0]["left_gripper"]["result"][-1] == pytest.approx((0.029 + 0.01) / 0.055)
    assert calls[0]["right_gripper"] is None
    assert "左臂" in outcome.execution_error
    assert outcome.info["plans"] == [
        {"left": "Success", "right": "Hold"},
        {"left": "Fail", "right": "Success"},
    ]
    assert outcome.observation.step_index == 2
    assert outcome.observation.timestamp_s == pytest.approx(0.012)
    retry = backend.step(_batch({"right": [_LIFT]}))
    assert retry.executed_steps == 1 and not retry.execution_error
    assert retry.observation.timestamp_s == pytest.approx(0.020)


@pytest.mark.parametrize(("limit", "expected"), [(2, 2), (8, 5)])
def test_waits_advance_physics_and_obey_both_limits(worker, limit, expected):
    backend, _, calls = worker
    backend.reset(_task(interactive=True, step_lim=limit))
    wait = {"left": [ParsedCommand("wait", None, 0, "")]}
    result = backend.step(_batch(*([wait] * 10)))
    assert result.truncated and result.executed_steps == expected
    assert result.observation.timestamp_s == pytest.approx(expected * 0.004)
    assert backend.step(_batch(wait)).executed_steps == 0
    assert calls == ["tick"] * expected


def test_invalid_trajectory_or_vector_never_moves_the_other_arm(worker):
    backend, env, calls = worker
    backend.reset(_task(interactive=True, step_lim=1))
    env.robot.right_plan_path = lambda pose: {
        **_plan(pose),
        "velocity": np.full((2, 1), np.nan),
    }
    assert backend.step(ActionChunk.from_vectors([[1, 2]])).execution_error
    result = backend.step(_batch({"left": [_CLOSE], "right": [_LIFT]}))
    assert result.execution_error and result.truncated
    assert result.info["plans"][0]["right"] == "Invalid trajectory"
    assert result.observation.timestamp_s == 0
    assert not calls


def test_world_axis_rotation_reaches_planner_in_wxyz_order(worker):
    backend, env, calls = worker
    backend.reset(_task(interactive=True))
    seen = []

    def capture(pose):
        seen.append(pose)
        return _plan(pose)

    env.robot.right_plan_path = capture
    turn = [ParsedCommand("rotate", axis, 90, "deg") for axis in ("roll", "pitch")]
    result = backend.step(_batch({"right": turn}))
    assert result.executed_steps == 1
    assert seen[0] == pytest.approx([0, 0, 0, 0.5, 0.5, 0.5, -0.5])
    assert calls[0]["left_arm"] is calls[0]["left_gripper"] is None


def test_final_sample_holds_the_drive_without_another_plan(worker):
    backend, _, calls = worker
    backend.reset(_task(interactive=True))
    action = ActionChunk.from_batch(_batch({"left": [_LIFT]}), metadata={"settle": True})
    outcome = backend.step(action)
    assert outcome.executed_steps == 1 and calls[1:] == ["tick"] * 100
    assert outcome.observation.timestamp_s == pytest.approx(0.408)
    rejected = backend.step(ActionChunk.from_batch(_batch({"left": [_FAR]}), metadata={"settle": True}))
    assert rejected.execution_error and len(calls) == 101


@pytest.mark.parametrize("interactive", [False, True])
def test_v7_worker_remeasures_on_second_step_and_preloads(worker, interactive):
    from wmllm.api.protocol import EefDeltaProtocol

    backend, env, calls = worker
    env.check_success = lambda: False
    backend.reset(_task(interactive=interactive))
    raw = env.get_obs()
    targets = []

    def measure_first_step():
        # The first target is 3 cm, but only 2 cm was physically achieved.
        raw["endpose"]["left_endpose"][0] = 0.02

    if interactive:
        def path(pose):
            targets.append(pose[0])
            measure_first_step()
            return _plan(pose)

        env.robot.left_plan_path = path
    else:
        def take_action(ee, action_type):
            assert action_type == "ee"
            env.take_action_cnt += 1
            targets.append(ee[0])
            calls.append(ee[7])
            measure_first_step()

        env.take_action = take_action
    batch = EefDeltaProtocol(embodiment="ALOHA").parse_response(
        '{"subtask":"Grasp","actions":[{"left_arm":{"x":3}},'
        '{"left_arm":{"x":1},"left_gripper":{"width":-8.8}}]}'
    )
    result = backend.step(ActionChunk.from_batch(batch))
    assert result.executed_steps == 2 and result.execution_error is None
    assert targets == pytest.approx([0.03, 0.03])
    drive = calls[-1]["left_gripper"]["result"][-1] if interactive else calls[-1]
    assert drive == 0
