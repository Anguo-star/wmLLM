"""Offline joint-space demonstration policies for the kinematic replay backend."""

from __future__ import annotations

from dataclasses import asdict, replace

from wmllm.api.types import ActionChunk, ActionSpace
from wmllm.env import create_env

from . import Budget, Driver
from .contracts import vector

SIDES = ("left", "right")
# Interpolation error budgets, in radians and metres. These are not hardware limits.
TOLERANCE = ([0.001] * 7 + [0.00025]) * 2
SIZE = len(TOLERANCE)
SCHEMA = "nero_joint_keyframes_v1"
ORDER = ["left_joints_rad[7]", "left_width_m", "right_joints_rad[7]", "right_width_m"]


def _targets(action):
    return {
        side: {"joints_rad": action[i : i + 7], "gripper": action[i + 7]} for side, i in zip(SIDES, (0, 8))
    }


def _chunk(actions):
    return ActionChunk.from_arm_targets([_targets(a) for a in actions], space=ActionSpace.JOINT_POS)


def _proprio(obs):
    return [v for side in SIDES for v in (*obs.arms[side].qpos, obs.extra["gripper"][side])]


def fit(task, states, demonstration):
    """Split at the worst interpolation residual until each channel is within tolerance."""
    import numpy as np

    stages = demonstration["stages"]
    first = stages[0]["start_frame"]
    samples = np.array(
        [[v for side in SIDES for v in (*s[side]["joints_rad"], s[side]["gripper"])] for s in states]
    )
    if samples.shape != (stages[-1]["end_frame"] - first + 1, SIZE) or not np.isfinite(samples).all():
        raise ValueError("Invalid demonstration shape or values")
    keep = set()
    for stage in stages:
        stack = [(stage["start_frame"] - first, stage["end_frame"] - first)]
        while stack:
            a, b = stack.pop()
            keep.update((a, b))
            if b <= a + 1:
                continue
            estimate = np.linspace(samples[a], samples[b], b - a + 1)
            residual = np.abs(samples[a : b + 1] - estimate) / TOLERANCE
            split = residual.max(axis=1).argmax()
            if residual[split].max() > 1:
                mid = a + int(split)
                stack.extend([(a, mid), (mid, b)])
    return {
        "schema": SCHEMA,
        "model_version": task.metadata["model_version"],
        "execution_mode": demonstration["execution_mode"],
        "fps": task.init_kwargs["fps"],
        "action_space": "joint_pos",
        "order": ORDER.copy(),
        "stages": stages,
        "keyframes": [[first + i, samples[i].tolist()] for i in sorted(keep)],
    }


def _segments(policy):
    """Expand one bounded segment at a time. No chunk spans two stage labels."""
    keys = iter(policy["keyframes"])
    frame, prev = next(keys)
    prev = vector(prev, SIZE)
    for j, stage in enumerate(policy["stages"]):
        start, end = stage["start_frame"], stage["end_frame"]
        if frame != (start - 1 if j else start) or end < start:
            raise ValueError("Noncontiguous stage boundaries")
        while frame < end:
            key = next(keys, None)
            if key is None:
                raise ValueError("Missing demonstration keyframe")
            target, values = key
            values = vector(values, SIZE)
            if not frame < target <= end or (frame < start and target != start):
                raise ValueError("Invalid demonstration keyframe")
            for k in range(frame + 1, target + 1):
                alpha = (k - frame) / (target - frame)
                yield stage, k, [a + (b - a) * alpha for a, b in zip(prev, values)]
            frame, prev = target, values
    if next(keys, None) is not None:
        raise ValueError("Unexpected trailing keyframes")


class _KinematicShadow:
    """Separate RPC worker. Every trial resets it from the current public joint state."""

    def __init__(self, primary, task):
        self.task = task
        self.env = create_env(task.env_name)
        if self.env is primary:
            raise RuntimeError("Independent kinematic replica required")

    def simulate(self, actions):
        kw = dict(self.task.init_kwargs, arms=_targets(self.start))
        self.env.reset(replace(self.task, init_kwargs=kw))
        result = self.env.step(_chunk(actions))
        return {"proprio": _proprio(result.observation)}


def _check_state(actual, expected):
    if any(abs(a - b) > tol for a, b, tol in zip(vector(actual, SIZE), expected, TOLERANCE)):
        raise ValueError("RUA joint tracking diverged from the demonstration")


def rollout(env, task, policy, calls=None, report=None):
    """Run an exported policy with only its initial task. Never consumes recorded outcomes."""
    if (
        task.env_name != "kinematic_replay"
        or task.init_kwargs["robot"]["profile_id"] != "nero_dual"
        or policy["schema"] != SCHEMA
        or policy["model_version"] != task.metadata["model_version"]
        or policy["fps"] != task.init_kwargs["fps"]
        or policy["order"] != ORDER
        or policy["action_space"] != "joint_pos"
        or not policy["stages"]
        or not policy["keyframes"]
    ):
        raise ValueError("Policy and kinematics model do not match")
    mode = policy["execution_mode"]
    clean = mode == "rua-clean"
    start, initial = policy["keyframes"][0]
    n = policy["keyframes"][-1][0] - start
    if n < 1 or start != policy["stages"][0]["start_frame"] or start + n != policy["stages"][-1]["end_frame"]:
        raise ValueError("Invalid policy range")
    current = env.reset(task)
    _check_state(_proprio(current), vector(initial, SIZE))
    yield current
    shadow = None if clean else _KinematicShadow(env, task)
    try:
        # Leave room for the explicit finish/submit after the last physical step.
        budget = Budget(calls=2 * n + 1, steps=n + 1, simulated_steps=n, chunk=8)
        driver = Driver(mode, "default", budget, (), SIZE, shadow=shadow)
        expected = initial
        pending = []

        def decide(obs, reply, tools):
            _check_state(obs["proprio"], expected)
            if "error" in reply:
                raise ValueError(reply["error"])
            if not pending:
                call = {"tool": "finish"} if clean else {"submit": True}
            elif clean:
                call = {"tool": "move", "action": pending[0]}
            elif "predicted" in reply:
                _check_state(reply["predicted"]["proprio"], pending[-1])
                call = {"tool": "execute_chunk", "actions": pending}
            else:
                shadow.start = obs["proprio"]
                call = {"tool": "simulate", "actions": pending}
            if calls is not None:
                calls.append(call)
            return call

        for stage, frame, target in _segments(policy):
            pending.append(target)
            if not clean and len(pending) < budget.chunk and frame < stage["end_frame"]:
                continue
            raw = _proprio(current)
            actions = driver.next_actions({"proprio": raw}, raw, decide)
            if len(actions) != len(pending):
                raise ValueError("Incomplete RUA execution")
            for action in actions:
                current = env.step(_chunk([action])).observation
                _check_state(_proprio(current), action)
                yield current
            expected = pending[-1]
            pending = []
        raw = _proprio(current)
        driver.next_actions({"proprio": raw}, raw, decide)
        if driver.usage.steps != n or not driver.finished or driver.usage.invalid:
            raise ValueError("RUA policy did not finish")
        if report is not None:
            report["usage"] = asdict(driver.usage)
    finally:
        if shadow is not None:
            shadow.env.close()
