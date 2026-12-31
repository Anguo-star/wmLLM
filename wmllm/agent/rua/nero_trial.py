"""Instruction-bound Nero skills. Same single-step RUA driver in preview and on the edge."""

from __future__ import annotations

import numpy as np

from wmllm.agent.rua import Budget, Driver
from wmllm.agent.rua.nero_instruction import parse_instruction
from wmllm.env.kinematics import digest

# Nero FW 1.21. Rechecked against the local SDK before connecting.
BOUNDS = np.array(
    [
        [-2.705261, 2.705261],
        [-1.745330, 1.745330],
        [-2.757621, 2.757621],
        [-1.012291, 2.146755],
        [-2.757621, 2.757621],
        [-0.733039, 0.872665],
        [-1.570797, 1.570797],
        [0.0, 0.1],
    ]
)
STEP = np.array([0.012] * 7 + [0.004])
START = np.array([0.01] * 7 + [0.004])
TRACK = np.array([0.045] * 7 + [0.009])
HZ = 20


def check_state(value):
    a = np.asarray(value, dtype=float)
    if a.shape != (16,) or not np.isfinite(a).all():
        raise ValueError("Expected 16 finite joint angles and gripper widths")
    arms = a.reshape(2, 8)
    if (arms < BOUNDS[:, 0]).any() or (arms > BOUNDS[:, 1]).any():
        raise ValueError("Nero joint or gripper outside limits")
    return a


def match_state(actual, reference, tolerance):
    diff = abs(check_state(actual) - check_state(reference)).reshape(2, 8)
    if (diff > tolerance).any():
        raise ValueError(f"Tracking mismatch: {diff[:, :7].max():.4f} rad / {diff[:, 7].max() * 1000:.1f} mm")
    return diff


def validate(program):
    if program["schema"] != "nero_trial_v1" or program["hz"] != HZ:
        raise ValueError("Unsupported Nero trial")
    if parse_instruction(program["instruction"]) != program["colors"]:
        raise ValueError("Instruction differs from the approved task")
    path = np.asarray(program["path"], dtype=float)
    if path.ndim != 2 or path.shape[1] != 16 or not 2 <= len(path) <= 18000 or not np.isfinite(path).all():
        raise ValueError("Invalid Nero path")
    arms = path.reshape(-1, 2, 8)
    if (arms < BOUNDS[:, 0]).any() or (arms > BOUNDS[:, 1]).any():
        raise ValueError("Path outside Nero limits")
    if (np.abs(np.diff(arms, axis=0)) > STEP + 1e-7).any():
        raise ValueError("Excessive single-step motion")
    stages = program["stages"]
    starts = [s["tick"] for s in stages]
    if (
        not starts
        or starts[0] != 0
        or any(type(i) is not int for i in starts)
        or min(np.diff(starts + [len(path)])) < 1
    ):
        raise ValueError("Invalid stage boundaries")
    return path


def unpack(packet, instruction, expected):
    program = packet["program"]
    if digest(program) != expected or expected != packet["version"]:
        raise ValueError("The approved trial version does not match")
    if parse_instruction(instruction) != program["colors"]:
        raise ValueError("Instruction does not match this trial")
    validate(program)
    return program


class Follow:
    """Advance a phase only while measured tracking stays within the reference envelope."""

    def __init__(self, program):
        self.path = validate(program)
        self.stages = {s["tick"]: s["name"] for s in program["stages"]}
        self.stage = None
        self.tick = 0
        self.driver = Driver("rua-clean", "default", Budget(len(self.path) + 1, len(self.path) + 1), (), 16)

    def decide(self, obs, reply, tools):
        i = self.tick
        actual = obs["proprio"]
        match_state(actual, self.path[max(0, i - 1)], TRACK if i else START)
        if i == len(self.path):
            return {"tool": "finish"}
        self.stage = self.stages.get(i, self.stage)
        self.tick += 1
        return {"tool": "move", "action": self.path[i].tolist()}

    def next(self, state):
        q = check_state(state).tolist()
        actions = self.driver.next_actions({"proprio": q}, q, self.decide)
        if self.driver.usage.invalid or self.driver.usage.steps != self.tick:
            raise RuntimeError("Invalid RUA decision")
        if not actions:
            if not self.driver.finished or self.tick != len(self.path):
                raise RuntimeError("Incomplete RUA trial")
            return None
        return actions[0]
