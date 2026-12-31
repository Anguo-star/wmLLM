"""Simulation-only Cartesian RUA program. Actions have no hardware adapter."""

from __future__ import annotations

from dataclasses import asdict

import numpy as np
from scipy.spatial.transform import Rotation

from wmllm.agent.rua import Budget, Driver


def gripper(xy, z, width, arm, angle=0):
    # X is the tool direction, Y points down, Z is the opening axis.
    frame = (
        Rotation.from_euler("y", -angle, degrees=True)
        * Rotation.from_euler("z", 75 + 30 * arm, degrees=True)
        * Rotation.from_euler("x", -90, degrees=True)
    )
    return np.array([*xy, z, *frame.as_quat(), width])


def initial(scene):
    return np.stack([gripper(scene["xy"][1 - j], 0.18, 0.098, j) for j in (0, 1)])


def execute(env, joints=None):
    """Use simulated cup poses to pick, transfer, release and withdraw."""
    driver = Driver("rua-clean", "default", Budget(calls=4000, steps=3900), (), 16)
    cfg = env.cfg
    opening = 0.098
    closed = cfg["pinch_gap_m"]
    rest = cfg["cup_height_m"] / 2 + 0.0015
    controller = cfg["controller"]
    stages = []
    hand = env.start.copy()
    n = len(env.scene["colors"]) - 1

    def move(label, duration, fn):
        nonlocal hand
        steps = round(duration * 20)
        stages.append([label, env.tick])
        block = []
        for t in np.linspace(0, 1, steps + 1)[1:]:
            u = t * t * (3 - 2 * t)
            target = fn(u)
            action = target.reshape(-1).tolist()
            actions = driver.next_actions(
                {"proprio": hand.reshape(-1).tolist()},
                action,
                lambda *_, a=action: {"tool": "move", "action": a},
            )
            if len(actions) != 1:
                raise RuntimeError("Incomplete Cartesian RUA move")
            block.append(np.reshape(actions[0], (2, 8)))
            hand = block[-1]
        path = np.asarray(block)
        env.step_many(joints.convert(path) if joints else path)

    def line(label, seconds, left=None, right=None):
        start = hand.copy()
        end = np.stack([start[0] if left is None else left, start[1] if right is None else right])
        move(label, seconds, lambda u: start * (1 - u) + end * u)

    def tracked(i):
        return np.array(env.frames[-1]["cups"][i][:2])

    source = tracked(0)
    home = gripper([0.18, 0.0], 0.31, closed, 1)
    line("source_pick", 1.2, right=gripper(source, rest, opening, 1))
    line("source_grasp", 0.4, right=gripper(source, rest, closed, 1))
    line("source_lift", 1.4, right=gripper(source, 0.31, closed, 1))
    line("source_stage", 1.2, right=home)
    for i in range(1, n + 1):
        pickup = tracked(i)
        line(f"approach_{i}", 1.4, left=gripper(pickup, 0.19, opening, 0))
        line(f"lower_{i}", 1.0, left=gripper(pickup, rest, opening, 0))
        line(f"grasp_{i}", 0.4, left=gripper(pickup, rest, closed, 0))
        line(f"lift_{i}", 1, left=gripper(pickup, 0.18, closed, 0))
        line(f"align_{i}", 1.7, left=gripper([0, 0], 0.18, closed, 0))
        center = tracked(i)
        angle = controller["tilt_deg"][0 if n == 1 else i]

        def pour(u, center=center, angle=angle):
            theta = u * angle
            r = np.deg2rad(theta)
            x = 0.017 + 0.046 * np.sin(r) + 0.023 * np.cos(r)
            return np.stack(
                [gripper([0, 0], 0.18, closed, 0), gripper(center + [x, 0], 0.304, closed, 1, theta)]
            )

        line(f"position_{i}", 1.1, right=pour(0)[1])
        move(f"tilt_{i}", 1.2, pour)
        move(f"dwell_{i}", controller["dwell_s"][0 if n == 1 else i], lambda _: pour(1))
        move(f"return_{i}", 1.1, lambda u: pour(1 - u))
        line(f"retract_{i}", 0.9, right=home)
        goal = env.scene["goals"][i]
        line(f"carry_{i}", 1.8, left=gripper(goal, 0.18, closed, 0))
        line(f"place_{i}", 1.1, left=gripper(goal, rest, closed, 0))
        line(f"release_{i}", 0.4, left=gripper(goal, rest, opening, 0))
        line(f"clear_{i}", 1, left=gripper(goal, 0.19, opening, 0))
    goal = env.scene["goals"][0]
    line("source_carry", 1.5, right=gripper(goal, 0.31, closed, 1))
    line("source_set", 1.5, right=gripper(goal, rest, closed, 1))
    line("source_release", 0.4, right=gripper(goal, rest, opening, 1))
    line("source_clear", 1, right=gripper(goal, 0.18, opening, 1))
    driver.next_actions({"proprio": hand.reshape(-1).tolist()}, [], lambda *_: {"tool": "finish"})
    if driver.usage.invalid or not driver.finished:
        raise RuntimeError("RUA submission failed")
    return {"usage": asdict(driver.usage), "stages": stages}
