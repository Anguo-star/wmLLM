"""20 Hz empirical joint servo and gripper model, with per-base flange kinematics."""

from __future__ import annotations

from copy import copy
from xml.etree import ElementTree

import numpy as np

from wmllm.env.kinematics import PROFILES

URDF = PROFILES.parent / "robots/nero_dual.urdf"


def fit_servo(records, history):
    """Nonnegative lag response. Constrain the update to a convex combination."""
    from scipy.optimize import nnls

    # Pool sufficient statistics, never take differences across episode boundaries.
    gram = np.zeros((16, history + 1, history + 1))
    changes = []
    excursions = []
    for record in records:
        q, u = record.state, record.commands
        delta = np.diff(q, axis=0)
        changes.append(np.abs(delta))
        excursions.append(np.abs(u[:-1] - q[:-1]))
        x = np.stack(
            [u[history - 1 - lag : len(u) - 1 - lag] - u[history - 1 : -1] for lag in range(history)]
            + [q[history:] - u[history - 1 : -1]],
            axis=-1,
        ).transpose(1, 0, 2)
        # Downweight saturation when identifying the small-signal delay.
        scale = np.maximum(np.abs(x).max(axis=-1, keepdims=True), 0.025)
        x = x / scale
        gram += x.transpose(0, 2, 1) @ x
    weights = []
    for g in gram:
        # Solve the small whitened least squares system instead of storing all frames.
        mat = np.linalg.cholesky(g + np.eye(history + 1) * 1e-10).T
        w, _ = nnls(mat[:, :-1], mat[:, -1])
        w[0] = max(0.0, 1 - w.sum())
        weights.append(w / w.sum())
    movement = np.vstack(changes)
    error = np.vstack(excursions)
    rate = np.quantile(movement, 0.9999, axis=0)
    for j in range(16):
        saturated = error[:, j] > 3 * rate[j]
        if saturated.sum() > 100:
            rate[j] = np.median(movement[saturated, j])
    return {"weights": np.array(weights).T.tolist(), "rate": rate.tolist()}


class Twin:
    """Actuation at t determines state t+1. A shadow owns an independent delay line."""

    def __init__(self, model, initial):
        self.weights = np.asarray(model["weights"])
        self.rate = np.asarray(model["rate"])
        self.state = np.array(initial, dtype=float)
        if (
            self.state.shape != (16,)
            or not np.isfinite(self.state).all()
            or self.weights.ndim != 2
            or self.weights.shape[1] != 16
            or self.rate.shape != (16,)
        ):
            raise ValueError("Expected a 16D Nero state and response")
        self.history = np.tile(self.state, (len(self.weights), 1))

    def step(self, action):
        self.history[1:] = self.history[:-1]
        self.history[0] = action
        delta = ((self.history - self.state) * self.weights).sum(axis=0)
        self.state = self.state + np.maximum(-self.rate, np.minimum(self.rate, delta))
        return self.state

    def simulate(self, actions):
        shadow = copy(self)
        shadow.history = self.history.copy()
        for action in actions:
            shadow.step(action)
        return {"proprio": shadow.state.tolist()}


def forward(states):
    """Vectorized FK from the same URDF as the single-episode MuJoCo replay."""
    from scipy.spatial.transform import Rotation

    robot = ElementTree.parse(URDF)

    def xyz(s):
        return np.fromstring(s, sep=" ")

    results = []
    for j, arm in enumerate(("left", "right")):
        pos = np.zeros((len(states), 3))
        rot = np.broadcast_to(np.eye(3), (len(states), 3, 3))
        for i, q in enumerate(states[:, 8 * j : 8 * j + 7].T):
            node = robot.find(f"joint[@name='{arm}_joint_{i + 1}']")
            pos += rot @ xyz(node.find("origin").get("xyz"))
            axis = xyz(node.find("axis").get("xyz"))
            rot = rot @ Rotation.from_rotvec(q[:, None] * axis).as_matrix()
        home = robot.find(f"joint[@name='{arm}_tip']/origin")
        rot = rot @ Rotation.from_euler("xyz", xyz(home.get("rpy"))).as_matrix()
        results.append((pos, rot))
    return tuple(np.stack(values, axis=1) for values in zip(*results))
