"""Geometric Nero IK for simulated poses. Limits and self-collisions are unknown."""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation

from wmllm.env.nero_twin import Twin

# From the shared URDF. The last revolute joint leaves the wrist offset invariant.
HOME = Rotation.from_euler("xyz", [np.pi / 2, -np.pi / 2, 0]).as_matrix()


class OutsideWorkspace(ValueError):
    pass


def solve(cal, targets):
    """One continuous elbow branch. Check the spherical wrist annulus before solving."""
    p = cal["params"]
    result = []
    margin = np.inf
    a, b = 0.310, 0.270
    for j in (0, 1):
        to_base = Rotation.from_euler("z", p[4 + j]).as_matrix()
        arm = targets[:, j]
        rot = to_base @ Rotation.from_quat(arm[:, 3:7]).as_matrix()
        shift = np.r_[p[2 * j : 2 * j + 2], -cal["height_offset"][j] - 0.138]
        last = rot @ HOME.T
        wrist = arm[:, :3] @ to_base.T + shift - rot[:, :, 0] * p[10] + last[:, :, 1] * 0.0235
        length = np.linalg.norm(wrist, axis=1)
        margin = min(margin, float(min((length - abs(a - b)).min(), (a + b - length).min())))
        if margin < 0:
            raise OutsideWorkspace(f"Arm {j} exceeds radial reach by {-margin * 1000:.1f} mm")
        axis = wrist / length[:, None]
        # Fix the redundant swivel: elbows outwards with a small upward component.
        guide = to_base @ np.array([2 * j - 1.0, 0, 0.65])
        normal = guide - (axis @ guide)[:, None] * axis
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        along = (length**2 + a * a - b * b) / (2 * length)
        elbow = axis * along[:, None] + normal * np.sqrt(np.maximum(0, a * a - along**2))[:, None]
        q1 = np.arctan2(-elbow[:, 1], -elbow[:, 0])
        q2 = np.arccos(np.clip(elbow[:, 2] / a, -1, 1))
        upper = Rotation.from_euler("ZY", np.c_[q1, -q2]).as_matrix()
        lower = np.einsum("nji,nj->ni", upper, wrist - elbow) / b
        q3 = np.arctan2(-lower[:, 1], -lower[:, 0])
        q4 = np.arccos(np.clip(lower[:, 2], -1, 1))
        rot4 = upper @ Rotation.from_euler("ZY", np.c_[q3, -q4]).as_matrix()
        e = Rotation.from_matrix(rot4.transpose(0, 2, 1) @ last).as_euler("ZXY")
        joints = np.c_[q1, q2, q3, q4, e[:, 0], -e[:, 1], -e[:, 2]]
        result.append(np.c_[np.unwrap(joints, axis=0), arm[:, 7]])
    return np.hstack(result), margin


class JointReplay:
    """IK, independent URDF closure check, and optional fitted actuator response."""

    def __init__(self, cal, servo, initial):
        self.cal = cal
        q, self.margin = solve(cal, initial[None])
        self.targets = q
        self.error_mm = self.error_deg = 0.0
        self.twin = Twin(servo, q[0]) if servo else None
        self.tracking_mm = 0.0

    def convert(self, targets):
        from tools.sim.nero_table import tools

        q, margin = solve(self.cal, targets)
        self.margin = min(self.margin, margin)
        for k in (0, 8):
            a = slice(k, k + 7)
            q[:, a] += np.round((self.targets[-1, a] - q[0, a]) / (2 * np.pi)) * 2 * np.pi
        closed = tools(self.cal, q)
        # Re-time along the path when observed servo rates would be exceeded.
        if self.twin:
            previous = np.vstack([self.targets[-1], q])
            step = np.diff(previous, axis=0)
            mult = np.maximum(1, np.ceil(np.max(abs(step) / self.twin.rate, axis=1))).astype(int)
            q = np.vstack([np.linspace(start, end, n + 1)[1:] for start, end, n in zip(previous, q, mult)])
        self.targets = np.vstack([self.targets, q])
        err = np.linalg.norm(closed[:, :, :3] - targets[:, :, :3], axis=2)
        dots = np.abs(np.sum(closed[:, :, 3:7] * targets[:, :, 3:7], axis=-1))
        self.error_mm = max(self.error_mm, 1000 * float(err.max()))
        self.error_deg = max(self.error_deg, float(np.rad2deg(2 * np.arccos(np.clip(dots.min(), 0.0, 1.0)))))
        if self.error_mm > 0.01 or self.error_deg > 0.01:
            raise RuntimeError("IK failed the URDF closure check")
        if not self.twin:
            return targets
        actual = tools(self.cal, np.array([self.twin.step(row) for row in q]))
        desired = tools(self.cal, q)
        self.tracking_mm = max(
            self.tracking_mm, float(1000 * np.linalg.norm(actual[:, :, :3] - desired[:, :, :3], axis=2).max())
        )
        return actual

    def metrics(self):
        return {
            "reach_margin_mm": self.margin * 1000,
            "fk_mm": self.error_mm,
            "fk_deg": self.error_deg,
            "steps": len(self.targets) - 1,
            "peak_tracking_mm": self.tracking_mm,
        }
