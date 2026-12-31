"""Reproduce the Nero flange fit with NumPy, SciPy and PyArrow. No hardware access."""

from __future__ import annotations

import json

import numpy as np
import pyarrow.parquet as pq
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from tools.sim.nero_rua import SUBSETS
from wmllm.real2sim import dataset_dir


def samples():
    # Both arms use the same chain. Each pose is measured relative to its own base.
    sets = []
    for name in sorted(SUBSETS):
        keys = ["episode_index", "observation.state", "observation.state.ee_pose"]
        table = pq.read_table(dataset_dir({"dataset": "collected_data"}) / name / "data", columns=keys)
        sets.append(
            np.column_stack(
                [table[k].combine_chunks().flatten().to_numpy().reshape(len(table), -1) for k in keys]
            )
        )
    rows = np.vstack(sets)
    return np.vstack(
        [
            np.column_stack([rows[:, 0], rows[:, q : q + 7], rows[:, pose : pose + 6]])
            for q, pose in [(1, 17), (9, 23)]
        ]
    )


def chain(q, axes):
    _, y, z = np.eye(3)
    rotation = np.broadcast_to(np.eye(3), (len(q), 3, 3))
    offsets = [rotation @ z]
    for i, (angle, axis) in enumerate(zip(q.T, axes, strict=True), 1):
        rotation = rotation @ Rotation.from_rotvec(angle[:, None] * axis).as_matrix()
        if i in (2, 4, 6):
            offsets.append(rotation @ (y if i == 6 else z))
    return rotation, np.stack(offsets, axis=2)


def measure(rows):
    return Rotation.from_euler("xyz", rows[:, 11:])


def fit(rows):
    recorded = measure(rows).as_matrix()

    def residual(p):
        axes = p[:21].reshape(7, 3)
        rotation, _ = chain(rows[:, 1:8], axes)
        predicted = rotation @ Rotation.from_rotvec(p[21:]).as_matrix()
        return np.r_[(predicted - recorded).ravel(), 10 * (np.linalg.norm(axes, axis=1) - 1)]

    _, y, z = np.eye(3)
    guess = np.r_[z, y, z, y, z, y, z, np.zeros(3)]
    estimate = least_squares(residual, guess)
    if not estimate.success:
        raise RuntimeError(estimate.message)
    # Constrain the observed near-cardinal axes and zero-pose basis to right angles.
    axes = estimate.x[:21].reshape(7, 3).round()
    rotation, design = chain(rows[:, 1:8], axes)
    home = np.median(rotation.transpose(0, 2, 1) @ recorded, axis=0).round()
    xyz = rows[:, 8:11]
    keep = np.ones(len(rows), dtype=bool)
    for _ in range(4):
        lengths = np.linalg.lstsq(design[keep].reshape(-1, 4), xyz[keep].ravel(), rcond=None)[0]
        keep = np.linalg.norm(design @ lengths - xyz, axis=1) < 1e-4
    return axes, home, lengths.round(4)


def validate(rows, axes, home, lengths):
    rotation, design = chain(rows[:, 1:8], axes)
    mm = 1000 * np.linalg.norm(design @ lengths - rows[:, 8:11], axis=1)
    delta = Rotation.from_matrix(rotation @ home).inv() * measure(rows)
    return np.column_stack([mm, np.degrees(delta.magnitude())])


def main():
    rows = samples()
    axes, home, lengths = fit(rows[rows[:, 0] < 10][::163])
    holdout = rows[rows[:, 0] >= 10]
    errors = np.vstack([validate(block, axes, home, lengths) for block in np.array_split(holdout, 32)])
    print(
        json.dumps(
            {
                "axes": axes.tolist(),
                "home_rotation": home.tolist(),
                "offsets_m": lengths.tolist(),
                "holdout_arm_frames": len(holdout),
                "p95_mm_deg": np.quantile(errors, 0.95, axis=0).tolist(),
                "max_mm_deg": errors.max(axis=0).tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
