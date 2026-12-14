"""Estimate one upright cube from a sequence of pre-contact wrist silhouettes (offline only)."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from wmllm.env.bimanual_code.engine import HeadlessTrossenEngine
from wmllm.env.bimanual_code.onboarding import _read_lerobot_episode_q14


def fit_cube(masks, eyes_mm, rotations, camera, table_mm, initial, fit_count):
    """Match 24 silhouette support lines at each viewpoint. No action or reward input."""
    directions = np.arange(24) * np.pi / 12
    axes = np.stack((np.cos(directions), np.sin(directions)))
    outlines = []
    for mask in masks:
        y, x = np.nonzero(mask)
        if (
            len(x) < 100
            or x.min() == 0
            or y.min() == 0
            or x.max() == mask.shape[1] - 1
            or y.max() == mask.shape[0] - 1
        ):
            raise ValueError("Missing or clipped pre-contact target")
        outlines.append(np.percentile(np.stack((x, y), axis=1) @ axes, 99.85, axis=0))
    vertices = np.array(list(product((-0.5, 0.5), (-0.5, 0.5), (0, 1))))
    k1, k2, p1, p2, k3 = camera["D"]

    def errors(params):
        tx, ty, edge, yaw = params
        c, s = np.cos(yaw), np.sin(yaw)
        corners = edge * vertices @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [tx, ty, table_mm]
        local = (corners - eyes_mm[:, None]) @ rotations
        if edge <= 0 or np.any(local[:, :, 2] <= 0):
            return np.full(len(masks), np.inf)
        x, y = (local[:, :, :2] / local[:, :, 2:]).transpose(2, 0, 1)
        r = x * x + y * y
        radial = 1 + r * (k1 + r * (k2 + r * k3))
        u = (x * radial + 2 * p1 * x * y + p2 * (r + 2 * x * x)) * camera["fx"] + camera["cx"]
        v = (y * radial + 2 * p2 * x * y + p1 * (r + 2 * y * y)) * camera["fy"] + camera["cy"]
        projected = (np.stack((u, v), axis=2) @ axes).max(axis=1)
        return np.abs(projected - outlines).mean(axis=1)

    def loss(params):
        return errors(params)[:fit_count].mean()

    def solve(yaw):
        z = np.array([*initial[:3], yaw], dtype=float)
        # Halve the search radius from 8 mm down to ~0.01 mm, trying three starting orientations.
        for scale in 2.0 ** np.arange(3, -8, -1):
            for _ in range(12):
                prev = z
                for step in scale * np.diag([1.0, 1.0, 1.0, 0.04]):
                    z = min((z, z + step, z - step), key=loss)
                if z is prev:
                    break
        z[3] = (z[3] + np.pi / 4) % (np.pi / 2) - np.pi / 4
        return z

    best = min(map(solve, (-0.6, 0.0, 0.6)), key=loss)
    return {
        "xy_mm": best[:2].round(1).tolist(),
        "edge_mm": round(float(best[2]), 1),
        "yaw_rad": round(float(best[3]), 3),
        "prior_outline_error_px": errors(initial).round(2).tolist(),
        "fit_outline_error_px": errors(best).round(2).tolist(),
    }


def fit_ep08691(spec, images: Path):
    """This detector is specific to the isolated yellow target in the right wrist view."""
    ids = [443, 455, 464, 473]
    holdout = [445, 463, 486, 489]
    sequence = sorted(ids + holdout)
    ds = dict(spec["dataset"], frame_indices=sequence, frame_start=sequence[0], frame_end=sequence[-1])
    frames, states, _ = _read_lerobot_episode_q14(dict(spec, dataset=ds))
    joints = dict(zip(frames, states))
    camera = "cam_right_wrist"
    intrinsics = json.loads(Path(spec["robot"]["intrinsics_path"]).read_text())["cameras"][camera]
    table = spec["scene"]["table_z_m"]
    engine = HeadlessTrossenEngine([], table_z_m=table)
    masks, eyes, rotations = [], [], []
    try:
        for frame in ids + holdout:
            with Image.open(images / f"f{frame:06d}_{camera}.jpg") as image:
                if image.size != (640, 360):
                    raise ValueError("Expected a 640x360 wrist frame")
                r, g, b = np.asarray(image.convert("RGB"), dtype=float).transpose(2, 0, 1)
            masks.append((g - b > 50) & (r - b > 50) & (g > 75) & (r > 85) & (np.abs(r - g) < 75))
            engine.set_joint_state_14d(joints[frame])
            cam = engine.data.cam(camera)
            eyes.append(cam.xpos.copy() * 1000)
            rotations.append(cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1]))
    finally:
        engine.close()
    prior = [-71, 172, 34, 0]
    result = fit_cube(masks, np.array(eyes), np.array(rotations), intrinsics, table * 1000, prior, len(ids))
    return dict(result, frames=ids + holdout, holdout=holdout, camera=camera, prior_xy_edge_mm_yaw_rad=prior)
