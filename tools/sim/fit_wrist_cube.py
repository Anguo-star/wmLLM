"""Estimate an upright box from pre-contact wrist silhouettes (offline only)."""

import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image

from wmllm.env.bimanual_code.vision import AXES, _centers, outline, project


def wrist_views(engine, states, frames, name, calibration):
    """Pair each image with its capture pose, using only joints available at that frame."""
    if not isinstance(calibration, dict) or calibration.keys() - {"delay_frames", "optical_to_mount_mm"}:
        raise ValueError("Invalid wrist calibration")
    delay = calibration.get("delay_frames", 0)
    if type(delay) not in (int, float) or not 0 <= delay < np.inf:
        raise ValueError("Expected a finite non-negative wrist delay in frames")
    transform = calibration.get("optical_to_mount_mm")
    if transform is not None:
        matrix = np.asarray(transform, dtype=float)
        if matrix.shape != (3, 4) or not np.isfinite(matrix).all():
            raise ValueError("Expected a finite 3x4 camera-to-mount transform")
        rotation = matrix[:, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) < 0:
            raise ValueError("Invalid camera rotation")

    for frame in frames:
        t = frame - delay
        lo, hi = int(np.floor(t)), int(np.ceil(t))
        if lo not in states or hi not in states:
            raise ValueError("Wrist delay outside the available joint history")
        q = states[lo]
        if lo != hi:
            q = np.asarray(q) + (t - lo) * np.subtract(states[hi], q)
        engine.set_joint_state_14d(q)
        cam = engine.data.cam(name)
        if transform is None:
            yield 1000 * cam.xpos, cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
        else:
            parent = engine.model.cam_bodyid[cam.id]
            world = engine.data.xmat[parent].reshape(3, 3)
            yield 1000 * engine.data.xpos[parent] + world @ matrix[:, 3], world @ rotation


def fit_cube(masks, eyes_mm, rotations, camera, table_mm, initial, fit_count):
    return fit_box(masks, eyes_mm, rotations, camera, table_mm, initial, fit_count, aspect=1)


def box_dimensions(values):
    dims = np.asarray(values)
    if dims.shape != (3,) or dims.dtype.kind not in "fiu" or not np.isfinite(dims).all() or min(dims) <= 0:
        raise ValueError("Expected positive target length, width and height in mm")
    if dims[0] < dims[1]:
        raise ValueError("Use the longer horizontal side as target length")
    return dims.astype(float).tolist()


def fit_box(
    masks, eyes_mm, rotations, camera, table_mm, initial, fit_count, *, aspect, size_mm=None, probe_mm=None, support_widths=0.0
):
    """Match 24 silhouette support lines at each viewpoint. No action or reward input."""
    steps = np.diag([1.0, 1.0, 1.0, 0.04])
    if size_mm is not None:
        length, width, height = box_dimensions(size_mm)
        aspect = length / width
        initial = [*initial[:2], width, initial[3]]
        steps = steps[[0, 1, 3]]  # Fit only translation and yaw when physical dimensions are known.
    if aspect < 1 or not 1 <= fit_count <= len(masks):
        raise ValueError("Expected a positive fit count and length/width >= 1")
    outlines = np.stack([outline(mask) for mask in masks])
    vertices = np.array(list(product((-0.5, 0.5), (-0.5, 0.5), (0, 1))))
    vertices[:, 0] *= aspect
    if size_mm is not None:
        vertices[:, 2] *= height / width
    if not 0 <= support_widths < np.inf:
        raise ValueError("Invalid support height in target widths")
    vertices[:, 2] += support_widths
    period = np.pi / 2 if aspect == 1 else np.pi

    def supports(params, count=None, floor=table_mm):
        tx, ty, edge, yaw = params
        c, s = np.cos(yaw), np.sin(yaw)
        corners = edge * vertices @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]]) + [tx, ty, floor]
        local = (corners - eyes_mm[:count, None]) @ rotations[:count]
        if edge <= 0 or np.any(local[:, :, 2] <= 0):
            return np.full_like(outlines[:count], np.inf)
        return (project(local, camera) @ AXES).max(axis=1)

    def errors(params, count=None):
        return np.abs(supports(params, count) - outlines[:count]).mean(axis=1)

    def loss(params):
        return errors(params, fit_count).mean()

    def solve(yaw):
        z = np.array([*initial[:3], yaw], dtype=float)
        # Halve the search radius from 8 mm down to ~0.01 mm.
        for scale in 2.0 ** np.arange(3, -8, -1):
            for _ in range(12):
                prev = z
                for step in scale * steps:
                    z = min((z, z + step, z - step), key=loss)
                if z is prev:
                    break
        z[3] = (z[3] + period / 2) % period - period / 2
        return z

    starts = (-0.6, 0.0, 0.6) if aspect == 1 else (-1.4, -0.7, 0.0, 0.7, 1.4)
    best = min(map(solve, starts), key=loss)
    result = {
        "xy_mm": best[:2].round(1).tolist(),
        "edge_mm": round(float(best[2]), 1),
        "yaw_rad": round(float(best[3]), 3),
        "prior_outline_error_px": errors(initial).round(2).tolist(),
        "fit_outline_error_px": errors(best).round(2).tolist(),
    }
    if size_mm is not None:
        result.update(edge_mm=width, dimensions_mm=[length, width, height])
    if probe_mm is not None:
        # A uniform scale about a single eye preserves every pixel, even with distortion.
        # With several views, measure how much their parallax breaks this ambiguity.
        eye = eyes_mm[:fit_count].mean(axis=0)
        depth = eye[2] - table_mm
        if not 0 < probe_mm < depth:
            raise ValueError("Height probe must be positive and below the mean camera height")
        base = np.array([*result["xy_mm"], table_mm])
        edge, yaw = result["edge_mm"], result["yaw_rad"]
        nominal = supports([*base[:2], edge, yaw])
        # Measure the actual rounded scene, separately from the unrounded optimizer output.
        result["scene_outline_error_px"] = np.abs(nominal - outlines).mean(axis=1).round(2).tolist()
        result["scale_probes"] = []
        for dz in (-probe_mm, probe_mm):
            xy = (base + dz / depth * (eye - base))[:2]
            scale = 1 - dz / depth if size_mm is None else 1.0
            shifted = supports([*xy, edge * scale, yaw], floor=table_mm + dz)
            drift = np.abs(shifted - nominal).mean(axis=1)
            result["scale_probes"].append(
                {
                    "dz_mm": dz,
                    "scale": float(scale),
                    "xy_mm": xy.tolist(),
                    "drift_px": drift.round(4).tolist(),
                    "outline_error_px": np.abs(shifted - outlines).mean(axis=1).round(2).tolist(),
                }
            )
    return result


def fit_candidates(masks, poses, camera, table, count, *, aspect, size=None, support=0.0, probe_mm=None):
    """Select aspect and wrist timing on the fit prefix, then evaluate the chosen geometry."""
    ratios = aspect if isinstance(aspect, list) else [aspect]
    if not ratios or any(type(r) not in (float, int) or not 1 <= r < np.inf for r in ratios):
        raise ValueError("Expected one or more finite aspect ratios >= 1")
    center_z = table + (size[2] / 2 + support * size[1] if size else 14 + support * 27)
    nominal = next(iter(poses))

    def fit(ratio, delay, length, probe=None):
        eyes, rotations = zip(*poses[delay][:length])
        centers = []
        for i in range(count):
            uv = np.mean(np.nonzero(masks[i]), axis=1)[::-1]
            centers.append(_centers(uv, center_z, eyes[i], rotations[i], camera)[:2])
        return fit_box(
            masks[:length], np.array(eyes), np.array(rotations), camera, table,
            [*np.median(centers, axis=0), 27, 0], count, aspect=ratio, size_mm=size,
            support_widths=support, probe_mm=probe,
        )

    candidates = []
    ratio, delay = ratios[0], nominal
    if len(poses) * len(ratios) > 1:
        for lag in poses:
            for shape in ratios:
                trial = fit(shape, lag, count)
                error = round(float(np.mean(trial["fit_outline_error_px"])), 3)
                candidates.append(dict(aspect=shape, delay_frames=lag, error_px=error))
        # Preserve nominal timing unless another fit gains over half a pixel.
        best = min(candidates, key=lambda c: c["error_px"] + 0.5 * (c["delay_frames"] != nominal))
        ratio, delay = best["aspect"], best["delay_frames"]
    result = fit(ratio, delay, len(masks), probe_mm)
    return dict(result, aspect=ratio, delay_frames=delay, candidates=candidates)


def fit_ep08691(spec, images: Path):
    """This detector is specific to the isolated yellow target in the right wrist view."""
    from wmllm.env.bimanual_code.engine import HeadlessTrossenEngine
    from wmllm.env.bimanual_code.onboarding import _read_lerobot_episode_q14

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
