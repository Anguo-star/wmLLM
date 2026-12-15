"""Localize known, upright tabletop boxes using only synchronous views and current joints."""

from __future__ import annotations

import colorsys
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

_angles = np.arange(24) * np.pi / 12
AXES = np.stack((np.cos(_angles), np.sin(_angles)))
CORNERS = np.array(list(product((-1, 1), repeat=3)))


def outline(mask):
    """Support distances in 24 directions, ignoring isolated edge noise."""
    y, x = np.nonzero(mask)
    if (
        len(x) < 100
        or x.min() == 0
        or y.min() == 0
        or x.max() == mask.shape[1] - 1
        or y.max() == mask.shape[0] - 1
    ):
        raise ValueError("Missing or clipped target")
    return np.percentile(np.stack((x, y), axis=1) @ AXES, 99.85, axis=0)


def project(local, camera):
    """Optical coordinates to pixels, including the five Brown-Conrady coefficients."""
    k1, k2, p1, p2, k3 = camera["D"]
    x, y = np.moveaxis(local[..., :2] / local[..., 2:], -1, 0)
    r = x * x + y * y
    radial = 1 + r * (k1 + r * (k2 + r * k3))
    u = (x * radial + 2 * p1 * x * y + p2 * (r + 2 * x * x)) * camera["fx"] + camera["cx"]
    v = (y * radial + 2 * p2 * x * y + p1 * (r + 2 * y * y)) * camera["fy"] + camera["cy"]
    return np.stack((u, v), axis=-1)


def camera_rays(uv, rotation, camera):
    """Back-project raw pixels into world directions, including lens distortion."""
    focal = np.array([camera["fx"], camera["fy"]])
    rays = np.ones((*uv.shape[:-1], 3))
    rays[..., :2] = (uv - [camera["cx"], camera["cy"]]) / focal
    for _ in range(4):
        rays[..., :2] += (uv - project(rays, camera)) / focal
    return rays @ rotation.T


def _centers(uv, height, eye, rotation, camera):
    """Intersect viewing rays with the known plane of object centers."""
    rays = camera_rays(uv, rotation, camera)
    if np.any(-rays[..., 2] < 0.25 * np.linalg.norm(rays, axis=-1)) or eye[2] <= height:
        raise ValueError("Grazing or backward ray")
    return eye + rays * ((height - eye[2]) / rays[..., 2:])


def _pose(mask, size, z, eye, rotation, camera):
    target = outline(mask)
    period = np.pi / 2 if size[0] == size[1] else np.pi
    yaw = np.arange(-period / 2, period / 2, np.pi / 180)
    c, s = np.cos(yaw), np.sin(yaw)
    x, y, h = (CORNERS * size).T
    offsets = np.stack(
        (np.outer(c, x) - np.outer(s, y), np.outer(s, x) + np.outer(c, y), np.tile(h, (len(yaw), 1))), axis=-1
    )
    # For every orientation, refine the projected center using the opposite silhouette edges.
    uv = 2 * target @ AXES.T / len(target)
    for _ in range(4):
        centers = _centers(uv, z, eye, rotation, camera)
        local = (centers[..., None, :] + offsets - eye) @ rotation
        if np.any(local[..., 2] <= 0):
            raise ValueError("Object behind camera")
        prediction = (project(local, camera) @ AXES).max(axis=1)
        diff = target - prediction
        uv = uv + 2 * diff @ AXES.T / len(target)
    error = np.abs(diff).mean(axis=1)
    best = error.argmin()
    diameter = 2 * prediction[best].mean()
    return centers[best], yaw[best], float(error[best]), float(diameter)


def _color_mask(rgb, rgba):
    # Hue on a circular scale avoids brightness dependence when a shadow crosses the object.
    hue, sat, _ = colorsys.rgb_to_hsv(*rgba[:3])
    if sat < 0.25:
        raise ValueError("Low-saturation asset needs an instance mask")
    h, s, v = np.asarray(Image.fromarray(rgb).convert("HSV")).transpose(2, 0, 1)
    delta = np.abs(h.astype(np.int16) - round(hue * 255))
    return (np.minimum(delta, 255 - delta) <= 11) & (s >= 80) & (v >= 60)


def _components(mask):
    """Connected regions using horizontal spans. Bounded work even on noisy masks."""
    if not mask.any():
        return
    mask = np.asarray(
        Image.fromarray(mask).filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3)), dtype=bool
    )
    starts = np.nonzero(mask & ~np.pad(mask[:, :-1], ((0, 0), (1, 0))))
    ends = np.nonzero(mask & ~np.pad(mask[:, 1:], ((0, 0), (0, 1))))[1]
    if len(ends) > 4096:
        raise ValueError("Excessive mask fragmentation")
    groups = {}
    previous, row, last = [], [], -1
    for idx, (y, left, right) in enumerate(zip(*starts, ends)):
        if y != last:
            previous, row, last = row if y == last + 1 else [], [], y
        hits = {g for l, r, g in previous if l <= right and left <= r}
        group = min(hits, default=idx)
        # Merge connected spans of the previous and current scanlines.
        for old in hits - {group}:
            groups[group].extend(groups.pop(old))
            for span in previous + row:
                if span[2] == old:
                    span[2] = group
        groups.setdefault(group, []).append((y, left, right))
        row.append([left, right, group])
    for spans in groups.values():
        # A clipped distractor must not invalidate an intact object in the same view.
        if any(y == 0 or y == mask.shape[0] - 1 or l == 0 or r == mask.shape[1] - 1 for y, l, r in spans):
            continue
        if sum(r - l + 1 for y, l, r in spans) >= 100:
            part = np.zeros_like(mask)
            for y, l, r in spans:
                part[y, l : r + 1] = True
            yield part


def _image(source, root, resolution, binary=False):
    if isinstance(source, (str, Path)):
        with Image.open(root / source) as img:
            if img.size != tuple(resolution):
                raise ValueError("Image resolution differs from the camera model")
            source = np.asarray(img.convert("L" if binary else "RGB"))
    array = np.ascontiguousarray(source)
    shape = tuple(reversed(resolution)) + (() if binary else (3,))
    if array.shape != shape or array.dtype not in ((bool, np.uint8) if binary else (np.uint8,)):
        raise ValueError("Expected an RGB uint8 image or a binary mask at the calibrated resolution")
    if binary and not np.isin(array, (0, 1, 255)).all():
        raise ValueError("Expected a binary instance mask")
    return array


def _locate(obj, views, table, cameras):
    size = np.asarray(obj["size_m"])
    height = table.pos[2] + table.size[2] + size[2]
    found, report = [], {}
    for name, mask in sorted(views.items()):
        candidates = []
        rejected = "no matching silhouette"
        for part in _components(mask):
            try:
                center, yaw, error, diameter = _pose(part, size, height, *cameras[name])
            except ValueError as exc:
                rejected = str(exc)
                continue
            # Allow at most 5% of the projected width per pixel of edge uncertainty.
            if diameter < 20:
                rejected = "insufficient resolution"
                continue
            c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
            extent = np.array([[c, s], [s, c]]) @ size[:2]
            if error <= 0.10 * diameter and np.all(
                abs(center[:2] - table.pos[:2]) + extent <= table.size[:2]
            ):
                candidates.append((center, yaw, error, diameter))
        if len(candidates) != 1:
            report[name] = {"rejected": "ambiguous" if candidates else rejected}
            continue
        center, yaw, error, diameter = candidates[0]
        report[name] = {"outline_error_px": round(error, 3), "width_px": round(diameter, 2)}
        found.append((center, yaw, diameter**2))
    if not found:
        raise ValueError(f"No unambiguous view for {obj['name']}: {report}")
    centers, angles, weights = map(np.asarray, zip(*found))
    # Boxes are invariant to half turns, square footprints to quarter turns.
    order = 4 if size[0] == size[1] else 2
    yaw = np.angle(np.average(np.exp(1j * order * angles), weights=weights)) / order
    center = np.average(centers, axis=0, weights=weights)
    delta = np.angle(np.exp(1j * order * (angles - yaw))) / order
    if np.any(np.linalg.norm(centers - center, axis=1) > min(size[:2]) / 2) or np.any(abs(delta) > np.pi / 9):
        raise ValueError(f"Conflicting camera estimates for {obj['name']}")
    return {"pos_m": center.tolist(), "yaw_rad": float(yaw)}, report


def localize(model, obs, root):
    """Return new world poses and provenance. Never load a replay or consult a prior pose."""
    from .engine import HeadlessTrossenEngine, discover_trossen_urdf

    scene = model["template"]["scene"]
    rgb, masks = obs.get("images", {}), obs.get("masks", {})
    movable = {o["name"]: o for o in scene["objects"] if not o.get("static")}
    targets = movable.keys() - obs.get("objects", {}).keys()
    if not targets or masks.keys() - targets:
        raise ValueError("Supply images or masks only for unresolved movable objects")
    names = list(dict.fromkeys(k for group in (rgb, *masks.values()) for k in group))
    if not names or set(names) - set(scene["cameras"]) or set(names) - set(obs.get("cameras", names)):
        raise ValueError("Images must use available, declared camera names")

    path = discover_trossen_urdf().parent / "cameras/intrinsics.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != model["template"]["robot"]["intrinsics_sha256"]:
        raise ValueError("Camera reference hash mismatch")
    calibration = json.loads(data)
    resolution = scene["render_resolution"]
    if resolution != [calibration["image_width"], calibration["image_height"]]:
        raise ValueError("Scene resolution does not match the intrinsics")

    fingerprints = {}

    def read(sources, key, binary=False):
        arrays = {k: _image(v, root, resolution, binary) for k, v in sources.items()}
        fingerprints[key] = {k: hashlib.sha256(v).hexdigest() for k, v in arrays.items()}
        return arrays

    frames = read(rgb, "rgb")
    engine = HeadlessTrossenEngine([], table_z_m=scene["table_z_m"])
    poses, evidence = {}, {}
    try:
        engine.set_joint_state_14d(obs["q14"])
        cameras = {}
        for name in names:
            cam = engine.data.cam(name)
            cameras[name] = (
                cam.xpos,
                cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1]),
                calibration["cameras"][name],
            )
        for key in sorted(targets):
            obj = movable[key]
            if obj["shape"] not in ("box", "beam"):
                raise ValueError(f"Provide measured pose for {key}: unsupported silhouette")
            if key in masks:
                views = read(masks[key], "mask/" + key, True)
            else:
                if not frames or not obj.get("rgba"):
                    raise ValueError(f"Missing RGB or asset color for {key}, supply an instance mask")
                views = {k: _color_mask(v, obj["rgba"]) for k, v in frames.items()}
            pose, report = _locate(obj, views, engine.model.geom("table_top"), cameras)
            for other, previous in poses.items():
                distance = np.linalg.norm(np.subtract(pose["pos_m"][:2], previous["pos_m"][:2]))
                if distance < min(obj["size_m"][:2]) + min(movable[other]["size_m"][:2]):
                    raise ValueError(f"Overlapping detections for {key} and {other}, supply distinct masks")
            poses[key] = pose
            evidence[key] = {"views": report, **pose}
    finally:
        engine.close()
    return poses, names, fingerprints, evidence
