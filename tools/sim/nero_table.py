"""Estimate the Nero table frame from training grasps and head-camera cup rims."""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from wmllm.env.nero_twin import forward

# Fixed camera setup. Rim centers and coaster centers lie on different planes.
SLOTS = np.array([[108, 214], [418, 212], [750, 208], [1170, 219]])
COLORS = ("red", "green", "blue", "yellow")


def appearance(bgr):
    b, g, r = bgr
    return np.array([r - max(g, b), g - r, b - g, min(r, g) - b])


def locate(rgb, colors, *, final=False):
    """Detect rim arcs against the mat, then assign bodies to the task's ordered colors."""
    import cv2

    if rgb.shape != (720, 1280, 3) or rgb.dtype != np.uint8:
        raise ValueError("Expected a Nero head RGB8 frame")
    cv2.setNumThreads(1)
    img = rgb[:, :, ::-1]
    im = cv2.resize(img[:508], (640, 254), interpolation=cv2.INTER_AREA)
    src = im.min(axis=2).astype(np.float32)
    bright = (np.maximum(0, src - cv2.GaussianBlur(src, (9, 9), 1.8)) * np.clip((src - 106) / 70, 0, 1)).clip(
        0, 44
    )
    res = np.zeros_like(src)
    for a, b in [(23, 19), (25, 20), (26, 22), (27, 24), (28, 25)]:
        for th in (-32, 0, 32):
            template = np.zeros((61, 61), np.float32)
            cv2.ellipse(template, (30, 30), (a, b), th, 0, 360, 1, 2)
            template -= cv2.GaussianBlur(template, (9, 9), 2)
            out = cv2.filter2D(bright, -1, template / np.sum(abs(template)), borderType=cv2.BORDER_CONSTANT)
            res = np.maximum(res, out)
    res *= np.clip((cv2.blur(src, (21, 21)) - 128) / 40, 0, 1)
    res[192:] = 0
    res[:, :12] = res[:, -12:] = 0
    points = []
    visible = {}
    scores = []
    for _ in range(12):
        y, x = np.unravel_index(np.argmax(res), res.shape)
        strength = float(res[y, x])
        if strength < 0.7:
            break
        cv2.circle(res, (x, y), 40, 0, -1)
        x, y = int(2 * x), int(2 * y)
        u = round(x + (640 - x) * 0.066)
        patch = img[y + 51 : y + 78, u - 20 : u + 20].mean(axis=(0, 1))
        evidence = appearance(patch)
        if final:
            # Both wrists obscure the outer slots when they return home. Require
            # an unambiguous body color and an interior rim away from the wrists.
            if 245 < x < 940 and y > 70 and strength >= 2.0:
                color = COLORS[int(np.argmax(evidence))]
                if color in colors and max(evidence) > 6:
                    visible.setdefault(color, []).append([x, y])
            continue
        points.append([x, y])
        scores.append(
            [
                strength + np.clip(evidence[COLORS.index(c)], -25, 25) * 0.065
                if (x > 935) == (i == 0)
                else -100
                for i, c in enumerate(colors)
            ]
        )
    if final:
        return {color: v[0] for color, v in visible.items() if len(v) == 1}
    if len(points) < len(colors):
        raise ValueError("Too few visible cup rims")
    cost = np.array(scores).T
    idx, assignment = linear_sum_assignment(-cost)
    confidence = cost[idx, assignment]
    if confidence.min() < 0.5:
        raise ValueError("Ambiguous cup layout")
    # Average the uncovered portions of each colored coaster.
    patches = [img[y - 33 : y + 33, x - 34 : x + 34].reshape(-1, 3) for x, y in SLOTS]
    hues = np.array([appearance(np.median(p, axis=0)) for p in patches])
    # In this fixed collection the supply pad is on the right. Cup occlusion
    # can otherwise swap the supply and a receiving pad of similar brightness.
    hues[3, COLORS.index(colors[0])] = 1e4
    _, slots = linear_sum_assignment(-hues.T)
    coasters = [int(slots[COLORS.index(c)]) for c in colors]
    return np.array(points)[assignment], coasters, confidence


def head_frame(root, row, exports, *, last=False):
    import av

    episode = row["episode"]
    if episode in exports:
        path = (
            root.parents[1]
            / "pour_rice_simplified/videos/observation.images.head/chunk-000"
            / f"file-{exports[episode]:03d}.mp4"
        )
    else:
        path = root / episode / "videos/rgb/head.mp4"
    if path.resolve() != path:
        raise ValueError("Indirect Nero video")
    with av.open(str(path)) as video:
        if last:
            stream = video.streams.video[0]
            if not stream.duration:
                return None
            video.seek(max(0, stream.duration - 2), stream=stream)
            frame = None
            for frame in video.decode(video=0):
                pass
            return None if frame is None else frame.to_ndarray(format="rgb24")
        return next(video.decode(video=0)).to_ndarray(format="rgb24")


def grips(r):
    """Calibration labels only. Ignore any earlier closing during approach."""
    for arm in (1, 0):
        count = 1 if arm else len(r.colors) - 1
        changes = np.diff((r.state[:, arm * 8 + 7] < 0.07).astype(int))
        close = np.flatnonzero(changes == 1)[-count:]
        release = np.flatnonzero(changes == -1)[-count:]
        if len(close) != count or len(release) != count or np.any(close + 10 >= release):
            raise ValueError("Incomplete grip cycles")
        for a, b in zip(close, release):
            pose = r.flange[[a + 4, b - 5], arm]
            yield arm, pose[:, :3], Rotation.from_euler("xyz", pose[:, 3:]).as_matrix()


def yaw(angle):
    return Rotation.from_euler("z", angle).as_matrix()


def project(params, pixels):
    sx, sy, perspective, shear = params[6:10]
    dx, dy = (np.asarray(pixels) - [640, 213]).T / 480
    return np.column_stack([sx * dx + shear * dy, -sy * dy]) / (1 + dy * perspective)[:, None]


def fit(observations, height):
    """Planar camera plus separate yaw and translations. Tool X points from wrist to grasp."""
    entries = []
    for r, pixels, slots in observations:
        for pt, slot, (arm, t, rot) in zip(pixels, slots, grips(r), strict=True):
            entries.append((pt, slot, arm, t, rot))
    px, slot, hand, xyz, rot = map(np.asarray, zip(*entries))
    if any((hand == j).sum() < 8 for j in (0, 1)):
        raise ValueError("Insufficient grasp correspondences")

    def residual(p):
        table = project(p, px)
        target = np.stack([table @ yaw(p[4 + j])[:2, :2].T + p[2 * j : 2 * j + 2] for j in range(2)])
        return target[hand, np.arange(len(table))] - xyz[:, 0, :2] - p[10] * rot[:, 0, :2, 0]

    init = [-0.48, 0.25, -0.46, -0.26, 1.57, 1.57, 0.34, 0.39, 0.21, 0, 0.14]
    keep = np.ones(len(px), dtype=bool)
    for _ in range(3):
        result = least_squares(
            lambda p, mask=keep: residual(p)[mask].ravel(),
            init,
            loss="soft_l1",
            f_scale=0.007,
            bounds=(
                [-0.65, 0.1, -0.7, -0.5, 1.25, 1.25, 0.24, 0.24, -0.2, -0.1, 0.085],
                [-0.3, 0.45, -0.15, -0.1, 1.9, 1.9, 0.45, 0.55, 0.5, 0.1, 0.19],
            ),
        )
        if not result.success:
            raise ValueError("Nero calibration failed")
        init = result.x
        err = np.linalg.norm(residual(init), axis=-1)
        keep = err < 0.025
    if keep.sum() < 0.65 * len(px):
        raise ValueError("Excessive reprojection error")
    center = xyz + init[10] * rot[:, :, :, 0]
    table_z = []
    placements = [[] for _ in range(4)]
    for j in (0, 1):
        use = (hand == j) & keep
        table_z.append(float(height / 2 - np.median(center[use, 0, 2])))
        for u in np.flatnonzero(use):
            placement = (center[u, 1, :2] - init[2 * j : 2 * j + 2]) @ yaw(init[4 + j])[:2, :2]
            placements[slot[u]].append(placement)
    if min(map(len, placements)) < 3:
        raise ValueError("Not enough examples per coaster")
    return {
        "params": init.tolist(),
        "height_offset": table_z,
        "slots": [np.median(p, axis=0).tolist() for p in placements],
        "pairs": len(px),
        "inliers": int(keep.sum()),
        "median_mm": float(np.median(err) * 1000),
        "p95_mm": float(np.percentile(err, 95) * 1000),
    }


def world(cal, pos, rot, j):
    p = cal["params"]
    shift = [-p[2 * j], -p[2 * j + 1], cal["height_offset"][j]]
    return (pos + rot[:, :, 0] * p[10] + shift) @ yaw(p[4 + j]), yaw(-p[4 + j]) @ rot


def tools(cal, states):
    pos, orientation = forward(states)
    hands = []
    for j in (0, 1):
        center, rot = world(cal, pos[:, j], orientation[:, j], j)
        hands.append(np.column_stack([center, Rotation.from_matrix(rot).as_quat(), states[:, 8 * j + 7]]))
    return np.stack(hands, axis=1)


def alignment(cal, record, positions):
    """Post-hoc grasp consistency, never used to initialize a simulation."""
    errors = []
    for xy, (j, pos, rot) in zip(positions, grips(record), strict=True):
        center, _ = world(cal, pos, rot, j)
        errors.append(float(1000 * np.linalg.norm(center[0, :2] - xy)))
    return errors


def calibrate(root, bundle, height):
    from tools.sim import nero_records
    from wmllm.env.kinematics import digest

    exports = bundle["recipe"]["simplified_head_exports"]
    rows = bundle["split"]["train"]
    observations = []
    rejected = []
    for row in rows:
        provenance = bundle["training"][row["episode"]]
        if (provenance["score"] or 0) < bundle["recipe"]["minimum_skill_score"]:
            continue
        record = nero_records.read(root, row, exports)
        if record.evidence != provenance["inputs"]:
            raise ValueError("Calibration inputs changed after Nero build")
        try:
            list(grips(record))
            points, slots, _ = locate(head_frame(root, row, exports), record.colors)
        except ValueError as exc:
            rejected.append({"episode": record.episode, "reason": str(exc)})
            continue
        observations.append((record, points, slots))
    cal = fit(observations, height)
    cal.update(
        training=digest(bundle["training"]), rejected=rejected, records=len(observations), cup_height_m=height
    )
    return cal
