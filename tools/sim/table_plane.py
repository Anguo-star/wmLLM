"""Estimate a horizontal plane from pre-reset FineART wrist images and metric camera motion."""

import numpy as np
from PIL import Image, ImageFilter

from wmllm.env.bimanual_code.vision import camera_rays, project


def wrist_textures(path, frames):
    """Read selected frames from one 30 Hz episode. Ignore the lower gripper region."""
    import av

    textures = []
    with av.open(str(path)) as video:
        stream = video.streams.video[0]
        stream.thread_count = 1
        if (stream.width, stream.height, stream.average_rate) != (640, 360, 30):
            raise ValueError(f"Expected a 640x360, 30 Hz wrist video in {path}")
        video.seek(int(frames[0] / stream.average_rate / stream.time_base), stream=stream)
        for frame in video.decode(stream):
            index = round(frame.pts * stream.time_base * stream.average_rate)
            if index < frames[len(textures)]:
                continue
            if index != frames[len(textures)]:
                break
            image = frame.to_image().crop((0, 0, 640, 210))
            gray = image.convert("L")
            # Prefer neutral midtones away from colored objects and clip strong edges.
            level = np.asarray(gray)
            mask = (np.ptp(np.asarray(image), axis=2) < 65) & (level > 58) & (level < 234)
            mask = Image.fromarray(mask.astype("uint8")).filter(ImageFilter.MinFilter(7))
            fine, coarse = (np.asarray(gray.filter(ImageFilter.GaussianBlur(r)), float) for r in (1.5, 7))
            textures.append(np.asarray(mask) * np.clip(fine - coarse, -5, 5))
            if len(textures) == len(frames):
                return textures
    raise ValueError(f"Missing wrist frame {frames[len(textures)]} in {path}")


def _scores(textures, poses, camera, heights):
    """Correlate the last view with earlier ones for each candidate plane, in mm."""
    eye, rotation = poses[-1]
    y, x = np.nonzero(np.abs(textures[-1]) >= 2)
    sample = np.linspace(0, len(x) - 1, min(1024, len(x)), dtype=int)
    rays = camera_rays(np.column_stack((x[sample], y[sample])), rotation, camera)
    down = rays[:, 2] < -0.25
    if down.sum() < 240:
        return
    target = textures[-1][y[sample], x[sample]][down]
    rays = rays[down]
    points = eye + (heights[:, None, None] - eye[2]) * rays / rays[:, 2:]
    for image, (origin, axes) in zip(textures, poses[:-1]):
        if np.linalg.norm(origin - eye) <= 10:
            continue
        local = (points - origin) @ axes
        uv = project(local.clip([-2500, -2500, 1], 2500), camera)
        h, w = image.shape
        u, v = np.moveaxis(np.rint(uv.clip(-1, max(h, w))).astype(int), -1, 0)
        valid = (u >= 0) & (u < w) & (v >= 0) & (v < h) & (local[..., 2] > 5) & (heights[:, None] < eye[2])
        seen = np.where(valid, image[v.clip(0, h - 1), u.clip(0, w - 1)], 0)
        overlap = seen != 0
        norm = np.sqrt((seen**2).sum(axis=1) * (target**2 * overlap).sum(axis=1) + 1)
        score = (seen * target).sum(axis=1) / norm * np.minimum(overlap.sum(axis=1) / 180, 1)
        if score.max() > 0.4:
            yield score


def estimate_plane(textures, views, camera, heights):
    """Choose a single delay by aggregate support. Require agreement across moving views."""
    best = {"status": "insufficient_support", "pairs": 0}
    strength = 0
    for delay, poses in views.items():
        if len(poses) != len(textures):
            raise ValueError("Expected one camera pose per image")
        scores = np.asarray(list(_scores(textures, poses, camera, heights)))
        if not len(scores):
            continue
        support = np.maximum(scores - 0.2, 0).sum(axis=0)
        i = support.argmax()
        if support[i] <= strength:
            continue
        strength = support[i]
        peaks = heights[scores.argmax(axis=1)]
        close = int((np.abs(peaks - heights[i]) <= 6).sum())
        status = "accepted"
        if i == 0 or i == len(heights) - 1:
            status = "search_boundary"
        elif close < 4 or close < 0.6 * len(peaks):
            status = "insufficient_consensus"
        best = dict(status=status, delay_frames=delay, z_mm=float(heights[i]), pairs=len(peaks), inliers=close)
    return best
