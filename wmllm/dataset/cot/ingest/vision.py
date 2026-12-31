"""Native view composition, quiet-jaw proposals and optional image-plane measurements."""

from __future__ import annotations

import io
import math

from ..core.contracts import require
from .profiles import EPISODE_CONFIG, load_config_mapping
from .sampling import duration_frames, interaction_cues, interaction_moments
from .video_cache import prefetch


def native_views(views, profile):
    from PIL import Image

    require(set(views) == set(profile.cameras), "Missing or unexpected view")
    images = {}
    for key in profile.cameras:
        value = views[key]
        if isinstance(value, bytes):
            with Image.open(io.BytesIO(value)) as image:
                images[key] = image.convert("RGB")
        else:
            image = value if isinstance(value, Image.Image) else Image.fromarray(value)
            images[key] = image if image.mode == "RGB" else image.convert("RGB")
    return images


def _scaled(box, size):
    w, h = size
    x, y, u, v = (
        round(val * scale)
        for val, scale in zip(box, (w / 640, h / 360, w / 640, h / 360), strict=True)
    )
    x, y = min(x, w - 1), min(y, h - 1)
    return x, y, max(x + 1, u), max(y + 1, v)


def _sheet(rows):
    """Keep native pixels, center crops in equal-width columns and pad with black."""
    from PIL import Image

    cell = max(tile.width for row in rows for tile in row)
    heights = [max(tile.height for tile in row) for row in rows]
    sheet = Image.new("RGB", (cell * max(map(len, rows)), sum(heights)))
    y = 0
    for row, h in zip(rows, heights):
        for j, tile in enumerate(row):
            sheet.paste(tile, (cell * j + (cell - tile.width) // 2, y))
        y += h
    return sheet


def full_panel(views, profile):
    images = list(native_views(views, profile).values())
    return _sheet([images[i : i + 2] for i in range(0, len(images), 2)])


def encode_png(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def detail_panels(images, t, profile, fps, *, review=False):
    """Compute boxes at T once and apply unchanged to the causal comparison frames."""
    from PIL import ImageChops, ImageStat

    require(images and min(images) >= 0 and max(images) == t, "Invalid detail cutoff")
    prior = min(images, key=lambda f: (abs(f - (t - duration_frames(fps, 6))), f))
    now, past = (native_views(images[f], profile) for f in (t, prior))
    cfg = profile.config["vision"]
    emb = profile.embodiment
    boxes = {}
    for name in emb["fixed_cameras"]:
        require(now[name].size == past[name].size, "View resolution changed")
        diff = ImageChops.difference(now[name].convert("L"), past[name].convert("L"))
        w, h = cfg["fixed_size"]
        candidates = (
            _scaled((x, y, x + w, y + h), diff.size)
            for x in cfg["detail_x"]
            for y in cfg["detail_y"]
        )
        boxes[name] = max(
            candidates, key=lambda b: ImageStat.Stat(diff.crop(b)).mean[0]
        )
    for name in emb["wrist_cameras"]:
        boxes[name] = _scaled(cfg["wrist_box"], now[name].size)
    frames = {t}
    if review:
        frames.update(t - duration_frames(fps, k) for k in (1, 3))
    panels = []
    for f in sorted(frames & images.keys()):
        views = now if f == t else native_views(images[f], profile)
        require(
            all(views[k].size == now[k].size for k in views), "View resolution changed"
        )
        rows = []
        for group in ("fixed_cameras", "wrist_cameras"):
            tiles = [views[k].crop(boxes[k]) for k in emb[group]]
            rows.extend(tiles[i : i + 2] for i in range(0, len(tiles), 2))
        panels.append(
            {
                "frame": f,
                "boxes": boxes,
                "image": _sheet(rows),
                "static_reference": not emb["has_mobile_base"],
            }
        )
    return panels


def review_panels(packet, t, read_views):
    """Read only the observation and its causal contact references, without an inventory."""
    require(type(t) is int and 0 <= t < packet.n, "Invalid review cutoff")
    frames = {t, *(max(0, t - duration_frames(packet.fps, k)) for k in (1, 3, 6))}
    return detail_panels(
        {f: read_views(f) for f in sorted(frames)},
        t,
        packet.profile,
        packet.fps,
        review=True,
    )


def non_arm_bright_edge_diff(tile_a, tile_b, cfg):
    from PIL import Image, ImageChops, ImageFilter, ImageStat

    require(tile_a.size == tile_b.size, "View resolution changed")
    ga = tile_a.convert("L")
    gb = tile_b.convert("L")
    valid_mask = Image.new("L", ga.size, 0)
    valid_mask.paste(255, _scaled(cfg["workspace"], ga.size))
    # Dark housings on the original rig. A threshold of zero disables this appearance prior.
    if cfg["dark_mask_below"]:
        lut = [255 if v < cfg["dark_mask_below"] else 0 for v in range(256)]
        dilate = ImageFilter.MaxFilter(cfg["mask_kernel"])
        arm_mask = ImageChops.lighter(
            ga.point(lut).filter(dilate), gb.point(lut).filter(dilate)
        )
        valid_mask = ImageChops.subtract(valid_mask, arm_mask)

    # Edge-enhanced intensity diff catches white perforated shelf rotation & object shifts cleanly.
    ea = ga.filter(ImageFilter.FIND_EDGES)
    eb = gb.filter(ImageFilter.FIND_EDGES)
    raw_diff = ImageChops.lighter(
        ImageChops.difference(ga, gb), ImageChops.difference(ea, eb)
    )
    masked_diff = ImageChops.darker(raw_diff, valid_mask)

    # Threshold significant structural change (> 34 levels) and denoise isolated 1px JPEG speckle.
    binary = masked_diff.point(
        [255 if v >= cfg["change_level"] else 0 for v in range(256)]
    )
    cleaned = binary.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    active_px = int(ImageStat.Stat(cleaned).sum[0] // 255)
    bbox = cleaned.getbbox()
    if not bbox:
        return {"active_px": 0, "bbox": None, "bbox_w": 0, "bbox_h": 0, "bbox_area": 0}
    bw = bbox[2] - bbox[0]
    bh = bbox[3] - bbox[1]
    return {
        "active_px": active_px,
        "bbox": list(bbox),
        "bbox_w": bw,
        "bbox_h": bh,
        "bbox_area": bw * bh,
    }


def interaction_events(packet, read_views):
    """Select cues on the episode clock. A change proposal never proves contact."""
    profile = packet.profile
    cfg = profile.config["vision"]
    settings = profile.config["evidence_sampling"]["interaction"]
    step, delta = (
        max(1, round(settings[k] * packet.fps)) for k in ("interval_s", "delta_s")
    )
    moments = {v["frame"]: v for v in interaction_moments(packet)}
    if not profile.embodiment["has_mobile_base"]:
        pairs = []
        for t in range(step, packet.n, step):
            if t < delta:
                continue
            item = interaction_cues(packet, t)
            if any(k.endswith(("opening", "closing", "reclose")) for k in item["cues"]):
                continue
            pairs.append((t, item))
        prefetch(read_views, (f for t, _ in pairs for f in (t - delta, t)))
        for t, item in pairs:
            before, now = (native_views(read_views(f), profile) for f in (t - delta, t))
            for camera in cfg["reference_cameras"]:
                diff = non_arm_bright_edge_diff(before[camera], now[camera], cfg)
                w, h = now[camera].size
                if diff["active_px"] < cfg["min_change_px"] * w * h / (640 * 360):
                    continue
                item["cues"].append("fixed_view.change")
                item.update(
                    fixed_pair=[t - delta, t], fixed_region=diff["bbox"], camera=camera
                )
                if item["risk"] == "low":
                    item["risk"] = "medium"
                moments[t] = item
                break
    return [moments[f] for f in sorted(moments)]


def _validate_images(a, b):
    import numpy as np

    if (
        any(
            not isinstance(im, np.ndarray) or im.ndim != 2 or im.dtype != np.uint8
            for im in (a, b)
        )
        or a.shape != b.shape
    ):
        raise ValueError("Expected equal-size grayscale uint8 images")
    return a.shape


def _box(box, shape):
    h, w = shape
    if len(box) != 4 or any(type(v) is not int for v in box):
        raise ValueError("Expected integer box")
    x, y, u, v = box
    require(
        0 <= x < u <= w and 0 <= y < v <= h and min(u - x, v - y) >= 8,
        "Invalid native box",
    )
    return tuple(box)


def _sobel(image):
    import numpy as np

    padded = np.pad(image.astype(np.float64), 1, mode="reflect")
    dx = padded[:, 2:] - padded[:, :-2]
    dy = padded[2:] - padded[:-2]
    return (dx[:-2] + 2 * dx[1:-1] + dx[2:], dy[:, :-2] + 2 * dy[:, 1:-1] + dy[:, 2:])


def _box_sum(image, h, w):
    import numpy as np

    sums = np.pad(image, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    return sums[h:, w:] - sums[:-h, w:] - sums[h:, :-w] + sums[:-h, :-w]


def _ncc(image, patch):
    """Zero-mean normalized correlation without materializing all overlapping tiles."""
    import numpy as np

    h, w = patch.shape
    image = image.astype(np.float64, copy=False)
    centered = patch - patch.mean()
    energy = (centered * centered).sum()
    variance = _box_sum(image * image, h, w) - _box_sum(image, h, w) ** 2 / patch.size
    norm = np.sqrt(energy * np.maximum(variance, 0))
    windows = np.lib.stride_tricks.sliding_window_view(image, patch.shape)
    products = np.einsum("ijxy,xy->ij", windows, centered)
    return np.divide(
        products, norm, out=np.zeros_like(products), where=norm > 1e-9
    ).clip(-1, 1)


def _match(a, b, box, radius, cfg):
    """Search a single patch. Reject periodic, flat and censored peaks."""
    import numpy as np

    H, W = a.shape
    x, y, u, v = box
    patch = a[y:v, x:u]
    if patch.std() < cfg["texture"]:
        return {"reason": "low_texture"}
    left, top = max(0, x - radius), max(0, y - radius)

    # Use a one-pixel halo for Sobel and the same search bounds in both channels.
    y0, x0 = max(0, top - 1), max(0, left - 1)
    end_y, end_x = min(H, v + radius), min(W, u + radius)

    def edge_crop(im, l, t, r, d):
        g = np.hypot(*_sobel(im[y0 : end_y + 1, x0 : end_x + 1]))
        return g[t - y0 : d - y0, l - x0 : r - x0]

    gray = _ncc(b[top:end_y, left:end_x], patch)
    edges_corr = _ncc(
        edge_crop(b, left, top, end_x, end_y),
        edge_crop(a, x, y, u, v),
    )
    corr = (gray + edges_corr) * 0.5
    j, i = map(int, np.unravel_index(corr.argmax(), corr.shape))
    peak = float(corr[j, i])
    dx, dy = left + i - x, top + j - y
    corr[max(j - 2, 0) : j + 3, max(i - 2, 0) : i + 3] = -1
    margin = float(peak - corr.max())
    result = {"shift_px": [dx, dy], "ncc": round(peak, 3), "margin": round(margin, 3)}
    if peak < cfg["peak"]:
        result["reason"] = "poor_match"
    elif max(abs(dx), abs(dy)) >= radius:
        result["reason"] = "search_limit"
    elif margin < cfg["margin"]:
        result["reason"] = "ambiguous"
    return result


def _track(a, b, box, radius, cfg):
    forward = _match(a, b, box, radius, cfg)
    data = {"box": box, "forward": forward}
    if "reason" in forward:
        return dict(data, reason=forward["reason"])
    dx, dy = forward["shift_px"]
    shifted = tuple(n + d for n, d in zip(box, (dx, dy, dx, dy)))
    back = data["reverse"] = _match(b, a, shifted, radius, cfg)
    if "reason" in back:
        return dict(data, reason="reverse_" + back["reason"])
    rx, ry = back["shift_px"]
    if math.hypot(dx + rx, dy + ry) > cfg["round_trip_px"]:
        return dict(data, reason="round_trip")
    return dict(data, shift_px=[dx, dy])


def relative_shift(a, b, roi, references, radius=None, *, profile=None, camera=None):
    """Bidirectional template matching, relative to an explicit fixed reference."""
    import numpy as np

    shape = _validate_images(a, b)
    if profile and (
        profile.embodiment["has_mobile_base"]
        or camera not in profile.embodiment["fixed_cameras"]
    ):
        return {"status": "uncertain", "reason": "non_static_view"}
    cfg = (profile.config if profile else load_config_mapping(EPISODE_CONFIG))[
        "vision"
    ]["ncc"]
    if radius is None:
        radius = cfg["radius"]
    if not references or type(radius) is not int or not 3 <= radius <= 64:
        raise ValueError("Provide fixed references and a radius in [3,64]")
    x, y, u, v = _box(roi, shape)
    boxes = [(x, y, u, v)]
    for box in references:
        l, t, r, d = _box(box, shape)
        if any(min(u, r) > max(x, l) and min(v, d) > max(y, t) for x, y, u, v in boxes):
            raise ValueError("Target and references must be separate")
        boxes.append((l, t, r, d))
    target = _track(a, b, roi, radius, cfg)
    anchors = [_track(a, b, box, radius, cfg) for box in references]
    out = {"status": "uncertain", "target": target, "references": anchors}
    if any("reason" in p for p in anchors):
        return dict(out, reason="reference_unreliable")
    shifts = np.array([p["shift_px"] for p in anchors])
    if np.any(np.ptp(shifts, axis=0) > cfg["reference_px"]):
        return dict(out, reason="reference_disagreement")
    if len(anchors) == 1 and np.linalg.norm(shifts[0]) >= 2:
        return dict(out, reason="moving_reference_needs_confirmation")
    if "reason" in target:
        return dict(out, reason=target["reason"])
    delta = target["shift_px"] - np.median(shifts, axis=0)
    return dict(
        out,
        relative_px=delta.tolist(),
        status="displacement"
        if np.linalg.norm(delta) >= cfg["displacement_px"]
        else "below_threshold",
    )


def _vector(a):
    return [round(float(v), 2) for v in a]


def _corners(image):
    """Shi–Tomasi minimum eigenvalue, 5x5 structure tensor and distance suppression."""
    import numpy as np

    if min(image.shape) < 13:
        return np.empty((0, 2), dtype=int)
    x, y = _sobel(image)
    xx, xy, yy = (_box_sum(v, 5, 5) for v in (x * x, x * y, y * y))
    scores = xx + yy - np.hypot(xx - yy, 2 * xy)
    peaks = np.lib.stride_tricks.sliding_window_view(scores, (3, 3)).max(axis=(-2, -1))
    center = scores[1:-1, 1:-1]
    ys, xs = np.nonzero((center == peaks) & (center > 0.004 * center.max()))
    blocked = np.ones(image.shape, dtype=bool)
    blocked[6:-6, 6:-6] = False
    disk = np.arange(-3, 4) ** 2
    points = []
    for index in np.argsort(-center[ys, xs]):
        x, y = xs[index] + 3, ys[index] + 3
        if not blocked[y, x]:
            points.append((x, y))
            blocked[y - 3 : y + 4, x - 3 : x + 4] |= disk[:, None] + disk < 16
            if len(points) == 1200:
                break
    return np.array(points, dtype=int).reshape(-1, 2)


def _block_flow(a, b, points):
    """Integer block tracking. Search a coarse grid then refine at native resolution."""
    import numpy as np

    def patches(image):
        return np.lib.stride_tricks.sliding_window_view(
            image.astype(np.int16), (13, 13)
        )

    src, dst = patches(a), patches(b)
    h, w = dst.shape[:2]
    tracked = points.copy()
    errors = np.full(len(points), np.inf)
    for start in range(0, len(points), 32):
        part = slice(start, start + 32)
        p = points[part] - 6
        ref = src[p[:, 1], p[:, 0]]
        best = p
        # Search every shift with subsampled blocks, then refine the best
        # location using all pixels. Batches bound the working set.
        for radius, step in ((24, 4), (1, 1)):
            offsets = np.arange(-radius, radius + 1)
            delta = np.stack(np.meshgrid(offsets, offsets), -1).reshape(-1, 2)
            positions = (best[:, None] + delta).clip([0, 0], [w - 1, h - 1])
            tiles = dst[:, :, ::step, ::step][positions[:, :, 1], positions[:, :, 0]]
            diff = np.abs(tiles - ref[:, None, ::step, ::step]).mean(axis=(-2, -1))
            idx = diff.argmin(axis=1)
            best = positions[np.arange(len(p)), idx]
        tracked[part] = best + 6
        errors[part] = diff.min(axis=1)
    return tracked, errors


def _tracks(a, b):
    try:
        import cv2 as cv
    except ImportError:
        p = _corners(a)
        if len(p) < 12:
            return None, None, None, None
        q, err = _block_flow(a, b, p)
        r, rev_err = _block_flow(b, a, q)
        return p, q, r, (err < 14) & (rev_err < 14)

    p = cv.goodFeaturesToTrack(
        a, maxCorners=1200, qualityLevel=0.004, minDistance=4, blockSize=5
    )
    if p is None or len(p) < 12:
        return None, None, None, None
    opts = {
        "winSize": (13, 13),
        "maxLevel": 2,
        "criteria": (cv.TERM_CRITERIA_COUNT | cv.TERM_CRITERIA_EPS, 20, 0.03),
    }
    q, ok, err = cv.calcOpticalFlowPyrLK(a, b, p, None, **opts)
    r, back, rev_err = cv.calcOpticalFlowPyrLK(b, a, q, None, **opts)
    p, q, r = (z.reshape(-1, 2) for z in (p, q, r))
    return (
        p,
        q,
        r,
        ((ok & back).ravel() != 0) & (err.ravel() < 14) & (rev_err.ravel() < 14),
    )


def screen(a, b, area, top=6, *, profile=None, camera=None):
    """Find small, coherent motion without target boxes, text or object IDs."""
    import numpy as np

    H, W = _validate_images(a, b)
    if profile and (
        profile.embodiment["has_mobile_base"]
        or camera not in profile.embodiment["fixed_cameras"]
    ):
        return {"status": "uncertain", "reason": "non_static_view", "candidates": []}
    x, y, u, v = _box(area, a.shape)
    if type(top) is not int or top < 1:
        raise ValueError("top must be positive")
    p, q, r, good = _tracks(a, b)
    if p is None or len(p) < 12:
        return {"status": "uncertain", "reason": "low_texture", "candidates": []}
    fb = np.linalg.norm(p - r, axis=1)
    good &= fb <= 0.85
    good &= ((q >= [6, 6]) & (q < [W - 6, H - 6])).all(axis=1)
    # Use only peripheral points for the reference, even for a custom area.
    px, py = p.T
    edge = (
        (px < W * 85 / 640)
        | (px > W - W * 85 / 640)
        | (py < H * 55 / 360)
        | (py > H - H * 24 / 360)
    )
    flow = q - p
    background = flow[good & edge]
    if len(background) < 12:
        return {"status": "uncertain", "reason": "few_anchors", "candidates": []}
    drift = np.median(background, axis=0)
    d = flow - drift
    speed = np.linalg.norm(d, axis=1)
    stable = good & edge & (speed < 0.9)
    quadrants = (px > W / 2).astype(int) + 2 * (py > H / 2).astype(int)
    out = {
        "background_px": _vector(drift),
        "anchors": int(stable.sum()),
        "candidates": [],
    }
    if (
        stable.sum() < max(12, 0.55 * len(background))
        or np.linalg.norm(drift) > 5
        or len(set(quadrants[stable])) < 3
    ):
        return dict(out, status="uncertain", reason="unstable_reference")
    inside = (px >= x) & (px < u) & (py >= y) & (py < v)
    out["tracks"] = int((inside & good).sum())
    out["corners"] = int(inside.sum())
    if out["tracks"] < 6:
        return dict(out, status="uncertain", reason="few_tracks")
    idx = np.flatnonzero(inside & good & (speed >= 1.75) & (speed <= 24))
    # A point and two nearby, similarly moving neighbours form a proposal.
    # Rank by inlier support. Allow coherent patches on dark or deformable objects.
    groups = []
    for i in idx:
        pool = idx[np.sum((p[idx] - p[i]) ** 2, axis=1) <= 25**2]
        pool = pool[
            np.sum((d[pool] - d[i]) ** 2, axis=1) <= (1.1 + 0.09 * speed[i]) ** 2
        ]
        if len(pool) >= 3:
            groups.append(pool)
    selected = []
    for pool in sorted(groups, key=len, reverse=True):
        centre = np.median(p[pool], axis=0)
        if any(np.linalg.norm(centre - c) < 32 for c in selected):
            continue
        selected.append(centre)
        out["candidates"].append(
            {
                "center_px": _vector(centre),
                "relative_px": _vector(np.median(d[pool], axis=0)),
                "support": len(pool),
                "fb_px": round(float(np.median(fb[pool])), 2),
                "points": np.rint(p[pool]).astype(int).tolist(),
            }
        )
        if len(selected) >= top:
            break
    return dict(out, status="candidates" if selected else "no_candidate")


def scan_changes(packet, plan, read_views):
    """Compare action confirmations and idle endpoints separately from cue retrieval."""
    profile = packet.profile
    if profile.embodiment["has_mobile_base"]:
        return []
    cfg = profile.config["vision"]
    pairs = {
        (
            a["start"],
            a["confirm"] if a["confirm"] is not None else min(packet.n - 1, a["end"]),
        )
        for a in plan["spans"]
    }
    pairs.update(
        (r["start"], r["end"] - 1)
        for r in plan["other_ranges"]
        if r["start"] and r["end"] - r["start"] >= duration_frames(packet.fps, 6)
    )
    prefetch(read_views, (t for a, b in pairs if a != b for t in (a, b)))
    out = []
    for start, end in sorted(pairs):
        if start == end:
            continue
        a, b = (native_views(read_views(t), profile) for t in (start, end))
        for key in cfg["reference_cameras"]:
            diff = non_arm_bright_edge_diff(a[key], b[key], cfg)
            w, h = a[key].size
            scale = w * h / (640 * 360)
            if diff["active_px"] < cfg["min_change_px"] * scale:
                continue
            structural = (
                diff["active_px"] >= cfg["structure_min_px"] * scale
                and diff["bbox_area"] >= cfg["structure_area_px"] * scale
                and min(diff["bbox_w"] * 640 / w, diff["bbox_h"] * 360 / h)
                >= cfg["structure_span_px"]
            )
            out.append(
                {
                    **diff,
                    "start": start,
                    "end": end,
                    "camera": key,
                    "changed": True,
                    "structural": structural,
                }
            )
    return out
