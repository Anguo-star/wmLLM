"""Vector hints stay attached to one recorded camera frame, never to the simulator."""

import base64
import io
import math

import numpy as np
from PIL import Image, ImageDraw

COLORS = {"box": "#44d9ff", "pen": "#44d9ff", "point": "#50f5aa", "arrow": "#ffbf47"}


def validate(marks, frame, views):
    if (
        not isinstance(marks, dict)
        or set(marks) != {"frame", "view", "shapes"}
        or marks["view"] not in views
        or type(marks["frame"]) is not int
        or marks["frame"] != frame
        or frame < 0
    ):
        raise ValueError("标注画面已变化，请重新标注")
    shapes = marks["shapes"]
    if not isinstance(shapes, list) or not 1 <= len(shapes) <= 8:
        raise ValueError("每次可添加 1 至 8 个标记")
    remaining = 192
    for shape in shapes:
        if not isinstance(shape, dict) or set(shape) != {"tool", "points"}:
            raise ValueError("标注格式错误")
        tool, points = shape["tool"], shape["points"]
        if (
            not isinstance(tool, str)
            or tool not in COLORS
            or not isinstance(points, list)
        ):
            raise ValueError("标注工具无效")
        remaining -= len(points)
        if (
            remaining < 0
            or not points
            or (tool != "pen" and len(points) != (1 if tool == "point" else 2))
        ):
            raise ValueError("标注点数无效")
        for pair in points:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or not all(type(v) is int and 0 <= v <= 1000 for v in pair)
            ):
                raise ValueError("标注坐标超出画面")
        if (
            tool == "arrow"
            and points[0] == points[-1]
            or tool == "box"
            and any(a == b for a, b in zip(*points))
        ):
            raise ValueError("请拖动绘制有效标记")


def reference(marks, frame):
    """Render a separate reference from the server's own JPEG, never a client upload."""
    view = marks["view"]
    source = base64.b64decode(frame["images"][view])
    image = Image.open(io.BytesIO(source)).convert("RGB")
    draw = ImageDraw.Draw(image)
    width = max(2, round(min(image.size) / 150))
    for shape in marks["shapes"]:
        tool = shape["tool"]
        points = [
            (x * (image.width - 1) / 1000, y * (image.height - 1) / 1000)
            for x, y in shape["points"]
        ]
        x, y = points[-1]
        a, b = points[0]
        for color, stroke in (("#07121e", width + 2), (COLORS[tool], width)):
            if tool == "box":
                draw.line(
                    [(a, b), (x, b), (x, y), (a, y), (a, b)],
                    color,
                    stroke,
                    joint="curve",
                )
            elif tool == "point":
                r = 4 * width
                draw.ellipse((x - r, y - r, x + r, y + r), outline=color, width=stroke)
                draw.ellipse(
                    (x - stroke, y - stroke, x + stroke, y + stroke), fill=color
                )
            elif tool == "arrow":
                angle = math.atan2(y - b, x - a)
                size = min(6 * width, math.hypot(x - a, y - b) * 0.55)
                draw.line(points, color, stroke)
                for t in (angle - 0.52, angle + 0.52):
                    draw.line(
                        [(x, y), (x - size * math.cos(t), y - size * math.sin(t))],
                        color,
                        stroke,
                    )
            else:
                draw.line(points, color, stroke, joint="curve")
                draw.ellipse(
                    (x - stroke / 2, y - stroke / 2, x + stroke / 2, y + stroke / 2),
                    fill=color,
                )
    out = io.BytesIO()
    image.save(out, "JPEG", quality=92)
    ends = {m["tool"]: m["points"][-1] for m in marks["shapes"]}
    return {
        "point": ends.get("point", ends.get("arrow")),
        "rays": frame.get("rays", {}).get(view),
        "image": base64.b64encode(out.getvalue()).decode("ascii"),
        "step": frame["step"],
        "view": view,
    }


def camera_map(camera):
    """Store the calibrated ray transform for this exact frame, including moving wrists."""
    h, w = camera.rgb.shape[:2]
    optical = np.linalg.solve(camera.K, np.diag([(w - 1) / 1000, (h - 1) / 1000, 1]))
    world = camera.T_world_optical[:3]
    return np.column_stack((world[:, :3] @ optical, world[:, 3])).tolist()


def project(rays, point, z):
    """Intersect the selected camera ray with a support plane, in metres."""
    transform = np.asarray(rays)
    origin = transform[:, 3]
    ray = transform[:, :3] @ np.r_[point, 1]
    if not np.isfinite(ray).all() or ray[2] >= -1e-6 or origin[2] <= z:
        raise ValueError("invalid_ray")
    return (origin + ray * ((z - origin[2]) / ray[2]))[:2]
