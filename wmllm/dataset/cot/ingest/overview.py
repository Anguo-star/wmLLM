"""Budgeted overview sheets. The native images used for drafting never change."""

from __future__ import annotations

import math

from ..core.codec import canonical_json
from ..core.contracts import require, thaw
from ..core.request_size import image_cost, text_cost
from .video_cache import prefetch
from .vision import full_panel

GRID_RULES = (
    " Overview sheets are chronological, read left-to-right then top-to-bottom. "
    "For each sheet, sheet_frames gives the absolute frame number of every tile in "
    "that order. Ignore empty tiles. Each tile contains the cameras in row-major "
    "order, two per row. A frame before lo is seam context only."
)


def overview_layout(packet, indices, read_views, context, schema, rules, target, level):
    """Budget both telemetry and images before decoding the rest of a window."""
    width, height = full_panel(read_views(indices[0]), packet.profile).size
    text = (
        text_cost(
            [{"content": rules}, {"content": canonical_json(thaw(context))}], schema
        )
        + 512
        + 8 * len(indices)
    )
    native = text + len(indices) * image_cost(width, height)
    if not level and native <= target and len(indices) <= 24:
        return None, native
    # Downsample the entire multi-view panel uniformly. Never drop a camera.
    scale = min(1.0, 640 / width, 360 / height) * (0.8**level)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    pages = []
    for j in range(0, len(indices), 9):
        group = indices[j : j + 9]
        cols, rows = min(3, len(group)), math.ceil(len(group) / 3)
        text += image_cost(cols * w, rows * h)
        pages.append(group)
    return (w, h, pages), text + 160


def overview_images(packet, indices, read_views, layout):
    prefetch(read_views, indices)
    if layout is None:
        for t in indices:
            yield "overview", t, full_panel(read_views(t), packet.profile)
        return
    from PIL import Image

    w, h, pages = layout
    for group in pages:
        sheet = Image.new(
            "RGB", (min(3, len(group)) * w, math.ceil(len(group) / 3) * h)
        )
        for i, t in enumerate(group):
            panel = full_panel(read_views(t), packet.profile)
            require(
                abs(panel.width * h - panel.height * w) <= panel.width + panel.height,
                "Inconsistent camera aspect ratio",
            )
            panel = panel.resize((w, h), Image.Resampling.LANCZOS)
            sheet.paste(panel, ((i % 3) * w, (i // 3) * h))
        yield "sheet", group[0], sheet
