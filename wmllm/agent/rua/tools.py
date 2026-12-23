"""Tool contracts and a parser with no access to the execution environment."""

from .contracts import vector

CLEAN = ("capture_scene", "move", "hold", "finish")
SIM = ("observe", "estimate_scene", "simulate", "execute_chunk", "compare")


def tools_for(mode, profile="default"):
    if mode == "rua-clean" and profile == "default":
        return CLEAN
    if mode == "rua-sim" and profile in ("default", "no-simulate"):
        return tuple(t for t in SIM if t != "simulate" or profile == "default")
    raise ValueError("unsupported RUA mode or tool profile")


def parse(call, tools, size, chunk, hold):
    if "execute_chunk" in tools and call == {"submit": True} and call["submit"] is True:
        return "submit", []
    if not isinstance(call, dict) or call.get("tool") not in tools:
        raise ValueError("unknown tool")
    name = call["tool"]
    keys = {"tool"}
    actions = []
    if name in ("simulate", "execute_chunk"):
        keys.add("actions")
        values = call.get("actions")
        if not isinstance(values, list) or not 1 <= len(values) <= chunk:
            raise ValueError("invalid action chunk")
        actions = [vector(v, size) for v in values]
    elif name == "move":
        keys.add("action")
        actions = [vector(call.get("action"), size)]
    elif name == "hold":
        actions = [vector(hold, size)]
    if keys != set(call):
        raise ValueError("unexpected arguments")
    return name, actions


def _thumbnail(url):
    """Small public RGB projection for appearance and motion estimates."""
    import base64
    import io

    import numpy as np
    from PIL import Image

    try:
        with Image.open(io.BytesIO(base64.b64decode(url.split(",", 1)[1], validate=True))) as image:
            return np.asarray(image.convert("RGB").resize((32, 32)), dtype=float) / 255
    except (OSError, ValueError):
        return None


def estimate_scene(obs):
    """A visual contrast centroid, not an object label or privileged pose."""
    import numpy as np

    views = {}
    for name, url in obs["images"].items():
        image = _thumbnail(url)
        if image is None:
            continue
        contrast = np.linalg.norm(image - np.median(image, axis=(0, 1)), axis=-1)
        if contrast.sum() > 0:
            y, x = np.indices(contrast.shape)
            views[name] = [
                round(float(np.average(axis + 0.5, weights=contrast) / 32), 3) for axis in (x, y)
            ]
    return {"contrast_centroid_xy_01": views, "proprio": obs["proprio"]}


def compare(before, after):
    import numpy as np

    changes = {}
    for name in before["images"].keys() & after["images"].keys():
        a, b = (_thumbnail(row["images"][name]) for row in (before, after))
        if a is not None and b is not None:
            changes[name] = round(float(np.abs(a - b).mean()), 4)
    return {
        "mean_absolute_rgb_delta": changes,
        "proprio_delta": [x - y for x, y in zip(after["proprio"], before["proprio"])],
        "before": before,
    }
