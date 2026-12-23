"""Public wire format. Only numeric proprioception and named RGB inputs cross it."""

import math
import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Budget:
    calls: int
    steps: int
    simulated_steps: int = 64
    chunk: int = 8


@dataclass
class Usage:
    calls: int = 0
    steps: int = 0
    simulated_steps: int = 0
    invalid: int = 0


def vector(value, size=None):
    if not isinstance(value, (list, tuple)) or (size is not None and len(value) != size):
        raise ValueError("invalid vector length")
    if not all(type(v) in (int, float) and math.isfinite(v) for v in value):
        raise ValueError("non-numeric vector")
    return list(value)


def public_observation(raw, cameras):
    images = raw.get("images", {})
    return {
        "images": {
            name: images[name]
            for name in cameras
            if name in images
            and isinstance(images[name], str)
            and re.fullmatch(r"data:image/(?:png|jpeg);base64,[a-zA-Z0-9+/]+=*", images[name])
        },
        "proprio": vector(raw.get("proprio", [])),
    }
