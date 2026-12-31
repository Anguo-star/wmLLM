"""Scheduling estimates, separate from provider billing and budget reservations."""

import math

from .codec import canonical_json

TARGET_TOKENS = 60_000
MAX_TOKENS = 80_000


class OversizedPlan(ValueError):
    """No model call has been made for this candidate window."""


def text_cost(messages, schema):
    # Include schema, camera labels, numeric telemetry and non-ASCII task text.
    n = sum(len(m["content"].encode("utf-8")) for m in messages)
    return 512 + math.ceil((n + len(canonical_json(schema).encode("utf-8"))) / 2.4)


def image_cost(width, height):
    # Conservative estimate from pilot panels. This is not a token count.
    return 96 + math.ceil((width or 1024) * (height or 768) / 768)


def estimate_input(request):
    return text_cost(request.messages, request.schema) + sum(
        image_cost(f.width, f.height) for f in request.frames
    )


def request_class(tokens):
    return "light" if tokens < 16_000 else "heavy" if tokens >= 48_000 else "normal"
