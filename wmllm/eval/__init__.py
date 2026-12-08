"""Decoupled unified evaluation suite for wmLLM (offline action, state, VQA, sim)."""

from __future__ import annotations

from typing import Any

from .client import (
    MockPolicyClient,
    OpenAICompatiblePolicyClient,
    PolicyCallStats,
    PolicyClient,
    PolicyResponse,
    StaticWaitPolicyClient,
    build_openai_messages,
    encode_camera_frame_data_url,
)

_FINEART_OFFLINE_EXPORTS = frozenset(
    {
        "aggregate_sample_records",
        "evaluate_fineart_offline",
        "load_task_manifest",
        "render_badcases_html",
    }
)

__all__ = [
    "MockPolicyClient",
    "OpenAICompatiblePolicyClient",
    "PolicyCallStats",
    "PolicyClient",
    "PolicyResponse",
    "StaticWaitPolicyClient",
    "aggregate_sample_records",
    "build_openai_messages",
    "encode_camera_frame_data_url",
    "evaluate_fineart_offline",
    "load_task_manifest",
    "render_badcases_html",
]


def __getattr__(name: str) -> Any:
    if name in _FINEART_OFFLINE_EXPORTS:
        from . import fineart_offline

        return getattr(fineart_offline, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
