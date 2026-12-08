"""Decoupled unified evaluation suite for wmLLM (strictly objective physical & VQA benchmarks)."""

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
        "FineARTOfflineEvaluator",
        "OracleFineARTPolicyClient",
        "aggregate_sample_records",
        "coerce_fineart_task",
        "evaluate_fineart_offline",
        "load_task_manifest",
        "render_badcases_html",
    }
)

__all__ = [
    "FineARTOfflineEvaluator",
    "MockPolicyClient",
    "OpenAICompatiblePolicyClient",
    "OracleFineARTPolicyClient",
    "PolicyCallStats",
    "PolicyClient",
    "PolicyResponse",
    "StaticWaitPolicyClient",
    "aggregate_sample_records",
    "build_openai_messages",
    "coerce_fineart_task",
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
