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

_SIM_CLOSED_LOOP_EXPORTS = frozenset(
    {
        "aggregate_closed_loop_records",
        "build_task_specs",
        "evaluate_sim_closed_loop",
        "run_agent_episode",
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
    "aggregate_closed_loop_records",
    "aggregate_sample_records",
    "build_openai_messages",
    "build_task_specs",
    "coerce_fineart_task",
    "encode_camera_frame_data_url",
    "evaluate_fineart_offline",
    "evaluate_sim_closed_loop",
    "load_task_manifest",
    "render_badcases_html",
    "run_agent_episode",
]


def __getattr__(name: str) -> Any:
    if name in _FINEART_OFFLINE_EXPORTS:
        from . import fineart_offline

        return getattr(fineart_offline, name)
    if name in _SIM_CLOSED_LOOP_EXPORTS:
        from . import sim_closed_loop

        return getattr(sim_closed_loop, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
