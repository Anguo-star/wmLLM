"""Decoupled unified evaluation suite for wmLLM (strictly objective physical & VQA benchmarks)."""

from __future__ import annotations

from typing import Any

_CLIENT_EXPORTS = {
    "MockPolicyClient",
    "OpenAICompatiblePolicyClient",
    "PolicyCallStats",
    "PolicyClient",
    "PolicyResponse",
    "StaticWaitPolicyClient",
    "build_openai_messages",
    "encode_camera_frame_data_url",
}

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

_STATE_PREDICT_EXPORTS = frozenset(
    {
        "evaluate_bimanual_causal_benchmark",
        "evaluate_world_state_tasks",
    }
)

_VQA_GUARD_EXPORTS = frozenset(
    {
        "evaluate_vqa_guard",
        "score_vqa_answer",
    }
)

_COMPARE_EXPORTS = frozenset(
    {
        "compare_checkpoints",
        "render_comparison_html",
        "render_comparison_markdown",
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
    "compare_checkpoints",
    "encode_camera_frame_data_url",
    "evaluate_bimanual_causal_benchmark",
    "evaluate_fineart_offline",
    "evaluate_sim_closed_loop",
    "evaluate_vqa_guard",
    "evaluate_world_state_tasks",
    "load_task_manifest",
    "render_badcases_html",
    "render_comparison_html",
    "render_comparison_markdown",
    "run_agent_episode",
    "score_vqa_answer",
]


def __getattr__(name: str) -> Any:
    if name in _CLIENT_EXPORTS:
        from . import client

        return getattr(client, name)
    if name in _FINEART_OFFLINE_EXPORTS:
        from . import fineart_offline

        return getattr(fineart_offline, name)
    if name in _SIM_CLOSED_LOOP_EXPORTS:
        from . import sim_closed_loop

        return getattr(sim_closed_loop, name)
    if name in _STATE_PREDICT_EXPORTS:
        from . import state_predict

        return getattr(state_predict, name)
    if name in _VQA_GUARD_EXPORTS:
        from . import vqa_guard

        return getattr(vqa_guard, name)
    if name in _COMPARE_EXPORTS:
        from . import compare

        return getattr(compare, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
