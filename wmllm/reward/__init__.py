"""Privileged verification and RL reward composition rules."""

from __future__ import annotations

from .causal_trace import (
    compute_causal_scores,
    compute_response_scores,
    match_object_anchor,
    match_world_states,
    score_causal_trace,
    score_causal_trace_group,
)
from .fineart import (
    FineARTRLRewardScorer,
    coerce_fineart_task,
    score_fineart_group,
    score_fineart_response,
)
from .reward import RewardComposer, RewardConfig, is_group_informative
from .verifier import (
    BimanualCausalTraceVerifier,
    OfflineFineARTVerifier,
    StagedProgressVerifier,
    StageSpec,
    TerminalBinaryVerifier,
    Verifier,
    create_verifier,
    default_pick_place_stages,
)

__all__ = [
    "BimanualCausalTraceVerifier",
    "FineARTRLRewardScorer",
    "OfflineFineARTVerifier",
    "RewardComposer",
    "RewardConfig",
    "StageSpec",
    "StagedProgressVerifier",
    "TerminalBinaryVerifier",
    "Verifier",
    "coerce_fineart_task",
    "compute_causal_scores",
    "compute_response_scores",
    "create_verifier",
    "default_pick_place_stages",
    "is_group_informative",
    "match_object_anchor",
    "match_world_states",
    "score_causal_trace",
    "score_causal_trace_group",
    "score_fineart_group",
    "score_fineart_response",
]
