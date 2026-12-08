"""Privileged verification and RL reward composition rules."""

from __future__ import annotations

from .fineart import (
    FineARTRLRewardScorer,
    coerce_fineart_task,
    score_fineart_group,
    score_fineart_response,
)
from .reward import RewardComposer, RewardConfig, is_group_informative
from .verifier import (
    OfflineFineARTVerifier,
    StagedProgressVerifier,
    StageSpec,
    TerminalBinaryVerifier,
    Verifier,
    create_verifier,
    default_pick_place_stages,
)

__all__ = [
    "FineARTRLRewardScorer",
    "OfflineFineARTVerifier",
    "RewardComposer",
    "RewardConfig",
    "StageSpec",
    "StagedProgressVerifier",
    "TerminalBinaryVerifier",
    "Verifier",
    "coerce_fineart_task",
    "create_verifier",
    "default_pick_place_stages",
    "is_group_informative",
    "score_fineart_group",
    "score_fineart_response",
]
