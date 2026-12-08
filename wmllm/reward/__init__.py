"""Verification and RL reward shaping primitives."""

from .reward import RewardComposer, RewardConfig, is_group_informative
from .verifier import (
    OfflineFineARTVerifier,
    StageSpec,
    StagedProgressVerifier,
    TerminalBinaryVerifier,
    Verifier,
    create_verifier,
    default_pick_place_stages,
)

__all__ = [
    "OfflineFineARTVerifier",
    "RewardComposer",
    "RewardConfig",
    "StageSpec",
    "StagedProgressVerifier",
    "TerminalBinaryVerifier",
    "Verifier",
    "create_verifier",
    "default_pick_place_stages",
    "is_group_informative",
]
