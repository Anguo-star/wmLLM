"""Framework-agnostic closed-loop environment runtime for wmLLM.

Zero imports from PyTorch or any training backend (ms-swift, AReaL, verl).
Shared identically by SFT closed-loop evaluation, online RL rollouts, and
multi-turn trajectory collection.
"""

from .context import ContextBudget, ContextWindow
from .driver import (
    AsyncEpisodeDriver,
    EpisodeRollout,
    ModelTurn,
    PolicyGenerateFn,
    TurnTransition,
)
from .protocol import ActionProtocol, FineARTEeDeltaProtocol, ParseError
from .reward import RewardComposer, RewardConfig, is_group_informative
from .runner import EpisodeRunner
from .sink import TrajectorySink
from .types import (
    ActionBatch,
    ArmState,
    CameraFrame,
    EpisodeRecord,
    Observation,
    ParsedCommand,
    StepOutcome,
    TaskSpec,
    ThinkMode,
    TurnRecord,
    VerifyResult,
)
from .verifier import (
    StageSpec,
    StagedProgressVerifier,
    TerminalBinaryVerifier,
    Verifier,
    create_verifier,
)

__all__ = [
    "ActionBatch",
    "ActionProtocol",
    "ArmState",
    "AsyncEpisodeDriver",
    "CameraFrame",
    "ContextBudget",
    "ContextWindow",
    "EpisodeRecord",
    "EpisodeRollout",
    "EpisodeRunner",
    "FineARTEeDeltaProtocol",
    "ModelTurn",
    "Observation",
    "ParseError",
    "ParsedCommand",
    "PolicyGenerateFn",
    "RewardComposer",
    "RewardConfig",
    "StageSpec",
    "StagedProgressVerifier",
    "StepOutcome",
    "TaskSpec",
    "TerminalBinaryVerifier",
    "ThinkMode",
    "TrajectorySink",
    "TurnRecord",
    "TurnTransition",
    "Verifier",
    "VerifyResult",
    "create_verifier",
    "is_group_informative",
]
