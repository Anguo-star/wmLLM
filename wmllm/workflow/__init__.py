"""Framework-agnostic multi-turn closed-loop execution workflows."""

from .context import ContextBudget, ContextWindow
from .sink import TrajectorySink

__all__ = [
    "AsyncEpisodeDriver",
    "ContextBudget",
    "ContextWindow",
    "EpisodeRollout",
    "EpisodeRunner",
    "ModelTurn",
    "PolicyGenerateFn",
    "SyncPolicyFn",
    "TrajectorySink",
    "TurnTransition",
]


def __getattr__(name):
    # Native scene discovery does not need the training reward stack.
    if name in {"EpisodeRunner", "SyncPolicyFn"}:
        from . import runner

        return getattr(runner, name)
    if name in {
        "AsyncEpisodeDriver",
        "EpisodeRollout",
        "ModelTurn",
        "PolicyGenerateFn",
        "TurnTransition",
    }:
        from . import driver

        return getattr(driver, name)
    raise AttributeError(name)
