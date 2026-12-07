"""EnvBackend protocol and lightweight backend registry."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Protocol

from ..types import ActionBatch, Observation, StepOutcome, TaskSpec


class EnvBackend(Protocol):
    """Minimal contract every simulator or robot execution backend implements."""

    name: str

    def reset(self, task: TaskSpec) -> Observation: ...

    def step(self, action: ActionBatch) -> StepOutcome: ...

    def privileged_state(self) -> dict[str, Any]: ...

    def close(self) -> None: ...


EnvFactory = Callable[..., EnvBackend]
_REGISTRY: dict[str, EnvFactory] = {}


def register_env_backend(name: str, factory: EnvFactory) -> None:
    if not name or not isinstance(name, str):
        raise ValueError("EnvBackend name must be a nonempty string")
    _REGISTRY[name] = factory


def create_env_backend(name: str, **kwargs: Any) -> EnvBackend:
    if name not in _REGISTRY:
        available = ", ".join(sorted(_REGISTRY)) or "(none)"
        raise KeyError(f"Unknown env backend {name!r}. Available: {available}")
    return _REGISTRY[name](**kwargs)


def list_env_backends() -> tuple[str, ...]:
    return tuple(sorted(_REGISTRY))
