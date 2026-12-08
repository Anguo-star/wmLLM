"""Lightweight registry for pluggable interactive and offline environments."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from wmllm.api.types import EnvBackend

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


# Concise aliases matching wmllm.env naming.
register_env = register_env_backend
create_env = create_env_backend
list_envs = list_env_backends
