"""Lightweight embodied agent orchestrator, swappable policy backends, and WS server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .agent import EmbodiedAgent, VlmWorldStatePredictor, parse_world_state_response
    from .backends import (
        MockPolicyClient,
        OpenAICompatiblePolicyClient,
        PolicyCallStats,
        PolicyClient,
        PolicyResponse,
        StaticWaitPolicyClient,
        WebsocketPolicyBackend,
    )
    from .registry import create_agent, list_agent_backends, register_agent
    from .serve import WebsocketAgentServer
    from .world_model import ShadowSimFutureSimulator, VlmFutureSimulator, WsWorldModelSimulator

__all__ = [
    "EmbodiedAgent",
    "MockPolicyClient",
    "OpenAICompatiblePolicyClient",
    "PolicyCallStats",
    "PolicyClient",
    "PolicyResponse",
    "ShadowSimFutureSimulator",
    "StaticWaitPolicyClient",
    "VlmFutureSimulator",
    "VlmWorldStatePredictor",
    "WebsocketAgentServer",
    "WebsocketPolicyBackend",
    "WsWorldModelSimulator",
    "create_agent",
    "list_agent_backends",
    "parse_world_state_response",
    "register_agent",
]


def __getattr__(name: str) -> Any:
    if name in {"EmbodiedAgent", "VlmWorldStatePredictor", "parse_world_state_response"}:
        from . import agent as _agent

        return getattr(_agent, name)
    if name in {
        "MockPolicyClient",
        "OpenAICompatiblePolicyClient",
        "PolicyCallStats",
        "PolicyClient",
        "PolicyResponse",
        "StaticWaitPolicyClient",
        "WebsocketPolicyBackend",
    }:
        from . import backends as _backends

        return getattr(_backends, name)
    if name in {"create_agent", "list_agent_backends", "register_agent"}:
        from . import registry as _registry

        return getattr(_registry, name)
    if name == "WebsocketAgentServer":
        from .serve import WebsocketAgentServer

        return WebsocketAgentServer
    if name in {"VlmFutureSimulator", "WsWorldModelSimulator", "ShadowSimFutureSimulator"}:
        from . import world_model as _wm

        return getattr(_wm, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
