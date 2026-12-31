"""Swappable inference & external VLA/WAM policy adapters."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .agy import (
    AgyAcpInvoker,
    AgyCliHarnessInvoker,
    GeminiAcpInvoker,
    GeminiCliHarnessInvoker,
)
from .invoke import (
    AutoEscalatingInvoker,
    CodexAppServerInvoker,
    CodexExecInvoker,
    HttpSingleCallInvoker,
    InvokeRequest,
    InvokeResult,
    ModelInvoker,
    RateGate,
    TokenUsage,
    create_invoker,
)
from .model_spec import VALID_EFFORTS, ModelSpec, normalize_effort, parse_model_spec
from .openai_api import (
    MockPolicyClient,
    OpenAICompatiblePolicyClient,
    PolicyCallStats,
    PolicyClient,
    PolicyResponse,
    StaticWaitPolicyClient,
    build_openai_messages,
    encode_camera_frame_data_url,
)

if TYPE_CHECKING:
    from .ws_policy import (
        WebsocketPolicyBackend,
        decode_frame_rgb,
        default_build_ws_query,
        parse_ws_action_response,
    )

_WS_EXPORTS: frozenset[str] = frozenset(
    {
        "WebsocketPolicyBackend",
        "decode_frame_rgb",
        "default_build_ws_query",
        "parse_ws_action_response",
    }
)


def __getattr__(name: str) -> Any:
    if name in _WS_EXPORTS:
        from . import ws_policy

        return getattr(ws_policy, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "VALID_EFFORTS",
    "AgyAcpInvoker",
    "AgyCliHarnessInvoker",
    "AutoEscalatingInvoker",
    "CodexAppServerInvoker",
    "CodexExecInvoker",
    "GeminiAcpInvoker",
    "GeminiCliHarnessInvoker",
    "HttpSingleCallInvoker",
    "InvokeRequest",
    "InvokeResult",
    "MockPolicyClient",
    "ModelInvoker",
    "ModelSpec",
    "OpenAICompatiblePolicyClient",
    "PolicyCallStats",
    "PolicyClient",
    "PolicyResponse",
    "RateGate",
    "StaticWaitPolicyClient",
    "TokenUsage",
    "WebsocketPolicyBackend",
    "build_openai_messages",
    "create_invoker",
    "decode_frame_rgb",
    "default_build_ws_query",
    "encode_camera_frame_data_url",
    "normalize_effort",
    "parse_model_spec",
    "parse_ws_action_response",
]
