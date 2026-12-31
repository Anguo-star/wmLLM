"""Subprocess JSON-RPC and WebSocket binary RPC bridges for isolated backends."""

from importlib import import_module

from .client import (
    RpcProtocolError,
    RpcTimeoutError,
    SubprocessRpcEnvBackend,
    deserialize_action,
    deserialize_observation,
    deserialize_step_outcome,
    serialize_action,
    serialize_observation,
    serialize_step_outcome,
)
from .server import StdioJsonRpcServer, isolate_stdout_for_rpc
from .ws import WebSocketClosed, WebSocketError, WsConnection, WsServer, ws_connect

__all__ = [
    "RpcProtocolError",
    "RpcTimeoutError",
    "StdioJsonRpcServer",
    "SubprocessRpcEnvBackend",
    "WebSocketClosed",
    "WebSocketError",
    "WsConnection",
    "WsServer",
    "deserialize_action",
    "deserialize_observation",
    "deserialize_step_outcome",
    "isolate_stdout_for_rpc",
    "msgpack_numpy",
    "serialize_action",
    "serialize_observation",
    "serialize_step_outcome",
    "ws_connect",
]


def __getattr__(name):
    # The JSON-only MuJoCo environment has no WebSocket codec dependencies.
    if name == "msgpack_numpy":
        return import_module(".msgpack_numpy", __name__)
    raise AttributeError(name)
