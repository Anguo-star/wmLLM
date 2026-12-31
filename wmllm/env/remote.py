"""Remote WebSocket + msgpack_numpy environment client & server (`remote` backend).

Connects `wmLLM` over LAN / container boundaries to:
  - Real-robot edge controllers (FineART Trossen ROS2, HuggingFace LeRobot, Dora-rs)
  - Remote GPU physics simulator nodes (RoboTwin / Isaac / ManiSkill)
without requiring ROS, hardware drivers, or rendering libraries on the agent/RL host.
"""

from __future__ import annotations

import threading
import traceback
from collections.abc import Callable, Mapping
from typing import Any

from wmllm.api.types import ActionBatch, ActionChunk, EnvBackend, Observation, StepOutcome, TaskSpec

from .registry import register_env_backend
from .rpc.client import (
    deserialize_action,
    deserialize_observation,
    deserialize_step_outcome,
    serialize_action,
    serialize_observation,
    serialize_step_outcome,
)
from .rpc.ws import WebSocketClosed, WsConnection, WsServer, ws_connect


class WebsocketEnvServer:
    """Exposes any local or edge-hardware `EnvBackend` over WebSocket + msgpack_numpy."""

    def __init__(
        self,
        backend_or_factory: EnvBackend | Callable[[], EnvBackend],
        *,
        host: str = "0.0.0.0",
        port: int = 10096,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        is_factory = isinstance(backend_or_factory, type) or (
            callable(backend_or_factory) and not hasattr(backend_or_factory, "reset")
        )
        self._factory = (
            backend_or_factory
            if is_factory
            else (lambda: backend_or_factory)  # type: ignore[return-value]
        )
        self._shared_backend: EnvBackend | None = (
            None
            if is_factory
            else backend_or_factory  # type: ignore[assignment]
        )
        self.metadata: dict[str, Any] = {
            "server_type": "wmllm_env_websocket",
            "env_name": getattr(self._shared_backend, "name", "remote_env"),
        }
        if metadata:
            self.metadata.update(metadata)
        self._ws = WsServer(self._handle_conn, host=host, port=port)

    @property
    def port(self) -> int:
        return self._ws.port

    @property
    def uri(self) -> str:
        return self._ws.uri

    def _handle_conn(self, conn: WsConnection) -> None:
        from .rpc import msgpack_numpy

        packer = msgpack_numpy.Packer()
        conn.send(packer.pack(self.metadata))
        backend = self._shared_backend if self._shared_backend is not None else self._factory()
        owns_backend = self._shared_backend is None

        try:
            while True:
                try:
                    raw = conn.recv()
                except WebSocketClosed:
                    break
                if isinstance(raw, str):
                    continue
                req = msgpack_numpy.unpackb(raw)
                if not isinstance(req, Mapping):
                    conn.send(packer.pack({"ok": False, "error": "Request must be a dict"}))
                    continue

                method = str(req.get("method", ""))
                params = req.get("params") if isinstance(req.get("params"), Mapping) else {}
                try:
                    if method == "ping":
                        res: dict[str, Any] = {"status": "ok"}
                    elif method == "reset":
                        task = TaskSpec.from_dict(dict(params["task"]))
                        obs = backend.reset(task)
                        res = {
                            "observation": serialize_observation(obs),
                            "privileged_state": backend.privileged_state(),
                        }
                    elif method == "step":
                        act = deserialize_action(dict(params["action"]))
                        outcome = backend.step(act)
                        res = serialize_step_outcome(
                            outcome, privileged_state=backend.privileged_state()
                        )
                    elif method == "privileged_state":
                        res = {"privileged_state": backend.privileged_state()}
                    elif method == "snapshot":
                        snap_fn = getattr(backend, "snapshot", None) or getattr(backend, "rpc_snapshot", None)
                        if not callable(snap_fn):
                            raise NotImplementedError(f"Backend {backend.name!r} does not support snapshot")
                        out_snap = snap_fn()
                        res = out_snap if isinstance(out_snap, dict) else {"snapshot_id": out_snap}
                    elif method == "restore":
                        rest_fn = getattr(backend, "restore", None) or getattr(backend, "rpc_restore", None)
                        if not callable(rest_fn):
                            raise NotImplementedError(f"Backend {backend.name!r} does not support restore")
                        rest_fn(params["snapshot_id"])
                        res = {"restored": True}
                    elif method == "close":
                        if owns_backend:
                            backend.close()
                        conn.send(packer.pack({"ok": True, "result": {"closed": True}}))
                        break
                    else:
                        raise ValueError(f"Unknown env RPC method: {method!r}")
                    conn.send(packer.pack({"ok": True, "result": res}))
                except Exception as exc:
                    conn.send(
                        packer.pack(
                            {
                                "ok": False,
                                "error": f"{type(exc).__name__}: {exc}",
                                "traceback": traceback.format_exc(),
                            }
                        )
                    )
        finally:
            if owns_backend:
                try:
                    backend.close()
                except Exception:
                    pass

    def serve_forever(self) -> None:
        self._ws.serve_forever()

    def start_background(self) -> str:
        return self._ws.start_background()

    def shutdown(self) -> None:
        self._ws.shutdown()


class RemoteWebsocketEnvBackend:
    """`EnvBackend` client driving a remote simulator or real-robot edge `WebsocketEnvServer`."""

    name = "remote"

    def __init__(
        self,
        uri: str = "ws://127.0.0.1:10096",
        *,
        api_key: str | None = None,
        connect_timeout_s: float = 30.0,
        recv_timeout_s: float = 180.0,
    ) -> None:
        self.uri = uri if "://" in uri else f"ws://{uri}"
        self.api_key = api_key
        self.connect_timeout_s = connect_timeout_s
        self.recv_timeout_s = recv_timeout_s
        from .rpc import msgpack_numpy

        self._packer = msgpack_numpy.Packer()
        self._unpack = msgpack_numpy.unpackb
        self._conn: WsConnection | None = None
        self._io_lock = threading.Lock()
        self.server_metadata: dict[str, Any] = {}
        self._last_privileged: dict[str, Any] = {}

    def _ensure_conn(self) -> WsConnection:
        if self._conn is None:
            headers = {"Authorization": f"Api-Key {self.api_key}"} if self.api_key else None
            conn = ws_connect(
                self.uri,
                headers=headers,
                open_timeout=self.connect_timeout_s,
                recv_timeout=self.recv_timeout_s,
            )
            first = conn.recv()
            if isinstance(first, bytes):
                meta = self._unpack(first)
                if isinstance(meta, Mapping):
                    self.server_metadata = dict(meta)
            self._conn = conn
        return self._conn

    def _call(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        with self._io_lock:
            conn = self._ensure_conn()
            conn.send(self._packer.pack({"method": method, "params": params}))
            raw = conn.recv()
        if isinstance(raw, str):
            raise RuntimeError(f"Remote env server fatal error:\n{raw}")
        reply = self._unpack(raw)
        if not isinstance(reply, Mapping) or not reply.get("ok", False):
            err = reply.get("error", "Unknown error") if isinstance(reply, Mapping) else str(reply)
            raise RuntimeError(f"Remote env error in {method!r}: {err}")
        return dict(reply.get("result") or {})

    def reset(self, task: TaskSpec) -> Observation:
        res = self._call("reset", {"task": task.to_dict()})
        self._last_privileged = dict(res.get("privileged_state") or {})
        return deserialize_observation(res["observation"])

    def step(self, action: ActionBatch | ActionChunk) -> StepOutcome:
        default_steps = action.horizon if isinstance(action, ActionChunk) else len(action.steps)
        res = self._call("step", {"action": serialize_action(action)})
        self._last_privileged = dict(res.get("privileged_state") or {})
        return deserialize_step_outcome(res, default_steps=default_steps)

    def privileged_state(self) -> dict[str, Any]:
        return dict(self._last_privileged)

    def snapshot(self) -> Any:
        res = self._call("snapshot", {})
        return res["snapshot_id"]

    def restore(self, snapshot_id: Any) -> None:
        self._call("restore", {"snapshot_id": snapshot_id})

    def close(self) -> None:
        with self._io_lock:
            if self._conn is not None:
                try:
                    self._conn.send(self._packer.pack({"method": "close", "params": {}}))
                    _ = self._conn.recv()
                except Exception:
                    pass
                try:
                    self._conn.close()
                finally:
                    self._conn = None


register_env_backend("remote", RemoteWebsocketEnvBackend)
