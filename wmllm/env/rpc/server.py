"""Pure-stdlib newline-delimited JSON-RPC server base for isolated simulator workers.

Automatically duplicates raw `stdout` fd for JSON-RPC frames and redirects fd 1 +
`sys.stdout` to `stderr`, preventing C++ physics/renderer logs or simulator `print()`
statements from ever corrupting the RPC stream.
"""

from __future__ import annotations

import io
import json
import os
import sys
import traceback
from collections.abc import Callable
from typing import Any, TextIO

from wmllm.api.types import EnvBackend, TaskSpec

from .client import deserialize_action, serialize_observation, serialize_step_outcome


def isolate_stdout_for_rpc() -> TextIO:
    """Duplicate fd 1 for exclusive RPC output and redirect fd 1 + sys.stdout to stderr."""
    rpc_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return io.TextIOWrapper(
        os.fdopen(rpc_fd, "wb", buffering=0),
        encoding="utf-8",
        line_buffering=True,
    )


class StdioJsonRpcServer:
    """Generic stdin/stdout JSON-RPC server wrapping any `EnvBackend`."""

    def __init__(
        self,
        backend_or_factory: EnvBackend | Callable[[], EnvBackend],
        *,
        in_stream: TextIO | None = None,
        out_stream: TextIO | None = None,
        redirect_stdout: bool = True,
    ) -> None:
        is_factory = isinstance(backend_or_factory, type) or (
            callable(backend_or_factory) and not hasattr(backend_or_factory, "reset")
        )
        self._factory = (
            backend_or_factory
            if is_factory
            else (lambda: backend_or_factory)  # type: ignore[return-value]
        )
        self._backend: EnvBackend | None = None
        self._in = in_stream or sys.stdin
        if out_stream is not None:
            self._out = out_stream
        elif redirect_stdout:
            self._out = isolate_stdout_for_rpc()
        else:
            self._out = sys.stdout

    def _get_backend(self) -> EnvBackend:
        if self._backend is None:
            self._backend = self._factory()
        return self._backend

    def _handle_method(self, method: str, params: dict[str, Any]) -> tuple[dict[str, Any], bool]:
        if method == "ping":
            return {"status": "ok"}, False

        if method == "close":
            if self._backend is not None:
                self._backend.close()
                self._backend = None
            return {"closed": True}, True

        backend = self._get_backend()
        if method == "reset":
            task = TaskSpec.from_dict(dict(params["task"]))
            obs = backend.reset(task)
            priv = backend.privileged_state()
            return {
                "observation": serialize_observation(obs),
                "privileged_state": priv,
            }, False

        if method == "step":
            raw_act = dict(params["action"])
            action = deserialize_action(raw_act)
            outcome = backend.step(action)
            priv = backend.privileged_state()
            return serialize_step_outcome(outcome, privileged_state=priv), False

        if method == "privileged_state":
            return {"privileged_state": backend.privileged_state()}, False

        # Optional custom extension methods (e.g., simulator state snapshot / restore)
        custom_fn = getattr(backend, f"rpc_{method}", None)
        if callable(custom_fn):
            return dict(custom_fn(**params) or {}), False

        raise ValueError(f"Unsupported RPC method: {method!r}")

    def serve_forever(self) -> None:
        try:
            for raw_line in self._in:
                line = raw_line.strip()
                if not line:
                    continue
                req_id: Any = None
                should_exit = False
                try:
                    req = json.loads(line)
                    req_id = req.get("id")
                    method = str(req["method"])
                    params = dict(req.get("params") or {})
                    result, should_exit = self._handle_method(method, params)
                    reply = {"id": req_id, "result": result, "error": None}
                except Exception as exc:
                    sys.stderr.write(traceback.format_exc() + "\n")
                    sys.stderr.flush()
                    reply = {
                        "id": req_id,
                        "result": None,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                self._out.write(json.dumps(reply, ensure_ascii=False) + "\n")
                self._out.flush()
                if should_exit:
                    break
        finally:
            if self._backend is not None:
                try:
                    self._backend.close()
                except Exception:
                    pass
                self._backend = None
