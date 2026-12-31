"""Keyless Antigravity (`agy`) invokers for Gemini (and AGY-hosted models).

Provides two explicit execution modes matching Codex's architecture:
1. `AgyAcpInvoker` (`mode="single_call"`): persistent sandboxed `agy acp` stdio JSON-RPC client
   with `clientCapabilities={}`, `mcpServers=[]`, `modeId="plan"`, exact interleaved multimodal
   (`image` + `text`) block ordering, `-32601` rejection + immediate failure on any server tool
   or permission activity, and local JSON Schema verification.
2. `AgyCliHarnessInvoker` (`mode="harness"`): bounded read-only `agy -p --mode plan --sandbox`
   subprocess operating strictly inside an isolated evidence directory.
"""

from __future__ import annotations

import base64
import contextlib
import json
import os
import selectors
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wmllm.agent.backends.invoke import (
    DEFAULT_BASE_INSTRUCTIONS,
    InvokeRequest,
    InvokeResult,
    RateGate,
    TokenUsage,
    _decode_data_url_bytes,
    _NullContext,
    _opt_int,
    _parse_structured,
    _redact_repr,
    _redact_text,
    _split_instructions_and_user_blocks,
    _usage_aliased_opt_int,
    _validate_request_messages_and_frames,
    encode_camera_frame_data_url,
    is_valid_single_call_usage,
)
from wmllm.agent.backends.model_spec import parse_model_spec

if TYPE_CHECKING:
    from typing import Self

_BENIGN_ACP_SESSION_UPDATES: frozenset[str] = frozenset(
    {
        "available_commands_update",
        "config_option_update",
        "current_mode_update",
        "session_info_update",
    }
)

_FORBIDDEN_ACP_TOOL_UPDATES: frozenset[str] = frozenset(
    {
        "permission_request",
        "plan",
        "terminal_output",
        "tool_call",
        "tool_call_update",
    }
)


def _extract_agy_usage(raw_usage: Any) -> TokenUsage:
    if raw_usage is None:
        return TokenUsage()
    if not isinstance(raw_usage, dict):
        return TokenUsage(invalid=True)
    inv_u = [False]
    in_tok = _usage_aliased_opt_int(
        raw_usage,
        ("inputTokens", "promptTokens", "input_tokens", "prompt_tokens"),
        invalid_box=inv_u,
        allow_null_single=False,
    )
    cached_tok = _usage_aliased_opt_int(
        raw_usage,
        (
            "cachedInputTokens",
            "cachedContentTokenCount",
            "cached_tokens",
            "cached_input_tokens",
        ),
        invalid_box=inv_u,
    )
    cache_write_tok = _usage_aliased_opt_int(
        raw_usage,
        ("cacheWriteInputTokens", "cache_write_input_tokens", "cache_write_tokens"),
        invalid_box=inv_u,
    )
    out_tok = _usage_aliased_opt_int(
        raw_usage,
        ("outputTokens", "candidatesTokens", "output_tokens", "completion_tokens"),
        invalid_box=inv_u,
        allow_null_single=False,
    )
    reason_tok = _usage_aliased_opt_int(
        raw_usage,
        (
            "reasoningOutputTokens",
            "thoughtTokens",
            "reasoning_tokens",
            "reasoning_output_tokens",
        ),
        invalid_box=inv_u,
    )
    tot_tok = _usage_aliased_opt_int(
        raw_usage,
        ("totalTokens", "total_tokens"),
        invalid_box=inv_u,
        allow_null_single=False,
    )
    if not inv_u[0] and tot_tok is None and in_tok is not None and out_tok is not None:
        tot_tok = in_tok + out_tok + (reason_tok or 0)
    res_u = TokenUsage(
        input_tokens=in_tok,
        cached_input_tokens=cached_tok,
        cache_write_input_tokens=cache_write_tok,
        output_tokens=out_tok,
        reasoning_output_tokens=reason_tok,
        total_tokens=tot_tok,
        invalid=inv_u[0],
    )
    if raw_usage and not res_u.invalid and not is_valid_single_call_usage(res_u)[0]:
        return TokenUsage(
            input_tokens=in_tok,
            cached_input_tokens=cached_tok,
            cache_write_input_tokens=cache_write_tok,
            output_tokens=out_tok,
            reasoning_output_tokens=reason_tok,
            total_tokens=tot_tok,
            invalid=True,
        )
    return res_u


def _split_data_url_mime_and_b64(data_url: str) -> tuple[str, str]:
    header, sep, b64 = data_url.partition(",")
    if not sep or not header.startswith("data:") or not b64:
        raise ValueError("Expected a valid base64 data URL")
    mime = header[5:].split(";", 1)[0].strip().lower()
    if not mime.startswith("image/"):
        raise ValueError(f"Unsupported image MIME type in data URL: {mime!r}")
    base64.b64decode(b64, validate=True)
    return mime, b64


class AgyAcpInvoker:
    """Keyless persistent single-call invoker using sandboxed `agy acp` over stdio JSON-RPC."""

    mode = "single_call"
    backend = "agy_acp"

    def __init__(
        self,
        *,
        default_model: str = "gemini-4-neon",
        default_effort: str | None = None,
        command: Sequence[str] = (
            "agy",
            "acp",
            "--sandbox",
            "--include-default-customizations=false",
        ),
        gate: RateGate | None = None,
    ) -> None:
        self.default_model = default_model
        self.default_effort = default_effort
        self._command = list(command)
        self.gate = gate
        self._io_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._pgid: int | None = None
        self._stdout_buf = bytearray()
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=40)
        self._stderr_stop: threading.Event | None = None
        self._stderr_thread: threading.Thread | None = None
        self._supports_images = False
        self._supports_session_close = False
        self._next_id = 1

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        with self._io_lock:
            self._close_locked()

    def _close_locked(self, *, force: bool = False) -> None:
        proc, self._proc = self._proc, None
        pgid, self._pgid = self._pgid, None
        tmpdir, self._tmpdir = self._tmpdir, None
        stderr_stop, self._stderr_stop = self._stderr_stop, None
        stderr_thread, self._stderr_thread = self._stderr_thread, None
        self._stdout_buf.clear()
        self._supports_images = False
        self._supports_session_close = False
        if stderr_stop is not None:
            stderr_stop.set()
        try:
            if proc is not None:
                if proc.stdin is not None:
                    with contextlib.suppress(OSError, ValueError):
                        proc.stdin.close()
                if not force and proc.poll() is None:
                    if pgid is not None:
                        with contextlib.suppress(
                            ProcessLookupError, PermissionError, OSError
                        ):
                            os.killpg(pgid, signal.SIGTERM)
                    with contextlib.suppress(OSError):
                        proc.terminate()
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        proc.wait(timeout=0.15)
                if pgid is not None:
                    with contextlib.suppress(
                        ProcessLookupError, PermissionError, OSError
                    ):
                        os.killpg(pgid, signal.SIGKILL)
                if proc.poll() is None:
                    with contextlib.suppress(OSError):
                        proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        proc.wait(timeout=0.15)
                if stderr_thread is not None and stderr_thread.is_alive():
                    stderr_thread.join(timeout=0.15)
                if proc.stdout is not None:
                    with contextlib.suppress(OSError, ValueError):
                        proc.stdout.close()
                if proc.stderr is not None:
                    with contextlib.suppress(OSError, ValueError):
                        proc.stderr.close()
            elif stderr_thread is not None and stderr_thread.is_alive():
                stderr_thread.join(timeout=0.15)
        finally:
            if tmpdir is not None:
                with contextlib.suppress(OSError):
                    tmpdir.cleanup()

    def _start_stderr_drain(
        self, stream: Any, stop_event: threading.Event
    ) -> threading.Thread:
        self._stderr_lines.clear()

        def _drain() -> None:
            buf = bytearray()
            with (
                contextlib.suppress(OSError, ValueError),
                selectors.DefaultSelector() as sel,
            ):
                fd = stream.fileno()
                os.set_blocking(fd, False)
                sel.register(fd, selectors.EVENT_READ)
                while not stop_event.is_set():
                    if not sel.select(timeout=0.05):
                        continue
                    chunk = os.read(fd, 8192)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    while True:
                        nl = buf.find(b"\n")
                        if nl < 0:
                            if len(buf) > 4096:
                                del buf[:-512]
                            break
                        raw_line = bytes(buf[:nl])
                        del buf[: nl + 1]
                        text = raw_line.decode("utf-8", errors="replace").strip()
                        if text:
                            self._stderr_lines.append(text[:240])
                if buf:
                    text = bytes(buf).decode("utf-8", errors="replace").strip()
                    if text:
                        self._stderr_lines.append(text[:240])

        t = threading.Thread(target=_drain, daemon=True)
        t.start()
        return t

    def _stderr_tail(self) -> str:
        return _redact_text(" | ".join(self._stderr_lines), limit=320)

    def _send_locked(self, payload: dict[str, Any], *, deadline: float) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        encoded = (
            json.dumps({"jsonrpc": "2.0", **payload}, ensure_ascii=False) + "\n"
        ).encode("utf-8")
        fd = self._proc.stdin.fileno()
        view = memoryview(encoded)
        offset = 0
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_WRITE)
            while offset < len(encoded):
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not sel.select(timeout=remaining):
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise TimeoutError(f"AGY ACP server timed out ({stderr_info})")
                try:
                    written = os.write(fd, view[offset:])
                except BlockingIOError:
                    continue
                except OSError as exc:
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise RuntimeError(
                        f"AGY ACP stdin write failed: {_redact_text(str(exc))} ({stderr_info})"
                    ) from None
                if written <= 0:
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise RuntimeError(
                        f"AGY ACP closed stdin unexpectedly ({stderr_info})"
                    )
                offset += written

    def _readline_raw_locked(self, deadline: float) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        fd = self._proc.stdout.fileno()
        with selectors.DefaultSelector() as sel:
            sel.register(fd, selectors.EVENT_READ)
            while True:
                nl = self._stdout_buf.find(b"\n")
                if nl >= 0:
                    raw_line = bytes(self._stdout_buf[:nl]).strip()
                    del self._stdout_buf[: nl + 1]
                    if not raw_line:
                        continue
                    try:
                        parsed = json.loads(raw_line.decode("utf-8"))
                    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                        self._close_locked(force=True)
                        raise RuntimeError(
                            f"AGY ACP emitted malformed JSON-RPC frame: {_redact_text(str(exc))}"
                        ) from None
                    if not isinstance(parsed, dict):
                        self._close_locked(force=True)
                        raise RuntimeError("AGY ACP frame must be a JSON object")
                    return parsed
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not sel.select(timeout=remaining):
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise TimeoutError(f"AGY ACP server timed out ({stderr_info})")
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                if not chunk:
                    rc = self._proc.poll()
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise RuntimeError(
                        f"AGY ACP server exited unexpectedly (rc={rc}, stderr={stderr_info})"
                    )
                self._stdout_buf.extend(chunk)

    def _rpc_locked(
        self,
        method: str,
        params: dict[str, Any],
        *,
        deadline: float,
        active_session_id: str | None = None,
        on_update: Any = None,
    ) -> dict[str, Any]:
        req_id = self._next_id
        self._next_id += 1
        self._send_locked(
            {"id": req_id, "method": method, "params": params}, deadline=deadline
        )
        while True:
            msg = self._readline_raw_locked(deadline)
            if "method" in msg and "id" in msg:
                with contextlib.suppress(OSError, TimeoutError):
                    self._send_locked(
                        {
                            "id": msg["id"],
                            "error": {
                                "code": -32601,
                                "message": "No tools permitted in single_call",
                            },
                        },
                        deadline=deadline,
                    )
                self._close_locked(force=True)
                raise RuntimeError(
                    f"Rejected unexpected AGY server RPC request during {method}: "
                    f"{_redact_text(str(msg['method']), limit=120)}"
                )
            if "method" in msg and "id" not in msg:
                if on_update is not None:
                    on_update(msg)
                elif msg.get("method") == "session/update":
                    p = msg.get("params")
                    u = p.get("update") if isinstance(p, dict) else None
                    u_kind = u.get("sessionUpdate") if isinstance(u, dict) else None
                    if (
                        active_session_id is not None
                        and isinstance(p, dict)
                        and p.get("sessionId") == active_session_id
                        and u_kind in _FORBIDDEN_ACP_TOOL_UPDATES
                    ):
                        self._close_locked(force=True)
                        raise RuntimeError(
                            f"Unexpected AGY tool/plan notification during {method}: {_redact_repr(u_kind)}"
                        )
                continue
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(
                        f"AGY ACP {method} failed: {_redact_text(json.dumps(msg['error'], ensure_ascii=False))}"
                    )
                result = msg.get("result")
                if result is None:
                    return {}
                if not isinstance(result, dict):
                    raise RuntimeError(f"AGY ACP {method} missing valid object result")
                return result
            raise RuntimeError(
                f"Unexpected JSON-RPC response id={_redact_repr(msg.get('id'))} while awaiting {method}"
            )

    def _ensure_started_locked(self, timeout_s: float) -> subprocess.Popen[bytes]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        self._close_locked()
        tmpdir = tempfile.TemporaryDirectory()
        self._tmpdir = tmpdir
        try:
            proc = subprocess.Popen(
                self._command,
                cwd=tmpdir.name,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=False,
                bufsize=0,
                start_new_session=True,
            )
            self._proc = proc
            self._pgid = proc.pid
            self._stdout_buf.clear()
            self._next_id = 1
            if proc.stdin is not None:
                os.set_blocking(proc.stdin.fileno(), False)
            if proc.stdout is not None:
                os.set_blocking(proc.stdout.fileno(), False)
            if proc.stderr is not None:
                stop_ev = threading.Event()
                self._stderr_stop = stop_ev
                self._stderr_thread = self._start_stderr_drain(proc.stderr, stop_ev)
            deadline = time.monotonic() + min(30.0, timeout_s)
            init_res = self._rpc_locked(
                "initialize",
                {"protocolVersion": 1, "clientCapabilities": {}},
                deadline=deadline,
            )
            agent_caps = (
                init_res.get("agentCapabilities")
                if isinstance(init_res.get("agentCapabilities"), dict)
                else {}
            )
            prompt_caps = (
                agent_caps.get("promptCapabilities")
                if isinstance(agent_caps.get("promptCapabilities"), dict)
                else {}
            )
            sess_caps = (
                agent_caps.get("sessionCapabilities")
                if isinstance(agent_caps.get("sessionCapabilities"), dict)
                else {}
            )
            self._supports_images = bool(prompt_caps.get("image"))
            self._supports_session_close = "close" in sess_caps
        except BaseException:
            self._close_locked(force=True)
            raise
        return proc

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        if (
            request.temperature is not None
            or request.max_tokens is not None
            or request.image_detail is not None
        ):
            raise ValueError(
                "AgyAcpInvoker does not accept custom temperature, max_tokens, or image_detail overrides; "
                "leave them as None to preserve exact cross-backend parameter semantics"
            )
        raw_model = request.model or self.default_model
        if not raw_model:
            raise ValueError("Model name is required for AgyAcpInvoker")
        raw_effort = (
            request.effort if request.effort is not None else self.default_effort
        )
        spec = parse_model_spec(raw_model, effort=raw_effort, provider="agy")
        wire_model_id = spec.agy_wire_model_id

        base_inst, dev_inst, user_inputs = _split_instructions_and_user_blocks(request)
        header_parts = [base_inst]
        if dev_inst:
            header_parts.append(dev_inst)
        if request.schema is not None:
            header_parts.append(
                "Return ONLY a single valid JSON value conforming strictly to this JSON Schema "
                "(no markdown code fences, no extra prose):\n"
                + json.dumps(request.schema, ensure_ascii=False)
            )
        instruction_header = "\n\n".join(p for p in header_parts if p).strip()

        prompt_parts: list[dict[str, str]] = []
        if instruction_header:
            prompt_parts.append({"type": "text", "text": instruction_header})
        has_images = False
        for block in user_inputs:
            if block["type"] == "text":
                prompt_parts.append({"type": "text", "text": block["text"]})
            else:
                has_images = True
                mime, b64 = _split_data_url_mime_and_b64(block["url"])
                prompt_parts.append({"type": "image", "mimeType": mime, "data": b64})

        ctx = self.gate if self.gate is not None else _NullContext()
        with ctx, self._io_lock:
            self._ensure_started_locked(request.timeout_s)
            assert self._tmpdir is not None
            t0 = time.perf_counter()
            deadline = time.monotonic() + request.timeout_s
            sid: str | None = None
            try:
                if has_images and not self._supports_images:
                    raise RuntimeError(
                        "AGY ACP server did not advertise promptCapabilities.image=True"
                    )
                sess_res = self._rpc_locked(
                    "session/new",
                    {"cwd": os.path.abspath(self._tmpdir.name), "mcpServers": []},
                    deadline=deadline,
                )
                raw_sid = sess_res.get("sessionId")
                if not isinstance(raw_sid, str) or not raw_sid:
                    raise RuntimeError("AGY ACP session/new returned empty sessionId")
                sid = raw_sid

                models_obj = (
                    sess_res.get("models")
                    if isinstance(sess_res.get("models"), dict)
                    else {}
                )
                avail_list = models_obj.get("availableModels")
                if isinstance(avail_list, list) and avail_list:
                    avail_ids = {
                        m["modelId"]
                        for m in avail_list
                        if isinstance(m, dict) and isinstance(m.get("modelId"), str)
                    }
                    if avail_ids and wire_model_id not in avail_ids:
                        raise ValueError(
                            f"AGY model {wire_model_id!r} is not available in current account; "
                            f"available: {sorted(avail_ids)}"
                        )

                modes_obj = (
                    sess_res.get("modes")
                    if isinstance(sess_res.get("modes"), dict)
                    else {}
                )
                avail_modes = {
                    m.get("id")
                    for m in (modes_obj.get("availableModes") or ())
                    if isinstance(m, dict)
                }
                if "plan" in avail_modes and modes_obj.get("currentModeId") != "plan":
                    self._rpc_locked(
                        "session/set_mode",
                        {"sessionId": sid, "modeId": "plan"},
                        deadline=deadline,
                        active_session_id=sid,
                    )

                if models_obj.get("currentModelId") != wire_model_id:
                    self._rpc_locked(
                        "session/set_model",
                        {"sessionId": sid, "modelId": wire_model_id},
                        deadline=deadline,
                        active_session_id=sid,
                    )

                text_chunks: list[str] = []
                reasoning_chunks: list[str] = []
                stream_usage: dict[str, Any] | None = None
                acp_usage_invalid = False

                def _handle_notification(msg: dict[str, Any]) -> None:
                    nonlocal stream_usage
                    method = msg.get("method")
                    if method != "session/update":
                        raise RuntimeError(
                            f"Unexpected AGY ACP notification method in single_call: {_redact_repr(method)}"
                        )
                    params = msg.get("params")
                    if not isinstance(params, dict):
                        raise RuntimeError(  # noqa: TRY004
                            "AGY session/update params must be an object"
                        )
                    notif_sid = params.get("sessionId")
                    if not isinstance(notif_sid, str) or not notif_sid:
                        raise RuntimeError(
                            "AGY session/update missing non-empty sessionId"
                        )
                    if notif_sid != sid:
                        return
                    update = params.get("update")
                    if not isinstance(update, dict):
                        raise RuntimeError("AGY session/update missing update object")  # noqa: TRY004
                    u_kind = update.get("sessionUpdate")
                    if u_kind == "agent_message_chunk":
                        content = update.get("content")
                        if not isinstance(content, dict) or not isinstance(
                            content.get("text"), str
                        ):
                            raise RuntimeError(
                                "AGY agent_message_chunk content.text must be a string"
                            )
                        text_chunks.append(content["text"])
                    elif u_kind in (
                        "agent_thought_chunk",
                        "thought_chunk",
                        "reasoning_chunk",
                    ):
                        content = update.get("content")
                        if isinstance(content, dict) and isinstance(
                            content.get("text"), str
                        ):
                            reasoning_chunks.append(content["text"])
                    elif u_kind in ("usage_update", "turn_usage"):
                        nonlocal acp_usage_invalid
                        if "usage" in update:
                            raw_su = update["usage"]
                            if isinstance(raw_su, dict):
                                if _extract_agy_usage(raw_su).invalid:
                                    acp_usage_invalid = True
                                elif not acp_usage_invalid:
                                    stream_usage = raw_su
                            else:
                                acp_usage_invalid = True
                    elif u_kind in _BENIGN_ACP_SESSION_UPDATES:
                        return
                    elif u_kind in _FORBIDDEN_ACP_TOOL_UPDATES or (
                        isinstance(u_kind, str) and "tool" in u_kind.lower()
                    ):
                        raise RuntimeError(
                            f"Unexpected tool/plan activity in AGY single_call: {_redact_repr(u_kind)}"
                        )
                    else:
                        raise RuntimeError(
                            f"Unexpected AGY sessionUpdate in single_call: {_redact_repr(u_kind)}"
                        )

                prompt_res = self._rpc_locked(
                    "session/prompt",
                    {"sessionId": sid, "prompt": prompt_parts},
                    deadline=deadline,
                    active_session_id=sid,
                    on_update=_handle_notification,
                )
                latency_s = time.perf_counter() - t0

                stop_reason = prompt_res.get("stopReason")
                if stop_reason != "end_turn":
                    raise RuntimeError(
                        f"AGY single_call ended with stopReason={_redact_repr(stop_reason)}"
                    )
                text = "".join(text_chunks)
                if not text.strip():
                    raise RuntimeError("AGY single_call completed without message text")

                raw_meta = prompt_res.get("_meta")
                if "_meta" in prompt_res and not isinstance(raw_meta, dict):
                    acp_usage_invalid = True
                meta_agy: dict[str, Any] | None = None
                if isinstance(raw_meta, dict):
                    raw_agy = raw_meta.get("antigravity")
                    if "antigravity" in raw_meta and not isinstance(raw_agy, dict):
                        acp_usage_invalid = True
                    elif isinstance(raw_agy, dict):
                        meta_agy = raw_agy
                        if "turnUsage" in meta_agy and not isinstance(
                            meta_agy["turnUsage"], dict
                        ):
                            acp_usage_invalid = True
                if "usage" in prompt_res and not isinstance(prompt_res["usage"], dict):
                    acp_usage_invalid = True

                for cand_acp_u in (
                    meta_agy.get("turnUsage") if isinstance(meta_agy, dict) else None,
                    prompt_res.get("usage"),
                    stream_usage,
                ):
                    if (
                        isinstance(cand_acp_u, dict)
                        and _extract_agy_usage(cand_acp_u).invalid
                    ):
                        acp_usage_invalid = True

                if acp_usage_invalid:
                    usage = TokenUsage(invalid=True)
                else:
                    raw_turn_usage = (
                        meta_agy["turnUsage"]
                        if isinstance(meta_agy, dict)
                        and isinstance(meta_agy.get("turnUsage"), dict)
                        and meta_agy["turnUsage"]
                        else prompt_res["usage"]
                        if isinstance(prompt_res.get("usage"), dict)
                        and prompt_res["usage"]
                        else stream_usage
                    )
                    usage = _extract_agy_usage(raw_turn_usage)

                if self._supports_session_close and sid is not None:
                    close_deadline = min(deadline, time.monotonic() + 2.0)
                    if close_deadline > time.monotonic():
                        with contextlib.suppress(RuntimeError, TimeoutError):
                            self._rpc_locked(
                                "session/close",
                                {"sessionId": sid},
                                deadline=close_deadline,
                                active_session_id=sid,
                            )
                data = _parse_structured(text, request.schema)
            except BaseException:
                self._close_locked(force=True)
                raise

        return InvokeResult(
            text=text,
            data=data,
            reasoning="".join(reasoning_chunks),
            usage=usage,
            latency_s=latency_s,
            attempts=1,
            backend=self.backend,
            mode=self.mode,
            request_id=sid,
        )


class AgyCliHarnessInvoker:
    """Bounded read-only `agy -p --mode plan --sandbox` autonomous exploration invoker."""

    mode = "harness"
    backend = "agy_cli_harness"

    def __init__(
        self,
        *,
        default_model: str = "gemini-4-neon",
        default_effort: str | None = None,
        command: str = "agy",
        workdir: str | Path | None = None,
        gate: RateGate | None = None,
    ) -> None:
        self.default_model = default_model
        self.default_effort = default_effort
        self._command = command
        self._workdir = Path(workdir).resolve() if workdir is not None else None
        self.gate = gate

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        if (
            request.temperature is not None
            or request.max_tokens is not None
            or request.image_detail is not None
        ):
            raise ValueError(
                "AgyCliHarnessInvoker does not support temperature, max_tokens, or image_detail overrides"
            )
        raw_model = request.model or self.default_model
        if not raw_model:
            raise ValueError("Model name is required for AgyCliHarnessInvoker")
        raw_effort = (
            request.effort if request.effort is not None else self.default_effort
        )
        spec = parse_model_spec(raw_model, effort=raw_effort, provider="agy")
        normalized = _validate_request_messages_and_frames(request)
        system_parts = [
            m["content"].strip()
            for m in normalized
            if m["role"] == "system" and m["content"].strip()
        ]
        dev_parts = [
            m["content"].strip()
            for m in normalized
            if m["role"] == "developer" and m["content"].strip()
        ]
        user_messages = [m for m in normalized if m["role"] == "user"]
        base_inst = (
            "\n\n".join(system_parts) if system_parts else DEFAULT_BASE_INSTRUCTIONS
        )
        dev_inst = "\n\n".join(dev_parts)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            frame_paths: list[Path] = []
            for idx, frame in enumerate(request.frames):
                data_url = encode_camera_frame_data_url(
                    frame,
                    max_image_edge=request.max_image_edge,
                    jpeg_quality=request.jpeg_quality,
                )
                ext, raw_bytes = _decode_data_url_bytes(data_url)
                img_path = tmp_path / f"frame_{idx:03d}.{ext}"
                img_path.write_bytes(raw_bytes)
                frame_paths.append(img_path)

            # Render exact frame file anchors so `agy -p --mode plan` can inspect attached frames read-only
            total_placeholders = sum(
                m["content"].count("<image>") for m in user_messages
            )
            rendered_turns: list[str] = []
            img_idx = 0
            for msg in user_messages:
                txt = msg["content"]
                if total_placeholders > 0:
                    chunks = txt.split("<image>")
                    out_parts = [chunks[0]]
                    for chunk in chunks[1:]:
                        fp = frame_paths[img_idx]
                        img_idx += 1
                        out_parts.append(f"[image #{img_idx}: {fp}]")
                        out_parts.append(chunk)
                    rendered_turns.append("".join(out_parts).strip())
                else:
                    rendered_turns.append(txt.strip())
            if total_placeholders == 0 and frame_paths:
                anchors = "\n".join(
                    f"[image #{i}: {fp}]" for i, fp in enumerate(frame_paths, start=1)
                )
                rendered_turns[-1] = f"{anchors}\n{rendered_turns[-1]}".strip()

            user_prompt = "\n\n---\n\n".join(t for t in rendered_turns if t)
            header = "\n\n".join(p for p in (base_inst, dev_inst) if p).strip()
            full_prompt = (
                f"{header}\n\n{user_prompt}".strip() if header else user_prompt
            )

            cmd = [
                self._command,
                "-p",
                "--mode",
                "plan",
                "--sandbox",
                "--no-server",
                "--disable-slash-commands",
                "--output-format",
                "json",
                "--model",
                spec.model,
            ]
            if spec.effort:
                cmd.extend(["--effort", spec.effort])
            if request.schema is not None:
                schema_path = tmp_path / "schema.json"
                schema_path.write_text(
                    json.dumps(request.schema, ensure_ascii=False), encoding="utf-8"
                )
                cmd.extend(["--json-schema", str(schema_path)])

            cwd = str(self._workdir) if self._workdir is not None else tmp
            if self._workdir is not None and frame_paths:
                cmd.extend(["--add-dir", str(tmp_path)])

            ctx = self.gate if self.gate is not None else _NullContext()
            with ctx:
                t0 = time.perf_counter()
                proc = subprocess.Popen(
                    cmd,
                    cwd=cwd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    stdout, stderr = proc.communicate(
                        input=full_prompt, timeout=request.timeout_s
                    )
                    returncode = proc.returncode
                except subprocess.TimeoutExpired as exc:
                    with contextlib.suppress(
                        ProcessLookupError, PermissionError, OSError
                    ):
                        os.killpg(proc.pid, signal.SIGKILL)
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        proc.communicate(timeout=2.0)
                    raise TimeoutError(
                        f"{self.backend} timed out after {request.timeout_s}s"
                    ) from exc
                latency_s = time.perf_counter() - t0

        if returncode != 0:
            detail = _redact_text(stderr or stdout, limit=400, from_end=True)
            raise RuntimeError(f"{self.backend} exited with {returncode}: {detail}")

        return _parse_agy_cli_json_output(
            stdout,
            backend=self.backend,
            schema=request.schema,
            latency_s=latency_s,
        )


def _parse_agy_cli_json_output(
    stdout: str,
    *,
    backend: str,
    schema: dict[str, Any] | None,
    latency_s: float,
) -> InvokeResult:
    cleaned = stdout.strip()
    if not cleaned:
        raise RuntimeError(f"{backend} returned empty stdout")

    text = cleaned
    reasoning = ""
    request_id: str | None = None
    attempts = 1
    tool_calls: list[dict[str, Any]] = []
    usage = TokenUsage()

    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict) and any(
            k in parsed
            for k in (
                "response",
                "result",
                "output",
                "conversation_id",
                "conversationId",
                "stats",
                "usage",
            )
        ):
            if parsed.get("error"):
                raise RuntimeError(
                    f"{backend} reported error: {_redact_repr(parsed['error'])}"
                )
            raw_resp = (
                parsed.get("response")
                if "response" in parsed
                else parsed.get("result")
                if "result" in parsed
                else parsed.get("output")
            )
            if isinstance(raw_resp, str):
                text = raw_resp
            elif raw_resp is not None:
                text = json.dumps(raw_resp, ensure_ascii=False)
            if isinstance(parsed.get("reasoning"), str):
                reasoning = parsed["reasoning"]
            req_id = (
                parsed.get("conversationId")
                or parsed.get("conversation_id")
                or parsed.get("sessionId")
            )
            if isinstance(req_id, str):
                request_id = req_id
            raw_tools = parsed.get("tool_calls") or parsed.get("toolCalls") or ()
            if isinstance(raw_tools, list):
                tool_calls = [t for t in raw_tools if isinstance(t, dict)]
            raw_turns = _opt_int(parsed.get("turns") or parsed.get("num_turns"))
            if raw_turns is not None and raw_turns >= 1:
                attempts = raw_turns
            has_bad_cli_u = (
                ("usage" in parsed and not isinstance(parsed["usage"], dict))
                or ("stats" in parsed and not isinstance(parsed["stats"], dict))
                or (
                    isinstance(parsed.get("usage"), dict)
                    and _extract_agy_usage(parsed["usage"]).invalid
                )
                or (
                    isinstance(parsed.get("stats"), dict)
                    and _extract_agy_usage(parsed["stats"]).invalid
                )
            )
            if has_bad_cli_u:
                usage = TokenUsage(invalid=True)
            else:
                raw_u = (
                    parsed["usage"]
                    if isinstance(parsed.get("usage"), dict) and parsed["usage"]
                    else parsed["stats"]
                    if isinstance(parsed.get("stats"), dict)
                    else parsed.get("usage")
                )
                usage = _extract_agy_usage(raw_u)

    data = _parse_structured(text, schema)
    return InvokeResult(
        text=text,
        data=data,
        reasoning=reasoning,
        usage=usage,
        latency_s=latency_s,
        attempts=attempts,
        backend=backend,
        mode="harness",
        request_id=request_id,
        tool_calls=tuple(tool_calls),
    )


GeminiAcpInvoker = AgyAcpInvoker
GeminiCliHarnessInvoker = AgyCliHarnessInvoker
