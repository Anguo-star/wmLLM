"""Recover complete single-call synthesis by replaying identical model requests only."""

from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
import threading
from pathlib import Path
from typing import Any

from wmllm.agent.backends import InvokeRequest, InvokeResult, TokenUsage
from wmllm.agent.backends.invoke import (
    DataValidationError,
    is_valid_single_call_usage,
    validate_stdlib_schema,
)

CHECKPOINT_FORMAT_VERSION = 2


def billable_token_counts(usage: TokenUsage, total: int) -> tuple[int, int]:
    """Split a validated total, charging unattributed tokens at the output rate."""
    inputs = usage.input_tokens
    if inputs is None:
        inputs = total - usage.output_tokens if usage.output_tokens is not None else 0
    return inputs, total - inputs


def compute_weighted_credits(usage: TokenUsage) -> float:
    """Compute Codex GPT-6.3-Astra weighted token credits `W = (I - C) + 0.05*C + 5*O`."""
    ok, total = is_valid_single_call_usage(usage)
    if not ok:
        return 0.0
    inputs, outputs = billable_token_counts(usage, total)
    cached = usage.cached_input_tokens or 0
    return round(inputs - cached + 0.05 * cached + 5 * outputs, 2)


class _RotatingInvoker:
    def __init__(self, inner, limit):
        if type(limit) is not int or limit < 1:
            raise ValueError("Rotation limit must be a positive integer")
        self.inner, self.limit = inner, limit
        self.usage_upper_bound = getattr(inner, "usage_upper_bound", None)
        self.mode, self.backend = inner.mode, inner.backend
        self.calls = 0
        self.lock = threading.Lock()

    def close(self):
        self.inner.close()

    def invoke(self, request):
        # Never close a transport while another turn is using it.
        with self.lock:
            if self.calls >= self.limit:
                self.close()
                self.calls = 0
            self.calls += 1
            return self.inner.invoke(request)


def rotating_invoker(inner, server_max_calls=6):
    """Keep a single counter per transport across planner, repair and review calls."""
    if type(server_max_calls) is not int or server_max_calls < 0:
        raise ValueError("server_max_calls must be a nonnegative integer")
    if not server_max_calls or getattr(inner, "backend", None) != "codex_app_server":
        return inner
    if isinstance(inner, (_RotatingInvoker, PlanCheckpoint)):
        return inner
    wrapper = getattr(inner, "_cot_rotation", None)
    if wrapper is None:
        wrapper = _RotatingInvoker(inner, server_max_calls)
        inner._cot_rotation = wrapper
    elif wrapper.limit != server_max_calls:
        raise ValueError("Inconsistent rotation limits for shared server")
    return wrapper


def _response_digest(body):
    content = {k: v for k, v in body.items() if k != "response_digest"}
    return hashlib.sha256(
        json.dumps(content, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate checkpoint JSON key")
    return obj


def _key(identity, request):
    # Include the actual image content, stage schema, causal history and model.
    data = dataclasses.asdict(request)
    data.pop("timeout_s")
    for frame in data["frames"]:
        if frame["path"] and not frame["image_base64"]:
            frame["content_digest"] = hashlib.sha256(
                Path(frame["path"]).read_bytes()
            ).hexdigest()
    raw = json.dumps(
        [identity, data], sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(raw.encode()).hexdigest()


class PlanCheckpoint:
    """Preserve structured answers without storing images, requests, keys or reasoning.

    A replay returns original usage so the batch reports logical token cost consistently,
    while marking `last_call_was_replay` and tracking live vs replayed vs failed call ledgers
    separately. Schema and usage integrity validation are never skipped on replay.
    """

    def __init__(
        self,
        inner,
        out: Path,
        previous: Path | None,
        identity: tuple,
        timeout: float | None,
        server_max_calls: int = 0,
    ):
        if type(server_max_calls) is not int or server_max_calls < 0:
            raise ValueError("server_max_calls must be a nonnegative integer")
        if inner.mode != "single_call":
            raise ValueError("Plan checkpoints require single_call")
        self.inner = (
            _RotatingInvoker(inner, server_max_calls)
            if server_max_calls and inner.backend == "codex_app_server"
            else inner
        )
        self.mode, self.backend = inner.mode, inner.backend
        self.out, self.previous = out / "responses", previous
        self.identity = (self.backend, *identity)
        self.timeout = timeout
        self.server_max_calls = server_max_calls
        self._stats_lock = threading.Lock()
        self.total_live_calls = 0
        self.replayed_calls = 0
        self.failed_live_calls = 0
        self.replayed_input_tokens = 0
        self.replayed_cached_input_tokens = 0
        self.replayed_output_tokens = 0
        self.replayed_total_tokens = 0
        self.replayed_weighted_credits = 0.0
        self.live_input_tokens = 0
        self.live_cached_input_tokens = 0
        self.live_output_tokens = 0
        self.live_total_tokens = 0
        self.live_weighted_credits = 0.0
        self._replay_tls = threading.local()

    @property
    def last_call_was_replay(self) -> bool:
        return bool(getattr(self._replay_tls, "was_replay", False))

    def ledger_snapshot(self) -> dict[str, Any]:
        with self._stats_lock:
            return {
                "live_calls": self.total_live_calls,
                "replayed_calls": self.replayed_calls,
                "failed_live_calls": self.failed_live_calls,
                "live_input_tokens": self.live_input_tokens,
                "live_cached_input_tokens": self.live_cached_input_tokens,
                "live_output_tokens": self.live_output_tokens,
                "live_total_tokens": self.live_total_tokens,
                "live_weighted_credits": round(self.live_weighted_credits, 2),
                "replayed_input_tokens": self.replayed_input_tokens,
                "replayed_cached_input_tokens": self.replayed_cached_input_tokens,
                "replayed_output_tokens": self.replayed_output_tokens,
                "replayed_total_tokens": self.replayed_total_tokens,
                "replayed_weighted_credits": round(self.replayed_weighted_credits, 2),
            }

    def close(self):
        closer = getattr(self.inner, "close", None)
        if closer is not None:
            closer()

    def request_digest(self, request: InvokeRequest) -> str:
        return _key(self.identity, request)

    def try_replay(self, request: InvokeRequest, *, persist: bool = True) -> InvokeResult | None:
        """Read before reserving live credits. A missing file never triggers a call here."""
        if self.previous is None:
            return None
        return self._invoke(request, replay_only=True, persist=persist)

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        return self._invoke(request, replay_only=False)

    def _invoke(self, request, *, replay_only, persist=True):
        self._replay_tls.was_replay = False
        digest = _key(self.identity, request)
        name = digest + ".json"
        source = self.previous / "responses" / name if self.previous else None
        replay = source is not None and source.is_file()
        if replay:
            try:
                saved = json.loads(
                    source.read_bytes(), object_pairs_hook=_unique_object
                )
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"Corrupted checkpoint JSON {source.name}") from exc
            if not isinstance(saved, dict):
                raise ValueError("Checkpoint must be a JSON object")
            # Historical responses have neither a version nor an integrity
            # digest. Never reinterpret an invalid versioned response as v1.
            legacy = "format_version" not in saved and "response_digest" not in saved
            if not legacy and (
                type(saved.get("format_version")) is not int
                or saved["format_version"] != CHECKPOINT_FORMAT_VERSION
                or "request_id" not in saved
            ):
                raise ValueError("Invalid checkpoint format or missing v2 metadata")
            attempts = saved.get("attempts", 1 if legacy else None)
            if (
                type(attempts) is not int
                or attempts < 1
                or type(saved.get("replayed")) is not bool
                or (
                    saved.get("request_id") is not None
                    and not isinstance(saved["request_id"], str)
                )
                or saved.get("request_digest") != digest
                or not isinstance(saved.get("data"), dict)
                or not isinstance(saved.get("usage"), dict)
            ):
                raise ValueError(
                    "Checkpoint does not match request or has invalid payload"
                )
            try:
                usage_obj = TokenUsage(**saved["usage"])
            except TypeError as exc:
                raise ValueError("Checkpoint usage fields incompatible") from exc
            ok_usage, resolved_tot = is_valid_single_call_usage(usage_obj)
            if not ok_usage or usage_obj.invalid is not False:
                raise ValueError("Checkpoint contains invalid or unmetered token usage")
            if request.schema is not None:
                try:
                    validate_stdlib_schema(
                        saved["data"], request.schema, root=request.schema
                    )
                except DataValidationError as exc:
                    raise ValueError(
                        f"Checkpoint payload failed request schema at {list(exc.path)}: {exc.detail}"
                    ) from exc
            if not legacy and saved.get("response_digest") != _response_digest(saved):
                raise ValueError("Checkpoint response integrity mismatch")
            result = InvokeResult(
                attempts=attempts,
                request_id=saved.get("request_id"),
                text=json.dumps(saved["data"], ensure_ascii=False),
                data=saved["data"],
                usage=usage_obj,
                mode=self.mode,
                backend=self.backend,
            )
            self._replay_tls.was_replay = True
            with self._stats_lock:
                self.replayed_calls += result.attempts
                self.replayed_input_tokens += int(usage_obj.input_tokens or 0)
                self.replayed_cached_input_tokens += int(
                    usage_obj.cached_input_tokens or 0
                )
                self.replayed_output_tokens += int(usage_obj.output_tokens or 0)
                self.replayed_total_tokens += int(resolved_tot)
                self.replayed_weighted_credits += compute_weighted_credits(usage_obj)
        else:
            if replay_only:
                return None
            if self.timeout is not None:
                request = dataclasses.replace(request, timeout_s=self.timeout)
            try:
                result = self.inner.invoke(request)
            except BaseException:
                with self._stats_lock:
                    self.failed_live_calls += 1
                raise
            ok_live, live_tot = is_valid_single_call_usage(result.usage)
            with self._stats_lock:
                self.total_live_calls += max(1, int(result.attempts or 1))
                if ok_live:
                    self.live_input_tokens += int(result.usage.input_tokens or 0)
                    self.live_cached_input_tokens += int(
                        result.usage.cached_input_tokens or 0
                    )
                    self.live_output_tokens += int(result.usage.output_tokens or 0)
                    self.live_total_tokens += int(live_tot)
                    self.live_weighted_credits += compute_weighted_credits(result.usage)
        if (
            persist and isinstance(result.data, dict)
            and is_valid_single_call_usage(result.usage)[0]
        ):
            body = {
                "format_version": CHECKPOINT_FORMAT_VERSION,
                "request_digest": digest,
                "replayed": replay,
                "attempts": result.attempts,
                "request_id": result.request_id,
                "data": result.data,
                "usage": dataclasses.asdict(result.usage),
            }
            body["response_digest"] = _response_digest(body)
            self.out.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(
                "w", dir=self.out, delete=False, encoding="utf-8"
            ) as stream:
                json.dump(body, stream, ensure_ascii=True, allow_nan=False)
            Path(stream.name).replace(self.out / name)
        return result
