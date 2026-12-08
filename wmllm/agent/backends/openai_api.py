"""Framework-free OpenAI-compatible multimodal VLM inference backend.

Supports SGLang, vLLM, ms-swift deploy, and cloud/self-hosted multimodal APIs,
plus deterministic baseline and mock clients for pure-CPU tests.
"""

from __future__ import annotations

import base64
import http.client
import io
import json
import mimetypes
import socket
import threading
import time
import urllib.error
import urllib.request
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from wmllm.api.types import CameraFrame, ThinkMode

_RETRYABLE_HTTP_CODES = frozenset({408, 409, 429, 500, 502, 503, 504})


@dataclass(frozen=True)
class PolicyCallStats:
    """Per-turn inference telemetry."""

    latency_ms: float
    ttft_ms: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    retries: int = 0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "latency_ms": round(self.latency_ms, 2),
            "ttft_ms": None if self.ttft_ms is None else round(self.ttft_ms, 2),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "retries": self.retries,
            "error": self.error,
        }


@dataclass(frozen=True)
class PolicyResponse:
    """Normalized response returned by a PolicyClient."""

    text: str
    stats: PolicyCallStats
    raw: dict[str, Any] | None = None


class PolicyClient(Protocol):
    """Minimal synchronous text/multimodal generation interface."""

    model_name: str

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        frames: Sequence[CameraFrame] = (),
        turn_index: int = 1,
    ) -> PolicyResponse: ...

    def __call__(
        self,
        messages: list[dict[str, str]],
        frames: list[CameraFrame],
        turn_index: int,
    ) -> str: ...


class _BoundedDataUrlCache:
    """Thread-safe LRU cache for base64 image data URLs."""

    def __init__(self, max_entries: int = 256) -> None:
        self.max_entries = max(0, max_entries)
        self._lock = threading.Lock()
        self._items: OrderedDict[tuple[Any, ...], str] = OrderedDict()

    def get(self, key: tuple[Any, ...]) -> str | None:
        if self.max_entries == 0:
            return None
        with self._lock:
            val = self._items.get(key)
            if val is not None:
                self._items.move_to_end(key)
            return val

    def put(self, key: tuple[Any, ...], value: str) -> None:
        if self.max_entries == 0:
            return
        with self._lock:
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)


def _resize_image_bytes(raw_bytes: bytes, max_edge: int, jpeg_quality: int = 85) -> tuple[bytes, str]:
    from PIL import Image

    with Image.open(io.BytesIO(raw_bytes)) as img:
        width, height = img.size
        longest = max(width, height)
        if longest <= max_edge:
            return raw_bytes, ""
        scale = max_edge / float(longest)
        resized = img.convert("RGB").resize(
            (max(1, round(width * scale)), max(1, round(height * scale))),
            Image.Resampling.BILINEAR,
        )
        buf = io.BytesIO()
        resized.save(buf, format="JPEG", quality=jpeg_quality)
        return buf.getvalue(), "image/jpeg"


def encode_camera_frame_data_url(
    frame: CameraFrame,
    *,
    max_image_edge: int | None = None,
    jpeg_quality: int = 85,
    cache: _BoundedDataUrlCache | None = None,
) -> str:
    """Convert a CameraFrame (inline base64 or local path) into a data URL."""
    if frame.image_base64 is not None:
        b64 = frame.image_base64.strip()
        if b64.startswith("data:"):
            return b64
        if max_image_edge is not None:
            raw = base64.b64decode(b64)
            resized_bytes, new_mime = _resize_image_bytes(raw, max_image_edge, jpeg_quality)
            mime = new_mime or frame.mime_type or "image/jpeg"
            return f"data:{mime};base64,{base64.b64encode(resized_bytes).decode('ascii')}"
        mime = frame.mime_type or "image/jpeg"
        return f"data:{mime};base64,{b64}"

    if frame.path is None:
        raise ValueError(f"CameraFrame({frame.camera!r}) has neither image_base64 nor path")
    file_path = Path(frame.path)
    stat = file_path.stat()
    cache_key = (str(file_path.resolve()), stat.st_mtime_ns, max_image_edge, jpeg_quality)
    if cache is not None:
        cached = cache.get(cache_key)
        if cached is not None:
            return cached

    raw_bytes = file_path.read_bytes()
    guessed_mime, _ = mimetypes.guess_type(file_path.name)
    mime = guessed_mime or frame.mime_type or "image/jpeg"
    if max_image_edge is not None:
        raw_bytes, new_mime = _resize_image_bytes(raw_bytes, max_image_edge, jpeg_quality)
        if new_mime:
            mime = new_mime
    data_url = f"data:{mime};base64,{base64.b64encode(raw_bytes).decode('ascii')}"
    if cache is not None:
        cache.put(cache_key, data_url)
    return data_url


def build_openai_messages(
    messages: Sequence[dict[str, str]],
    frames: Sequence[CameraFrame] = (),
    *,
    max_image_edge: int | None = None,
    jpeg_quality: int = 85,
    cache: _BoundedDataUrlCache | None = None,
) -> list[dict[str, Any]]:
    """Expand `<image>` placeholders and CameraFrames into OpenAI multimodal messages."""
    if not frames:
        return [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]

    encoded_urls = [
        encode_camera_frame_data_url(
            frame, max_image_edge=max_image_edge, jpeg_quality=jpeg_quality, cache=cache
        )
        for frame in frames
    ]
    total_placeholders = sum(
        str(m["content"]).count("<image>") for m in messages if m.get("role") == "user"
    )

    if total_placeholders > 0:
        if total_placeholders != len(encoded_urls):
            raise ValueError(
                f"User messages contain {total_placeholders} '<image>' placeholders "
                f"but {len(encoded_urls)} CameraFrames were supplied"
            )
        url_iter = iter(encoded_urls)
        out: list[dict[str, Any]] = []
        for msg in messages:
            role = str(msg["role"])
            text = str(msg["content"])
            if role != "user" or "<image>" not in text:
                out.append({"role": role, "content": text})
                continue
            parts = text.split("<image>")
            blocks: list[dict[str, Any]] = []
            for idx, chunk in enumerate(parts):
                cleaned = chunk.strip("\n")
                if cleaned.strip():
                    blocks.append({"type": "text", "text": cleaned})
                if idx < len(parts) - 1:
                    blocks.append(
                        {"type": "image_url", "image_url": {"url": next(url_iter)}}
                    )
            out.append({"role": role, "content": blocks})
        return out

    last_user_idx = max(
        (idx for idx, m in enumerate(messages) if m.get("role") == "user"),
        default=-1,
    )
    if last_user_idx < 0:
        raise ValueError("Cannot attach CameraFrames when no user message is present")
    out = []
    for idx, msg in enumerate(messages):
        role = str(msg["role"])
        text = str(msg["content"])
        if idx != last_user_idx:
            out.append({"role": role, "content": text})
            continue
        blocks = [{"type": "image_url", "image_url": {"url": url}} for url in encoded_urls]
        if text.strip():
            blocks.append({"type": "text", "text": text})
        out.append({"role": role, "content": blocks})
    return out


class _ThreadLocalHistoryMixin:
    """Stores per-thread call telemetry so concurrent EpisodeRunner workers never collide."""

    def _init_history(self) -> None:
        self._tls = threading.local()

    def reset_thread_stats(self) -> None:
        self._tls.stats = []

    def _record_stats(self, stats: PolicyCallStats) -> None:
        history: list[PolicyCallStats] | None = getattr(self._tls, "stats", None)
        if history is None:
            history = []
            self._tls.stats = history
        history.append(stats)

    def pop_thread_stats(self) -> list[PolicyCallStats]:
        history: list[PolicyCallStats] = list(getattr(self._tls, "stats", ()))
        self._tls.stats = []
        return history

    def last_call_stats(self) -> PolicyCallStats | None:
        history: list[PolicyCallStats] = getattr(self._tls, "stats", ())
        return history[-1] if history else None


@dataclass
class OpenAICompatiblePolicyClient(_ThreadLocalHistoryMixin):
    """Framework-free client for SGLang / vLLM / OpenAI `/v1/chat/completions`."""

    base_url: str
    model_name: str
    api_key: str = "EMPTY"
    think_mode: ThinkMode = ThinkMode.FAST
    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 512
    timeout_s: float = 90.0
    max_retries: int = 2
    retry_backoff_s: float = 0.5
    stream: bool = True
    max_image_edge: int | None = None
    jpeg_quality: int = 85
    cache_size: int = 256
    send_chat_template_kwargs: bool = True
    extra_body: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._init_history()
        normalized = self.base_url.rstrip("/")
        if normalized.endswith("/chat/completions"):
            self._endpoint = normalized
        elif normalized.endswith("/v1"):
            self._endpoint = f"{normalized}/chat/completions"
        else:
            self._endpoint = f"{normalized}/v1/chat/completions"
        self._cache = _BoundedDataUrlCache(max_entries=self.cache_size)

    def _build_payload(
        self,
        openai_messages: list[dict[str, Any]],
        *,
        include_template_kwargs: bool,
        include_stream_options: bool,
        think_mode_override: ThinkMode | None = None,
        max_tokens_override: int | None = None,
    ) -> dict[str, Any]:
        active_think = think_mode_override or self.think_mode
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": openai_messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": max_tokens_override or self.max_tokens,
            "stream": self.stream,
        }
        if self.stream and include_stream_options:
            payload["stream_options"] = {"include_usage": True}
        if include_template_kwargs and self.send_chat_template_kwargs:
            payload["chat_template_kwargs"] = {
                "enable_thinking": active_think != ThinkMode.FAST
            }
        if self.extra_body:
            payload.update(self.extra_body)
        return payload

    def _assemble_text(
        self,
        content: str,
        reasoning: str,
        *,
        active_think: ThinkMode | None = None,
    ) -> str:
        mode = active_think or self.think_mode
        if mode == ThinkMode.SLOW_SHORT and reasoning.strip():
            if "<think>" not in content:
                return f"<think>{reasoning.strip()}</think>\n{content.lstrip()}"
        return content

    def _send_once(
        self,
        payload: dict[str, Any],
        *,
        active_think: ThinkMode | None = None,
    ) -> tuple[str, float, float | None, int | None, int | None, dict[str, Any] | None]:
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if self.stream else "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        req = urllib.request.Request(
            self._endpoint, data=body_bytes, headers=headers, method="POST"
        )
        t0 = time.perf_counter()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=self.timeout_s) as resp:
            if not self.stream:
                raw_json = json.loads(resp.read().decode("utf-8"))
                latency_ms = (time.perf_counter() - t0) * 1000.0
                choice = (raw_json.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                content = str(msg.get("content") or "")
                reasoning = str(
                    msg.get("reasoning_content") or msg.get("reasoning") or ""
                )
                usage = raw_json.get("usage") or {}
                return (
                    self._assemble_text(content, reasoning, active_think=active_think),
                    latency_ms,
                    None,
                    usage.get("prompt_tokens"),
                    usage.get("completion_tokens"),
                    raw_json,
                )

            ttft_ms: float | None = None
            content_parts: list[str] = []
            reasoning_parts: list[str] = []
            prompt_tokens: int | None = None
            completion_tokens: int | None = None

            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                event = json.loads(data_str)
                usage = event.get("usage")
                if isinstance(usage, dict):
                    if usage.get("prompt_tokens") is not None:
                        prompt_tokens = int(usage["prompt_tokens"])
                    if usage.get("completion_tokens") is not None:
                        completion_tokens = int(usage["completion_tokens"])
                choices = event.get("choices")
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                c_piece = delta.get("content")
                r_piece = delta.get("reasoning_content") or delta.get("reasoning")
                if (c_piece or r_piece) and ttft_ms is None:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                if r_piece:
                    reasoning_parts.append(str(r_piece))
                if c_piece:
                    content_parts.append(str(c_piece))

            latency_ms = (time.perf_counter() - t0) * 1000.0
            full_text = self._assemble_text(
                "".join(content_parts),
                "".join(reasoning_parts),
                active_think=active_think,
            )
            return full_text, latency_ms, ttft_ms, prompt_tokens, completion_tokens, None

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        frames: Sequence[CameraFrame] = (),
        turn_index: int = 1,
        *,
        think_mode_override: ThinkMode | None = None,
        max_tokens_override: int | None = None,
    ) -> PolicyResponse:
        del turn_index
        active_think = think_mode_override or self.think_mode
        openai_messages = build_openai_messages(
            messages,
            frames,
            max_image_edge=self.max_image_edge,
            jpeg_quality=self.jpeg_quality,
            cache=self._cache,
        )
        include_template_kwargs = True
        include_stream_options = True
        retries = 0
        t_start = time.perf_counter()

        while True:
            payload = self._build_payload(
                openai_messages,
                include_template_kwargs=include_template_kwargs,
                include_stream_options=include_stream_options,
                think_mode_override=active_think,
                max_tokens_override=max_tokens_override,
            )
            try:
                text, latency_ms, ttft_ms, p_tok, c_tok, raw = self._send_once(
                    payload, active_think=active_think
                )
                stats = PolicyCallStats(
                    latency_ms=latency_ms,
                    ttft_ms=ttft_ms,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    retries=retries,
                )
                self._record_stats(stats)
                return PolicyResponse(text=text, stats=stats, raw=raw)
            except urllib.error.HTTPError as exc:
                err_body = ""
                try:
                    err_body = exc.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                if exc.code == 400 and (
                    ("chat_template_kwargs" in err_body and include_template_kwargs)
                    or ("stream_options" in err_body and include_stream_options)
                ):
                    if "chat_template_kwargs" in err_body:
                        include_template_kwargs = False
                    if "stream_options" in err_body:
                        include_stream_options = False
                    continue
                if exc.code in _RETRYABLE_HTTP_CODES and retries < self.max_retries:
                    retries += 1
                    time.sleep(self.retry_backoff_s * (2 ** (retries - 1)))
                    continue
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                msg = f"HTTP {exc.code}: {err_body[:300] or exc.reason}"
                self._record_stats(
                    PolicyCallStats(latency_ms=elapsed_ms, retries=retries, error=msg)
                )
                raise RuntimeError(f"Policy HTTP request failed ({msg})") from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                http.client.HTTPException,
                ConnectionError,
            ) as exc:
                if retries < self.max_retries:
                    retries += 1
                    time.sleep(self.retry_backoff_s * (2 ** (retries - 1)))
                    continue
                elapsed_ms = (time.perf_counter() - t_start) * 1000.0
                msg = f"{type(exc).__name__}: {exc}"
                self._record_stats(
                    PolicyCallStats(latency_ms=elapsed_ms, retries=retries, error=msg)
                )
                raise RuntimeError(f"Policy transport error ({msg})") from exc

    def __call__(
        self,
        messages: list[dict[str, str]],
        frames: list[CameraFrame],
        turn_index: int,
    ) -> str:
        return self.generate(messages, frames, turn_index).text


class StaticWaitPolicyClient(_ThreadLocalHistoryMixin):
    """Zero-motion reference baseline returning a valid 1-step dual-arm `wait` action."""

    model_name = "baseline:all_wait"
    _WAIT_JSON = '{"progress":null,"steps":[{"left":["wait"],"right":["wait"]}]}'

    def __init__(self) -> None:
        self._init_history()

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        frames: Sequence[CameraFrame] = (),
        turn_index: int = 1,
    ) -> PolicyResponse:
        del messages, frames, turn_index
        stats = PolicyCallStats(latency_ms=0.0, ttft_ms=0.0, prompt_tokens=0, completion_tokens=0)
        self._record_stats(stats)
        return PolicyResponse(text=self._WAIT_JSON, stats=stats)

    def __call__(
        self,
        messages: list[dict[str, str]],
        frames: list[CameraFrame],
        turn_index: int,
    ) -> str:
        return self.generate(messages, frames, turn_index).text


class MockPolicyClient(_ThreadLocalHistoryMixin):
    """Deterministic scriptable policy client for pure-CPU unit tests."""

    def __init__(
        self,
        responses: Sequence[str | Exception] | Callable[[Sequence[dict[str, str]], Sequence[CameraFrame], int], str],
        *,
        model_name: str = "mock_policy",
        synthetic_latency_ms: float = 1.0,
        synthetic_ttft_ms: float = 0.4,
    ) -> None:
        self._init_history()
        self.model_name = model_name
        self.synthetic_latency_ms = synthetic_latency_ms
        self.synthetic_ttft_ms = synthetic_ttft_ms
        self._lock = threading.Lock()
        self._cursor = 0
        if callable(responses):
            self._fn: Callable[[Sequence[dict[str, str]], Sequence[CameraFrame], int], str] | None = responses
            self._items: list[str | Exception] = []
        else:
            self._fn = None
            self._items = list(responses)
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        frames: Sequence[CameraFrame] = (),
        turn_index: int = 1,
    ) -> PolicyResponse:
        with self._lock:
            self.calls.append(
                {
                    "messages": [dict(m) for m in messages],
                    "num_frames": len(frames),
                    "cameras": [f.camera for f in frames],
                    "turn_index": turn_index,
                }
            )
            if self._fn is not None:
                item: str | Exception = self._fn(messages, frames, turn_index)
            else:
                if not self._items:
                    raise RuntimeError("MockPolicyClient received no canned responses")
                idx = min(self._cursor, len(self._items) - 1)
                self._cursor += 1
                item = self._items[idx]

        if isinstance(item, Exception):
            stats = PolicyCallStats(
                latency_ms=self.synthetic_latency_ms,
                error=f"{type(item).__name__}: {item}",
            )
            self._record_stats(stats)
            raise item

        stats = PolicyCallStats(
            latency_ms=self.synthetic_latency_ms,
            ttft_ms=self.synthetic_ttft_ms,
            prompt_tokens=128,
            completion_tokens=max(1, len(item) // 4),
        )
        self._record_stats(stats)
        return PolicyResponse(text=str(item), stats=stats)

    def __call__(
        self,
        messages: list[dict[str, str]],
        frames: list[CameraFrame],
        turn_index: int,
    ) -> str:
        return self.generate(messages, frames, turn_index).text
