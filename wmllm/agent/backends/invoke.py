"""Unified model invocation layer separating Single-Call from Autonomous Harness execution.

Design guarantees:
1. `mode="single_call"` uses an identical `InvokeRequest -> InvokeResult` contract whether the
   provider is a self-deployed OpenAI-compatible server (`vLLM` / `SGLang`), a direct OpenAI
   HTTP endpoint (`/v1/chat/completions` or `/v1/responses`), or a keyless local Codex login
   via persistent `codex app-server` (`isolatedDynamicTools=True`, zero built-in tools, zero
   inherited agent instructions, in-memory image data URLs, native JSON Schema).
2. `mode="single_call"` performs strictly one model turn with zero tool execution and zero
   implicit client retries (any transport reconnect/fallback is rejected by default unless
   `allow_transport_reconnects=True` is explicitly opted in for diagnostic metering).
3. `mode="harness"` explicitly runs a bounded multi-turn autonomous agent session (e.g. `codex`
   read-only exploration) and records every tool call and cumulative token bill separately.
"""

from __future__ import annotations

import base64
import contextlib
import json
import math
import os
import re
import selectors
import signal
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache, reduce
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol
from urllib.parse import unquote, urlsplit

from wmllm.api.types import CameraFrame

from .openai_api import build_openai_messages, encode_camera_frame_data_url

if TYPE_CHECKING:
    from typing import Self

DEFAULT_BASE_INSTRUCTIONS = "Answer strictly from the supplied images and text. Do not call tools or speculate beyond evidence."

_DIRECT_SECRET_PATTERN = re.compile(
    r"\bsk-[A-Za-z0-9_-]{8,}",
    re.IGNORECASE,
)
_CORE_STANDALONE_AUTH = re.compile(
    r"(?:Bearer|Basic|Token|Digest|OAuth|ApiKey)\b(?=[ \t\r\n\\])",
    re.IGNORECASE,
)
_CORE_SENSITIVE_KEY_ASSIGN = re.compile(
    r"(?:api[_-]?key|token|secret|password|passwd|credential|auth(?:orization)?|signature|cookie|session(?:[_-]?id)?|sid)\b"
    r"""(?:\\*["'])?(?:[ \t\r\n]|\\+(?:[trn]|u000[9ad]|u0020|x0[9ad]|x20))*[:=]""",
    re.IGNORECASE,
)
_ANY_KEY_ASSIGN = re.compile(
    r"[A-Za-z0-9_.-]{1,64}"
    r"""(?:\\*["'])?(?:[ \t\r\n]|\\+(?:[trn]|u000[9ad]|u0020|x0[9ad]|x20))*[:=]""",
)
_BS_RUN_RE = re.compile(r"\\+")
_BS_OR_NL_RE = re.compile(r"[\r\n]|\\+")
_KEY_FAST_SUBS: tuple[str, ...] = (
    "key",
    "token",
    "secret",
    "passw",
    "credential",
    "auth",
    "signature",
    "cookie",
    "session",
    "sid",
)
_AUTH_FAST_SUBS: tuple[str, ...] = (
    "bearer",
    "basic",
    "token",
    "digest",
    "oauth",
    "apikey",
)
_AUTH_SCHEME_WORD = re.compile(
    r"^(?:Bearer|Basic|Token|Digest|ApiKey|OAuth)$",
    re.IGNORECASE,
)

_BENIGN_GLOBAL_APP_NOTIFICATIONS: frozenset[str] = frozenset(
    {
        "account/gatewayOAuth/changed",
        "account/login/completed",
        "account/rateLimits/updated",
        "account/updated",
        "app/list/updated",
        "deprecationNotice",
        "mcpServer/oauthLogin/completed",
        "mcpServer/startupStatus/updated",
        "project/changed",
        "remoteControl/status/changed",
        "skills/changed",
        "windows/worldWritableWarning",
        "windowsSandbox/setupCompleted",
    }
)
_DIAGNOSTIC_APP_NOTIFICATIONS: frozenset[str] = frozenset(
    {"configWarning", "error", "warning"}
)
_ALLOWED_THREAD_APP_NOTIFICATIONS: frozenset[str] = frozenset(
    {
        "item/agentMessage/delta",
        "item/completed",
        "item/reasoning/summaryPartAdded",
        "item/reasoning/summaryTextDelta",
        "item/reasoning/textDelta",
        "item/started",
        "item/updated",
        "model/rerouted",
        "model/safetyBuffering/updated",
        "model/verification",
        "modelProvider/authRecoveryCompleted",
        "modelProvider/authRecoveryStarted",
        "thread/archived",
        "thread/closed",
        "thread/name/updated",
        "thread/readState/changed",
        "thread/settings/updated",
        "thread/started",
        "thread/status/changed",
        "thread/tokenUsage/updated",
        "turn/completed",
        "turn/moderationMetadata",
        "turn/started",
    }
)

_PROTECTED_HTTP_BODY_KEYS: frozenset[str] = frozenset(
    {
        "audio",
        "background",
        "conversation",
        "function_call",
        "functions",
        "include",
        "input",
        "instructions",
        "max_completion_tokens",
        "max_output_tokens",
        "max_tokens",
        "messages",
        "modalities",
        "model",
        "n",
        "parallel_tool_calls",
        "prediction",
        "previous_response_id",
        "prompt",
        "reasoning",
        "reasoning_effort",
        "response_format",
        "store",
        "stream",
        "stream_options",
        "temperature",
        "text",
        "tool_choice",
        "tools",
    }
)

_STRIPPED_DISABLE_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "unified_exec_tty",
    "plugins",
    "multi_agent",
    "multi_agent_v2",
    "apps",
    "view_image",
    "image_generation",
    "browser_use",
    "computer_use",
    "code_mode_host",
    "sleep_tool",
    "goals",
    "defer_goal_tools",
    "incremental_tools",
    "incremental_exec_tools",
    "tool_suggest",
)

_LJX_LEGACY_DISABLE_FEATURES: tuple[str, ...] = (
    "shell_tool",
    "unified_exec",
    "plugins",
    "multi_agent",
    "apps",
    "view_image",
    "image_generation",
)


def _match_hspace_token(text: str, idx: int) -> int:
    """If `idx` is at horizontal space/tab (raw or backslash-escaped), return end index; else `idx`."""
    n = len(text)
    if idx >= n:
        return idx
    ch = text[idx]
    if ch in " \t":
        return idx + 1
    if ch == "\\":
        p = _skip_backslash_run(text, idx, n)
        if p < n and text[p] == "t":
            return p + 1
        if (
            p + 5 <= n
            and text[p] == "u"
            and text[p + 1 : p + 5].lower() in ("0009", "0020")
        ):
            return p + 5
        if (
            p + 3 <= n
            and text[p] == "x"
            and text[p + 1 : p + 3].lower() in ("09", "20")
        ):
            return p + 3
    return idx


def _match_single_escaped_cr_or_lf(text: str, idx: int) -> tuple[str, int]:
    """Match one raw or backslash-escaped CR or LF token starting at `idx`."""
    n = len(text)
    if idx >= n:
        return "", idx
    ch = text[idx]
    if ch in "\r\n":
        return ch, idx + 1
    if ch == "\\":
        p = _skip_backslash_run(text, idx, n)
        if p < n and text[p] in "rn":
            return ("\r" if text[p] == "r" else "\n"), p + 1
        if p + 5 <= n and text[p] == "u":
            hx = text[p + 1 : p + 5].lower()
            if hx == "000d":
                return "\r", p + 5
            if hx == "000a":
                return "\n", p + 5
        if p + 3 <= n and text[p] == "x":
            hx2 = text[p + 1 : p + 3].lower()
            if hx2 == "0d":
                return "\r", p + 3
            if hx2 == "0a":
                return "\n", p + 3
    return "", idx


def _match_linebreak_token(text: str, idx: int) -> int:
    """If `idx` begins CR, LF, or CRLF (raw or backslash-escaped), return end index; else `idx`."""
    kind, end1 = _match_single_escaped_cr_or_lf(text, idx)
    if not kind:
        return idx
    if kind == "\r":
        kind2, end2 = _match_single_escaped_cr_or_lf(text, end1)
        if kind2 == "\n":
            return end2
    return end1


def _skip_inline_ws(text: str, idx: int, *, allow_newlines: bool = False) -> int:
    """Skip horizontal spaces/tabs (and raw/escaped CR/LF when `allow_newlines=True`)."""
    i = idx
    while True:
        nxt = _match_hspace_token(text, i)
        if nxt > i:
            i = nxt
            continue
        if allow_newlines:
            nxt_lb = _match_linebreak_token(text, i)
            if nxt_lb > i:
                i = nxt_lb
                continue
        break
    return i


def _skip_folded_auth_ws(text: str, idx: int) -> int:
    """Skip horizontal spaces/tabs and RFC 7230 folded continuation lines (raw or escaped `\\r?\\n[ \\t]+`)."""
    i = _skip_inline_ws(text, idx)
    while True:
        lb_end = _match_linebreak_token(text, i)
        if lb_end > i:
            hs_end = _match_hspace_token(text, lb_end)
            if hs_end > lb_end:
                i = _skip_inline_ws(text, hs_end)
                continue
        break
    return i


def _is_word_or_escaped_ws_boundary(text: str, pos: int) -> bool:
    """Return True if `pos` is at a word boundary or immediately preceded by an escaped whitespace sequence."""
    if pos <= 0:
        return True
    prev = text[pos - 1]
    if not (prev.isalnum() or prev == "_"):
        return True
    if pos >= 2 and text[pos - 2] == "\\" and prev in "trn":
        return True
    if (
        pos >= 6
        and text[pos - 6] == "\\"
        and text[pos - 5] == "u"
        and text[pos - 4 : pos].lower() in ("0009", "000a", "000d", "0020")
    ):
        return True
    return (
        pos >= 4
        and text[pos - 4] == "\\"
        and text[pos - 3] == "x"
        and text[pos - 2 : pos].lower() in ("09", "0a", "0d", "20")
    )


def _resolve_sensitive_key_start(text: str, kw_start: int, floor: int) -> int | None:
    """Walk up to 40 `[A-Za-z0-9_-]` prefix chars before `kw_start` and verify boundary."""
    limit = max(floor, kw_start - 40)
    k0 = kw_start
    while k0 > limit and (text[k0 - 1].isalnum() or text[k0 - 1] in "_-"):
        k0 -= 1
    # Trim leading escaped whitespace token (`\n`, `\u000a`, `\x0a`, etc.) absorbed into prefix
    if k0 > 0 and text[k0 - 1] == "\\":
        rem = kw_start - k0
        if rem >= 1 and text[k0] in "trn":
            k0 += 1
        elif (
            rem >= 5
            and text[k0] == "u"
            and text[k0 + 1 : k0 + 5].lower() in ("0009", "000a", "000d", "0020")
        ):
            k0 += 5
        elif (
            rem >= 3
            and text[k0] == "x"
            and text[k0 + 1 : k0 + 3].lower() in ("09", "0a", "0d", "20")
        ):
            k0 += 3
    if not _is_word_or_escaped_ws_boundary(text, k0):
        return None
    if k0 > floor and text[k0 - 1] in ('"', "'"):
        k0 -= 1
        while k0 > floor and text[k0 - 1] == "\\":
            k0 -= 1
    return k0


def _skip_backslash_run(text: str, idx: int, limit: int) -> int:
    """Advance past a contiguous run of backslashes starting at `idx` (bounded by `limit`) in C."""
    m = _BS_RUN_RE.match(text, idx, limit)
    return m.end() if m is not None else idx


def _first_linebreak_end(text: str, start: int, end: int) -> int | None:
    """Return index immediately after the first raw or escaped CR/LF within `text[start:end]`, or None."""
    i = start
    while i < end:
        m = _BS_OR_NL_RE.search(text, i, end)
        if m is None:
            return None
        s = m.start()
        if text[s] in "\r\n":
            lb_end = _match_linebreak_token(text, s)
            if lb_end > s and lb_end <= end:
                return lb_end
            i = s + 1
        else:
            run_end = m.end()
            if run_end < end and text[run_end] in "rnuUxX":
                lb_end = _match_linebreak_token(text, s)
                if lb_end > s and lb_end <= end:
                    return lb_end
            i = run_end
    return None


def _scan_quoted_span_bounds(text: str, pos: int) -> tuple[int, int] | None:
    """If `pos` begins an optionally backslash-escaped quote, return `(close_delim_start, end_idx)`."""
    n = len(text)
    q_open = _skip_backslash_run(text, pos, n)
    if q_open >= n or text[q_open] not in ('"', "'"):
        return None
    open_bs = q_open - pos
    unit = open_bs + 1
    q = text[q_open]
    i = q_open + 1
    while i < n:
        q_idx = text.find(q, i)
        if q_idx < 0:
            return n, n
        run = 0
        if q_idx > i and text[q_idx - 1] == "\\":
            chunk = text[i:q_idx]
            run = len(chunk) - len(chunk.rstrip("\\"))
        if run < open_bs or run % (2 * unit) == open_bs:
            return q_idx - run, q_idx + 1
        i = q_idx + 1
    return n, n


def _scan_quoted_span(text: str, pos: int) -> int | None:
    """If `pos` begins an optionally backslash-escaped quote, return the end index of that quoted value."""
    bounds = _scan_quoted_span_bounds(text, pos)
    return bounds[1] if bounds is not None else None


def _span_opens_sensitive_quote(text: str, span_start: int, quote_idx: int) -> bool:
    """Check whether `text[span_start:quote_idx]` contains a key assignment or auth header opening `quote_idx`."""
    m = _ANY_KEY_ASSIGN.search(text, span_start, quote_idx)
    while m is not None:
        pos = _skip_inline_ws(text, m.end(), allow_newlines=True)
        if pos == quote_idx:
            return True
        s_end = pos
        while s_end < quote_idx and text[s_end].isalpha():
            s_end += 1
        if (
            s_end > pos
            and _AUTH_SCHEME_WORD.match(text[pos:s_end])
            and _skip_inline_ws(text, s_end, allow_newlines=True) == quote_idx
        ):
            return True
        m = _ANY_KEY_ASSIGN.search(text, m.end(), quote_idx)
    ms = _CORE_STANDALONE_AUTH.search(text, span_start, quote_idx)
    while ms is not None:
        if (
            _is_word_or_escaped_ws_boundary(text, ms.start())
            and _skip_folded_auth_ws(text, ms.end()) == quote_idx
        ):
            return True
        ms = _CORE_STANDALONE_AUTH.search(text, ms.end(), quote_idx)
    return False


def _looks_like_quoted_key_after_open_quote(text: str, pos: int) -> bool:
    """Return True if `pos` is the identifier of a quoted key (`key":` or `key\"=`) whose opening quote was just consumed."""
    n = len(text)
    k_end = pos
    limit = min(n, pos + 64)
    while k_end < limit and (text[k_end].isalnum() or text[k_end] in "_.-"):
        k_end += 1
    if k_end == pos:
        return False
    p = _skip_backslash_run(text, k_end, n)
    if p >= n or text[p] not in ('"', "'"):
        return False
    p = _skip_inline_ws(text, p + 1, allow_newlines=True)
    return p < n and text[p] in ":="


def _extend_chained_quoted_span(text: str, pos: int) -> int | None:
    """Scan a quoted span from `pos`, extending monotonically when an unclosed quote paired with a sensitive key's value quote."""
    n = len(text)
    cur_open = pos
    bounds = _scan_quoted_span_bounds(text, cur_open)
    if bounds is None:
        return None
    close_start, q_end = bounds
    while q_end <= n and close_start < n and q_end > cur_open + 1:
        lb_after = _first_linebreak_end(text, cur_open + 1, close_start)
        if lb_after is None:
            break
        if not _span_opens_sensitive_quote(text, lb_after, close_start):
            break
        nxt_bounds = _scan_quoted_span_bounds(text, close_start)
        if nxt_bounds is None or nxt_bounds[1] <= q_end:
            break
        cur_open = close_start
        close_start, q_end = nxt_bounds
    return q_end


def _scan_value_span_end(text: str, start_pos: int) -> int:
    """Scan from `start_pos` across a quoted or line-folded credential value without consuming a subsequent line's quoted key."""
    n = len(text)
    i = start_pos
    if i < n:
        q0 = _skip_backslash_run(text, i, n)
        if q0 < n and text[q0] in ('"', "'"):
            q_end = _extend_chained_quoted_span(text, i)
            if q_end is not None:
                if _first_linebreak_end(
                    text, i, q_end
                ) is not None and _looks_like_quoted_key_after_open_quote(text, q_end):
                    return q_end
                i = q_end
    while i < n:
        ch = text[i]
        if ch in "\r\n":
            lb_end = _match_linebreak_token(text, i)
            hs_end = _match_hspace_token(text, lb_end)
            if hs_end > lb_end:
                i = _skip_inline_ws(text, hs_end)
                continue
            break
        if ch in ('"', "'"):
            sub_q = _extend_chained_quoted_span(text, i)
            if sub_q is not None:
                if _first_linebreak_end(
                    text, i, sub_q
                ) is not None and _looks_like_quoted_key_after_open_quote(text, sub_q):
                    return sub_q
                i = sub_q
                continue
            i += 1
        elif ch == "\\":
            run_end = _skip_backslash_run(text, i, n)
            if run_end < n and text[run_end] in ('"', "'"):
                sub_q = _extend_chained_quoted_span(text, i)
                if sub_q is not None:
                    if _first_linebreak_end(
                        text, i, sub_q
                    ) is not None and _looks_like_quoted_key_after_open_quote(
                        text, sub_q
                    ):
                        return sub_q
                    i = sub_q
                    continue
            i = run_end
        else:
            i += 1
    return i


def _redact_key_value_spans(text: str) -> str:
    """Strictly O(N) single-pass redactor for sensitive key assignments and HTTP auth/cookie headers."""
    if ":" not in text and "=" not in text:
        return text
    low = text.lower()
    if not any(sub in low for sub in _KEY_FAST_SUBS):
        return text
    n = len(text)
    out: list[str] = []
    cursor = 0
    search_at = 0
    while search_at < n:
        m = _CORE_SENSITIVE_KEY_ASSIGN.search(text, search_at)
        if m is None:
            out.append(text[cursor:])
            break
        key_start = _resolve_sensitive_key_start(text, m.start(), cursor)
        if key_start is None:
            search_at = m.end()
            continue
        pos = _skip_inline_ws(text, m.end(), allow_newlines=True)
        out.append(text[cursor:key_start])
        val_start = pos
        s_end = pos
        while s_end < n and text[s_end].isalpha():
            s_end += 1
        if s_end > pos and _AUTH_SCHEME_WORD.match(text[pos:s_end]):
            after_scheme = _skip_inline_ws(text, s_end, allow_newlines=True)
            if _scan_quoted_span(text, pos) is None:
                val_start = after_scheme
        end_pos = _scan_value_span_end(text, val_start)
        out.append("[REDACTED]")
        cursor = max(pos + 1, end_pos) if pos < n else n
        search_at = cursor
    else:
        if cursor < n:
            out.append(text[cursor:])
    return "".join(out)


def _redact_standalone_auth_spans(text: str) -> str:
    """Strictly O(N) single-pass redactor for standalone `Bearer/Basic/Token/Digest/OAuth/ApiKey <credentials>`."""
    low = text.lower()
    if not any(sub in low for sub in _AUTH_FAST_SUBS):
        return text
    n = len(text)
    out: list[str] = []
    cursor = 0
    search_at = 0
    while search_at < n:
        m = _CORE_STANDALONE_AUTH.search(text, search_at)
        if m is None:
            out.append(text[cursor:])
            break
        if not _is_word_or_escaped_ws_boundary(text, m.start()):
            search_at = m.end()
            continue
        sp = _skip_folded_auth_ws(text, m.end())
        if sp == m.end() or sp >= n or text[sp] in "\r\n":
            search_at = m.end()
            continue
        if text.startswith("[REDACTED]", sp):
            out.append(text[cursor:sp])
            cursor = sp
            search_at = sp
            continue
        end_pos = _scan_value_span_end(text, sp)
        out.append(text[cursor : m.start()])
        out.append("[REDACTED]")
        cursor = max(sp + 1, end_pos)
        search_at = cursor
    else:
        if cursor < n:
            out.append(text[cursor:])
    return "".join(out)


def _kmp_secret_prefix_at_tail(tail: str, secret: str) -> int:
    """Exact O(M) KMP longest prefix of `secret` (>=6) matching a suffix of `tail`."""
    max_k = len(tail)
    pi = [0] * max_k
    j = 0
    for i in range(1, max_k):
        ch = secret[i]
        while j > 0 and ch != secret[j]:
            j = pi[j - 1]
        if ch == secret[j]:
            j += 1
        pi[i] = j
    j = 0
    for ch in tail:
        while j > 0 and ch != secret[j]:
            j = pi[j - 1]
        if ch == secret[j]:
            j += 1
    return j if j >= 6 else 0


def _longest_secret_prefix_at_tail(text: str, secret: str) -> int:
    """Return length of longest prefix of `secret` (>=6, <len(secret)) matching a suffix of `text` in O(M)."""
    max_k = min(len(secret) - 1, len(text))
    if max_k < 6:
        return 0
    last_end = secret.rfind(text[-1], 5, max_k)
    if last_end < 5:
        return 0
    max_k = last_end + 1
    first_hit = text.find(secret[:6], len(text) - max_k)
    if first_hit < 0 or len(text) - first_hit < 6:
        return 0
    return _kmp_secret_prefix_at_tail(text[first_hit:], secret)


@lru_cache(maxsize=32)
def _secret_variants(sec: str) -> tuple[str, ...]:
    """Expand a configured secret into raw + 2-round JSON / single-quote-repr / double-quote-repr closure."""
    if json.dumps(sec) == f'"{sec}"' and "'" not in sec and "\x7f" not in sec:
        return (sec,)

    def _one_step(s: str) -> tuple[str, ...]:
        return (
            s,
            json.dumps(s, ensure_ascii=False)[1:-1],
            json.dumps(s, ensure_ascii=True)[1:-1],
            repr('"' + s)[2:-1],
            repr("'" + s)[2:-1],
        )

    pool: set[str] = set(_one_step(sec))
    for mid in tuple(pool):
        pool.update(_one_step(mid))
    pool.discard("")
    return tuple(sorted(pool, key=len, reverse=True))


def _redact_text(
    text: str,
    *,
    secrets: Sequence[str | None] = (),
    limit: int = 360,
    from_end: bool = False,
) -> str:
    cleaned = text or ""
    for sec in secrets:
        if sec and sec != "EMPTY":
            for variant in _secret_variants(sec):
                if variant in cleaned:
                    cleaned = cleaned.replace(variant, "[REDACTED]")
                tail_k = _longest_secret_prefix_at_tail(cleaned, variant)
                if tail_k >= 6:
                    cleaned = cleaned[:-tail_k] + "[REDACTED]"
    cleaned = _redact_key_value_spans(cleaned)
    cleaned = _redact_standalone_auth_spans(cleaned)
    if "sk-" in cleaned or "SK-" in cleaned or "sk-" in cleaned.lower():
        cleaned = _DIRECT_SECRET_PATTERN.sub("[REDACTED]", cleaned)
    return cleaned[-limit:] if from_end else cleaned[:limit]


def _sanitize_for_repr(
    value: Any, secrets: Sequence[str | None], depth: int = 0
) -> Any:
    if isinstance(value, str):
        return _redact_text(value, secrets=secrets, limit=160)
    if depth >= 6:
        return "[...]"
    if isinstance(value, list):
        return [_sanitize_for_repr(v, secrets, depth + 1) for v in value[:20]]
    if isinstance(value, tuple):
        return tuple(_sanitize_for_repr(v, secrets, depth + 1) for v in value[:20])
    if isinstance(value, dict):
        return {
            _sanitize_for_repr(k, secrets, depth + 1): _sanitize_for_repr(
                v, secrets, depth + 1
            )
            for k, v in list(value.items())[:20]
        }
    return value


def _redact_repr(value: Any, *, secrets: Sequence[str | None] = ()) -> str:
    sanitized = _sanitize_for_repr(value, secrets)
    if isinstance(sanitized, str):
        return repr(sanitized)
    return _redact_text(repr(sanitized), secrets=secrets, limit=160)


def _validate_http_base_url(base_url: str) -> tuple[str, bool]:
    if not isinstance(base_url, str) or not base_url:
        raise ValueError("HTTP base_url must be a non-empty string")
    if (
        base_url != base_url.strip()
        or "?" in base_url
        or "#" in base_url
        or any(ord(ch) <= 0x20 or ord(ch) == 0x7F or ch == "\\" for ch in base_url)
    ):
        raise ValueError(
            "Invalid HTTP base_url: no whitespace, control chars, backslashes, query '?', or fragment '#' allowed"
        )
    base = base_url.rstrip("/")
    parts = urlsplit(base)
    try:
        port = parts.port
    except ValueError as exc:
        raise ValueError("Invalid HTTP port in base_url") from exc
    path_segments = [seg for seg in parts.path.split("/") if seg]
    decoded_segments = [unquote(seg) for seg in path_segments]
    if (
        parts.scheme not in ("http", "https")
        or not parts.hostname
        or parts.username is not None
        or parts.password is not None
        or parts.query
        or parts.fragment
        or port == 0
        or "//" in parts.path
        or any(seg in (".", "..") for seg in path_segments)
        or any(
            dseg in (".", "..") or "/" in dseg or "\\" in dseg
            for dseg in decoded_segments
        )
    ):
        raise ValueError(
            "Invalid HTTP base_url: use clean http(s)://host[:port][/path] without credentials, dot segments, query, or fragment"
        )
    is_loopback = parts.hostname in ("127.0.0.1", "localhost", "::1")
    return base, is_loopback


def _effective_port(scheme: str, port: int | None) -> int:
    if port is not None:
        return port
    return 443 if scheme == "https" else 80


def _same_origin_and_prefix(candidate_url: str, trusted_url: str) -> bool:
    c_base, _ = _validate_http_base_url(candidate_url)
    t_base, _ = _validate_http_base_url(trusted_url)
    c_parts, t_parts = urlsplit(c_base), urlsplit(t_base)
    if (
        c_parts.scheme,
        c_parts.hostname,
        _effective_port(c_parts.scheme, c_parts.port),
    ) != (
        t_parts.scheme,
        t_parts.hostname,
        _effective_port(t_parts.scheme, t_parts.port),
    ):
        return False
    t_path = t_parts.path.rstrip("/")
    c_path = c_parts.path.rstrip("/")
    return c_path == t_path or c_path.startswith(t_path + "/")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Forbid automatic redirects so Authorization headers never leak cross-origin."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> None:
        del req, fp, headers, newurl
        raise urllib.error.HTTPError(
            "",
            code,
            f"HTTP redirect ({code} {msg}) refused to protect single_call and credentials",
            {},
            None,
        )


@dataclass(frozen=True)
class TokenUsage:
    """Normalized per-invocation token accounting across HTTP and Codex backends."""

    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    cache_write_input_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_output_tokens: int | None = None
    total_tokens: int | None = None
    invalid: bool = False

    @property
    def uncached_input_tokens(self) -> int | None:
        if self.input_tokens is None:
            return None
        if self.cached_input_tokens is None:
            return None
        return max(0, self.input_tokens - self.cached_input_tokens)

    def to_dict(self) -> dict[str, int | None]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "uncached_input_tokens": self.uncached_input_tokens,
            "cache_write_input_tokens": self.cache_write_input_tokens,
            "output_tokens": self.output_tokens,
            "reasoning_output_tokens": self.reasoning_output_tokens,
            "total_tokens": self.total_tokens,
        }


class InvalidUsageError(ValueError):
    """Raised when a model response contains a non-integer or malformed token-usage counter."""


def _opt_int(
    value: Any,
    *,
    field: str = "usage",
    secrets: Sequence[str | None] = (),
) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        digits = stripped[1:] if stripped[:1] in "+-" else stripped
        if digits and digits.isascii() and digits.isdecimal():
            with contextlib.suppress(ValueError):
                return int(stripped, 10)
    raise InvalidUsageError(
        f"Invalid integer in {field}: {_redact_repr(value, secrets=secrets)}"
    )


def _usage_opt_int(
    value: Any,
    *,
    invalid_box: list[bool],
    field: str = "usage",
    secrets: Sequence[str | None] = (),
) -> int | None:
    """Parse an optional token-usage integer while flagging JSON booleans (`true`/`false`) as invalid metering."""
    if value is None:
        return None
    if isinstance(value, bool):
        invalid_box[0] = True
        return None
    parsed = _opt_int(value, field=field, secrets=secrets)
    if parsed is not None and parsed < 0:
        invalid_box[0] = True
        return None
    return parsed


def _usage_aliased_opt_int(
    mapping: dict[str, Any],
    keys: Sequence[str],
    *,
    invalid_box: list[bool],
    allow_null_single: bool = True,
    field: str = "usage",
    secrets: Sequence[str | None] = (),
) -> int | None:
    """Validate EVERY present alias in `keys`; mark `invalid_box[0] = True` on booleans, negatives, forbidden nulls, or conflicting alias values."""
    present_vals: list[int | None] = []
    for k in keys:
        if k not in mapping:
            continue
        raw_v = mapping[k]
        if raw_v is None:
            if not allow_null_single:
                invalid_box[0] = True
            present_vals.append(None)
            continue
        if isinstance(raw_v, bool):
            invalid_box[0] = True
            present_vals.append(None)
            continue
        val = _opt_int(raw_v, field=f"{field}.{k}", secrets=secrets)
        if val is None or val < 0:
            invalid_box[0] = True
            present_vals.append(None)
            continue
        present_vals.append(val)
    if not present_vals:
        return None
    first = present_vals[0]
    if any(v != first for v in present_vals[1:]):
        invalid_box[0] = True
        return None
    return None if invalid_box[0] else first


def is_valid_single_call_usage(u: TokenUsage) -> tuple[bool, int]:
    """Single source of truth for non-empty LLM call token-usage validity; returns `(is_valid, resolved_total_tokens)`."""
    if getattr(u, "invalid", False):
        raw_in_bad = (
            max(0, int(u.input_tokens))
            if isinstance(u.input_tokens, int) and not isinstance(u.input_tokens, bool)
            else 0
        )
        raw_out_bad = (
            max(0, int(u.output_tokens))
            if isinstance(u.output_tokens, int)
            and not isinstance(u.output_tokens, bool)
            else 0
        )
        raw_tot_bad = (
            max(0, int(u.total_tokens))
            if isinstance(u.total_tokens, int) and not isinstance(u.total_tokens, bool)
            else (raw_in_bad + raw_out_bad)
        )
        return False, max(raw_tot_bad, raw_in_bad + raw_out_bad)

    for v in (
        u.input_tokens,
        u.cached_input_tokens,
        u.cache_write_input_tokens,
        u.output_tokens,
        u.reasoning_output_tokens,
        u.total_tokens,
    ):
        if v is not None and (isinstance(v, bool) or not isinstance(v, int) or v < 0):
            raw_in_b = (
                max(0, int(u.input_tokens))
                if isinstance(u.input_tokens, int)
                and not isinstance(u.input_tokens, bool)
                else 0
            )
            raw_out_b = (
                max(0, int(u.output_tokens))
                if isinstance(u.output_tokens, int)
                and not isinstance(u.output_tokens, bool)
                else 0
            )
            raw_tot_b = (
                max(0, int(u.total_tokens))
                if isinstance(u.total_tokens, int)
                and not isinstance(u.total_tokens, bool)
                else (raw_in_b + raw_out_b)
            )
            return False, max(raw_tot_b, raw_in_b + raw_out_b)

    has_in = u.input_tokens is not None
    has_out = u.output_tokens is not None
    has_tot = u.total_tokens is not None
    if not (has_in or has_out or has_tot):
        return False, 0

    in_tok = int(u.input_tokens) if has_in and u.input_tokens is not None else 0
    out_tok = int(u.output_tokens) if has_out and u.output_tokens is not None else 0
    cached_in = int(u.cached_input_tokens) if u.cached_input_tokens is not None else 0
    cwrite_in = (
        int(u.cache_write_input_tokens) if u.cache_write_input_tokens is not None else 0
    )
    reas_out = (
        int(u.reasoning_output_tokens) if u.reasoning_output_tokens is not None else 0
    )

    min_input = max(1, cached_in + cwrite_in)
    min_output = max(1, reas_out)

    if has_in and has_out:
        derived = in_tok + out_tok
        ok_io = in_tok >= min_input and out_tok >= min_output
        if has_tot and u.total_tokens is not None:
            raw_tot = int(u.total_tokens)
            if raw_tot < derived:
                return False, derived
            return (ok_io and raw_tot >= min_input + min_output), raw_tot
        return ok_io, derived

    if has_tot and u.total_tokens is not None:
        raw_tot = int(u.total_tokens)
        if not has_in and not has_out:
            return raw_tot >= (min_input + min_output), raw_tot
        if has_out and not has_in:
            if out_tok >= min_output and (raw_tot - out_tok) >= min_input:
                return True, raw_tot
            return False, max(raw_tot, out_tok)
        if has_in and not has_out:
            if in_tok >= min_input and (raw_tot - in_tok) >= min_output:
                return True, raw_tot
            return False, max(raw_tot, in_tok)

    return False, in_tok + out_tok


@dataclass(frozen=True)
class InvokeRequest:
    """Provider-agnostic multimodal invocation request."""

    messages: Sequence[dict[str, str]]
    frames: Sequence[CameraFrame] = ()
    schema: dict[str, Any] | None = None
    schema_name: str = "structured_output"
    model: str = ""
    effort: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout_s: float = 240.0
    max_image_edge: int | None = None
    jpeg_quality: int = 90
    image_detail: str | None = None


@dataclass(frozen=True)
class InvokeResult:
    """Normalized invocation output and exact billing/execution telemetry."""

    text: str
    data: Any = None
    reasoning: str = ""
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_s: float = 0.0
    attempts: int = 1
    backend: str = ""
    mode: str = "single_call"
    request_id: str | None = None
    tool_calls: tuple[dict[str, Any], ...] = ()
    reconnects: int = 0
    escalated: bool = False
    ambiguity_reason: str = ""


class ModelInvoker(Protocol):
    """Unified synchronous invocation interface."""

    mode: str
    backend: str

    def invoke(self, request: InvokeRequest) -> InvokeResult: ...


class RateGate:
    """Optional thread-safe concurrency and pacing gate shared across parallel workers."""

    def __init__(self, max_concurrency: int = 8, min_interval_s: float = 0.0) -> None:
        if max_concurrency < 1 or min_interval_s < 0:
            raise ValueError("max_concurrency must be >= 1 and min_interval_s >= 0")
        self._sem = threading.BoundedSemaphore(max_concurrency)
        self._min_interval_s = float(min_interval_s)
        self._lock = threading.Lock()
        self._next_start = 0.0

    def __enter__(self) -> Self:
        self._sem.acquire()
        try:
            if self._min_interval_s > 0:
                with self._lock:
                    now = time.monotonic()
                    wait_s = max(0.0, self._next_start - now)
                    self._next_start = max(now, self._next_start) + self._min_interval_s
                if wait_s > 0:
                    time.sleep(wait_s)
        except BaseException:
            self._sem.release()
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self._sem.release()


def _matches_json_type(value: Any, expected: str) -> bool:
    if expected == "null":
        return value is None
    if expected == "boolean":
        return isinstance(value, bool)
    if expected == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if expected == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected == "string":
        return isinstance(value, str)
    if expected == "array":
        return isinstance(value, list)
    if expected == "object":
        return isinstance(value, dict)
    raise ValueError(f"Unsupported JSON Schema type {expected!r}")


_SUPPORTED_STDLIB_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "$defs",
        "$ref",
        "$schema",
        "additionalProperties",
        "allOf",
        "anyOf",
        "const",
        "default",
        "definitions",
        "description",
        "enum",
        "exclusiveMaximum",
        "exclusiveMinimum",
        "items",
        "maxItems",
        "maxLength",
        "maximum",
        "minItems",
        "minLength",
        "minimum",
        "oneOf",
        "pattern",
        "properties",
        "required",
        "title",
        "type",
        "uniqueItems",
    }
)


def _json_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _json_equal(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(_json_equal(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


_VALID_JSON_TYPES: frozenset[str] = frozenset(
    {"null", "boolean", "integer", "number", "string", "array", "object"}
)


class _DataValidationError(ValueError):
    """Raised when JSON instance data violates a valid JSON Schema."""

    def __init__(self, path: tuple[str | int, ...], detail: str) -> None:
        self.path = path
        self.detail = detail
        super().__init__(
            f"Structured output violated JSON Schema at {list(path)}: {detail}"
        )


DataValidationError = _DataValidationError


def _check_stdlib_schema_definition(
    schema: dict[str, Any] | bool,
    *,
    root: dict[str, Any],
    path: tuple[str | int, ...] = (),
    depth: int = 0,
) -> None:
    """Validate that a JSON Schema tree uses only valid Draft 2020-12 structures for supported keywords."""
    if depth > 64:
        raise ValueError("JSON Schema recursion depth exceeded")
    if isinstance(schema, bool):
        return
    if not isinstance(schema, dict):
        raise TypeError("JSON Schema node must be a dict or bool")
    unsupported = sorted(set(schema).difference(_SUPPORTED_STDLIB_SCHEMA_KEYS))
    if unsupported:
        raise ValueError(
            f"Unsupported JSON Schema keywords at {list(path)}: {unsupported}"
        )
    for str_kw in ("$schema", "$ref", "title", "description", "pattern"):
        if str_kw in schema and not isinstance(schema[str_kw], str):
            raise ValueError(f"JSON Schema {str_kw} at {list(path)} must be a string")
    if "$ref" in schema:
        ref = schema["$ref"]
        if not ref.startswith("#/"):
            raise ValueError(f"Unsupported external JSON Schema $ref: {ref!r}")
        target: Any = root
        for raw_part in ref[2:].split("/"):
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                raise ValueError(f"Unresolved JSON Schema $ref: {ref!r}")
            target = target[part]
        _check_stdlib_schema_definition(target, root=root, path=path, depth=depth + 1)
    if "type" in schema:
        expected_type = schema["type"]
        if isinstance(expected_type, str):
            if expected_type not in _VALID_JSON_TYPES:
                raise ValueError(
                    f"Unsupported JSON Schema type {expected_type!r} at {list(path)}"
                )
        elif isinstance(expected_type, list):
            if (
                not expected_type
                or not all(
                    isinstance(t, str) and t in _VALID_JSON_TYPES for t in expected_type
                )
                or len(set(expected_type)) != len(expected_type)
            ):
                raise ValueError(
                    f"Invalid JSON Schema type list {expected_type!r} at {list(path)}"
                )
        else:
            raise ValueError(
                f"JSON Schema type at {list(path)} must be a string or non-empty list"
            )
    if "enum" in schema:
        enum_val = schema["enum"]
        if not isinstance(enum_val, list) or not enum_val:
            raise ValueError(
                f"JSON Schema enum at {list(path)} must be a non-empty list"
            )
    if "required" in schema:
        req_val = schema["required"]
        if (
            not isinstance(req_val, list)
            or not all(isinstance(k, str) for k in req_val)
            or len(set(req_val)) != len(req_val)
        ):
            raise ValueError(
                f"JSON Schema required at {list(path)} must be a list of unique strings"
            )
    for int_kw in ("minLength", "maxLength", "minItems", "maxItems"):
        if int_kw in schema:
            v = schema[int_kw]
            if not isinstance(v, int) or isinstance(v, bool) or v < 0:
                raise ValueError(
                    f"JSON Schema {int_kw} at {list(path)} must be a non-negative integer"
                )
    for num_kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if num_kw in schema:
            v = schema[num_kw]
            if (
                not isinstance(v, (int, float))
                or isinstance(v, bool)
                or not math.isfinite(v)
            ):
                raise ValueError(
                    f"JSON Schema {num_kw} at {list(path)} must be a finite number"
                )
    if "uniqueItems" in schema and not isinstance(schema["uniqueItems"], bool):
        raise ValueError(f"JSON Schema uniqueItems at {list(path)} must be a boolean")
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            raise ValueError(
                f"Invalid JSON Schema pattern at {list(path)}: {exc}"
            ) from None
    for kw in ("allOf", "anyOf", "oneOf"):
        if kw in schema:
            branches = schema[kw]
            if not isinstance(branches, list) or not branches:
                raise ValueError(
                    f"JSON Schema {kw} at {list(path)} must be a non-empty list"
                )
            for idx, branch in enumerate(branches):
                _check_stdlib_schema_definition(
                    branch, root=root, path=(*path, kw, idx), depth=depth + 1
                )
    if "items" in schema:
        if not isinstance(schema["items"], (dict, bool)):
            raise ValueError(f"Unsupported non-schema items at {list(path)}")
        _check_stdlib_schema_definition(
            schema["items"], root=root, path=(*path, "items"), depth=depth + 1
        )
    for map_kw in ("properties", "$defs", "definitions"):
        if map_kw in schema:
            submap = schema[map_kw]
            if not isinstance(submap, dict) or not all(
                isinstance(k, str) for k in submap
            ):
                raise ValueError(f"JSON Schema {map_kw} at {list(path)} must be a dict")
            for key, subschema in submap.items():
                _check_stdlib_schema_definition(
                    subschema, root=root, path=(*path, map_kw, key), depth=depth + 1
                )
    if "additionalProperties" in schema:
        addl = schema["additionalProperties"]
        if not isinstance(addl, (dict, bool)):
            raise ValueError(f"Invalid additionalProperties at {list(path)}")
        if isinstance(addl, dict):
            _check_stdlib_schema_definition(
                addl, root=root, path=(*path, "additionalProperties"), depth=depth + 1
            )


def _validate_stdlib_schema(
    value: Any,
    schema: dict[str, Any] | bool,
    *,
    root: dict[str, Any],
    path: tuple[str | int, ...] = (),
    depth: int = 0,
    secrets: Sequence[str | None] = (),
) -> None:
    if depth == 0:
        _check_stdlib_schema_definition(
            schema, root=root if isinstance(root, dict) else {}, path=path
        )
    if depth > 64:
        raise ValueError("JSON Schema recursion depth exceeded")
    if isinstance(schema, bool):
        if not schema:
            raise _DataValidationError(path, "violated false JSON Schema")
        return
    if not isinstance(schema, dict):
        raise TypeError("JSON Schema node must be a dict or bool")
    unsupported = sorted(set(schema).difference(_SUPPORTED_STDLIB_SCHEMA_KEYS))
    if unsupported:
        raise ValueError(
            f"Unsupported JSON Schema keywords at {list(path)}: {unsupported}"
        )

    if "$ref" in schema:
        ref = str(schema["$ref"])
        if not ref.startswith("#/"):
            raise ValueError(f"Unsupported external JSON Schema $ref: {ref!r}")
        target: Any = root
        for raw_part in ref[2:].split("/"):
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if not isinstance(target, dict) or part not in target:
                raise ValueError(f"Unresolved JSON Schema $ref: {ref!r}")
            target = target[part]
        _validate_stdlib_schema(
            value, target, root=root, path=path, depth=depth + 1, secrets=secrets
        )
        sibling = {k: v for k, v in schema.items() if k != "$ref"}
        if sibling:
            _validate_stdlib_schema(
                value,
                sibling,
                root=root,
                path=path,
                depth=depth + 1,
                secrets=secrets,
            )
        return

    if "allOf" in schema:
        for branch in schema["allOf"]:
            _validate_stdlib_schema(
                value,
                branch,
                root=root,
                path=path,
                depth=depth + 1,
                secrets=secrets,
            )

    if "anyOf" in schema:
        for branch in schema["anyOf"]:
            try:
                _validate_stdlib_schema(
                    value,
                    branch,
                    root=root,
                    path=path,
                    depth=depth + 1,
                    secrets=secrets,
                )
            except _DataValidationError:
                continue
            else:
                break
        else:
            raise _DataValidationError(path, "no anyOf branch matched")

    if "oneOf" in schema:
        matched = 0
        for branch in schema["oneOf"]:
            try:
                _validate_stdlib_schema(
                    value,
                    branch,
                    root=root,
                    path=path,
                    depth=depth + 1,
                    secrets=secrets,
                )
                matched += 1
            except _DataValidationError:
                continue
        if matched != 1:
            raise _DataValidationError(path, f"expected 1 oneOf match, got {matched}")

    if "enum" in schema and not any(
        _json_equal(value, item) for item in schema["enum"]
    ):
        raise _DataValidationError(
            path, f"{_redact_repr(value, secrets=secrets)} not in {schema['enum']}"
        )
    if "const" in schema and not _json_equal(value, schema["const"]):
        raise _DataValidationError(path, f"expected const {schema['const']!r}")

    expected_type = schema.get("type")
    if expected_type is not None:
        allowed = (
            [expected_type] if isinstance(expected_type, str) else list(expected_type)
        )
        if not any(_matches_json_type(value, t) for t in allowed):
            raise _DataValidationError(
                path,
                f"expected type {expected_type!r}, got {type(value).__name__}",
            )

    if isinstance(value, str):
        if "minLength" in schema and len(value) < int(schema["minLength"]):
            raise _DataValidationError(path, "string shorter than minLength")
        if "maxLength" in schema and len(value) > int(schema["maxLength"]):
            raise _DataValidationError(path, "string longer than maxLength")
        if "pattern" in schema and re.search(str(schema["pattern"]), value) is None:
            raise _DataValidationError(
                path, f"pattern {schema['pattern']!r} did not match"
            )
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < float(schema["minimum"]):
            raise _DataValidationError(path, "below minimum")
        if "maximum" in schema and value > float(schema["maximum"]):
            raise _DataValidationError(path, "above maximum")
        if "exclusiveMinimum" in schema and value <= float(schema["exclusiveMinimum"]):
            raise _DataValidationError(path, "not above exclusiveMinimum")
        if "exclusiveMaximum" in schema and value >= float(schema["exclusiveMaximum"]):
            raise _DataValidationError(path, "not below exclusiveMaximum")
    elif isinstance(value, list):
        if "minItems" in schema and len(value) < int(schema["minItems"]):
            raise _DataValidationError(path, "fewer than minItems")
        if "maxItems" in schema and len(value) > int(schema["maxItems"]):
            raise _DataValidationError(path, "more than maxItems")
        if schema.get("uniqueItems") is True:
            for idx, elem in enumerate(value):
                if any(_json_equal(elem, prev) for prev in value[:idx]):
                    raise _DataValidationError(path, "duplicate array items")
        if "items" in schema and isinstance(schema["items"], (dict, bool)):
            item_schema = schema["items"]
            for idx, elem in enumerate(value):
                _validate_stdlib_schema(
                    elem,
                    item_schema,
                    root=root,
                    path=(*path, idx),
                    depth=depth + 1,
                    secrets=secrets,
                )
    elif isinstance(value, dict):
        required = schema.get("required") or ()
        missing = [k for k in required if k not in value]
        if missing:
            raise _DataValidationError(path, f"missing required {missing}")
        props = (
            schema.get("properties")
            if isinstance(schema.get("properties"), dict)
            else {}
        )
        addl = schema.get("additionalProperties", True)
        for key, subval in value.items():
            if key in props:
                _validate_stdlib_schema(
                    subval,
                    props[key],
                    root=root,
                    path=(*path, key),
                    depth=depth + 1,
                    secrets=secrets,
                )
            elif addl is False:
                raise _DataValidationError(
                    (*path, key), "unexpected additional property"
                )
            elif isinstance(addl, dict):
                _validate_stdlib_schema(
                    subval,
                    addl,
                    root=root,
                    path=(*path, key),
                    depth=depth + 1,
                    secrets=secrets,
                )


validate_stdlib_schema = _validate_stdlib_schema


@lru_cache(maxsize=64)
def _compiled_validator(schema_json: str) -> Any:
    try:
        from jsonschema import Draft202012Validator
    except ModuleNotFoundError:
        return None
    schema = json.loads(schema_json)
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def _parse_structured(
    text: str,
    schema: dict[str, Any] | None,
    *,
    secrets: Sequence[str | None] = (),
) -> Any:
    if not text or not text.strip():
        raise ValueError("Model returned an empty response text")
    if schema is None:
        return None
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.removeprefix("```json").removeprefix("```").strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"Structured output was not valid JSON ({exc.msg} at line {exc.lineno} col {exc.colno})"
        ) from None
    canonical = json.dumps(schema, sort_keys=True, ensure_ascii=False)
    validator = _compiled_validator(canonical)
    if validator is not None:
        errors = sorted(
            validator.iter_errors(parsed), key=lambda err: str(list(err.path))
        )
        if errors:
            first = errors[0]
            path_redacted = _redact_repr(list(first.path), secrets=secrets)
            msg_redacted = _redact_text(first.message, secrets=secrets)
            raise ValueError(
                f"Structured output violated JSON Schema at {path_redacted}: {msg_redacted}"
            )
    else:
        try:
            _validate_stdlib_schema(parsed, schema, root=schema, secrets=secrets)
        except _DataValidationError as exc:
            path_redacted = _redact_repr(list(exc.path), secrets=secrets)
            detail_redacted = _redact_text(exc.detail, secrets=secrets)
            raise ValueError(
                f"Structured output violated JSON Schema at {path_redacted}: {detail_redacted}"
            ) from None
    return parsed


def _validate_request_messages_and_frames(
    request: InvokeRequest,
) -> list[dict[str, str]]:
    """Enforce consistent single-turn roles and placeholder counts across every backend."""
    if request.timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if request.image_detail is not None and request.image_detail not in (
        "low",
        "high",
        "auto",
        "original",
    ):
        raise ValueError(f"Unsupported image_detail: {request.image_detail!r}")
    if not request.messages:
        raise ValueError("InvokeRequest.messages must not be empty")

    normalized: list[dict[str, str]] = []
    user_count = 0
    non_user_placeholders = 0
    user_placeholders = 0
    for msg in request.messages:
        role = str(msg.get("role") or "")
        content = str(msg.get("content") or "")
        if role not in ("system", "developer", "user"):
            raise ValueError(f"Single-turn request does not accept role={role!r}")
        if role == "user":
            user_count += 1
            user_placeholders += content.count("<image>")
        else:
            non_user_placeholders += content.count("<image>")
        normalized.append({"role": role, "content": content})

    if user_count == 0:
        raise ValueError("InvokeRequest requires at least one user message")
    if non_user_placeholders > 0:
        raise ValueError("'<image>' placeholders are only allowed in user messages")
    if user_placeholders > 0 and user_placeholders != len(request.frames):
        raise ValueError(
            f"User messages contain {user_placeholders} '<image>' placeholders "
            f"but {len(request.frames)} CameraFrames were supplied"
        )
    return normalized


validate_request_messages_and_frames = _validate_request_messages_and_frames


def _split_instructions_and_user_blocks(
    request: InvokeRequest,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Split validated messages + CameraFrames into (base_instructions, developer_instructions, ordered_user_inputs)."""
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

    openai_user = build_openai_messages(
        user_messages,
        request.frames,
        max_image_edge=request.max_image_edge,
        jpeg_quality=request.jpeg_quality,
    )
    inputs: list[dict[str, Any]] = []
    for msg in openai_user:
        content = msg["content"]
        if isinstance(content, str):
            if content:
                inputs.append({"type": "text", "text": content})
            continue
        for block in content:
            if block["type"] == "text":
                inputs.append({"type": "text", "text": block["text"]})
            elif block["type"] == "image_url":
                item: dict[str, Any] = {
                    "type": "image",
                    "url": block["image_url"]["url"],
                }
                if request.image_detail:
                    item["detail"] = request.image_detail
                inputs.append(item)

    base_inst = "\n\n".join(system_parts) if system_parts else DEFAULT_BASE_INSTRUCTIONS
    dev_inst = "\n\n".join(dev_parts)
    return base_inst, dev_inst, inputs


def _render_cli_user_prompt(
    user_messages: Sequence[dict[str, str]], num_frames: int
) -> str:
    """Render user messages for CLI `-i` attachment mode while preserving exact image anchor positions."""
    total_placeholders = sum(m["content"].count("<image>") for m in user_messages)
    rendered_turns: list[str] = []
    img_idx = 0
    for msg in user_messages:
        text = msg["content"]
        if total_placeholders > 0:
            chunks = text.split("<image>")
            out_parts = [chunks[0]]
            for chunk in chunks[1:]:
                img_idx += 1
                out_parts.append(f"[image #{img_idx}]")
                out_parts.append(chunk)
            rendered_turns.append("".join(out_parts).strip())
        else:
            rendered_turns.append(text.strip())
    if total_placeholders == 0 and num_frames > 0:
        anchors = " ".join(f"[image #{i}]" for i in range(1, num_frames + 1))
        rendered_turns[-1] = f"{anchors}\n{rendered_turns[-1]}".strip()
    return "\n\n---\n\n".join(t for t in rendered_turns if t)


def _decode_data_url_bytes(data_url: str) -> tuple[str, bytes]:
    header, _, b64 = data_url.partition(",")
    if not header.startswith("data:") or not b64:
        raise ValueError("Expected base64 data URL")
    mime = header[5:].split(";", 1)[0].lower()
    ext = "png" if mime == "image/png" else "webp" if mime == "image/webp" else "jpg"
    return ext, base64.b64decode(b64, validate=True)


class HttpSingleCallInvoker:
    """Strict single-POST HTTP invoker for self-deployed vLLM/SGLang and OpenAI HTTP APIs."""

    mode = "single_call"

    def __init__(
        self,
        base_url: str,
        *,
        default_model: str = "",
        default_effort: str | None = None,
        api_key: str | None = None,
        wire_api: str = "chat",
        gate: RateGate | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        if wire_api not in ("chat", "responses"):
            raise ValueError("wire_api must be 'chat' or 'responses'")
        base, is_loopback = _validate_http_base_url(base_url)
        extra = dict(extra_body or {})
        forbidden = sorted(_PROTECTED_HTTP_BODY_KEYS.intersection(extra))
        if forbidden:
            raise ValueError(
                f"extra_body cannot override protected single_call keys: {forbidden}"
            )

        self.wire_api = wire_api
        self.backend = f"http_{wire_api}"
        self.default_model = default_model
        self.default_effort = default_effort
        self.api_key = api_key
        self.gate = gate
        self.extra_body = extra
        self._is_loopback = is_loopback

        suffix = "/chat/completions" if wire_api == "chat" else "/responses"
        if base.endswith(suffix):
            self.endpoint = base
        elif (
            base.endswith(("/v1", "/openai"))
            or re.search(r"/v\d+(?:alpha|beta)?$", base) is not None
        ):
            self.endpoint = base + suffix
        else:
            self.endpoint = base + "/v1" + suffix

    def _build_body(self, request: InvokeRequest, model: str) -> dict[str, Any]:
        normalized = _validate_request_messages_and_frames(request)
        temperature = 0.0 if request.temperature is None else float(request.temperature)
        max_tokens = 4096 if request.max_tokens is None else int(request.max_tokens)
        if max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")

        if self.wire_api == "chat":
            messages = build_openai_messages(
                normalized,
                request.frames,
                max_image_edge=request.max_image_edge,
                jpeg_quality=request.jpeg_quality,
            )
            if request.image_detail:
                for msg in messages:
                    if isinstance(msg.get("content"), list):
                        for block in msg["content"]:
                            if block.get("type") == "image_url":
                                block["image_url"]["detail"] = request.image_detail
            body: dict[str, Any] = dict(self.extra_body)
            body.update(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    "stream": False,
                }
            )
            effort = (
                request.effort if request.effort is not None else self.default_effort
            )
            if effort:
                body["reasoning_effort"] = effort
            if request.schema is not None:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": request.schema_name,
                        "strict": True,
                        "schema": request.schema,
                    },
                }
            return body

        base_inst, dev_inst, user_inputs = _split_instructions_and_user_blocks(request)
        instructions = f"{base_inst}\n\n{dev_inst}".strip() if dev_inst else base_inst
        resp_content: list[dict[str, Any]] = []
        for item in user_inputs:
            if item["type"] == "text":
                resp_content.append({"type": "input_text", "text": item["text"]})
            else:
                img_block: dict[str, Any] = {
                    "type": "input_image",
                    "image_url": item["url"],
                }
                if item.get("detail"):
                    img_block["detail"] = item["detail"]
                resp_content.append(img_block)
        body = dict(self.extra_body)
        body.update(
            {
                "model": model,
                "instructions": instructions,
                "input": [{"role": "user", "content": resp_content}],
                "tools": [],
                "tool_choice": "none",
                "max_output_tokens": max_tokens,
                "store": False,
            }
        )
        if request.temperature is not None:
            body["temperature"] = float(request.temperature)
        effort = request.effort if request.effort is not None else self.default_effort
        if effort:
            body["reasoning"] = {"effort": effort}
        if request.schema is not None:
            body["text"] = {
                "format": {
                    "type": "json_schema",
                    "name": request.schema_name,
                    "strict": True,
                    "schema": request.schema,
                }
            }
        return body

    def _build_opener(self) -> urllib.request.OpenerDirector:
        handlers: list[urllib.request.BaseHandler] = [_NoRedirectHandler()]
        if self._is_loopback:
            handlers.append(urllib.request.ProxyHandler({}))
        return urllib.request.build_opener(*handlers)

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        model = request.model or self.default_model
        if not model:
            raise ValueError("Model name is required for HttpSingleCallInvoker")
        body = self._build_body(request, model)
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        http_req = urllib.request.Request(
            self.endpoint,
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        opener = self._build_opener()
        ctx = self.gate if self.gate is not None else _NullContext()
        with ctx:
            t0 = time.perf_counter()
            try:
                with opener.open(http_req, timeout=request.timeout_s) as resp:
                    raw_body = resp.read().decode("utf-8", errors="replace")
                try:
                    raw = json.loads(raw_body)
                except json.JSONDecodeError:
                    raise RuntimeError(
                        f"HTTP non-JSON response from {self.endpoint}: {_redact_text(raw_body, secrets=(self.api_key,))}"
                    ) from None
            except urllib.error.HTTPError as exc:
                err_bytes = b""
                if exc.fp is not None:
                    with contextlib.suppress(OSError, ValueError):
                        err_bytes = exc.read(65536)
                err_text = _redact_text(
                    err_bytes.decode("utf-8", errors="replace"),
                    secrets=(self.api_key,),
                )
                reason_text = _redact_text(
                    str(exc.reason),
                    secrets=(self.api_key,),
                )
                raise RuntimeError(
                    f"HTTP {exc.code} from {self.endpoint}: {err_text or reason_text}"
                ) from None
            except urllib.error.URLError as exc:
                reason_text = _redact_text(
                    str(exc.reason),
                    secrets=(self.api_key,),
                )
                raise RuntimeError(
                    f"HTTP transport error from {self.endpoint}: {reason_text}"
                ) from None
            latency_s = time.perf_counter() - t0

        if not isinstance(raw, dict):
            raise TypeError("HTTP response payload must be a JSON object")
        if raw.get("error"):
            raise RuntimeError(
                f"HTTP response contained error object: {_redact_repr(raw['error'], secrets=(self.api_key,))}"
            )

        if self.wire_api == "chat":
            choices = raw.get("choices")
            if not isinstance(choices, list) or len(choices) != 1:
                raise RuntimeError(
                    "HTTP chat single_call expected exactly 1 choice in response"
                )
            choice = choices[0]
            if not isinstance(choice, dict):
                raise TypeError("HTTP chat choice must be a JSON object")
            finish_reason = choice.get("finish_reason")
            if finish_reason != "stop":
                raise RuntimeError(
                    f"HTTP chat response finished with non-stop reason: {_redact_repr(finish_reason, secrets=(self.api_key,))}"
                )
            msg = choice.get("message")
            if not isinstance(msg, dict):
                raise RuntimeError("HTTP chat choice missing message object")
            if msg.get("tool_calls") or msg.get("function_call"):
                raise RuntimeError(
                    "Unexpected tool/function call in single_call HTTP chat response"
                )
            if msg.get("refusal"):
                raise RuntimeError(
                    f"Model refused request: {_redact_repr(msg['refusal'], secrets=(self.api_key,))}"
                )
            content_val = msg.get("content")
            if not isinstance(content_val, str):
                raise RuntimeError("HTTP chat message content must be a string")
            text = content_val
            reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
            u = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
            p_details = (
                u.get("prompt_tokens_details")
                if isinstance(u.get("prompt_tokens_details"), dict)
                else {}
            )
            c_details = (
                u.get("completion_tokens_details")
                if isinstance(u.get("completion_tokens_details"), dict)
                else {}
            )
            sec_tuple = (self.api_key,)
            inv_u = ["usage" in raw and not isinstance(raw.get("usage"), dict)]
            if "prompt_tokens_details" in u and not isinstance(
                u.get("prompt_tokens_details"), (dict, type(None))
            ):
                inv_u[0] = True
            if "completion_tokens_details" in u and not isinstance(
                u.get("completion_tokens_details"), (dict, type(None))
            ):
                inv_u[0] = True
            usage = TokenUsage(
                input_tokens=_usage_aliased_opt_int(
                    u,
                    ("prompt_tokens", "input_tokens", "inputTokens", "promptTokens"),
                    invalid_box=inv_u,
                    allow_null_single=False,
                    field="prompt_tokens",
                    secrets=sec_tuple,
                ),
                cached_input_tokens=_usage_aliased_opt_int(
                    p_details,
                    ("cached_tokens", "cached_input_tokens", "cachedInputTokens"),
                    invalid_box=inv_u,
                    field="cached_tokens",
                    secrets=sec_tuple,
                ),
                cache_write_input_tokens=_usage_aliased_opt_int(
                    p_details,
                    (
                        "cache_creation_input_tokens",
                        "cache_write_tokens",
                        "cache_write_input_tokens",
                        "cacheWriteInputTokens",
                    ),
                    invalid_box=inv_u,
                    field="cache_write_tokens",
                    secrets=sec_tuple,
                ),
                output_tokens=_usage_aliased_opt_int(
                    u,
                    ("completion_tokens", "output_tokens", "outputTokens"),
                    invalid_box=inv_u,
                    allow_null_single=False,
                    field="completion_tokens",
                    secrets=sec_tuple,
                ),
                reasoning_output_tokens=_usage_aliased_opt_int(
                    c_details,
                    (
                        "reasoning_tokens",
                        "reasoning_output_tokens",
                        "reasoningOutputTokens",
                    ),
                    invalid_box=inv_u,
                    field="reasoning_tokens",
                    secrets=sec_tuple,
                ),
                total_tokens=_usage_aliased_opt_int(
                    u,
                    ("total_tokens", "totalTokens"),
                    invalid_box=inv_u,
                    allow_null_single=False,
                    field="total_tokens",
                    secrets=sec_tuple,
                ),
                invalid=inv_u[0],
            )
        else:
            status = raw.get("status")
            if status != "completed":
                raise RuntimeError(
                    f"Responses API ended with status={_redact_repr(status, secrets=(self.api_key,))}, "
                    f"incomplete={_redact_repr(raw.get('incomplete_details'), secrets=(self.api_key,))}"
                )
            if raw.get("incomplete_details"):
                raise RuntimeError(
                    f"Responses API returned incomplete output: {_redact_repr(raw['incomplete_details'], secrets=(self.api_key,))}"
                )
            output_items = raw.get("output")
            if not isinstance(output_items, list) or not output_items:
                raise RuntimeError(
                    "Responses API 'output' field must be a non-empty list"
                )
            texts: list[str] = []
            reasonings: list[str] = []
            for item in output_items:
                if not isinstance(item, dict):
                    raise TypeError("Invalid item in Responses API output")
                if item.get("status") not in (None, "completed"):
                    raise RuntimeError(
                        f"Responses API item incomplete with status={_redact_repr(item.get('status'), secrets=(self.api_key,))}"
                    )
                itype = item.get("type")
                if itype == "message":
                    content_parts = item.get("content")
                    if not isinstance(content_parts, list) or not content_parts:
                        raise RuntimeError(
                            "Responses API message item missing content list"
                        )
                    for part in content_parts:
                        if not isinstance(part, dict):
                            raise TypeError(
                                "Responses API content block must be a dict"
                            )
                        ptype = part.get("type")
                        if ptype == "refusal":
                            raise RuntimeError(
                                f"Model refused request: {_redact_repr(part.get('refusal'), secrets=(self.api_key,))}"
                            )
                        if ptype in ("output_text", "text"):
                            tval = part.get("text")
                            if not isinstance(tval, str):
                                raise RuntimeError(
                                    "Responses API text block missing string text"
                                )
                            texts.append(tval)
                        else:
                            raise RuntimeError(
                                f"Unexpected content block {_redact_repr(ptype, secrets=(self.api_key,))} in Responses API message"
                            )
                elif itype == "reasoning":
                    for part in item.get("summary") or ():
                        if isinstance(part, dict) and part.get("text"):
                            reasonings.append(str(part["text"]))
                else:
                    raise RuntimeError(
                        f"Unexpected non-message item {_redact_repr(itype, secrets=(self.api_key,))} in single_call Responses output"
                    )
            if not texts:
                raise RuntimeError("Responses API output contained no message text")
            text = "\n".join(texts)
            reasoning = "\n".join(reasonings)
            u = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
            in_details = (
                u.get("input_tokens_details")
                if isinstance(u.get("input_tokens_details"), dict)
                else {}
            )
            out_details = (
                u.get("output_tokens_details")
                if isinstance(u.get("output_tokens_details"), dict)
                else {}
            )
            sec_tuple = (self.api_key,)
            inv_u = ["usage" in raw and not isinstance(raw.get("usage"), dict)]
            if "input_tokens_details" in u and not isinstance(
                u.get("input_tokens_details"), (dict, type(None))
            ):
                inv_u[0] = True
            if "output_tokens_details" in u and not isinstance(
                u.get("output_tokens_details"), (dict, type(None))
            ):
                inv_u[0] = True
            usage = TokenUsage(
                input_tokens=_usage_aliased_opt_int(
                    u,
                    ("input_tokens", "prompt_tokens", "inputTokens", "promptTokens"),
                    invalid_box=inv_u,
                    allow_null_single=False,
                    field="input_tokens",
                    secrets=sec_tuple,
                ),
                cached_input_tokens=_usage_aliased_opt_int(
                    in_details,
                    ("cached_tokens", "cached_input_tokens", "cachedInputTokens"),
                    invalid_box=inv_u,
                    field="cached_tokens",
                    secrets=sec_tuple,
                ),
                cache_write_input_tokens=_usage_aliased_opt_int(
                    in_details,
                    (
                        "cache_write_tokens",
                        "cache_creation_input_tokens",
                        "cache_write_input_tokens",
                        "cacheWriteInputTokens",
                    ),
                    invalid_box=inv_u,
                    field="cache_write_tokens",
                    secrets=sec_tuple,
                ),
                output_tokens=_usage_aliased_opt_int(
                    u,
                    ("output_tokens", "completion_tokens", "outputTokens"),
                    invalid_box=inv_u,
                    allow_null_single=False,
                    field="output_tokens",
                    secrets=sec_tuple,
                ),
                reasoning_output_tokens=_usage_aliased_opt_int(
                    out_details,
                    (
                        "reasoning_tokens",
                        "reasoning_output_tokens",
                        "reasoningOutputTokens",
                    ),
                    invalid_box=inv_u,
                    field="reasoning_tokens",
                    secrets=sec_tuple,
                ),
                total_tokens=_usage_aliased_opt_int(
                    u,
                    ("total_tokens", "totalTokens"),
                    invalid_box=inv_u,
                    allow_null_single=False,
                    field="total_tokens",
                    secrets=sec_tuple,
                ),
                invalid=inv_u[0],
            )

        data = _parse_structured(text, request.schema, secrets=(self.api_key,))
        return InvokeResult(
            text=text,
            data=data,
            reasoning=reasoning,
            usage=usage,
            latency_s=latency_s,
            attempts=1,
            backend=self.backend,
            mode=self.mode,
            request_id=raw.get("id"),
        )


class CodexAppServerInvoker:
    """Keyless persistent single-call invoker using `codex app-server` + `isolatedDynamicTools`."""

    mode = "single_call"
    backend = "codex_app_server"

    def __init__(
        self,
        *,
        default_model: str = "gpt-6.3-astra",
        default_effort: str | None = None,
        command: Sequence[str] = ("codex", "app-server"),
        gate: RateGate | None = None,
        allow_transport_reconnects: bool = False,
    ) -> None:
        self.default_model = default_model
        self.default_effort = default_effort
        self._command = list(command)
        self.gate = gate
        self.allow_transport_reconnects = allow_transport_reconnects
        self._io_lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._pgid: int | None = None
        self._stdout_buf = bytearray()
        self._tmpdir: tempfile.TemporaryDirectory[str] | None = None
        self._stderr_lines: deque[str] = deque(maxlen=40)
        self._stderr_stop: threading.Event | None = None
        self._stderr_thread: threading.Thread | None = None
        self._pending_notifications: deque[dict[str, Any]] = deque()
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
        self._pending_notifications.clear()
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
            self._rpc_locked(
                "initialize",
                {
                    "clientInfo": {"name": "wmllm-invoke", "version": "1"},
                    "capabilities": {"experimentalApi": True},
                },
                deadline=deadline,
            )
            self._send_locked(
                {"method": "initialized", "params": {}}, deadline=deadline
            )
        except BaseException:
            self._close_locked(force=True)
            raise
        return proc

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
                    raise TimeoutError(f"Codex app-server timed out ({stderr_info})")
                try:
                    written = os.write(fd, view[offset:])
                except BlockingIOError:
                    continue
                except OSError as exc:
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise RuntimeError(
                        f"Codex app-server stdin write failed ({stderr_info})"
                    ) from exc
                if written <= 0:
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise RuntimeError(
                        f"Codex app-server closed stdin unexpectedly ({stderr_info})"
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
                    raw_bytes = bytes(self._stdout_buf[:nl])
                    del self._stdout_buf[: nl + 1]
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0 or not sel.select(timeout=remaining):
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise TimeoutError(f"Codex app-server timed out ({stderr_info})")
                try:
                    chunk = os.read(fd, 65536)
                except BlockingIOError:
                    continue
                except OSError as exc:
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    raise RuntimeError(
                        f"Codex app-server stdout read failed ({stderr_info})"
                    ) from exc
                if not chunk:
                    stderr_info = self._stderr_tail()
                    self._close_locked(force=True)
                    if time.monotonic() >= deadline:
                        raise TimeoutError(
                            f"Codex app-server timed out ({stderr_info})"
                        )
                    raise RuntimeError(
                        f"Codex app-server closed unexpectedly ({stderr_info})"
                    )
                self._stdout_buf.extend(chunk)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            self._close_locked(force=True)
            raise RuntimeError(
                "Codex app-server emitted invalid JSON-RPC frame"
            ) from None
        if not isinstance(parsed, dict):
            self._close_locked(force=True)
            raise TypeError("Codex app-server emitted non-object JSON-RPC frame")
        return parsed

    def _next_notification_locked(self, deadline: float) -> dict[str, Any]:
        if self._pending_notifications:
            return self._pending_notifications.popleft()
        return self._readline_raw_locked(deadline)

    def _precheck_notification_locked(self, msg: dict[str, Any]) -> None:
        """Validate notification allowlist, structure, and ID invariants immediately upon arrival."""
        method = msg.get("method")
        if not isinstance(method, str) or not method:
            raise RuntimeError("Codex single_call received notification without method")
        safe_method = _redact_text(method, limit=120)
        if "params" not in msg or not isinstance(msg["params"], dict):
            raise RuntimeError(
                f"Codex single_call {safe_method} params must be an object"
            )
        if (
            method not in _ALLOWED_THREAD_APP_NOTIFICATIONS
            and method not in _DIAGNOSTIC_APP_NOTIFICATIONS
            and method not in _BENIGN_GLOBAL_APP_NOTIFICATIONS
        ):
            raise RuntimeError(
                f"Unexpected notification method in single_call: {safe_method}"
            )
        params = msg["params"]

        # 1) Universal thread / threadId validation across ALL notifications
        if method == "thread/started" or "thread" in params:
            thr_obj = params.get("thread")
            if not isinstance(thr_obj, dict):
                raise RuntimeError(f"Codex single_call {method} missing thread object")
            thr_obj_id = thr_obj.get("id")
            if not isinstance(thr_obj_id, str) or not thr_obj_id:
                raise RuntimeError(f"Codex single_call {method} invalid thread.id")
            if "threadId" in params:
                p_thrid = params["threadId"]
                if not isinstance(p_thrid, str) or not p_thrid:
                    raise RuntimeError(f"Codex single_call {method} invalid threadId")
                if p_thrid != thr_obj_id:
                    raise RuntimeError(
                        f"Codex single_call {method} threadId mismatched thread.id"
                    )
        notif_thread_id = params.get("threadId")
        if (
            "threadId" in params
            and notif_thread_id is not None
            and (not isinstance(notif_thread_id, str) or not notif_thread_id)
        ):
            raise RuntimeError(f"Codex single_call {method} invalid threadId")

        # 2) Universal turn / turnId validation across ALL notifications (including error/warning!)
        if method in ("turn/started", "turn/completed") or "turn" in params:
            turn_obj = params.get("turn")
            if not isinstance(turn_obj, dict):
                raise RuntimeError(f"Codex single_call {method} missing turn object")
            t_id = turn_obj.get("id")
            if not isinstance(t_id, str) or not t_id:
                raise RuntimeError(f"Codex single_call {method} invalid turn.id")
            if "turnId" in params:
                p_tid = params["turnId"]
                if not isinstance(p_tid, str) or not p_tid:
                    raise RuntimeError(f"Codex single_call {method} invalid turnId")
                if p_tid != t_id:
                    raise RuntimeError(
                        f"Codex single_call {method} turnId mismatched turn.id"
                    )
        elif (
            "turnId" in params
            and params["turnId"] is not None
            and (not isinstance(params["turnId"], str) or not params["turnId"])
        ):
            raise RuntimeError(f"Codex single_call {method} invalid turnId")

        # 3) Scope-specific threadId requirement and global diagnostic gate
        if method == "thread/started":
            return
        if method in _DIAGNOSTIC_APP_NOTIFICATIONS:
            if notif_thread_id is None:
                err_msg = str(
                    (params.get("error") or {}).get("message")
                    or params.get("message")
                    or params.get("summary")
                    or ""
                )
                is_transient = (
                    "Reconnecting" in err_msg
                    or "Falling back from WebSockets" in err_msg
                )
                if method in ("warning", "configWarning") and not is_transient:
                    return
                if is_transient and self.allow_transport_reconnects:
                    return
                raise RuntimeError(
                    f"Codex app-server error in single_call: {_redact_text(err_msg)}"
                )
            return
        if method in _BENIGN_GLOBAL_APP_NOTIFICATIONS:
            return
        if not isinstance(notif_thread_id, str) or not notif_thread_id:
            raise RuntimeError(
                f"Codex single_call {method} missing or invalid threadId"
            )

    def _rpc_locked(
        self, method: str, params: Any, *, deadline: float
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
                    f"Rejected unexpected server RPC request during {method}: {_redact_text(str(msg['method']), limit=120)}"
                )
            if "method" in msg and "id" not in msg:
                self._precheck_notification_locked(msg)
                self._pending_notifications.append(msg)
                continue
            if msg.get("id") == req_id:
                if "error" in msg:
                    raise RuntimeError(
                        f"Codex app-server {method} failed: {_redact_text(json.dumps(msg['error'], ensure_ascii=False))}"
                    )
                if "result" not in msg or not isinstance(msg["result"], dict):
                    raise RuntimeError(
                        f"Codex app-server {method} missing valid object result"
                    )
                return msg["result"]
            raise RuntimeError(
                f"Unexpected JSON-RPC response id={_redact_repr(msg.get('id'))} while awaiting {method}"
            )

    def read_rate_limits(self, timeout_s: float = 15.0) -> dict[str, Any]:
        """Query official account rate-limit / 7-day quota percentage without model tokens."""
        if timeout_s <= 0:
            raise ValueError("timeout_s must be positive")
        with self._io_lock:
            self._ensure_started_locked(timeout_s)
            try:
                return self._rpc_locked(
                    "account/rateLimits/read",
                    None,
                    deadline=time.monotonic() + timeout_s,
                )
            except BaseException:
                self._close_locked(force=True)
                raise

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        if request.temperature is not None or request.max_tokens is not None:
            raise ValueError(
                "CodexAppServerInvoker does not accept custom temperature or max_tokens overrides; "
                "leave them as None to preserve exact cross-backend parameter semantics"
            )
        model = request.model or self.default_model
        if not model:
            raise ValueError("Model name is required for CodexAppServerInvoker")
        base_inst, dev_inst, user_inputs = _split_instructions_and_user_blocks(request)

        ctx = self.gate if self.gate is not None else _NullContext()
        with ctx, self._io_lock:
            self._ensure_started_locked(request.timeout_s)
            t0 = time.perf_counter()
            deadline = time.monotonic() + request.timeout_s
            try:
                thread_res = self._rpc_locked(
                    "thread/start",
                    {
                        "model": model,
                        "ephemeral": True,
                        "isolatedDynamicTools": True,
                        "dynamicTools": [],
                        "environments": [],
                        "baseInstructions": base_inst,
                        "developerInstructions": dev_inst,
                    },
                    deadline=deadline,
                )
                if thread_res.get("isolatedDynamicTools") is not True:
                    raise RuntimeError(
                        "Codex app-server did not confirm isolatedDynamicTools=True"
                    )
                thread_id = (thread_res.get("thread") or {}).get("id")
                if not isinstance(thread_id, str) or not thread_id:
                    raise RuntimeError("Codex app-server returned empty thread.id")

                turn_params: dict[str, Any] = {
                    "threadId": thread_id,
                    "input": user_inputs,
                    "environments": [],
                }
                effort = (
                    request.effort
                    if request.effort is not None
                    else self.default_effort
                )
                if effort:
                    turn_params["effort"] = effort
                if request.schema is not None:
                    turn_params["outputSchema"] = request.schema

                turn_res = self._rpc_locked(
                    "turn/start", turn_params, deadline=deadline
                )
                turn_id = (turn_res.get("turn") or {}).get("id")
                if not isinstance(turn_id, str) or not turn_id:
                    raise RuntimeError("Codex app-server returned empty turn.id")

                usage_dict: dict[str, Any] | None = None
                app_usage_invalid = False
                started_agent_messages = 0
                agent_message_id: str | None = None
                streamed_messages: list[str] = []
                streamed_reasoning: list[str] = []
                reconnects = 0
                completed_turn: dict[str, Any] | None = None

                def _record_agent_msg_id(item_obj: dict[str, Any]) -> None:
                    nonlocal agent_message_id
                    if "id" not in item_obj:
                        return
                    raw_id = item_obj["id"]
                    if not isinstance(raw_id, str) or not raw_id:
                        raise RuntimeError(
                            "Codex single_call agentMessage id must be a non-empty string"
                        )
                    if agent_message_id is None:
                        agent_message_id = raw_id
                    elif raw_id != agent_message_id:
                        raise RuntimeError(
                            f"Codex single_call saw mismatched agentMessage IDs: {_redact_repr(agent_message_id)} vs {_redact_repr(raw_id)}"
                        )

                def _validate_optional_item_id(item_obj: dict[str, Any]) -> str | None:
                    if "id" not in item_obj:
                        return None
                    raw_id = item_obj["id"]
                    if not isinstance(raw_id, str) or not raw_id:
                        raise RuntimeError(
                            "Codex single_call item.id must be a non-empty string"
                        )
                    return raw_id

                while completed_turn is None:
                    msg = self._next_notification_locked(deadline)
                    method = msg.get("method")
                    if method and "id" in msg:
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
                        raise RuntimeError(
                            f"Rejected unexpected server tool/approval request: {_redact_text(str(method), limit=120)}"
                        )
                    if not method:
                        raise RuntimeError(
                            "Unexpected non-notification JSON-RPC frame during turn stream"
                        )
                    self._precheck_notification_locked(msg)
                    params = msg["params"]
                    if method == "thread/started":
                        continue

                    notif_thread_id = params.get("threadId")
                    if method in ("error", "warning", "configWarning"):
                        if notif_thread_id not in (None, thread_id):
                            continue
                    elif method in _BENIGN_GLOBAL_APP_NOTIFICATIONS:
                        if notif_thread_id not in (None, thread_id):
                            continue
                        if notif_thread_id is None:
                            continue
                    elif notif_thread_id != thread_id:
                        continue

                    if method in ("turn/started", "turn/completed") or "turn" in params:
                        turn_obj = params["turn"]
                        t_id = turn_obj["id"]
                        if t_id != turn_id:
                            continue
                        if method == "turn/started":
                            continue
                        if method == "turn/completed":
                            completed_turn = turn_obj
                            continue

                    notif_turn_id = params.get("turnId")
                    if (
                        "turnId" in params
                        and notif_turn_id is not None
                        and notif_turn_id != turn_id
                    ):
                        continue

                    if method == "thread/tokenUsage/updated":
                        if notif_turn_id != turn_id:
                            raise RuntimeError(
                                "Codex single_call thread/tokenUsage/updated missing turnId"
                            )
                        raw_tu = params.get("tokenUsage")
                        if "tokenUsage" in params and not isinstance(raw_tu, dict):
                            app_usage_invalid = True
                            usage_dict = None
                        elif isinstance(raw_tu, dict):
                            has_bad_sub = (
                                "last" in raw_tu
                                and not isinstance(raw_tu["last"], dict)
                            ) or (
                                "total" in raw_tu
                                and not isinstance(raw_tu["total"], dict)
                            )
                            for sub_cand in (raw_tu.get("last"), raw_tu.get("total")):
                                if isinstance(sub_cand, dict):
                                    sub_inv = [False]
                                    s_in = _usage_aliased_opt_int(
                                        sub_cand,
                                        ("inputTokens", "input_tokens", "promptTokens"),
                                        invalid_box=sub_inv,
                                        allow_null_single=False,
                                    )
                                    s_ca = _usage_aliased_opt_int(
                                        sub_cand,
                                        ("cachedInputTokens", "cached_input_tokens"),
                                        invalid_box=sub_inv,
                                    )
                                    s_cw = _usage_aliased_opt_int(
                                        sub_cand,
                                        (
                                            "cacheWriteInputTokens",
                                            "cache_write_input_tokens",
                                        ),
                                        invalid_box=sub_inv,
                                    )
                                    s_out = _usage_aliased_opt_int(
                                        sub_cand,
                                        ("outputTokens", "output_tokens"),
                                        invalid_box=sub_inv,
                                        allow_null_single=False,
                                    )
                                    s_re = _usage_aliased_opt_int(
                                        sub_cand,
                                        (
                                            "reasoningOutputTokens",
                                            "reasoning_output_tokens",
                                        ),
                                        invalid_box=sub_inv,
                                    )
                                    s_tot = _usage_aliased_opt_int(
                                        sub_cand,
                                        ("totalTokens", "total_tokens"),
                                        invalid_box=sub_inv,
                                        allow_null_single=False,
                                    )
                                    if sub_inv[0] or (
                                        sub_cand
                                        and not is_valid_single_call_usage(
                                            TokenUsage(
                                                input_tokens=s_in,
                                                cached_input_tokens=s_ca,
                                                cache_write_input_tokens=s_cw,
                                                output_tokens=s_out,
                                                reasoning_output_tokens=s_re,
                                                total_tokens=s_tot,
                                            )
                                        )[0]
                                    ):
                                        has_bad_sub = True
                            if has_bad_sub:
                                app_usage_invalid = True
                                usage_dict = None
                            elif not app_usage_invalid:
                                candidate = (
                                    raw_tu["last"]
                                    if isinstance(raw_tu.get("last"), dict)
                                    and raw_tu["last"]
                                    else raw_tu.get("total")
                                    if isinstance(raw_tu.get("total"), dict)
                                    else raw_tu.get("last")
                                )
                                if isinstance(candidate, dict):
                                    usage_dict = candidate
                    elif method == "item/completed":
                        if notif_turn_id != turn_id:
                            raise RuntimeError(
                                "Codex single_call item/completed missing turnId"
                            )
                        item = params.get("item")
                        if not isinstance(item, dict):
                            raise RuntimeError(
                                "Codex single_call item/completed missing item object"
                            )
                        itype = item.get("type")
                        if itype == "agentMessage":
                            _record_agent_msg_id(item)
                            streamed_messages.append(str(item.get("text") or ""))
                        elif itype == "reasoning":
                            _validate_optional_item_id(item)
                            summary = item.get("summary") or ()
                            if isinstance(summary, list):
                                streamed_reasoning.extend(str(s) for s in summary if s)
                        elif (
                            itype == "error"
                            and self.allow_transport_reconnects
                            and (
                                "Falling back from WebSockets"
                                in str(item.get("message") or "")
                                or "Reconnecting" in str(item.get("message") or "")
                            )
                        ):
                            reconnects += 1
                        elif itype not in ("userMessage", "hookPrompt"):
                            raise RuntimeError(
                                f"Unexpected non-message item in single_call: {_redact_repr(itype)}"
                            )
                    elif method in ("item/started", "item/updated"):
                        if notif_turn_id != turn_id:
                            raise RuntimeError(
                                f"Codex single_call {method} missing turnId"
                            )
                        item = params.get("item")
                        if not isinstance(item, dict):
                            raise RuntimeError(
                                f"Codex single_call {method} missing item object"
                            )
                        itype = item.get("type")
                        if (
                            itype == "error"
                            and self.allow_transport_reconnects
                            and (
                                "Falling back from WebSockets"
                                in str(item.get("message") or "")
                                or "Reconnecting" in str(item.get("message") or "")
                            )
                        ):
                            continue
                        if itype not in (
                            "userMessage",
                            "hookPrompt",
                            "agentMessage",
                            "reasoning",
                        ):
                            raise RuntimeError(
                                f"Unexpected tool/action item started in single_call: {_redact_repr(itype)}"
                            )
                        if itype == "agentMessage":
                            _record_agent_msg_id(item)
                        else:
                            _validate_optional_item_id(item)
                        if method == "item/started" and itype == "agentMessage":
                            started_agent_messages += 1
                            if started_agent_messages > 1:
                                raise RuntimeError(
                                    "Codex single_call started more than 1 agentMessage"
                                )
                    elif method == "item/agentMessage/delta":
                        if notif_turn_id != turn_id:
                            raise RuntimeError(
                                "Codex single_call item/agentMessage/delta missing turnId"
                            )
                        if "item" in params:
                            item = params["item"]
                            if (
                                not isinstance(item, dict)
                                or item.get("type") != "agentMessage"
                            ):
                                raise RuntimeError(
                                    "Codex single_call item/agentMessage/delta invalid item"
                                )
                            _record_agent_msg_id(item)
                        raw_item_id = params.get("itemId")
                        if not isinstance(raw_item_id, str) or not raw_item_id:
                            raise RuntimeError(
                                "Codex single_call item/agentMessage/delta invalid itemId"
                            )
                        _record_agent_msg_id({"id": raw_item_id})
                        if not isinstance(params.get("delta"), str):
                            raise RuntimeError(
                                "Codex single_call item/agentMessage/delta invalid delta"
                            )
                    elif method in (
                        "item/reasoning/summaryTextDelta",
                        "item/reasoning/summaryPartAdded",
                        "item/reasoning/textDelta",
                    ):
                        if notif_turn_id != turn_id:
                            raise RuntimeError(
                                f"Codex single_call {method} missing turnId"
                            )
                        r_emb_id: str | None = None
                        if "item" in params:
                            r_item = params["item"]
                            if (
                                not isinstance(r_item, dict)
                                or r_item.get("type") != "reasoning"
                            ):
                                raise RuntimeError(
                                    f"Codex single_call {method} invalid item"
                                )
                            r_emb_id = _validate_optional_item_id(r_item)
                        r_id = params.get("itemId")
                        if not isinstance(r_id, str) or not r_id:
                            raise RuntimeError(
                                f"Codex single_call {method} invalid itemId"
                            )
                        if r_emb_id is not None and r_emb_id != r_id:
                            raise RuntimeError(
                                f"Codex single_call {method} item.id mismatched itemId"
                            )
                        for idx_kw in ("summaryIndex", "contentIndex"):
                            if idx_kw in params:
                                idx_val = params[idx_kw]
                                if (
                                    not isinstance(idx_val, int)
                                    or isinstance(idx_val, bool)
                                    or idx_val < 0
                                ):
                                    raise RuntimeError(
                                        f"Codex single_call {method} invalid {idx_kw}"
                                    )
                        if method == "item/reasoning/summaryPartAdded":
                            if "delta" in params and not isinstance(
                                params["delta"], str
                            ):
                                raise RuntimeError(
                                    f"Codex single_call {method} invalid delta"
                                )
                        elif not isinstance(params.get("delta"), str):
                            raise RuntimeError(
                                f"Codex single_call {method} invalid delta"
                            )
                    elif method.startswith("item/"):
                        raise RuntimeError(
                            f"Unexpected item notification in single_call: {method}"
                        )
                    elif method in (
                        "turn/diff/updated",
                        "turn/plan/updated",
                        "autoApprovalReview/strictReviewRequired",
                        "guardianWarning",
                    ):
                        raise RuntimeError(
                            f"Unexpected tool/plan notification in single_call: {method}"
                        )
                    elif method in ("error", "warning", "configWarning"):
                        err_msg = str(
                            (params.get("error") or {}).get("message")
                            or params.get("message")
                            or params.get("summary")
                            or ""
                        )
                        is_transient = (
                            "Reconnecting" in err_msg
                            or "Falling back from WebSockets" in err_msg
                        )
                        if is_transient and self.allow_transport_reconnects:
                            reconnects += 1
                            continue
                        if method in ("warning", "configWarning") and not is_transient:
                            continue
                        raise RuntimeError(
                            f"Codex app-server error in single_call: {_redact_text(err_msg)}"
                        )

                latency_s = time.perf_counter() - t0

                status = completed_turn.get("status")
                if status != "completed":
                    raise RuntimeError(
                        f"Codex single_call turn ended with status={_redact_repr(status)}, "
                        f"error={_redact_text(str(completed_turn.get('error')))}"
                    )

                raw_turn_items = completed_turn.get("items")
                if raw_turn_items is not None and not isinstance(raw_turn_items, list):
                    raise RuntimeError(
                        "Codex single_call turn/completed items must be a list"
                    )
                turn_texts: list[str] = []
                turn_reasonings: list[str] = []
                for item in raw_turn_items or ():
                    if not isinstance(item, dict):
                        raise TypeError(
                            "Codex single_call turn/completed items must contain only objects"
                        )
                    itype = item.get("type")
                    if itype == "agentMessage":
                        _record_agent_msg_id(item)
                        turn_texts.append(str(item.get("text") or ""))
                    elif itype == "reasoning":
                        _validate_optional_item_id(item)
                        summary = item.get("summary") or ()
                        if isinstance(summary, list):
                            turn_reasonings.extend(str(s) for s in summary if s)
                    elif (
                        itype == "error"
                        and self.allow_transport_reconnects
                        and (
                            "Falling back from WebSockets"
                            in str(item.get("message") or "")
                            or "Reconnecting" in str(item.get("message") or "")
                        )
                    ):
                        continue
                    elif itype not in ("userMessage", "hookPrompt"):
                        raise RuntimeError(
                            f"Unexpected tool/action item in single_call turn: {_redact_repr(itype)}"
                        )

                if len(streamed_messages) > 1 or len(turn_texts) > 1:
                    raise RuntimeError(
                        "Codex single_call emitted multiple agentMessage items "
                        f"(streamed={len(streamed_messages)}, final={len(turn_texts)})"
                    )
                if turn_texts and streamed_messages and turn_texts != streamed_messages:
                    raise RuntimeError(
                        "Codex single_call streamed agentMessage mismatched final turn items"
                    )
                final_texts = turn_texts or streamed_messages
                if len(final_texts) != 1:
                    raise RuntimeError(
                        f"Codex single_call expected exactly 1 agentMessage, got {len(final_texts)}"
                    )
                text = final_texts[0]
                reasoning = "\n".join(turn_reasonings or streamed_reasoning)
                if isinstance(completed_turn, dict) and "usage" in completed_turn:
                    ct_u = completed_turn["usage"]
                    if not isinstance(ct_u, dict):
                        app_usage_invalid = True
                    else:
                        ct_inv = [False]
                        c_in = _usage_aliased_opt_int(
                            ct_u,
                            ("inputTokens", "input_tokens", "promptTokens"),
                            invalid_box=ct_inv,
                            allow_null_single=False,
                        )
                        c_ca = _usage_aliased_opt_int(
                            ct_u,
                            ("cachedInputTokens", "cached_input_tokens"),
                            invalid_box=ct_inv,
                        )
                        c_cw = _usage_aliased_opt_int(
                            ct_u,
                            ("cacheWriteInputTokens", "cache_write_input_tokens"),
                            invalid_box=ct_inv,
                        )
                        c_out = _usage_aliased_opt_int(
                            ct_u,
                            ("outputTokens", "output_tokens"),
                            invalid_box=ct_inv,
                            allow_null_single=False,
                        )
                        c_re = _usage_aliased_opt_int(
                            ct_u,
                            ("reasoningOutputTokens", "reasoning_output_tokens"),
                            invalid_box=ct_inv,
                        )
                        c_tot = _usage_aliased_opt_int(
                            ct_u,
                            ("totalTokens", "total_tokens"),
                            invalid_box=ct_inv,
                            allow_null_single=False,
                        )
                        if ct_inv[0] or (
                            ct_u
                            and not is_valid_single_call_usage(
                                TokenUsage(
                                    input_tokens=c_in,
                                    cached_input_tokens=c_ca,
                                    cache_write_input_tokens=c_cw,
                                    output_tokens=c_out,
                                    reasoning_output_tokens=c_re,
                                    total_tokens=c_tot,
                                )
                            )[0]
                        ):
                            app_usage_invalid = True
                        elif usage_dict is None and not app_usage_invalid:
                            usage_dict = ct_u
                u = (usage_dict or {}) if not app_usage_invalid else {}
                inv_u = [app_usage_invalid]
                usage = TokenUsage(
                    input_tokens=_usage_aliased_opt_int(
                        u,
                        ("inputTokens", "input_tokens", "promptTokens"),
                        invalid_box=inv_u,
                        allow_null_single=False,
                    ),
                    cached_input_tokens=_usage_aliased_opt_int(
                        u,
                        ("cachedInputTokens", "cached_input_tokens"),
                        invalid_box=inv_u,
                    ),
                    cache_write_input_tokens=_usage_aliased_opt_int(
                        u,
                        ("cacheWriteInputTokens", "cache_write_input_tokens"),
                        invalid_box=inv_u,
                    ),
                    output_tokens=_usage_aliased_opt_int(
                        u,
                        ("outputTokens", "output_tokens"),
                        invalid_box=inv_u,
                        allow_null_single=False,
                    ),
                    reasoning_output_tokens=_usage_aliased_opt_int(
                        u,
                        ("reasoningOutputTokens", "reasoning_output_tokens"),
                        invalid_box=inv_u,
                    ),
                    total_tokens=_usage_aliased_opt_int(
                        u,
                        ("totalTokens", "total_tokens"),
                        invalid_box=inv_u,
                        allow_null_single=False,
                    ),
                    invalid=inv_u[0],
                )
                data = _parse_structured(text, request.schema)
            except BaseException:
                self._close_locked(force=True)
                raise
        return InvokeResult(
            text=text,
            data=data,
            reasoning=reasoning,
            usage=usage,
            latency_s=latency_s,
            attempts=1,
            backend=self.backend,
            mode=self.mode,
            request_id=f"{thread_id}:{turn_id}",
            reconnects=reconnects,
        )


class CodexExecInvoker:
    """Subprocess `codex exec` invoker supporting stripped single-turn, legacy 7-disable, and autonomous harness."""

    def __init__(
        self,
        *,
        preset: str = "stripped",
        default_model: str = "gpt-6.3-astra",
        default_effort: str | None = None,
        command: str = "codex",
        workdir: str | Path | None = None,
        gate: RateGate | None = None,
        allow_transport_reconnects: bool = False,
    ) -> None:
        if preset not in ("stripped", "ljx_legacy", "harness"):
            raise ValueError("preset must be 'stripped', 'ljx_legacy', or 'harness'")
        self.preset = preset
        self.mode = "harness" if preset == "harness" else "single_call"
        self.backend = f"codex_exec_{preset}"
        self.default_model = default_model
        self.default_effort = default_effort
        self._command = command
        self._workdir = Path(workdir).resolve() if workdir is not None else None
        self.gate = gate
        self.allow_transport_reconnects = allow_transport_reconnects

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        if (
            request.temperature is not None
            or request.max_tokens is not None
            or request.image_detail is not None
        ):
            raise ValueError(
                "CodexExecInvoker does not support temperature, max_tokens, or image_detail overrides"
            )
        model = request.model or self.default_model
        if not model:
            raise ValueError("Model name is required for CodexExecInvoker")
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
        user_prompt = _render_cli_user_prompt(user_messages, len(request.frames))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            cmd = [
                self._command,
                "exec",
                "--ephemeral",
                "--skip-git-repo-check",
                "--sandbox",
                "read-only",
                "-m",
                model,
                "--json",
            ]
            effort = (
                request.effort if request.effort is not None else self.default_effort
            )
            if effort:
                cmd.extend(["--effort", effort])

            if self.preset == "stripped":
                inst_file = tmp_path / "instructions.md"
                combined_inst = (
                    f"{base_inst}\n\n{dev_inst}".strip() if dev_inst else base_inst
                )
                inst_file.write_text(combined_inst + "\n", encoding="utf-8")
                cmd.extend(
                    [
                        "--ignore-user-config",
                        "--ignore-rules",
                        "--no-read-memories",
                        "--no-subagents",
                        "--web-search",
                        "disabled",
                        "-c",
                        f"model_instructions_file={json.dumps(str(inst_file))}",
                        "-c",
                        "project_doc_max_bytes=0",
                        "-c",
                        "include_environment_context=false",
                        "-c",
                        "skills.include_instructions=false",
                    ]
                )
                for feat in _STRIPPED_DISABLE_FEATURES:
                    cmd.extend(["--disable", feat])
                prompt = user_prompt
            elif self.preset == "ljx_legacy":
                cmd.extend(["-c", 'web_search="disabled"'])
                for feat in _LJX_LEGACY_DISABLE_FEATURES:
                    cmd.extend(["--disable", feat])
                explicit_hdr = "\n\n".join([*system_parts, *dev_parts]).strip()
                prompt = (
                    f"{explicit_hdr}\n\n{user_prompt}".strip()
                    if explicit_hdr
                    else user_prompt
                )
            else:
                cmd.extend(["--web-search", "disabled"])
                explicit_hdr = "\n\n".join([*system_parts, *dev_parts]).strip()
                prompt = (
                    f"{explicit_hdr}\n\n{user_prompt}".strip()
                    if explicit_hdr
                    else user_prompt
                )

            if request.schema is not None:
                schema_path = tmp_path / "schema.json"
                schema_path.write_text(
                    json.dumps(request.schema, ensure_ascii=False), encoding="utf-8"
                )
                cmd.extend(["--output-schema", str(schema_path)])

            for idx, frame in enumerate(request.frames):
                data_url = encode_camera_frame_data_url(
                    frame,
                    max_image_edge=request.max_image_edge,
                    jpeg_quality=request.jpeg_quality,
                )
                ext, raw_bytes = _decode_data_url_bytes(data_url)
                img_path = tmp_path / f"frame_{idx:03d}.{ext}"
                img_path.write_bytes(raw_bytes)
                cmd.extend(["-i", str(img_path)])

            cwd = (
                str(self._workdir)
                if (self.preset == "harness" and self._workdir)
                else tmp
            )
            ctx = self.gate if self.gate is not None else _NullContext()
            with ctx:
                t0 = time.perf_counter()
                proc = subprocess.Popen(
                    [*cmd, "-"],
                    cwd=cwd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    start_new_session=True,
                )
                try:
                    stdout, stderr = proc.communicate(
                        input=prompt, timeout=request.timeout_s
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

        allow_reconnects = self.allow_transport_reconnects or self.mode == "harness"
        return _parse_codex_exec_jsonl(
            stdout,
            mode=self.mode,
            backend=self.backend,
            schema=request.schema,
            latency_s=latency_s,
            allow_reconnects=allow_reconnects,
        )


def _parse_codex_exec_jsonl(
    stdout: str,
    *,
    mode: str,
    backend: str,
    schema: dict[str, Any] | None,
    latency_s: float,
    allow_reconnects: bool,
) -> InvokeResult:
    thread_id: str | None = None
    turns_started = 0
    turns_completed = 0
    reconnects = 0
    turn_usages: list[TokenUsage] = []
    messages: list[str] = []
    agent_message_id: str | None = None
    reasonings: list[str] = []
    tool_calls: list[dict[str, Any]] = []

    def _check_exec_msg_id(item_obj: dict[str, Any]) -> None:
        nonlocal agent_message_id
        if mode != "single_call" or "id" not in item_obj:
            return
        raw_id = item_obj["id"]
        if not isinstance(raw_id, str) or not raw_id:
            raise RuntimeError(
                f"{backend} single_call agent_message id must be a non-empty string"
            )
        if agent_message_id is None:
            agent_message_id = raw_id
        elif raw_id != agent_message_id:
            raise RuntimeError(
                f"{backend} single_call saw mismatched agent_message IDs: {_redact_repr(agent_message_id)} vs {_redact_repr(raw_id)}"
            )

    for line in stdout.splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        etype = event.get("type")
        if etype == "thread.started":
            thread_id = event.get("thread_id")
        elif etype == "turn.started":
            turns_started += 1
        elif etype == "turn.completed":
            turns_completed += 1
            raw_turn_u = event.get("usage")
            if raw_turn_u is not None and not isinstance(raw_turn_u, dict):
                raise RuntimeError(f"{backend} turn.completed usage must be an object")
            u = raw_turn_u if isinstance(raw_turn_u, dict) else {}
            turn_inv_u = ["usage" in event and raw_turn_u is None]
            in_val = _usage_aliased_opt_int(
                u,
                ("input_tokens", "inputTokens", "prompt_tokens", "promptTokens"),
                invalid_box=turn_inv_u,
                allow_null_single=False,
            )
            out_val = _usage_aliased_opt_int(
                u,
                ("output_tokens", "outputTokens", "completion_tokens"),
                invalid_box=turn_inv_u,
                allow_null_single=False,
            )
            if (in_val is None or out_val is None) and not turn_inv_u[0]:
                raise RuntimeError(
                    f"{backend} turn.completed missing input_tokens or output_tokens"
                )
            cached_val = _usage_aliased_opt_int(
                u,
                ("cached_input_tokens", "cachedInputTokens", "cached_tokens"),
                invalid_box=turn_inv_u,
            )
            cwrite_val = _usage_aliased_opt_int(
                u,
                (
                    "cache_write_input_tokens",
                    "cacheWriteInputTokens",
                    "cache_creation_input_tokens",
                ),
                invalid_box=turn_inv_u,
            )
            reason_val = _usage_aliased_opt_int(
                u,
                (
                    "reasoning_output_tokens",
                    "reasoningOutputTokens",
                    "reasoning_tokens",
                ),
                invalid_box=turn_inv_u,
            )
            tot_val = _usage_aliased_opt_int(
                u,
                ("total_tokens", "totalTokens"),
                invalid_box=turn_inv_u,
                allow_null_single=False,
            )
            resolved_tot = (
                tot_val
                if tot_val is not None
                else (
                    (in_val + out_val)
                    if (
                        not turn_inv_u[0] and in_val is not None and out_val is not None
                    )
                    else None
                )
            )
            turn_u_obj = TokenUsage(
                input_tokens=in_val,
                cached_input_tokens=cached_val,
                cache_write_input_tokens=cwrite_val,
                output_tokens=out_val,
                reasoning_output_tokens=reason_val,
                total_tokens=resolved_tot,
                invalid=turn_inv_u[0],
            )
            ok_turn_u, _ = is_valid_single_call_usage(turn_u_obj)
            if not ok_turn_u:
                turn_u_obj = replace(turn_u_obj, invalid=True)
            turn_usages.append(turn_u_obj)
            final_item_lists: list[Any] = []
            if "items" in event and event["items"] is not None:
                final_item_lists.append(event["items"])
            turn_obj = event.get("turn")
            if (
                isinstance(turn_obj, dict)
                and "items" in turn_obj
                and turn_obj["items"] is not None
            ):
                final_item_lists.append(turn_obj["items"])
            for final_items in final_item_lists:
                if not isinstance(final_items, list):
                    if mode == "single_call":
                        raise RuntimeError(
                            f"{backend} turn.completed items must be a list"
                        )
                    continue
                turn_msgs: list[str] = []
                for f_item in final_items:
                    if not isinstance(f_item, dict):
                        if mode == "single_call":
                            raise RuntimeError(
                                f"{backend} turn.completed items must contain only objects"
                            )
                        continue
                    f_type = f_item.get("type")
                    if f_type in ("agent_message", "agentMessage"):
                        _check_exec_msg_id(f_item)
                        turn_msgs.append(str(f_item.get("text") or ""))
                    elif f_type == "error":
                        f_msg = str(f_item.get("message") or "")
                        is_transient_f = (
                            "Falling back from WebSockets" in f_msg
                            or "Reconnecting" in f_msg
                        )
                        if is_transient_f and allow_reconnects:
                            continue
                        if f_item.get("severity") == "warning" and not is_transient_f:
                            continue
                        if mode == "single_call":
                            raise RuntimeError(
                                f"{backend} error item in single_call: {_redact_text(f_msg)}"
                            )
                    elif mode == "single_call" and f_type not in (
                        "reasoning",
                        "user_message",
                        "userMessage",
                        "hook_prompt",
                        "hookPrompt",
                    ):
                        raise RuntimeError(
                            f"Non-answer final item {_redact_repr(f_type)} rejected in single_call ({backend})"
                        )
                if mode == "single_call":
                    if len(turn_msgs) > 1:
                        raise RuntimeError(
                            f"{backend} single_call turn.completed had {len(turn_msgs)} agent messages"
                        )
                    if turn_msgs and messages and turn_msgs != messages:
                        raise RuntimeError(
                            f"{backend} single_call turn.completed message mismatched streamed message"
                        )
                    if turn_msgs and not messages:
                        messages.extend(turn_msgs)
        elif etype == "turn.failed":
            raise RuntimeError(
                f"{backend} reported turn.failed: {_redact_text(str(event.get('error')))}"
            )
        elif etype == "error":
            msg = str(event.get("message") or "")
            if "Reconnecting" in msg and allow_reconnects:
                reconnects += 1
                continue
            raise RuntimeError(f"{backend} stream error: {_redact_text(msg)}")
        elif etype == "item.completed":
            raw_item = event.get("item")
            if not isinstance(raw_item, dict):
                if mode == "single_call":
                    raise RuntimeError(f"{backend} item.completed missing item object")
                continue
            item = raw_item
            itype = item.get("type")
            if itype == "agent_message":
                _check_exec_msg_id(item)
                messages.append(str(item.get("text") or ""))
            elif itype == "reasoning":
                if item.get("text"):
                    reasonings.append(str(item["text"]))
            elif itype == "error":
                e_msg = str(item.get("message") or "")
                is_transient_e = (
                    "Falling back from WebSockets" in e_msg or "Reconnecting" in e_msg
                )
                if is_transient_e and allow_reconnects:
                    reconnects += 1
                elif item.get("severity") == "warning" and not is_transient_e:
                    continue
                elif mode == "single_call":
                    raise RuntimeError(
                        f"{backend} error item in single_call: {_redact_text(e_msg)}"
                    )
            else:
                if mode == "single_call":
                    raise RuntimeError(
                        f"Non-answer item {_redact_repr(itype)} rejected in single_call ({backend})"
                    )
                tool_calls.append(item)
        elif etype in ("item.started", "item.updated"):
            raw_item = event.get("item")
            if not isinstance(raw_item, dict):
                if mode == "single_call":
                    raise RuntimeError(f"{backend} {etype} missing item object")
                continue
            item = raw_item
            itype = item.get("type")
            if itype == "error":
                e_msg = str(item.get("message") or "")
                is_transient_s = (
                    "Falling back from WebSockets" in e_msg or "Reconnecting" in e_msg
                )
                if (is_transient_s and allow_reconnects) or (
                    item.get("severity") == "warning" and not is_transient_s
                ):
                    continue
            if mode == "single_call" and itype not in ("agent_message", "reasoning"):
                raise RuntimeError(
                    f"Tool activity {_redact_repr(itype)} rejected in single_call ({backend})"
                )
            if itype == "agent_message":
                _check_exec_msg_id(item)
        else:
            if mode == "single_call":
                raise RuntimeError(
                    f"Unexpected event {_redact_repr(etype)} rejected in single_call ({backend})"
                )

    if turns_started < 1 or turns_started != turns_completed:
        raise RuntimeError(
            f"{backend} turn lifecycle mismatch: started={turns_started}, completed={turns_completed}"
        )
    if not messages:
        raise RuntimeError(f"{backend} completed without agent_message")
    if mode == "single_call" and (turns_started != 1 or len(messages) != 1):
        raise RuntimeError(
            f"single_call expected 1 turn and 1 message, got turns={turns_started}, messages={len(messages)}"
        )

    text = messages[-1]
    data = _parse_structured(text, schema)
    usage = (
        reduce(_sum_token_usage, turn_usages)
        if len(turn_usages) > 1
        else (turn_usages[0] if turn_usages else TokenUsage(invalid=True))
    )
    return InvokeResult(
        text=text,
        data=data,
        reasoning="\n".join(reasonings),
        usage=usage,
        latency_s=latency_s,
        attempts=turns_completed,
        backend=backend,
        mode=mode,
        request_id=thread_id,
        tool_calls=tuple(tool_calls),
        reconnects=reconnects,
    )


class _NullContext:
    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


_AUTO_PROBE_SUBSCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["needs_exploration", "ambiguity_reason"],
    "properties": {
        "needs_exploration": {"type": "boolean"},
        "ambiguity_reason": {"type": "string"},
    },
}

_AUTO_PROBE_INSTRUCTION = (
    "First assess whether the supplied frames and measurements are sufficient to answer accurately "
    "without guessing occluded or missing states. Set `probe.needs_exploration` to `false` (and "
    '`probe.ambiguity_reason` to `""`) whenever the answer is clear from current evidence; set '
    "`probe.needs_exploration` to `true` with a concise `probe.ambiguity_reason` ONLY if additional "
    "frames or causal inspection are strictly required."
)


def _rewrite_root_self_ref(node: Any) -> Any:
    if isinstance(node, dict):
        out: dict[str, Any] = {}
        for k, v in node.items():
            if k == "$ref" and v == "#":
                out[k] = "#/properties/answer"
            else:
                out[k] = _rewrite_root_self_ref(v)
        return out
    if isinstance(node, list):
        return [_rewrite_root_self_ref(item) for item in node]
    return node


def _wrap_auto_probe_schema(user_schema: dict[str, Any] | None) -> dict[str, Any]:
    """Wrap a user JSON Schema in an outer `{answer, probe}` envelope without breaking `$defs`/`$ref` or `additionalProperties: false`."""
    if user_schema is None:
        return {
            "type": "object",
            "additionalProperties": False,
            "required": ["answer_text", "probe"],
            "properties": {
                "answer_text": {"type": "string", "minLength": 1},
                "probe": _AUTO_PROBE_SUBSCHEMA,
            },
        }
    if not isinstance(user_schema, dict):
        raise TypeError("request.schema must be a JSON Schema dict or None")
    envelope: dict[str, Any] = {}
    answer_subschema: dict[str, Any] = {}
    for key, val in user_schema.items():
        if key in ("$schema", "$defs", "definitions"):
            envelope[key] = _rewrite_root_self_ref(val)
        else:
            answer_subschema[key] = _rewrite_root_self_ref(val)
    envelope.update(
        {
            "type": "object",
            "additionalProperties": False,
            "required": ["answer", "probe"],
            "properties": {
                "answer": answer_subschema,
                "probe": _AUTO_PROBE_SUBSCHEMA,
            },
        }
    )
    return envelope


def _sum_token_usage(first: TokenUsage, second: TokenUsage) -> TokenUsage:
    ok1, t1 = is_valid_single_call_usage(first)
    ok2, t2 = is_valid_single_call_usage(second)
    both_valid = ok1 and ok2

    def _add_req(a: int | None, b: int | None) -> int | None:
        return (a + b) if (both_valid and a is not None and b is not None) else None

    def _add_opt(a: int | None, b: int | None) -> int | None:
        if not both_valid or (a is None and b is None):
            return None
        return (a or 0) + (b or 0)

    in_sum = _add_req(first.input_tokens, second.input_tokens)
    out_sum = _add_req(first.output_tokens, second.output_tokens)
    tot_sum = (t1 + t2) if both_valid else None
    return TokenUsage(
        input_tokens=in_sum,
        cached_input_tokens=_add_req(
            first.cached_input_tokens, second.cached_input_tokens
        ),
        cache_write_input_tokens=_add_opt(
            first.cache_write_input_tokens, second.cache_write_input_tokens
        ),
        output_tokens=out_sum,
        reasoning_output_tokens=_add_req(
            first.reasoning_output_tokens, second.reasoning_output_tokens
        ),
        total_tokens=tot_sum,
        invalid=not both_valid,
    )


class AutoEscalatingInvoker:
    """Single-call-first invoker (`mode="auto"`) that escalates at most once when the model flags genuine visual ambiguity."""

    mode = "auto"

    def __init__(
        self,
        primary: ModelInvoker,
        *,
        escalation: ModelInvoker | None = None,
        escalate_request_fn: Callable[[InvokeRequest, str], InvokeRequest]
        | None = None,
    ) -> None:
        if primary.mode != "single_call":
            raise ValueError(
                "AutoEscalatingInvoker primary invoker must be single_call"
            )
        self.primary = primary
        self.escalation = escalation
        self.escalate_request_fn = escalate_request_fn
        target_name = (
            escalation.backend
            if escalation is not None
            else "dense_single_call"
            if escalate_request_fn is not None
            else "unresolvable"
        )
        self.backend = f"auto({primary.backend}->{target_name})"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def close(self) -> None:
        for inv in (self.primary, self.escalation):
            close_fn = getattr(inv, "close", None)
            if callable(close_fn):
                close_fn()

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        _validate_request_messages_and_frames(request)
        wrapped_schema = _wrap_auto_probe_schema(request.schema)
        probe_messages = [
            *request.messages,
            {"role": "developer", "content": _AUTO_PROBE_INSTRUCTION},
        ]
        probe_req = replace(
            request,
            messages=probe_messages,
            schema=wrapped_schema,
            schema_name=f"{request.schema_name}_auto_probe",
        )
        first_res = self.primary.invoke(probe_req)
        payload = first_res.data
        if not isinstance(payload, dict) or not isinstance(payload.get("probe"), dict):
            raise RuntimeError("Auto probe response missing valid probe object")  # noqa: TRY004
        probe = payload["probe"]
        needs_exp = bool(probe.get("needs_exploration"))
        reason = str(probe.get("ambiguity_reason") or "").strip()

        if request.schema is None:
            unwrapped_text = str(payload.get("answer_text") or "")
            unwrapped_data = None
        else:
            unwrapped_text = json.dumps(payload["answer"], ensure_ascii=False)
            unwrapped_data = _parse_structured(unwrapped_text, request.schema)

        if not needs_exp:
            return InvokeResult(
                text=unwrapped_text,
                data=unwrapped_data,
                reasoning=first_res.reasoning,
                usage=first_res.usage,
                latency_s=first_res.latency_s,
                attempts=first_res.attempts,
                backend=self.backend,
                mode="auto",
                request_id=first_res.request_id,
                tool_calls=first_res.tool_calls,
                reconnects=first_res.reconnects,
                escalated=False,
                ambiguity_reason="",
            )

        second_res: InvokeResult | None = None
        if self.escalation is not None:
            second_res = self.escalation.invoke(request)
        elif self.escalate_request_fn is not None:
            dense_req = self.escalate_request_fn(request, reason)
            if not isinstance(dense_req, InvokeRequest):
                raise TypeError("escalate_request_fn must return an InvokeRequest")
            second_res = self.primary.invoke(dense_req)

        if second_res is None:
            return InvokeResult(
                text=unwrapped_text,
                data=unwrapped_data,
                reasoning=first_res.reasoning,
                usage=first_res.usage,
                latency_s=first_res.latency_s,
                attempts=first_res.attempts,
                backend=self.backend,
                mode="auto",
                request_id=first_res.request_id,
                tool_calls=first_res.tool_calls,
                reconnects=first_res.reconnects,
                escalated=False,
                ambiguity_reason=reason or "needs_exploration_without_escalation_path",
            )

        combined_reasoning = "\n".join(
            r for r in (first_res.reasoning, second_res.reasoning) if r
        )
        return InvokeResult(
            text=second_res.text,
            data=second_res.data,
            reasoning=combined_reasoning,
            usage=_sum_token_usage(first_res.usage, second_res.usage),
            latency_s=first_res.latency_s + second_res.latency_s,
            attempts=first_res.attempts + second_res.attempts,
            backend=self.backend,
            mode="auto",
            request_id=second_res.request_id or first_res.request_id,
            tool_calls=(*first_res.tool_calls, *second_res.tool_calls),
            reconnects=first_res.reconnects + second_res.reconnects,
            escalated=True,
            ambiguity_reason=reason,
        )


def create_invoker(
    spec: str,
    *,
    mode: str = "single_call",
    effort: str | None = None,
    endpoint: str | None = None,
    api_key: str | None = None,
    wire_api: str = "chat",
    codex_transport: str = "app_server",
    workdir: str | Path | None = None,
    gate: RateGate | None = None,
    allow_transport_reconnects: bool = False,
    default_model: str | None = None,
    escalate_request_fn: Callable[[InvokeRequest, str], InvokeRequest] | None = None,
) -> ModelInvoker:
    """Create a unified `ModelInvoker` supporting Codex (GPT), AGY (Gemini), and HTTP (`vLLM` / OpenAI / Gemini API) across `single_call`, `harness`, and `auto` modes."""
    if mode not in ("single_call", "harness", "auto"):
        raise ValueError("mode must be 'single_call', 'harness', or 'auto'")

    from .agy import AgyAcpInvoker, AgyCliHarnessInvoker
    from .model_spec import parse_model_spec

    parsed = parse_model_spec(
        spec,
        effort=effort,
        api_base=endpoint,
        wire_api=wire_api,
        default_model=default_model,
    )
    effective_mode = parsed.inferred_mode or mode
    if (
        parsed.inferred_mode is not None
        and mode != "single_call"
        and mode != parsed.inferred_mode
    ):
        raise ValueError(f"Conflicting mode={mode!r} with model shorthand {spec!r}")

    if parsed.provider == "http":
        if effective_mode == "harness":
            raise ValueError(
                "HTTP endpoints only support mode='single_call' or mode='auto'"
            )
        assert parsed.endpoint is not None
        trusted_local = os.getenv("WM_VL_URL", "http://127.0.0.1:8000/v1")
        trusted_openai = "https://api.openai.com/v1"
        trusted_gemini = "https://generativelanguage.googleapis.com/v1beta/openai"
        resolved_key = api_key
        if resolved_key is None:
            if _same_origin_and_prefix(parsed.endpoint, trusted_local):
                resolved_key = os.getenv("WM_VL_KEY", "EMPTY")
            elif _same_origin_and_prefix(parsed.endpoint, trusted_openai):
                resolved_key = os.getenv("OPENAI_API_KEY")
            elif _same_origin_and_prefix(parsed.endpoint, trusted_gemini):
                resolved_key = os.getenv("GEMINI_API_KEY")
        http_inv = HttpSingleCallInvoker(
            parsed.endpoint,
            default_model=parsed.model,
            default_effort=parsed.effort,
            api_key=resolved_key,
            wire_api=parsed.wire_api,
            gate=gate,
        )
        if effective_mode == "auto":
            return AutoEscalatingInvoker(
                http_inv,
                escalation=None,
                escalate_request_fn=escalate_request_fn,
            )
        return http_inv

    if parsed.provider == "codex":
        if effective_mode == "harness":
            return CodexExecInvoker(
                preset="harness",
                default_model=parsed.model,
                default_effort=parsed.effort,
                workdir=workdir,
                gate=gate,
                allow_transport_reconnects=True,
            )
        if codex_transport == "app_server":
            primary_codex: ModelInvoker = CodexAppServerInvoker(
                default_model=parsed.model,
                default_effort=parsed.effort,
                gate=gate,
                allow_transport_reconnects=allow_transport_reconnects,
            )
        elif codex_transport in ("stripped", "ljx_legacy"):
            primary_codex = CodexExecInvoker(
                preset=codex_transport,
                default_model=parsed.model,
                default_effort=parsed.effort,
                gate=gate,
                allow_transport_reconnects=allow_transport_reconnects,
            )
        else:
            raise ValueError(f"Unknown codex_transport: {codex_transport!r}")
        if effective_mode == "auto":
            esc_codex: ModelInvoker | None = (
                CodexExecInvoker(
                    preset="harness",
                    default_model=parsed.model,
                    default_effort=parsed.effort,
                    workdir=workdir,
                    gate=gate,
                    allow_transport_reconnects=True,
                )
                if workdir is not None or escalate_request_fn is None
                else None
            )
            return AutoEscalatingInvoker(
                primary_codex,
                escalation=esc_codex,
                escalate_request_fn=escalate_request_fn,
            )
        return primary_codex

    if parsed.provider == "agy":
        if effective_mode == "harness":
            return AgyCliHarnessInvoker(
                default_model=parsed.model,
                default_effort=parsed.effort,
                workdir=workdir,
                gate=gate,
            )
        primary_agy = AgyAcpInvoker(
            default_model=parsed.model,
            default_effort=parsed.effort,
            gate=gate,
        )
        if effective_mode == "auto":
            esc_agy: ModelInvoker | None = (
                AgyCliHarnessInvoker(
                    default_model=parsed.model,
                    default_effort=parsed.effort,
                    workdir=workdir,
                    gate=gate,
                )
                if workdir is not None or escalate_request_fn is None
                else None
            )
            return AutoEscalatingInvoker(
                primary_agy,
                escalation=esc_agy,
                escalate_request_fn=escalate_request_fn,
            )
        return primary_agy

    raise ValueError(f"Unsupported invoker spec: {spec!r}")
