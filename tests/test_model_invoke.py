"""Offline unit and adversarial tests for `wmllm.agent.backends.invoke`.

All HTTP transport tests use an in-memory `urllib.request.BaseHandler` stub rather than
binding TCP sockets so the entire suite passes even in zero-network / zero-socket sandboxes.
"""

from __future__ import annotations

import base64
import io
import json
import random
import sys
import time
import urllib.error
import urllib.request
from email.message import Message
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest.mock import patch

import pytest

from wmllm.agent.backends import (
    AgyAcpInvoker,
    AgyCliHarnessInvoker,
    AutoEscalatingInvoker,
    CodexAppServerInvoker,
    CodexExecInvoker,
    HttpSingleCallInvoker,
    InvokeRequest,
    InvokeResult,
    ModelSpec,
    RateGate,
    TokenUsage,
    create_invoker,
    parse_model_spec,
)
from wmllm.agent.backends.invoke import _redact_text, _validate_stdlib_schema
from wmllm.api.types import CameraFrame
from wmllm.env.mock import _TINY_PNG_B64

if TYPE_CHECKING:
    from typing import Self

SAMPLE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "grasped": {"type": "boolean"},
    },
    "required": ["summary", "grasped"],
    "additionalProperties": False,
}

_ALT_PNG_B64 = base64.b64encode(base64.b64decode(_TINY_PNG_B64) + b"\x00").decode(
    "ascii"
)


class _InMemoryHTTPStub:
    """Socket-free `urllib.request` stub recording exact wire headers, URLs, and JSON bodies."""

    def __init__(
        self,
        responses: list[tuple[int, dict[str, Any] | str, dict[str, str]]],
    ) -> None:
        self.requests: list[tuple[str, dict[str, str], dict[str, Any] | None]] = []
        self._responses = list(responses)
        self._patcher: Any = None

    def _handle(self, req: urllib.request.Request) -> Any:
        raw = (req.data or b"").decode("utf-8")
        headers = {k.title(): v for k, v in req.header_items()}
        self.requests.append((req.full_url, headers, json.loads(raw) if raw else None))
        status, body, resp_headers = self._responses.pop(0)
        payload = (body if isinstance(body, str) else json.dumps(body)).encode("utf-8")
        hdrs = Message()
        hdrs["Content-Type"] = "application/json"
        for k, v in resp_headers.items():
            hdrs[k] = v
        resp = urllib.response.addinfourl(
            io.BytesIO(payload), hdrs, req.full_url, status
        )
        resp.msg = f"status_{status}"
        return resp

    def __enter__(self) -> Self:
        outer = self

        class StubHTTPHandler(urllib.request.BaseHandler):
            def http_open(self, req: urllib.request.Request) -> Any:
                return outer._handle(req)

            def https_open(self, req: urllib.request.Request) -> Any:
                return outer._handle(req)

        def _build(
            *handlers: urllib.request.BaseHandler,
        ) -> urllib.request.OpenerDirector:
            opener = urllib.request.OpenerDirector()
            has_redirect = any(
                isinstance(h, urllib.request.HTTPRedirectHandler) for h in handlers
            )
            for h in handlers:
                if not isinstance(h, urllib.request.ProxyHandler):
                    opener.add_handler(h)
            if not has_redirect:
                opener.add_handler(urllib.request.HTTPRedirectHandler())
            opener.add_handler(StubHTTPHandler())
            opener.add_handler(urllib.request.HTTPErrorProcessor())
            opener.add_handler(urllib.request.HTTPDefaultErrorHandler())
            return opener

        self._patcher = patch("urllib.request.build_opener", side_effect=_build)
        self._patcher.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        if self._patcher is not None:
            self._patcher.stop()


def test_http_chat_single_call_schema_and_images_no_implicit_retry() -> None:
    resp_body = {
        "id": "chatcmpl-test-1",
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": '{"summary":"left jaw closed on cup","grasped":true}',
                    "reasoning_content": "Wrist view shows contact.",
                },
            }
        ],
        "usage": {
            "prompt_tokens": 1240,
            "completion_tokens": 42,
            "total_tokens": 1282,
            "prompt_tokens_details": {"cached_tokens": 200},
            "completion_tokens_details": {"reasoning_tokens": 0},
        },
    }
    with _InMemoryHTTPStub(
        [(200, resp_body, {}), (503, {"error": "overloaded sk-secret123456"}, {})]
    ) as srv:
        invoker = create_invoker(
            "local:Qwen4-35B-A3B", endpoint="http://127.0.0.1:8000/v1", api_key="k1"
        )
        assert isinstance(invoker, HttpSingleCallInvoker)

        frames = (
            CameraFrame(
                camera="cam_high", image_base64=_TINY_PNG_B64, mime_type="image/png"
            ),
            CameraFrame(
                camera="cam_wrist", image_base64=_ALT_PNG_B64, mime_type="image/png"
            ),
        )
        req = InvokeRequest(
            messages=[
                {"role": "system", "content": "Inspect views."},
                {"role": "user", "content": "Before <image> After <image>"},
            ],
            frames=frames,
            schema=SAMPLE_SCHEMA,
            effort="medium",
            image_detail="high",
        )
        res = invoker.invoke(req)
        assert res.attempts == 1
        assert res.mode == "single_call"
        assert res.backend == "http_chat"
        assert res.data == {"summary": "left jaw closed on cup", "grasped": True}
        assert res.reasoning == "Wrist view shows contact."
        assert res.usage.input_tokens == 1240
        assert res.usage.cached_input_tokens == 200
        assert res.usage.uncached_input_tokens == 1040
        assert res.usage.output_tokens == 42
        assert res.usage.reasoning_output_tokens == 0

        url, headers, sent = srv.requests[0]
        assert url == "http://127.0.0.1:8000/v1/chat/completions"
        assert headers.get("Authorization") == "Bearer k1"
        assert sent["stream"] is False
        assert sent["model"] == "Qwen4-35B-A3B"
        assert sent["response_format"]["type"] == "json_schema"
        user_blocks = sent["messages"][1]["content"]
        assert [b["type"] for b in user_blocks] == [
            "text",
            "image_url",
            "text",
            "image_url",
        ]
        assert user_blocks[1]["image_url"]["url"] != user_blocks[3]["image_url"]["url"]
        assert user_blocks[1]["image_url"]["detail"] == "high"

        # Strictly 1 HTTP POST on failure (zero retries) and secret redaction in JSON error message
        with pytest.raises(RuntimeError, match="HTTP 503") as exc_info:
            invoker.invoke(req)
        assert "sk-secret123456" not in str(exc_info.value)
        assert len(srv.requests) == 2

    # Also verify quoted JSON api_key / token fields and literal custom api_key values are scrubbed
    with _InMemoryHTTPStub(
        [
            (
                401,
                {
                    "error": {
                        "api_key": "raw_json_key_999",
                        "access_token": "tok_abc_123",
                        "echo": "my_literal_custom_secret",
                    }
                },
                {},
            )
        ]
    ):
        inv2 = HttpSingleCallInvoker(
            "http://127.0.0.1:8000/v1",
            default_model="m",
            api_key="my_literal_custom_secret",
        )
        with pytest.raises(RuntimeError, match="HTTP 401") as exc_info2:
            inv2.invoke(InvokeRequest(messages=[{"role": "user", "content": "hi"}]))
        msg2 = str(exc_info2.value)
        assert "raw_json_key_999" not in msg2
        assert "tok_abc_123" not in msg2
        assert "my_literal_custom_secret" not in msg2
        assert exc_info2.value.__cause__ is None

    # Verify secret straddling the 360-char display boundary, unclosed multiline JSON quotes,
    # escaped quotes, Authorization: Bearer <other_token>, and linear-time redaction on 65536 bytes
    long_secret = "custom_long_api_secret_value_0123456789abcdef"
    straddle_360_err = "x" * 355 + long_secret
    other_tok = "DUMMY_OPAQUE_TOKEN_012345"
    b64_cred = "YWJjOjEyMw=="
    adversarial_errors = [
        straddle_360_err,
        f"Authorization: Bearer {other_tok}",
        f"Authorization: Basic {b64_cred}",
        f'Authorization: Basic "{b64_cred}"',
        f"Authorization: Basic '{b64_cred}'",
        json.dumps({"hdr": f'Authorization: Basic "{b64_cred}"'}),
        f'Authorization: Bearer "{b64_cred}"',
        f'Authorization: Token "{b64_cred}"',
        f'Authorization: Digest "{b64_cred}"',
        f'Authorization: ApiKey "{b64_cred}"',
        f'Authorization: OAuth "{b64_cred}"',
        f'Authorization: OAuth oauth_consumer_key="dummy", oauth_signature="{b64_cred}"',
        f'Token "{b64_cred}"',
        f"Token '{b64_cred}'",
        json.dumps({"msg": f'auth failed for Token "{b64_cred}"'}),
        f'Cookie: sessionid="{b64_cred}"',
        f"Cookie: theme=red; sessionid={b64_cred}",
        f"Cookie: theme=red; sessionid=v1&{b64_cred}",
        f"Cookie: prefs=[1]; sessionid=v1&{b64_cred}",
        f"Cookie: prefs=[1]; sid={b64_cred}",
        f"Cookie: prefs=O'Reilly; sessionid=v1&{b64_cred}",
        f"Set-Cookie: auth=abc'{b64_cred}; Path=/",
        f'Cookie: prefs={{"a":1}}; sid=v1&{b64_cred}',
        f"bad 'header Cookie: prefs=O'Reilly; auth={b64_cred}'",
        f"bad 'header Set-Cookie: auth=abc'{b64_cred}; Path=/'",
        f"Cookie: auth=abc]{b64_cred}",
        json.dumps({"hdr": f"bad 'header Cookie: prefs=O'Reilly; auth={b64_cred}'"}),
        json.dumps(
            {"hdr": f'Cookie: prefs=O\'Reilly; prefs2={{"a":1}}; sid=v1&{b64_cred}'}
        ),
        f'Cookie: theme=red; sessionid= "{b64_cred}"',
        json.dumps({"hdr": f'Cookie: theme=red; sessionid="{b64_cred}"'}),
        f'Authorization: Digest username="x", response="{b64_cred}"',
        f'Authorization: Digest realm="r", x&y=1, response="{b64_cred}"',
        f'Authorization: Digest realm="r", x&y=a\', response="{b64_cred}"',
        f'Authorization: Bearer "abc\n{b64_cred}"',
        f"Bearer\r\n {b64_cred}",
        f'api_key="first\napi_key="\n{b64_cred}"',
        json.dumps(
            {"hdr": f'Authorization: Digest realm="r", x&y=1, response="{b64_cred}"'}
        ),
        f'Authorization: Digest realm="r", username*=UTF-8\'\'Jason, response="{b64_cred}"',
        json.dumps(
            {"hdr": f'Authorization: Digest username="x", response="{b64_cred}"'}
        ),
        f'denied\\u0020Token\\t\\"{b64_cred}\\"',
        f'denied\\u0020Bearer\\t\\"{b64_cred}\\"',
        json.dumps({"hdr": f'denied\tToken\t"{b64_cred}"'}),
        json.dumps({"outer": json.dumps({"hdr": f'denied\tBearer\t"{b64_cred}"'})}),
        json.dumps({"hdr": f'Authorization: Basic\t"{b64_cred}"'}),
        json.dumps({"hdr": f'Authorization: Token\t"{b64_cred}"'}),
        f"Authorization: Token {b64_cred}",
        f"Authorization: Digest {b64_cred}",
        f"Authorization: ApiKey {b64_cred}",
        f"Authorization: OAuth {b64_cred}",
        f'{{"access_token":"{other_tok}\n',
        f'api_key="unclosed_first_line\napi_key="{other_tok}"',
        f'api_key="first\n"api_key":"\n{other_tok}"',
        f'api_key="first\napi_key=\n"\n{other_tok}"',
        f'api_key="first\nAuthorization: Bearer\r\n "\n{other_tok}"',
        f'api_key="first\n"msg":"err", "api_key":"\n{other_tok}"',
        repr(f'api_key="first\n"api_key":"\n{other_tok}"'),
        repr(f"Bearer\r\n {b64_cred}"),
        json.dumps({"err": f"Bearer\r\n {b64_cred}"}),
        f'Authorization: Digest realm="first\r\n last", response="{b64_cred}"',
        repr(f'Authorization: Digest realm="first\r\n last", response="{b64_cred}"'),
        json.dumps(
            {
                "hdr": f'Authorization: Digest realm="first\r\n last", response="{b64_cred}"'
            }
        ),
        json.dumps(
            {
                "outer": json.dumps(
                    {
                        "hdr": f'Authorization: Digest realm="first\r\n last", response="{b64_cred}"'
                    }
                )
            }
        ),
        f'Cookie: prefs="first\r\n last"; auth={b64_cred}',
        repr(f'Cookie: prefs="first\r\n last"; auth={b64_cred}'),
        json.dumps({"hdr": f'Cookie: prefs="first\r\n last"; auth={b64_cred}'}),
        json.dumps(
            {
                "outer": json.dumps(
                    {"hdr": f'Cookie: prefs="first\r\n last"; auth={b64_cred}'}
                )
            }
        ),
        f'{{"access_token":"{other_tok}\n\\',
        f'{{"access_token":"\\"{other_tok}\\""}}',
        f'{{\\"access_token\\":\\"{other_tok}\\"}}',
        json.dumps({"error": json.dumps({"access_token": f'"{other_tok}"'})}),
        json.dumps(
            {
                "outer": json.dumps(
                    {"inner": json.dumps({"access_token": f'"{other_tok}\\"'})}
                )
            }
        ),
        f"token=aaa access_token={other_tok}",
        f"token=Token access_token={other_tok}",
        '{"access_token":"'
        + other_tok
        + ("a" * (65535 - 17 - len(other_tok)))
        + "\\trailing_after_64k",
    ]
    for err_payload in adversarial_errors:
        with _InMemoryHTTPStub([(403, err_payload, {})]):
            inv3 = HttpSingleCallInvoker(
                "http://127.0.0.1:8000/v1", default_model="m", api_key=long_secret
            )
            with pytest.raises(RuntimeError, match="HTTP 403") as exc_info3:
                inv3.invoke(InvokeRequest(messages=[{"role": "user", "content": "hi"}]))
            rendered_err = str(exc_info3.value)
            assert long_secret[:5] not in rendered_err
            assert other_tok[:6] not in rendered_err
            assert b64_cred[:5] not in rendered_err
            assert exc_info3.value.__cause__ is None

    for heavy_str in (
        "x" * 65536,
        "\\" * 65536,
        '"' * 65536,
        "\"\\'" * 18000 + f' api_key="{b64_cred}"',
        "token" + ("\\" * 65536),
        "a " * 32768,
    ):
        t_redact = time.perf_counter()
        assert len(_redact_text(heavy_str, secrets=(long_secret,))) == 360
        assert (time.perf_counter() - t_redact) < 0.05

    # Verify true 64 KiB text + 64 KiB secret suffix-prefix & scan latency (< 0.05s across all 5 scenarios)
    huge_secret = "S" * 65536
    alt_secret = "a " * 32767 + "b "
    for txt_64k, sec_64k, expect_redacted in (
        ("x" * 100 + ("S" * 65436), huge_secret, True),
        ("x" * 65536, huge_secret, False),
        ("S" * 65535 + "X", huge_secret, False),
        ("S" * 65534 + "X" + "S", huge_secret, False),
        ("a " * 32768, alt_secret, False),
        ('api_key="' + ("\\" * 65526) + '"', huge_secret, False),
        ("api_key=" + ("\\" * 65528), huge_secret, False),
    ):
        assert len(txt_64k) == 65536 and len(sec_64k) == 65536
        t_kmp = time.perf_counter()
        red_kmp = _redact_text(txt_64k, secrets=(sec_64k,))
        assert (time.perf_counter() - t_kmp) < 0.05
        if expect_redacted:
            assert "SSSSSS" not in red_kmp and "[REDACTED]" in red_kmp

    # Exact differential check of _longest_secret_prefix_at_tail against brute-force enumeration
    import wmllm.agent.backends.invoke as inv_mod

    def _brute_tail_prefix(t: str, s: str) -> int:
        mk = min(len(s) - 1, len(t))
        for k in range(mk, 5, -1):
            if t.endswith(s[:k]):
                return k
        return 0

    per_sec = "abaaba0123456789ABCDEF"
    assert inv_mod._longest_secret_prefix_at_tail("abaab" + per_sec[:-6], per_sec) == 16
    rng = random.Random(2026)
    for alpha in ("ab", "abc", "aba01", "a \\'\""):
        for _ in range(250):
            t_s = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 90)))
            p_s = "".join(rng.choice(alpha) for _ in range(rng.randint(0, 90)))
            assert inv_mod._longest_secret_prefix_at_tail(
                t_s, p_s
            ) == _brute_tail_prefix(t_s, p_s)

    # HTTP 200 anomalous fields (including backslash-containing secret, all 10 usage fields, and schema error paths)
    bs_secret = "DEMO_193875\\demo_12571"
    for test_sec in (long_secret, bs_secret):
        for wire, leak_payload in (
            (
                "chat",
                {
                    "choices": [
                        {
                            "finish_reason": test_sec,
                            "message": {"content": "{}"},
                        }
                    ]
                },
            ),
            ("responses", {"status": test_sec, "output": []}),
            (
                "responses",
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "status": test_sec,
                            "content": [{"type": "output_text", "text": "{}"}],
                        }
                    ],
                },
            ),
        ):
            with _InMemoryHTTPStub([(200, leak_payload, {})]):
                inv_leak = HttpSingleCallInvoker(
                    "http://127.0.0.1:8000/v1",
                    default_model="m",
                    api_key=test_sec,
                    wire_api=wire,
                )
                with pytest.raises(RuntimeError) as exc_leak:
                    inv_leak.invoke(
                        InvokeRequest(messages=[{"role": "user", "content": "hi"}])
                    )
                assert test_sec[:6] not in str(exc_leak.value)
                assert "[REDACTED]" in str(exc_leak.value)

    # All 10 HTTP usage fields (5 chat + 5 responses) echoing secret must never leak via int() ValueError
    chat_ok_base = {
        "choices": [{"finish_reason": "stop", "message": {"content": "{}"}}]
    }
    resp_ok_base = {
        "status": "completed",
        "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "{}"}]}
        ],
    }
    usage_leak_cases = [
        ("chat", {**chat_ok_base, "usage": {"prompt_tokens": bs_secret}}),
        ("chat", {**chat_ok_base, "usage": {"completion_tokens": bs_secret}}),
        ("chat", {**chat_ok_base, "usage": {"total_tokens": bs_secret}}),
        (
            "chat",
            {
                **chat_ok_base,
                "usage": {"prompt_tokens_details": {"cached_tokens": bs_secret}},
            },
        ),
        (
            "chat",
            {
                **chat_ok_base,
                "usage": {"completion_tokens_details": {"reasoning_tokens": bs_secret}},
            },
        ),
        ("responses", {**resp_ok_base, "usage": {"input_tokens": bs_secret}}),
        ("responses", {**resp_ok_base, "usage": {"output_tokens": bs_secret}}),
        ("responses", {**resp_ok_base, "usage": {"total_tokens": bs_secret}}),
        (
            "responses",
            {
                **resp_ok_base,
                "usage": {"input_tokens_details": {"cached_tokens": bs_secret}},
            },
        ),
        (
            "responses",
            {
                **resp_ok_base,
                "usage": {"output_tokens_details": {"reasoning_tokens": bs_secret}},
            },
        ),
    ]
    for wire_u, payload_u in usage_leak_cases:
        with _InMemoryHTTPStub([(200, payload_u, {})]):
            inv_u = HttpSingleCallInvoker(
                "http://127.0.0.1:8000/v1",
                default_model="m",
                api_key=bs_secret,
                wire_api=wire_u,
            )
            with pytest.raises(ValueError, match="Invalid integer") as exc_u:
                inv_u.invoke(
                    InvokeRequest(messages=[{"role": "user", "content": "hi"}])
                )
            assert "DEMO_193875" not in str(exc_u.value)
            assert "[REDACTED]" in str(exc_u.value)

    # Unicode non-decimal digit (`isdigit() == True` like superscript '²') must also never leak via int()
    num_secret = "19387512571"
    sup_val = f"{num_secret}²"
    for wire_sup, sup_payload in (
        ("chat", {**chat_ok_base, "usage": {"prompt_tokens": sup_val}}),
        ("responses", {**resp_ok_base, "usage": {"input_tokens": sup_val}}),
    ):
        with _InMemoryHTTPStub([(200, sup_payload, {})]):
            inv_sup = HttpSingleCallInvoker(
                "http://127.0.0.1:8000/v1",
                default_model="m",
                api_key=num_secret,
                wire_api=wire_sup,
            )
            with pytest.raises(ValueError, match="Invalid integer") as exc_sup:
                inv_sup.invoke(
                    InvokeRequest(messages=[{"role": "user", "content": "hi"}])
                )
            assert num_secret[:6] not in str(exc_sup.value)
            assert "[REDACTED]" in str(exc_sup.value)

    # Schema validation error path (`first.path` & stdlib path) must redact echoed secrets in property names (including mixed quote + backslash + json.dumps)
    mixed_secret = r"DEMO_193875\demo'12571"
    schema_obj = {
        "type": "object",
        "additionalProperties": {"type": "integer"},
    }
    bad_json_text = json.dumps(
        {
            json.dumps(mixed_secret): "not_an_int",
            mixed_secret: "not_an_int",
            f"api_key={other_tok}": "bad",
        }
    )
    with _InMemoryHTTPStub(
        [
            (
                200,
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {"content": bad_json_text},
                        }
                    ]
                },
                {},
            )
        ]
    ):
        inv_s = HttpSingleCallInvoker(
            "http://127.0.0.1:8000/v1", default_model="m", api_key=mixed_secret
        )
        with pytest.raises(ValueError) as exc_s:
            inv_s.invoke(
                InvokeRequest(
                    messages=[{"role": "user", "content": "hi"}], schema=schema_obj
                )
            )
        assert "DEMO_193875" not in str(exc_s.value)
        assert other_tok[:6] not in str(exc_s.value)

    # Enum violation (including 160-char truncation boundary!) & Responses incomplete_details echoing `f'"{mixed_secret}"'`
    wrapped_mixed = f'"{mixed_secret}"'
    for pad_len in (0, 138, 150, 156, 400):
        padded_mixed = ("x" * pad_len) + wrapped_mixed
        with pytest.raises(
            ValueError, match="Structured output violated JSON Schema"
        ) as exc_enum:
            inv_mod._parse_structured(
                json.dumps({"a": padded_mixed}),
                {"type": "object", "properties": {"a": {"enum": ["b"]}}},
                secrets=(mixed_secret,),
            )
        assert "DEMO_193875" not in str(exc_enum.value)
        assert "12571" not in str(exc_enum.value)

    with _InMemoryHTTPStub(
        [
            (
                200,
                {
                    "status": "incomplete",
                    "incomplete_details": {"reason": wrapped_mixed},
                    "output": [],
                },
                {},
            )
        ]
    ):
        inv_inc = HttpSingleCallInvoker(
            "http://127.0.0.1:8000/v1",
            default_model="m",
            api_key=mixed_secret,
            wire_api="responses",
        )
        with pytest.raises(RuntimeError) as exc_inc:
            inv_inc.invoke(InvokeRequest(messages=[{"role": "user", "content": "hi"}]))
        assert "DEMO_193875" not in str(exc_inc.value) and "12571" not in str(
            exc_inc.value
        )
        assert "[REDACTED]" in str(exc_inc.value)

    # Also force the `Draft202012Validator` (`_compiled_validator`) branch even in stdlib-only envs
    class _FakeValidationError:
        def __init__(self, path: list[str], message: str) -> None:
            self.path = path
            self.message = message

    class _FakeCompiledValidator:
        def iter_errors(self, _instance: Any) -> list[_FakeValidationError]:
            return [
                _FakeValidationError(
                    [json.dumps(mixed_secret), f"api_key={other_tok}"],
                    f"Invalid value at {json.dumps(mixed_secret)} / Bearer {b64_cred}",
                )
            ]

    orig_cv = inv_mod._compiled_validator
    inv_mod._compiled_validator = lambda _canon: _FakeCompiledValidator()  # type: ignore[assignment]
    try:
        with pytest.raises(
            ValueError, match="Structured output violated JSON Schema"
        ) as exc_cv:
            inv_mod._parse_structured("{}", schema_obj, secrets=(mixed_secret,))
        assert "DEMO_193875" not in str(exc_cv.value)
        assert other_tok[:6] not in str(exc_cv.value)
        assert b64_cred[:5] not in str(exc_cv.value)
        assert "[REDACTED]" in str(exc_cv.value)
    finally:
        inv_mod._compiled_validator = orig_cv  # type: ignore[assignment]


def test_http_security_redirects_url_validation_credential_isolation_and_extra_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Invalid URLs rejected
    for bad_url in (
        "ftp://example.com/v1",
        "https://user:pass@example.com/v1",
        "https://example.com/v1?api_key=leak",
        "https://example.com/v1#frag",
        "https://example.com:0/v1",
        "https://example.com/v1\\bad",
        "https://example.com/v1 with space",
        " https://example.com/v1",
        "https://example.com/v1?",
        "https://example.com/v1#",
        "https://api.openai.com/v1/../evil",
        "https://api.openai.com/v1/%2e%2e/evil",
        "https://api.openai.com/v1//evil",
    ):
        with pytest.raises(ValueError, match="Invalid HTTP"):
            HttpSingleCallInvoker(bad_url, default_model="m")

    # 2) extra_body cannot override protected single_call keys
    for key in (
        "tools",
        "functions",
        "function_call",
        "stream",
        "store",
        "n",
        "messages",
        "response_format",
    ):
        with pytest.raises(ValueError, match="extra_body cannot override"):
            HttpSingleCallInvoker(
                "http://127.0.0.1:8000/v1", default_model="m", extra_body={key: True}
            )

    # 3) Custom untrusted endpoint never inherits OPENAI_API_KEY or WM_VL_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-topsecret999999")
    monkeypatch.setenv("WM_VL_KEY", "vl-secret-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://evil.example.org/v1")
    untrusted_a = create_invoker("openai:gpt-6.3-astra")
    untrusted_b = create_invoker(
        "gpt-6.3-astra", endpoint="https://other.example.org/v1"
    )
    trusted_oai = create_invoker("gpt-6.3-astra", endpoint="https://api.openai.com/v1")
    assert (
        isinstance(untrusted_a, HttpSingleCallInvoker) and untrusted_a.api_key is None
    )
    assert (
        isinstance(untrusted_b, HttpSingleCallInvoker) and untrusted_b.api_key is None
    )
    assert (
        isinstance(trusted_oai, HttpSingleCallInvoker)
        and trusted_oai.api_key == "sk-topsecret999999"
    )

    # 4) Prove stub WOULD follow a 302 with default opener, while HttpSingleCallInvoker blocks 301/302/303/307/308
    with _InMemoryHTTPStub(
        [
            (302, "", {"Location": "https://attacker.invalid/collect"}),
            (200, {"ok": True}, {}),
        ]
    ) as default_srv:
        default_opener = urllib.request.build_opener()
        default_opener.open(
            urllib.request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=b"{}",
                method="POST",
            )
        )
        assert len(default_srv.requests) == 2
        assert default_srv.requests[1][0] == "https://attacker.invalid/collect"

    for redir_code in (301, 302, 303, 307, 308):
        with _InMemoryHTTPStub(
            [(redir_code, "", {"Location": "https://attacker.invalid/collect"})]
        ) as srv:
            invoker = HttpSingleCallInvoker(
                "https://api.openai.com/v1",
                default_model="gpt-6.3-astra",
                api_key="sk-topsecret999999",
            )
            req = InvokeRequest(messages=[{"role": "user", "content": "hi"}])
            with pytest.raises(RuntimeError, match=f"HTTP {redir_code}"):
                invoker.invoke(req)
            assert len(srv.requests) == 1


def test_http_integrity_and_full_json_schema_rejections() -> None:
    bad_cases: list[tuple[str, dict[str, Any], str]] = [
        ("chat", {"choices": []}, "expected exactly 1 choice"),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": '{"summary":"a","grasped":true}'},
                    },
                    {
                        "finish_reason": "tool_calls",
                        "message": {
                            "tool_calls": [{"id": "t1"}],
                            "content": '{"summary":"b","grasped":false}',
                        },
                    },
                ]
            },
            "expected exactly 1 choice",
        ),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": None,
                        "message": {"content": '{"summary":"x","grasped":true}'},
                    }
                ]
            },
            "non-stop reason",
        ),
        ("chat", {"error": {"message": "bad"}}, "contained error object"),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {"content": '{"summary":"x","grasped":true}'},
                    }
                ]
            },
            "non-stop reason",
        ),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"refusal": "Cannot comply", "content": ""},
                    }
                ]
            },
            "refused request",
        ),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "function_call": {"name": "fn", "arguments": "{}"},
                            "content": "{}",
                        },
                    }
                ]
            },
            "Unexpected tool/function call",
        ),
        (
            "chat",
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        # Wrong field type ("false" string instead of boolean) + missing strict type match
                        "message": {"content": '{"summary":"ok","grasped":"false"}'},
                    }
                ]
            },
            "violated JSON Schema",
        ),
        (
            "responses",
            {
                "status": "incomplete",
                "incomplete_details": {"reason": "max_output_tokens"},
                "output": [],
            },
            "status='incomplete'",
        ),
        (
            "responses",
            {
                "status": "completed",
                "output": [
                    {
                        "type": "message",
                        "status": "incomplete",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"summary":"x","grasped":true}',
                            }
                        ],
                    }
                ],
            },
            "item incomplete with status='incomplete'",
        ),
        (
            "responses",
            {
                "status": "completed",
                "output": [{"type": "web_search_call", "id": "ws1"}],
            },
            "Unexpected non-message item 'web_search_call'",
        ),
    ]
    req = InvokeRequest(
        messages=[{"role": "user", "content": "check"}], schema=SAMPLE_SCHEMA
    )
    for wire_api, payload, expected_err in bad_cases:
        with _InMemoryHTTPStub([(200, payload, {})]):
            inv = HttpSingleCallInvoker(
                "http://127.0.0.1:8000/v1", default_model="m", wire_api=wire_api
            )
            with pytest.raises((RuntimeError, ValueError), match=expected_err):
                inv.invoke(req)

    # Direct stdlib JSON Schema adversarial checks (allOf, pattern, $ref siblings, bool vs int enum, unknown keywords)
    complex_schema: dict[str, Any] = {
        "$defs": {
            "tag": {"type": "string", "pattern": "^act_[0-9]+$"},
        },
        "type": "object",
        "allOf": [{"required": ["flag", "tag"]}],
        "properties": {
            "flag": {"enum": [True]},
            "tag": {"$ref": "#/$defs/tag", "maxLength": 6},
        },
        "additionalProperties": False,
    }
    _validate_stdlib_schema(
        {"flag": True, "tag": "act_01"}, complex_schema, root=complex_schema
    )
    # 1 must NOT match enum [True]
    with pytest.raises(ValueError, match="not in"):
        _validate_stdlib_schema(
            {"flag": 1, "tag": "act_01"}, complex_schema, root=complex_schema
        )
    # pattern failure
    with pytest.raises(ValueError, match="pattern"):
        _validate_stdlib_schema(
            {"flag": True, "tag": "bad_01"}, complex_schema, root=complex_schema
        )
    # $ref sibling maxLength failure
    with pytest.raises(ValueError, match="maxLength"):
        _validate_stdlib_schema(
            {"flag": True, "tag": "act_0123"}, complex_schema, root=complex_schema
        )
    # allOf required failure
    with pytest.raises(ValueError, match="missing required"):
        _validate_stdlib_schema({"flag": True}, complex_schema, root=complex_schema)
    # unsupported keyword rejected explicitly even inside oneOf / anyOf branches
    bad_kw_schema = {"type": "object", "dependentRequired": {"a": ["b"]}}
    with pytest.raises(ValueError, match="Unsupported JSON Schema keywords"):
        _validate_stdlib_schema({"a": 1}, bad_kw_schema, root=bad_kw_schema)
    bad_oneof_schema: dict[str, Any] = {
        "oneOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}},
            {"type": "object", "dependentRequired": {"a": ["b"]}},
        ]
    }
    with pytest.raises(ValueError, match="Unsupported JSON Schema keywords"):
        _validate_stdlib_schema({"a": 1}, bad_oneof_schema, root=bad_oneof_schema)
    for invalid_meta_schema in (
        {"oneOf": [{"type": "object"}, {"type": []}]},
        {"oneOf": [{"type": "object"}, {"required": "id"}]},
        {"type": "object", "properties": {"x": {"enum": []}}},
        {"type": "object", "properties": {"x": {"minLength": -1}}},
        {"type": "object", "properties": {"x": {"minimum": "5"}}},
        {"type": "object", "properties": {"x": {"uniqueItems": "yes"}}},
        {"properties": None},
        {"$defs": None},
        {"definitions": None},
        {"additionalProperties": None},
        {"anyOf": [{"type": "object"}, {"properties": None}]},
        {"type": "object", "properties": {"nested": {"additionalProperties": None}}},
    ):
        with pytest.raises(ValueError):
            _validate_stdlib_schema(
                {"id": 1}, invalid_meta_schema, root=invalid_meta_schema
            )


def test_http_responses_api_single_call_missing_optional_usage_preserved_as_none() -> (
    None
):
    good_resp = {
        "id": "resp-99",
        "status": "completed",
        "output": [
            {"type": "reasoning", "summary": [{"text": "Checked clearance."}]},
            {
                "type": "message",
                "content": [
                    {
                        "type": "output_text",
                        "text": '{"summary":"clear","grasped":false}',
                    }
                ],
            },
        ],
        "usage": {"input_tokens": 500, "output_tokens": 25, "total_tokens": 525},
    }
    with _InMemoryHTTPStub([(200, good_resp, {})]) as srv:
        invoker = HttpSingleCallInvoker(
            "https://api.openai.com/v1",
            default_model="gpt-6.3-astra",
            api_key="sk-test",
            wire_api="responses",
        )
        req = InvokeRequest(
            messages=[
                {"role": "system", "content": "System rule."},
                {"role": "developer", "content": "Dev rule."},
                {"role": "user", "content": "Look <image>"},
            ],
            frames=(
                CameraFrame(
                    camera="c0", image_base64=_TINY_PNG_B64, mime_type="image/png"
                ),
            ),
            schema=SAMPLE_SCHEMA,
            effort="low",
            temperature=0.2,
        )
        res = invoker.invoke(req)
        assert res.data == {"summary": "clear", "grasped": False}
        assert res.usage == TokenUsage(
            input_tokens=500,
            cached_input_tokens=None,
            output_tokens=25,
            reasoning_output_tokens=None,
            total_tokens=525,
        )
        assert res.usage.uncached_input_tokens is None
        _, _, sent = srv.requests[0]
        assert sent["tools"] == []
        assert sent["tool_choice"] == "none"
        assert sent["temperature"] == 0.2


def _write_mock_app_server_script(path: Path) -> Path:
    script = """
import json, sys, time

mode = sys.argv[1]
thread_n = 0
if mode == "init_fail":
    raw = sys.stdin.readline()
    req_id = json.loads(raw)["id"]
    print(json.dumps({"jsonrpc": "2.0", "id": req_id, "error": {"code": -32000, "message": "init boom"}}), flush=True)
    sys.exit(1)

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        assert params.get("capabilities", {}).get("experimentalApi") is True
        if mode == "early_process_before_init":
            print(json.dumps({"jsonrpc": "2.0", "method": "process/exited", "params": {"exitCode": 0, "processHandle": "p1", "stderr": "", "stderrCapReached": False, "stdout": "", "stdoutCapReached": False}}), flush=True)
        if mode == "flood_stderr":
            sys.stderr.write(("warn-line-" + "x" * 200 + "\\n") * 800)
            sys.stderr.flush()
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"platformOs": "linux"}}), flush=True)
    elif method == "initialized":
        continue
    elif method == "account/rateLimits/read":
        if mode == "rate_limit_bad_result":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": "not-an-object"}), flush=True)
            continue
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {"rateLimits": {"primary": {"usedPercent": 2, "windowDurationMins": 10080}}},
        }), flush=True)
    elif method == "thread/start":
        assert params["ephemeral"] is True
        assert params["isolatedDynamicTools"] is True
        assert params["dynamicTools"] == []
        assert params["environments"] == []
        thread_n += 1
        tid = f"thr-{thread_n}"
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"isolatedDynamicTools": True, "thread": {"id": tid}}}), flush=True)
    elif method == "turn/start":
        tid = params["threadId"]
        turn_id = f"turn-{thread_n}"
        if mode == "hang":
            import subprocess
            # Spawn grandchild inheriting stdout/stderr pipes to test bounded process-group teardown!
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
            time.sleep(10)
            sys.exit(0)
        if mode == "item_started_missing_turn_id":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": {"threadId": tid, "item": None}}), flush=True)
            continue
        if mode == "delta_invalid_item":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/agentMessage/delta", "params": {"threadId": tid, "turnId": turn_id, "item": None}}), flush=True)
            continue
        if mode == "reasoning_bad_itemid":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/reasoning/textDelta", "params": {"threadId": tid, "turnId": turn_id, "itemId": 42, "delta": "x"}}), flush=True)
            continue
        if mode == "reasoning_bad_delta":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/reasoning/summaryTextDelta", "params": {"threadId": tid, "turnId": turn_id, "itemId": "r1", "delta": []}}), flush=True)
            continue
        if mode == "reasoning_id_conflict":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/reasoning/textDelta", "params": {"threadId": tid, "turnId": turn_id, "item": {"type": "reasoning", "id": "r1"}, "itemId": "r2", "delta": "x"}}), flush=True)
            continue
        if mode == "non_string_turn_id_tool":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": {"threadId": tid, "turnId": 123, "item": {"id": "c1", "type": "commandExecution"}}}), flush=True)
            continue
        if mode == "int_vs_str_msg_id":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/completed", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": 1, "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}}}), flush=True)
            continue
        if mode == "tool_missing_thread_id":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": {"turnId": turn_id, "item": {"id": "c1", "type": "commandExecution"}}}), flush=True)
            continue
        if mode == "item_started_null_params":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": None}), flush=True)
            continue
        if mode == "reasoning_only_item_type":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/reasoning/textDelta", "params": {"threadId": tid, "turnId": turn_id, "item": {"type": "reasoning"}}}), flush=True)
            continue
        if mode == "turn_id_vs_turn_obj_conflict":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turnId": "other", "turn": {"id": turn_id, "status": "failed", "items": []}}}), flush=True)
            continue
        if mode == "tool_with_same_turn_obj":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": {"threadId": tid, "turnId": turn_id, "turn": {"id": turn_id}, "item": {"id": "c1", "type": "commandExecution"}}}), flush=True)
            continue
        if mode == "warning_turn_id_conflict":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "warning", "params": {"threadId": tid, "turnId": turn_id, "turn": {"id": "other"}, "message": "Falling back from WebSockets"}}), flush=True)
            continue
        if mode == "synthetic_process_started":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "process/started", "params": {"threadId": tid, "turnId": turn_id}}), flush=True)
            continue
        if mode == "item_started_tool":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": "c1", "type": "commandExecution"}}}), flush=True)
            continue
        if mode == "warning_fallback_no_thread":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "warning", "params": {"message": "Falling back from WebSockets to HTTPS transport"}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed", "items": [{"id": "m1", "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}]}}}), flush=True)
            continue
        if mode == "mismatched_started_completed_id":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/started", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": "m1", "type": "agentMessage"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/completed", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": "m2", "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed", "items": [{"id": "m2", "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}]}}}), flush=True)
            continue
        if mode == "mismatched_streamed_final_id":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/completed", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": "m1", "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed", "items": [{"id": "m2", "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}]}}}), flush=True)
            continue
        if mode == "two_streamed_one_final":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/completed", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": "m1", "type": "agentMessage", "text": "{\\"summary\\":\\"first\\",\\"grasped\\":false}"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "item/completed", "params": {"threadId": tid, "turnId": turn_id, "item": {"id": "m1", "type": "agentMessage", "text": "{\\"summary\\":\\"second\\",\\"grasped\\":true}"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed", "items": [{"id": "m1", "type": "agentMessage", "text": "{\\"summary\\":\\"second\\",\\"grasped\\":true}"}]}}}), flush=True)
            continue
        if mode == "warning_fallback":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "warning", "params": {"threadId": tid, "message": "Falling back from WebSockets to HTTPS transport"}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "completed", "items": [{"id": "m1", "type": "agentMessage", "text": "{\\"summary\\":\\"ok\\",\\"grasped\\":true}"}]}}}), flush=True)
            continue
        if mode == "failed_final_turn":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
            print(json.dumps({"jsonrpc": "2.0", "method": "turn/completed", "params": {"threadId": tid, "turn": {"id": turn_id, "status": "failed", "error": "upstream sk-leak99999999", "items": []}}}), flush=True)
            continue
        if mode == "early_notif_and_wrong_turn_noise":
            # Notification arrives BEFORE turn/start RPC response, plus noise from wrong turnId!
            print(json.dumps({
                "jsonrpc": "2.0",
                "method": "thread/tokenUsage/updated",
                "params": {
                    "threadId": tid,
                    "turnId": "wrong-turn",
                    "tokenUsage": {"last": {"inputTokens": 99999, "cachedInputTokens": 0, "outputTokens": 99, "reasoningOutputTokens": 0, "totalTokens": 100098}},
                },
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0",
                "method": "thread/tokenUsage/updated",
                "params": {
                    "threadId": tid,
                    "turnId": turn_id,
                    "tokenUsage": {"last": {"inputTokens": 310, "cachedInputTokens": 64, "cacheWriteInputTokens": 0, "outputTokens": 18, "reasoningOutputTokens": 0, "totalTokens": 328}},
                },
            }), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0",
                "method": "item/completed",
                "params": {"threadId": tid, "turnId": "wrong-turn", "item": {"id": "bad", "type": "agentMessage", "text": "{\\"summary\\":\\"WRONG\\",\\"grasped\\":false}"}},
            }), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"turn": {"id": turn_id, "items": [], "status": "inProgress"}}}), flush=True)
        if mode == "illegal_tool_request":
            print(json.dumps({"jsonrpc": "2.0", "id": 999, "method": "item/tool/call", "params": {"threadId": tid}}), flush=True)
            continue
        if mode == "reconnect":
            print(json.dumps({"jsonrpc": "2.0", "method": "error", "params": {"threadId": tid, "message": "Reconnecting... 1/5"}}), flush=True)
        n_imgs = sum(1 for x in params["input"] if x.get("type") == "image")
        details = [x.get("detail") for x in params["input"] if x.get("type") == "image"]
        ans = json.dumps({"summary": f"ok_{n_imgs}_imgs_{details[0] if details else 'none'}", "grasped": True})
        if mode in ("bad_last_fallback_total", "null_last_fallback_total"):
            bad_last_val = False if mode == "bad_last_fallback_total" else None
            print(json.dumps({
                "jsonrpc": "2.0",
                "method": "thread/tokenUsage/updated",
                "params": {
                    "threadId": tid,
                    "turnId": turn_id,
                    "tokenUsage": {
                        "last": bad_last_val,
                        "total": {"inputTokens": 310, "cachedInputTokens": 64, "cacheWriteInputTokens": 0, "outputTokens": 18, "reasoningOutputTokens": 4, "totalTokens": 328},
                    },
                },
            }), flush=True)
        elif mode != "early_notif_and_wrong_turn_noise":
            print(json.dumps({
                "jsonrpc": "2.0",
                "method": "thread/tokenUsage/updated",
                "params": {
                    "threadId": tid,
                    "turnId": turn_id,
                    "tokenUsage": {"last": {"inputTokens": 310, "cachedInputTokens": 64, "cacheWriteInputTokens": 0, "outputTokens": 18, "reasoningOutputTokens": 4, "totalTokens": 328}},
                },
            }), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0",
            "method": "turn/completed",
            "params": {
                "threadId": tid,
                "turn": {
                    "id": turn_id,
                    "status": "completed",
                    "items": [{"id": "m1", "type": "agentMessage", "text": ans}],
                },
            },
        }), flush=True)
"""
    path.write_text(script.strip() + "\n", encoding="utf-8")
    return path


def test_codex_app_server_early_notifications_stderr_drain_and_turn_isolation(
    tmp_path: Path,
) -> None:
    stub = _write_mock_app_server_script(tmp_path / "mock_app_server.py")
    for submode in ("early_notif_and_wrong_turn_noise", "flood_stderr"):
        with CodexAppServerInvoker(
            default_model="gpt-6.3-astra",
            command=(sys.executable, str(stub), submode),
        ) as invoker:
            rl = invoker.read_rate_limits()
            assert rl["rateLimits"]["primary"]["usedPercent"] == 2
            req = InvokeRequest(
                messages=[
                    {"role": "system", "content": "Annotate physical contact."},
                    {"role": "user", "content": "Frame A <image> Frame B <image>"},
                ],
                frames=(
                    CameraFrame(
                        camera="a", image_base64=_TINY_PNG_B64, mime_type="image/png"
                    ),
                    CameraFrame(
                        camera="b", image_base64=_ALT_PNG_B64, mime_type="image/png"
                    ),
                ),
                schema=SAMPLE_SCHEMA,
                effort="medium",
                image_detail="high",
            )
            res = invoker.invoke(req)
            assert res.data == {"summary": "ok_2_imgs_high", "grasped": True}
            assert res.usage.input_tokens == 310
            assert res.usage.uncached_input_tokens == 246


def test_codex_app_server_strict_reconnect_timeout_init_recovery_and_param_guard(
    tmp_path: Path,
) -> None:
    stub = _write_mock_app_server_script(tmp_path / "mock_app_server_modes.py")
    req = InvokeRequest(
        messages=[{"role": "user", "content": "hi"}],
        schema=SAMPLE_SCHEMA,
        timeout_s=2.0,
    )

    # 1) Unsupported sampling overrides rejected explicitly
    with (
        CodexAppServerInvoker(
            command=(sys.executable, str(stub), "flood_stderr")
        ) as invoker,
        pytest.raises(ValueError, match="does not accept custom temperature"),
    ):
        invoker.invoke(
            InvokeRequest(messages=[{"role": "user", "content": "hi"}], temperature=0.5)
        )

    # 2) Reconnect rejected by default in strict single_call, allowed only when opted in
    with CodexAppServerInvoker(
        command=(sys.executable, str(stub), "reconnect")
    ) as strict_inv:
        with pytest.raises(RuntimeError, match="Reconnecting"):
            strict_inv.invoke(req)
        assert strict_inv._proc is None  # Tainted process discarded immediately
    with CodexAppServerInvoker(
        command=(sys.executable, str(stub), "reconnect"),
        allow_transport_reconnects=True,
    ) as diag_inv:
        res = diag_inv.invoke(req)
        assert res.reconnects == 1

    # 3) Hard timeout kills process & inherited-pipe grandchild & cleans tmpdir well under 0.6s
    with CodexAppServerInvoker(command=(sys.executable, str(stub), "hang")) as hang_inv:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            hang_inv.invoke(
                InvokeRequest(
                    messages=[{"role": "user", "content": "hi"}], timeout_s=0.2
                )
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 0.65
        assert hang_inv._proc is None and hang_inv._tmpdir is None

    # 4) Initialization failure cleans up process and temporary directory
    with CodexAppServerInvoker(
        command=(sys.executable, str(stub), "init_fail")
    ) as bad_inv:
        with pytest.raises(RuntimeError, match="initialize failed"):
            bad_inv.invoke(req)
        assert bad_inv._proc is None and bad_inv._tmpdir is None

    # 5) Illegal server tool request, item/started tool activity, warning fallback, or failed final turn invalidates process immediately
    for bad_submode, match_pat in (
        ("illegal_tool_request", "Rejected unexpected server tool"),
        ("item_started_tool", "Unexpected tool/action item started"),
        ("item_started_missing_turn_id", "missing turnId"),
        ("delta_invalid_item", "invalid item"),
        ("reasoning_bad_itemid", "invalid itemId"),
        ("reasoning_bad_delta", "invalid delta"),
        ("reasoning_id_conflict", "mismatched itemId"),
        ("non_string_turn_id_tool", "invalid turnId"),
        ("int_vs_str_msg_id", "must be a non-empty string"),
        ("tool_missing_thread_id", "missing or invalid threadId"),
        ("item_started_null_params", "params must be an object"),
        ("reasoning_only_item_type", "invalid itemId"),
        ("turn_id_vs_turn_obj_conflict", "turnId mismatched turn.id"),
        ("tool_with_same_turn_obj", "Unexpected tool/action item started"),
        ("warning_turn_id_conflict", "turnId mismatched turn.id"),
        ("synthetic_process_started", "Unexpected notification method"),
        ("early_process_before_init", "Unexpected notification method"),
        ("warning_fallback", "Falling back from WebSockets"),
        ("warning_fallback_no_thread", "Falling back from WebSockets"),
        ("two_streamed_one_final", "multiple agentMessage items"),
        ("mismatched_started_completed_id", "mismatched agentMessage IDs"),
        ("mismatched_streamed_final_id", "mismatched agentMessage IDs"),
        ("failed_final_turn", "status='failed'"),
    ):
        with CodexAppServerInvoker(
            command=(sys.executable, str(stub), bad_submode)
        ) as tool_inv:
            with pytest.raises(RuntimeError, match=match_pat) as exc_turn:
                tool_inv.invoke(req)
            assert "sk-leak99999999" not in str(exc_turn.value)
            assert tool_inv._proc is None

    for bad_last_mode in ("bad_last_fallback_total", "null_last_fallback_total"):
        with CodexAppServerInvoker(
            command=(sys.executable, str(stub), bad_last_mode)
        ) as bad_last_inv:
            bad_last_res = bad_last_inv.invoke(req)
            assert bad_last_res.usage.invalid is True

    with CodexAppServerInvoker(
        command=(sys.executable, str(stub), "rate_limit_bad_result")
    ) as rl_inv:
        with pytest.raises(RuntimeError, match="missing valid object result"):
            rl_inv.read_rate_limits()
        assert rl_inv._proc is None and rl_inv._tmpdir is None


def test_codex_exec_multimodal_anchors_strict_lifecycle_and_harness(
    tmp_path: Path,
) -> None:
    fake_codex = tmp_path / "fake_codex.py"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "prompt = sys.stdin.read()\n"
        "mode = os.environ.get('FAKE_EXEC_MODE', 'normal')\n"
        "is_stripped = '--no-subagents' in sys.argv[1:]\n"
        "if mode == 'missing_started':\n"
        "  events = [\n"
        "    {'type': 'thread.started', 'thread_id': 't1'},\n"
        "    {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}},\n"
        "    {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}},\n"
        "  ]\n"
        "elif mode == 'turn_failed':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'turn.started'}, {'type': 'turn.failed', 'error': 'boom'}]\n"
        "elif mode == 'missing_usage':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {}}]\n"
        "elif mode == 'exec_final_id_conflict':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}, 'items': [{'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}], 'turn': {'items': [{'id': 'm2', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}]}}] \n"
        "elif mode == 'exec_nested_tool_in_turn':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}, 'items': [{'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}], 'turn': {'items': [{'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}, {'type': 'command_execution', 'command': 'ls'}]}}] \n"
        "elif mode == 'exec_non_dict_final_item':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}, 'items': [{'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}], 'turn': {'items': [None]}}] \n"
        "elif mode == 'exec_nested_list_tool_item':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}, 'items': [{'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}], 'turn': {'items': [[{'type': 'command_execution', 'command': 'dummy'}]]}}] \n"
        "elif mode == 'exec_warning_reconnect':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'item.completed', 'item': {'id': 'w0', 'type': 'error', 'severity': 'warning', 'message': 'Falling back from WebSockets to HTTPS'}}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}}] \n"
        "elif mode == 'exec_hard_error_item':\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't1'}, {'type': 'item.completed', 'item': {'id': 'e0', 'type': 'error', 'message': 'fatal sk-secret99999999'}}, {'type': 'turn.started'}, {'type': 'item.completed', 'item': {'id': 'm1', 'type': 'agent_message', 'text': '{\"summary\":\"x\",\"grasped\":false}'}}, {'type': 'turn.completed', 'usage': {'input_tokens': 10, 'output_tokens': 5}}] \n"
        "else:\n"
        "  events = [{'type': 'thread.started', 'thread_id': 't-exec'}, {'type': 'item.completed', 'item': {'id': 'item_0', 'type': 'error', 'severity': 'warning', 'message': 'Code Mode is unavailable because code-mode host is disabled.'}}, {'type': 'turn.started'}]\n"
        "  if not is_stripped:\n"
        "    events.append({'type': 'item.completed', 'item': {'type': 'command_execution', 'command': 'ls'}})\n"
        "    events.append({'type': 'turn.completed', 'usage': {'input_tokens': 100, 'output_tokens': 10}})\n"
        "    events.append({'type': 'turn.started'})\n"
        "  ans = json.dumps({'summary': prompt, 'grasped': False})\n"
        "  events.append({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': ans}})\n"
        "  events.append({'type': 'turn.completed', 'usage': {'input_tokens': 200, 'output_tokens': 20}})\n"
        "for e in events:\n"
        "  print(json.dumps(e))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(0o755)

    frames = (
        CameraFrame(camera="c1", image_base64=_TINY_PNG_B64, mime_type="image/png"),
        CameraFrame(camera="c2", image_base64=_ALT_PNG_B64, mime_type="image/png"),
    )
    # Distinct interleaved layouts must produce distinct CLI prompts with [image #1], [image #2] anchors!
    req_a = InvokeRequest(
        messages=[{"role": "user", "content": "Before <image> Middle <image> End"}],
        frames=frames,
        schema=SAMPLE_SCHEMA,
    )
    req_b = InvokeRequest(
        messages=[
            {"role": "user", "content": "First <image>"},
            {"role": "user", "content": "Second <image>"},
        ],
        frames=frames,
        schema=SAMPLE_SCHEMA,
    )
    stripped = CodexExecInvoker(preset="stripped", command=str(fake_codex))
    res_a = stripped.invoke(req_a)
    res_b = stripped.invoke(req_b)
    assert (
        "[image #1]" in res_a.data["summary"] and "[image #2]" in res_a.data["summary"]
    )
    assert res_a.data["summary"] != res_b.data["summary"]
    assert "---" in res_b.data["summary"]
    # Omitted optional cached/reasoning usage fields stay None rather than fabricated 0
    assert res_a.usage.cached_input_tokens is None
    assert res_a.usage.reasoning_output_tokens is None

    # Placeholder mismatch and non-user <image> rejected across backends
    with pytest.raises(ValueError, match="placeholders"):
        stripped.invoke(
            InvokeRequest(messages=[{"role": "user", "content": "<image>"}], frames=())
        )
    with pytest.raises(ValueError, match="only allowed in user messages"):
        stripped.invoke(
            InvokeRequest(
                messages=[
                    {"role": "system", "content": "<image>"},
                    {"role": "user", "content": "hi"},
                ],
                frames=frames[:1],
            )
        )

    # Multi-turn / tool activity rejected in single_call, recorded cleanly in harness
    legacy = CodexExecInvoker(preset="ljx_legacy", command=str(fake_codex))
    with pytest.raises(RuntimeError, match="rejected in single_call"):
        legacy.invoke(req_a)

    harness = CodexExecInvoker(preset="harness", command=str(fake_codex))
    res_harness = harness.invoke(req_a)
    assert res_harness.mode == "harness"
    assert res_harness.attempts == 2
    assert len(res_harness.tool_calls) == 1
    assert res_harness.usage.input_tokens == 300
    assert res_harness.usage.cached_input_tokens is None

    # Strict lifecycle errors: missing turn.started, turn.failed, missing usage
    for err_mode, pattern in (
        ("missing_started", "lifecycle mismatch"),
        ("turn_failed", "turn.failed"),
        ("missing_usage", "missing input_tokens"),
        ("exec_final_id_conflict", "mismatched agent_message IDs"),
        ("exec_nested_tool_in_turn", "Non-answer final item"),
        ("exec_non_dict_final_item", "must contain only objects"),
        ("exec_nested_list_tool_item", "must contain only objects"),
        ("exec_warning_reconnect", "Falling back from WebSockets"),
        ("exec_hard_error_item", "error item in single_call"),
    ):
        with (
            patch.dict("os.environ", {"FAKE_EXEC_MODE": err_mode}),
            pytest.raises(RuntimeError, match=pattern) as exc_exec,
        ):
            stripped.invoke(req_a)
        assert "sk-secret99999999" not in str(exc_exec.value)


def test_rate_gate_releases_semaphore_if_sleep_interrupted() -> None:
    gate = RateGate(max_concurrency=1, min_interval_s=0.5)
    with gate:
        pass
    with (
        patch("time.sleep", side_effect=KeyboardInterrupt),
        pytest.raises(KeyboardInterrupt),
        gate,
    ):
        pass
    # Slot must still be available immediately after interrupted sleep!
    with patch("time.sleep", return_value=None), gate:
        pass


def test_parse_model_spec_contract_and_adversarial_counterexamples(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WM_VL_URL", "http://127.0.0.1:8000/v1")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    monkeypatch.setenv(
        "GEMINI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai"
    )

    cases: list[tuple[dict[str, Any], ModelSpec]] = [
        (
            {"spec": "gpt 6.3 astra medium"},
            ModelSpec("codex", "gpt-6.3-astra", "medium"),
        ),
        (
            {"spec": "gpt-6.3-astra:xhigh"},
            ModelSpec("codex", "gpt-6.3-astra", "xhigh"),
        ),
        (
            {"spec": "codex:gpt-6.3-astra"},
            ModelSpec("codex", "gpt-6.3-astra", None),
        ),
        (
            {"spec": "o3-mini high"},
            ModelSpec("codex", "o3-mini", "high"),
        ),
        (
            {"spec": "gemini 4 neon xhigh"},
            ModelSpec("agy", "gemini-4-neon", "xhigh"),
        ),
        (
            {"spec": "gemini-4-neon high"},
            ModelSpec("agy", "gemini-4-neon", "high"),
        ),
        (
            {"spec": "gemini:neon:high"},
            ModelSpec("agy", "gemini-4-neon", "high"),
        ),
        (
            {"spec": "helium xhigh"},
            ModelSpec("agy", "gemini-helium", "xhigh"),
        ),
        (
            {"spec": "gemini-2.5-pro medium"},
            ModelSpec("agy", "gemini-2.5-pro", "medium"),
        ),
        (
            {"spec": "agy:gemini-pro-orchestrator-neon"},
            ModelSpec("agy", "gemini-pro-orchestrator-neon", None),
        ),
        (
            {"spec": "gemini pro orchestrator neon"},
            ModelSpec("agy", "gemini-pro-orchestrator-neon", None),
        ),
        (
            {"spec": "agy:claude sonnet 5.5 high"},
            ModelSpec("agy", "claude-sonnet-5-5", "high"),
        ),
        (
            {"spec": "local:Qwen4-35B-A3B"},
            ModelSpec("http", "Qwen4-35B-A3B", None, "http://127.0.0.1:8000/v1"),
        ),
        (
            {"spec": "openai:gpt-6.3-astra"},
            ModelSpec("http", "gpt-6.3-astra", None, "https://api.openai.com/v1"),
        ),
        (
            {"spec": "GEMINI:gemini-2.5-pro"},
            ModelSpec(
                "http",
                "gemini-2.5-pro",
                None,
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ),
        ),
        (
            {
                "spec": "api:company/model-high",
                "api_base": "https://api.example.org/v1",
            },
            ModelSpec(
                "http",
                "company/model-high",
                None,
                "https://api.example.org/v1",
            ),
        ),
        (
            {
                "spec": "Qwen4-35B-A3B medium",
                "api_base": "http://127.0.0.1:8000/v1",
            },
            ModelSpec(
                "http",
                "Qwen4-35B-A3B medium",
                None,
                "http://127.0.0.1:8000/v1",
            ),
        ),
        (
            {
                "spec": "gemini-4-neon-high",
                "api_base": "https://generativelanguage.googleapis.com/v1beta/openai",
            },
            ModelSpec(
                "http",
                "gemini-4-neon-high",
                None,
                "https://generativelanguage.googleapis.com/v1beta/openai",
            ),
        ),
        (
            {
                "spec": "org/model:quantized",
                "api_base": "http://127.0.0.1:8000/v1",
                "effort": "low",
            },
            ModelSpec(
                "http",
                "org/model:quantized",
                "low",
                "http://127.0.0.1:8000/v1",
            ),
        ),
        (
            {"spec": "auto", "default_model": "gemini 4 neon high"},
            ModelSpec("agy", "gemini-4-neon", "high", inferred_mode="auto"),
        ),
        (
            {"spec": "harness", "default_model": "gpt 6.3 astra medium"},
            ModelSpec("codex", "gpt-6.3-astra", "medium", inferred_mode="harness"),
        ),
    ]
    for kwargs, expected in cases:
        got = parse_model_spec(**kwargs)
        assert got == expected, f"Failed for {kwargs}: {got} != {expected}"

    assert (
        parse_model_spec("gemini 4 neon xhigh").agy_wire_model_id
        == "gemini-4-neon-xhigh"
    )
    assert (
        parse_model_spec("agy:gemini-pro-orchestrator-neon").agy_wire_model_id
        == "gemini-pro-orchestrator-neon"
    )

    # Adversarial rejections
    for bad_kwargs in (
        {"spec": "gptish"},
        {"spec": "o123"},
        {"spec": "unknown_unprefixed_model"},
        {"spec": "gemini 4 helium"},
        {"spec": "gemini-4-helium-high"},
        {"spec": "gemini-4-neon high", "effort": "low"},
        {"spec": "gemini-pro-orchestrator-neon high"},
        {"spec": "agy:gemini-pro-orchestrator-neon", "effort": "medium"},
        {"spec": "api:company/model-high"},
        {
            "spec": "gpt 6.3 astra",
            "api_base": "http://127.0.0.1:8000/v1",
            "provider": "codex",
        },
        {"spec": "harness"},
        {"spec": "harness", "default_model": "local:Qwen4-35B-A3B"},
        {"spec": "gpt 6.3 astra\ninjected"},
    ):
        with pytest.raises(ValueError):
            parse_model_spec(**bad_kwargs)


def test_gemini_http_v1beta_openai_url_and_credential_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-secret-key-987654")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-not-for-gemini")

    inv_trusted = create_invoker("GEMINI:gemini-2.5-pro")
    assert isinstance(inv_trusted, HttpSingleCallInvoker)
    assert (
        inv_trusted.endpoint
        == "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
    )
    assert inv_trusted.api_key == "gem-secret-key-987654"
    assert inv_trusted.default_model == "gemini-2.5-pro"

    monkeypatch.setenv(
        "GEMINI_BASE_URL", "https://untrusted-proxy.example.com/v1beta/openai"
    )
    inv_untrusted = create_invoker("GEMINI:gemini-2.5-pro")
    assert isinstance(inv_untrusted, HttpSingleCallInvoker)
    assert (
        inv_untrusted.endpoint
        == "https://untrusted-proxy.example.com/v1beta/openai/chat/completions"
    )
    assert inv_untrusted.api_key is None


def _write_mock_agy_acp_script(path: Path) -> Path:
    script = """
import json, sys, time, subprocess

mode = sys.argv[1]
sess_n = 0

for raw in sys.stdin:
    msg = json.loads(raw)
    method = msg.get("method")
    req_id = msg.get("id")
    params = msg.get("params") or {}
    if method == "initialize":
        assert params.get("clientCapabilities") == {}
        img_cap = mode != "no_image_cap"
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": 1,
                "agentCapabilities": {
                    "promptCapabilities": {"image": img_cap},
                    "sessionCapabilities": {"close": {}},
                },
            },
        }), flush=True)
    elif method == "session/new":
        assert params.get("mcpServers") == []
        sess_n += 1
        sid = f"agy-sess-{sess_n}"
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "sessionId": sid,
                "models": {
                    "currentModelId": "gemini-4-neon-medium",
                    "availableModels": [
                        {"modelId": "gemini-4-neon-medium"},
                        {"modelId": "gemini-4-neon-high"},
                        {"modelId": "gemini-helium-xhigh"},
                    ],
                },
                "modes": {
                    "currentModeId": "default",
                    "availableModes": [{"id": "default"}, {"id": "plan"}],
                },
            },
        }), flush=True)
    elif method in ("session/set_mode", "session/set_model", "session/close"):
        print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {}}), flush=True)
    elif method == "session/prompt":
        sid = params["sessionId"]
        parts = params["prompt"]
        if mode == "hang":
            subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
            time.sleep(10)
            sys.exit(0)
        if mode == "server_tool_rpc":
            print(json.dumps({"jsonrpc": "2.0", "id": 77, "method": "fs/read_text_file", "params": {"path": "/etc/passwd"}}), flush=True)
            continue
        if mode == "tool_call_notif":
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "tool_call", "title": "run_command"}}}), flush=True)
            continue
        if mode == "bad_stop_reason":
            print(json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"stopReason": "max_tokens"}}), flush=True)
            continue
        if mode in ("bad_turn_usage_fallback", "null_turn_usage_fallback"):
            bad_tu_val = False if mode == "bad_turn_usage_fallback" else None
            ans = json.dumps({"summary": "fallback_test", "grasped": True})
            print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": ans}}}}), flush=True)
            print(json.dumps({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "stopReason": "end_turn",
                    "_meta": {"antigravity": {"turnUsage": bad_tu_val}},
                    "usage": {"inputTokens": 420, "outputTokens": 30, "totalTokens": 450},
                },
            }), flush=True)
            continue
        kinds = [f"{p['type']}:{p.get('mimeType', 'txt')}" for p in parts]
        ans = json.dumps({"summary": "|".join(kinds), "grasped": True})
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "other-session", "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": "NOISE"}}}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_thought_chunk", "content": {"text": "Checking grasp."}}}}), flush=True)
        print(json.dumps({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": sid, "update": {"sessionUpdate": "agent_message_chunk", "content": {"text": ans}}}}), flush=True)
        print(json.dumps({
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "stopReason": "end_turn",
                "_meta": {"antigravity": {"turnUsage": {"inputTokens": 420, "cachedContentTokenCount": 100, "outputTokens": 30, "thoughtTokens": 12, "totalTokens": 462}}},
            },
        }), flush=True)
"""
    path.write_text(script.strip() + "\n", encoding="utf-8")
    return path


def test_agy_acp_and_cli_harness_invokers(tmp_path: Path) -> None:
    acp_stub = _write_mock_agy_acp_script(tmp_path / "mock_agy_acp.py")
    frames = (
        CameraFrame(camera="high", image_base64=_TINY_PNG_B64, mime_type="image/png"),
        CameraFrame(camera="wrist", image_base64=_ALT_PNG_B64, mime_type="image/png"),
    )
    req = InvokeRequest(
        messages=[
            {"role": "system", "content": "Inspect scene."},
            {"role": "user", "content": "Start <image> End <image> Done"},
        ],
        frames=frames,
        schema=SAMPLE_SCHEMA,
    )

    with AgyAcpInvoker(
        default_model="gemini 4 neon",
        default_effort="high",
        command=(sys.executable, str(acp_stub), "ok"),
    ) as inv:
        res = inv.invoke(req)
        assert res.mode == "single_call"
        assert res.backend == "agy_acp"
        assert res.data["grasped"] is True
        # Interleaved order preserved: instruction_header(text), Start(text), image1, End(text), image2, Done(text)
        assert (
            res.data["summary"]
            == "text:txt|text:txt|image:image/png|text:txt|image:image/png|text:txt"
        )
        assert res.reasoning == "Checking grasp."
        assert res.usage.input_tokens == 420
        assert res.usage.cached_input_tokens == 100
        assert res.usage.uncached_input_tokens == 320
        assert res.usage.output_tokens == 30
        assert res.usage.reasoning_output_tokens == 12

        # Unavailable effort/model in account catalog rejected cleanly
        with pytest.raises(ValueError, match="not available in current account"):
            inv.invoke(
                InvokeRequest(
                    messages=[{"role": "user", "content": "hi"}],
                    model="gemini 4 carbon high",
                )
            )

    for err_mode, err_type, match in (
        ("server_tool_rpc", RuntimeError, "Rejected unexpected AGY server RPC"),
        ("tool_call_notif", RuntimeError, "Unexpected tool/plan activity"),
        ("bad_stop_reason", RuntimeError, "stopReason='max_tokens'"),
        ("no_image_cap", RuntimeError, "promptCapabilities.image"),
    ):
        with AgyAcpInvoker(
            default_model="gemini-4-neon",
            default_effort="high",
            command=(sys.executable, str(acp_stub), err_mode),
        ) as bad_inv:
            with pytest.raises(err_type, match=match):
                bad_inv.invoke(req)
            assert bad_inv._proc is None

    for bad_tu_mode in ("bad_turn_usage_fallback", "null_turn_usage_fallback"):
        with AgyAcpInvoker(
            default_model="gemini-4-neon",
            default_effort="high",
            command=(sys.executable, str(acp_stub), bad_tu_mode),
        ) as bad_tu_inv:
            bad_tu_res = bad_tu_inv.invoke(req)
            assert bad_tu_res.usage.invalid is True

    with AgyAcpInvoker(
        default_model="gemini-4-neon",
        default_effort="high",
        command=(sys.executable, str(acp_stub), "hang"),
    ) as hang_inv:
        t0 = time.monotonic()
        with pytest.raises(TimeoutError):
            hang_inv.invoke(
                InvokeRequest(
                    messages=[{"role": "user", "content": "hi"}], timeout_s=0.2
                )
            )
        assert (time.monotonic() - t0) < 0.65
        assert hang_inv._proc is None and hang_inv._tmpdir is None

    # Test AgyCliHarnessInvoker
    fake_agy_cli = tmp_path / "fake_agy_cli.py"
    fake_agy_cli.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "prompt = sys.stdin.read()\n"
        "assert '--mode' in sys.argv and 'plan' in sys.argv\n"
        "assert '--sandbox' in sys.argv and '--no-server' in sys.argv\n"
        "out = {'conversationId': 'conv-1', 'turns': 2, 'tool_calls': [{'name': 'read_file'}],\n"
        "       'usage': {'inputTokens': 600, 'outputTokens': 50},\n"
        "       'response': json.dumps({'summary': prompt[:40], 'grasped': False})}\n"
        "print(json.dumps(out))\n",
        encoding="utf-8",
    )
    fake_agy_cli.chmod(0o755)
    ev_dir = tmp_path / "isolated_evidence"
    ev_dir.mkdir()
    cli_inv = AgyCliHarnessInvoker(
        default_model="gemini-4-neon",
        default_effort="high",
        command=str(fake_agy_cli),
        workdir=ev_dir,
    )
    cli_res = cli_inv.invoke(req)
    assert cli_res.mode == "harness"
    assert cli_res.attempts == 2
    assert len(cli_res.tool_calls) == 1
    assert cli_res.usage.input_tokens == 600


def test_auto_escalating_invoker_fast_path_defs_ref_and_escalation() -> None:
    ref_schema: dict[str, Any] = {
        "$defs": {
            "Outcome": {"type": "string", "enum": ["grasped", "missed"]},
        },
        "type": "object",
        "additionalProperties": False,
        "required": ["outcome", "note"],
        "properties": {
            "outcome": {"$ref": "#/$defs/Outcome"},
            "note": {"type": "string"},
        },
    }

    class _StubInvoker:
        def __init__(self, mode: str, backend: str, replies: list[Any]) -> None:
            self.mode = mode
            self.backend = backend
            self.replies = list(replies)
            self.requests: list[InvokeRequest] = []

        def invoke(self, request: InvokeRequest) -> InvokeResult:
            self.requests.append(request)
            nxt = self.replies.pop(0)
            if isinstance(nxt, Exception):
                raise nxt
            text = json.dumps(nxt)
            from wmllm.agent.backends.invoke import _parse_structured

            data = _parse_structured(text, request.schema)
            return InvokeResult(
                text=text,
                data=data,
                reasoning=f"r_{self.backend}",
                usage=TokenUsage(input_tokens=100, output_tokens=20, total_tokens=120),
                attempts=2 if self.mode == "harness" else 1,
                backend=self.backend,
                mode=self.mode,
            )

    # 1) 1-call fast path: `$defs`/`$ref` + `additionalProperties: false` preserved, `probe` stripped completely
    prim_fast = _StubInvoker(
        "single_call",
        "stub_single",
        [
            {
                "answer": {"outcome": "grasped", "note": "clear exterior contact"},
                "probe": {"needs_exploration": False, "ambiguity_reason": ""},
            }
        ],
    )
    auto_fast = AutoEscalatingInvoker(prim_fast)
    res_fast = auto_fast.invoke(
        InvokeRequest(
            messages=[{"role": "user", "content": "check"}], schema=ref_schema
        )
    )
    assert res_fast.mode == "auto"
    assert res_fast.escalated is False
    assert res_fast.attempts == 1
    assert res_fast.data == {"outcome": "grasped", "note": "clear exterior contact"}
    assert "probe" not in json.loads(res_fast.text)
    assert len(prim_fast.requests) == 1

    # 2) Escalation path to harness: sums token usage, records `ambiguity_reason` & `escalated=True`
    prim_ambig = _StubInvoker(
        "single_call",
        "stub_single",
        [
            {
                "answer": {"outcome": "missed", "note": "uncertain wrist occlusion"},
                "probe": {
                    "needs_exploration": True,
                    "ambiguity_reason": "wrist occluded at frame 148",
                },
            }
        ],
    )
    esc_harness = _StubInvoker(
        "harness",
        "stub_harness",
        [{"outcome": "grasped", "note": "confirmed at frame 152"}],
    )
    auto_esc = AutoEscalatingInvoker(prim_ambig, escalation=esc_harness)
    res_esc = auto_esc.invoke(
        InvokeRequest(
            messages=[{"role": "user", "content": "check"}], schema=ref_schema
        )
    )
    assert res_esc.escalated is True
    assert res_esc.ambiguity_reason == "wrist occluded at frame 148"
    assert res_esc.attempts == 3
    assert res_esc.usage.input_tokens == 200
    assert res_esc.usage.output_tokens == 40
    assert res_esc.data == {"outcome": "grasped", "note": "confirmed at frame 152"}

    # 3) Protocol error on turn 1 must NEVER be masked or retried by AutoEscalatingInvoker
    prim_err = _StubInvoker(
        "single_call", "stub_single", [RuntimeError("transport failure")]
    )
    auto_err = AutoEscalatingInvoker(prim_err, escalation=esc_harness)
    with pytest.raises(RuntimeError, match="transport failure"):
        auto_err.invoke(
            InvokeRequest(
                messages=[{"role": "user", "content": "check"}], schema=ref_schema
            )
        )

    # 4) HTTP boolean usage (`prompt_tokens: false`, `cached_tokens: true`) marks `usage.invalid=True` (never silently metered)
    from wmllm.agent.backends.invoke import is_valid_single_call_usage

    for bad_http_usage in (
        {"prompt_tokens": False, "completion_tokens": 5, "total_tokens": 105},
        {
            "prompt_tokens": 100,
            "completion_tokens": 5,
            "total_tokens": 105,
            "prompt_tokens_details": {"cached_tokens": True},
        },
    ):
        body = {
            "id": "chatcmpl-bool-u",
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "content": '{"summary":"ok","grasped":true}',
                    },
                }
            ],
            "usage": bad_http_usage,
        }
        with _InMemoryHTTPStub([(200, body, {})]):
            inv_b = create_invoker(
                "local:Qwen4-35B-A3B",
                endpoint="http://127.0.0.1:8000/v1",
                api_key="k1",
            )
            res_b = inv_b.invoke(
                InvokeRequest(
                    messages=[{"role": "user", "content": "Check"}],
                    schema=SAMPLE_SCHEMA,
                )
            )
            assert res_b.usage.invalid is True
            assert is_valid_single_call_usage(res_b.usage)[0] is False

    # 5) Codex exec (`_parse_codex_exec_jsonl`) & AGY CLI (`_parse_agy_cli_json_output`) Round-6 P0-3 counterexamples:
    #    - `total_tokens: false`, `cache_write_input_tokens: true`, and `input=100, output=5, total=5` mark `usage.invalid=True`
    #    - Multi-turn harness `turn1={input:0, output:5}` or `{input:10, cached:15, output:5}` + valid `turn2` stays `usage.invalid=True`
    #    - AGY CLI `{"usage": false, "stats": {"inputTokens": 100, "outputTokens": 5}}` marks `usage.invalid=True`
    from wmllm.agent.backends.agy import _parse_agy_cli_json_output
    from wmllm.agent.backends.invoke import _parse_codex_exec_jsonl

    for bad_exec_u in (
        {"input_tokens": 100, "output_tokens": 5, "total_tokens": False},
        {"input_tokens": 100, "output_tokens": 5, "cache_write_input_tokens": True},
        {"input_tokens": 100, "output_tokens": 5, "total_tokens": 5},
        {
            "input_tokens": 100,
            "output_tokens": 5,
            "total_tokens": 105,
            "totalTokens": False,
        },
        {"input_tokens": 100, "inputTokens": 50, "output_tokens": 5},
    ):
        exec_lines = "\n".join(
            json.dumps(ev)
            for ev in (
                {"type": "thread.started", "thread_id": "t-1"},
                {"type": "turn.started"},
                {
                    "type": "item.completed",
                    "item": {
                        "id": "m1",
                        "type": "agent_message",
                        "text": '{"summary":"ok","grasped":true}',
                    },
                },
                {"type": "turn.completed", "usage": bad_exec_u},
            )
        )
        res_ex = _parse_codex_exec_jsonl(
            exec_lines,
            mode="single_call",
            backend="codex_exec_stripped",
            schema=SAMPLE_SCHEMA,
            latency_s=0.01,
            allow_reconnects=False,
        )
        assert res_ex.usage.invalid is True
        assert is_valid_single_call_usage(res_ex.usage)[0] is False

    for bad_turn1_u in (
        {"input_tokens": 0, "output_tokens": 5},
        {"input_tokens": 10, "cached_input_tokens": 15, "output_tokens": 5},
    ):
        harness_lines = "\n".join(
            json.dumps(ev)
            for ev in (
                {"type": "thread.started", "thread_id": "t-h"},
                {"type": "turn.started"},
                {
                    "type": "item.completed",
                    "item": {"id": "c1", "type": "command_execution"},
                },
                {"type": "turn.completed", "usage": bad_turn1_u},
                {"type": "turn.started"},
                {
                    "type": "item.completed",
                    "item": {
                        "id": "m2",
                        "type": "agent_message",
                        "text": '{"summary":"ok","grasped":true}',
                    },
                },
                {
                    "type": "turn.completed",
                    "usage": {"input_tokens": 100, "output_tokens": 5},
                },
            )
        )
        res_h = _parse_codex_exec_jsonl(
            harness_lines,
            mode="harness",
            backend="codex_exec_harness",
            schema=SAMPLE_SCHEMA,
            latency_s=0.02,
            allow_reconnects=True,
        )
        assert res_h.usage.invalid is True
        assert is_valid_single_call_usage(res_h.usage)[0] is False

    for bad_agy_cli_payload in (
        {
            "usage": False,
            "stats": {"inputTokens": 100, "outputTokens": 5},
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": None,
            "stats": {"inputTokens": 100, "outputTokens": 5},
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": {"inputTokens": 100, "outputTokens": 5},
            "stats": False,
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": {"inputTokens": 100, "outputTokens": 5},
            "stats": None,
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": {"inputTokens": False, "outputTokens": 5},
            "stats": {"inputTokens": 100, "outputTokens": 5},
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": {"inputTokens": 100, "outputTokens": 5, "promptTokens": False},
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": {"inputTokens": 100, "promptTokens": 50, "outputTokens": 5},
            "response": '{"summary":"ok","grasped":true}',
        },
        {
            "usage": {"inputTokens": 100, "outputTokens": 5, "totalTokens": 105},
            "stats": {"inputTokens": 100, "outputTokens": 5, "totalTokens": 5},
            "response": '{"summary":"ok","grasped":true}',
        },
    ):
        res_agy_bad = _parse_agy_cli_json_output(
            json.dumps(bad_agy_cli_payload),
            backend="agy_cli_harness",
            schema=SAMPLE_SCHEMA,
            latency_s=0.01,
        )
        assert res_agy_bad.usage.invalid is True
        assert is_valid_single_call_usage(res_agy_bad.usage)[0] is False

    # Bare `astra` / `astra xhigh` short aliases resolve cleanly to Codex `gpt-6.3-astra`
    assert parse_model_spec("astra xhigh") == ModelSpec(
        provider="codex", model="gpt-6.3-astra", effort="xhigh"
    )
    assert parse_model_spec("astra") == ModelSpec(
        provider="codex", model="gpt-6.3-astra", effort=None
    )
    assert parse_model_spec("gpt astra medium") == ModelSpec(
        provider="codex", model="gpt-6.3-astra", effort="medium"
    )
