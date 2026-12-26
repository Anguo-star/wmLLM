"""Only the operator can configure endpoints, credentials and served model names."""

import base64
import http.client
import io
import json
import os
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .types import BenchmarkError

_NON_RETRYABLE_HTTP = {400, 401, 403, 404, 413, 422}


def models(benchmark=None, protocol=None):
    names = os.getenv("WM_BENCHMARK_MODELS", "local:Qwen4-35B-A3B").split(",")
    registered = tuple(name.strip() for name in names if name.strip() not in ("", "mock"))
    if benchmark == "robotwin" and protocol != "nanoastra":
        # One XPolicyLab server binds a single policy. Never relabel it via HTTP.
        policy = os.getenv("WM_BENCHMARK_XPOLICY_MODEL")
        return (policy,) if policy else registered[:1]
    return registered + ("mock",) if benchmark in ("erqa", "cv-bench", "mmmu") else registered


def image_part(image, camera=None):
    buf = io.BytesIO()
    image.save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    part = {"type": "image_url", "image_url": {"url": url}}
    if camera:
        part["camera"] = camera
    return part


def api_base():
    return (
        os.getenv("WM_BENCHMARK_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "http://127.0.0.1:8000/v1"
    )


def enable_thinking():
    value = os.getenv("WM_BENCHMARK_ENABLE_THINKING", "").lower()
    if not value:
        return None
    if value not in ("true", "false"):
        raise BenchmarkError("WM_BENCHMARK_ENABLE_THINKING 必须为 true 或 false")
    return value == "true"


def _post_json(request, *, timeout=180, attempts=10):
    last_exc = None
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as exc:
            last_exc = exc
            if exc.code in _NON_RETRYABLE_HTTP or attempt == attempts:
                break
        except (TimeoutError, URLError, http.client.HTTPException, OSError) as exc:
            last_exc = exc
            if attempt == attempts:
                break
        time.sleep(min(15.0, 0.5 * (2 ** (attempt - 1))))
    raise BenchmarkError(f"模型服务请求失败 {last_exc}", "MODEL_UNAVAILABLE", 503) from last_exc


def complete(model, content=None, budget=300, *, record=None, messages=None, chat_template_kwargs=None):
    if (content is None) == (messages is None):
        raise ValueError("Supply either a user message or a conversation")
    if model == "mock":
        return "A"
    base = api_base()
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    body = {
        "model": model.removeprefix("local:"),
        "messages": messages if messages is not None else [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": budget,
    }
    thinking = enable_thinking()
    if chat_template_kwargs is not None:
        body["chat_template_kwargs"] = chat_template_kwargs
    elif thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    request = Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    reply = _post_json(request)
    try:
        choice = reply["choices"][0]
        message = choice["message"]
        prediction = message["content"]
        # SGLang can serialize an empty generation as null. Keep the raw reply
        # for audit and let the task score it as a non-answer, like an empty string.
        if (
            prediction is None
            and choice.get("finish_reason") in ("stop", "length")
            and message.get("role") == "assistant"
            and not any(message.get(k) for k in ("tool_calls", "function_call", "refusal"))
            and not reply.get("error")
        ):
            prediction = ""
        if not isinstance(prediction, str):
            raise TypeError
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise BenchmarkError("模型响应格式无效", "INVALID_RESPONSE", 502) from exc
    if record:
        record(reply)
    return prediction
