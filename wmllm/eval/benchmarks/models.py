"""Only the operator can configure endpoints, credentials and served model names."""

import base64
import io
import json
import os
from urllib.error import URLError
from urllib.request import Request, urlopen

from .types import BenchmarkError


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


def complete(model, content, budget=300, *, record=None):
    if model == "mock":
        return "A"
    base = api_base()
    headers = {"Content-Type": "application/json"}
    if key := os.getenv("OPENAI_API_KEY"):
        headers["Authorization"] = "Bearer " + key
    body = {
        "model": model.removeprefix("local:"),
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "max_tokens": budget,
    }
    thinking = enable_thinking()
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    request = Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(), headers)
    try:
        with urlopen(request, timeout=90) as response:
            reply = json.load(response)
        prediction = reply["choices"][0]["message"]["content"]
        if not isinstance(prediction, str):
            raise TypeError
    except (TimeoutError, URLError) as exc:
        raise BenchmarkError(f"模型服务请求失败 {exc}", "MODEL_UNAVAILABLE", 503) from exc
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise BenchmarkError("模型响应格式无效", "INVALID_RESPONSE", 502) from exc
    if record:
        record(reply)
    return prediction
