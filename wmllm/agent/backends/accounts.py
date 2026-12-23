"""Use the official local logins. No tokens, account files or shell commands from the browser."""

import base64
import json
import os
import shutil
import subprocess
import tempfile
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path


@contextmanager
def rpc(command, folder, timeout_s=180):
    """New stdio session per decision. Only image and text blocks cross this boundary."""
    with subprocess.Popen(
        command,
        cwd=folder,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    ) as process:
        expired = threading.Event()

        def expire():
            expired.set()
            process.kill()

        timeout = threading.Timer(timeout_s, expire)
        timeout.start()

        def call(index, method, params, receive=None):
            def send(message):
                print(
                    json.dumps({"jsonrpc": "2.0", **message}),
                    file=process.stdin,
                    flush=True,
                )

            request = {"method": method, "params": params}
            if index is None:
                send(request)
                return
            send({"id": index, **request})
            for line in process.stdout:
                message = json.loads(line)
                if "method" in message:
                    if "id" in message:
                        send(
                            {
                                "id": message["id"],
                                "error": {"code": -32601, "message": "No tools"},
                            }
                        )
                    elif receive and message["method"] == "session/update":
                        update = message["params"]["update"]
                        if update.get("sessionUpdate") == "agent_message_chunk":
                            receive(update["content"].get("text", ""))
                    continue
                if message.get("id") == index:
                    if "error" in message:
                        raise ValueError(
                            f"{command[0]} 拒绝了 {method}，请检查模型权限、登录和额度"
                        )
                    return message["result"]
            if expired.is_set():
                raise subprocess.TimeoutExpired(command, timeout_s)
            raise ValueError(f"{command[0]} 未响应，请检查登录状态或重试")

        try:
            yield call
        finally:
            timeout.cancel()
            process.terminate()


def available(provider):
    if provider == "codex":
        with (
            tempfile.TemporaryDirectory() as folder,
            rpc(["codex", "app-server"], folder, timeout_s=15) as call,
        ):
            call(1, "initialize", {"clientInfo": {"name": "wmllm", "version": "1"}})
            call(None, "initialized", {})
            page = call(2, "model/list", {"includeHidden": False})
            items = page["data"]
            while cursor := page.get("nextCursor"):
                page = call(3, "model/list", {"cursor": cursor, "includeHidden": False})
                items.extend(page["data"])
            return [
                AccountModel(
                    item["id"],
                    provider,
                    tuple(
                        level["reasoningEffort"]
                        for level in item.get("supportedReasoningEfforts", [])
                    ),
                    item.get("defaultReasoningEffort", ""),
                )
                for item in items
                if "image" in item.get("inputModalities", [])
            ]
    output = subprocess.check_output(
        ["agy", "models"], text=True, stderr=subprocess.DEVNULL, timeout=25
    )
    groups = {}
    for name in (
        line.split()[0] for line in output.splitlines() if line.startswith("gemini-")
    ):
        base, _, level = name.rpartition("-")
        if level in {"minimal", "low", "medium", "high", "xhigh", "max", "ultra"}:
            groups.setdefault(base, []).append(level)
        else:
            groups.setdefault(name, [])
    return [
        AccountModel(name, provider, tuple(levels), levels[0] if levels else "")
        for name, levels in groups.items()
    ]


def discover(provider):
    if not shutil.which(provider):
        return "未安装", {}
    arg = "status" if provider == "codex" else "--status"
    try:
        if subprocess.run(
            [provider, "login", arg], capture_output=True, timeout=15, check=False
        ).returncode:
            return "未登录", {}
        models = {provider + ":" + model.name: model for model in available(provider)}
        return ("已登录" if models else "暂无模型"), models
    except (OSError, subprocess.SubprocessError, KeyError, ValueError):
        return "读取失败", {}


@dataclass(frozen=True)
class AccountModel:
    name: str
    provider: str
    efforts: tuple[str, ...] = ()
    effort: str = ""

    def generate(self, messages):
        prompt = "仅根据附件回答，不使用任何工具。\n"
        images = []
        for block in messages[0]["content"]:
            if block["type"] == "text":
                prompt += block["text"]
            else:
                images.append(block["image_url"]["url"].split(",", 1)[1])
                prompt += f"（图{len(images)}）"
        with tempfile.TemporaryDirectory() as folder:
            if self.provider == "codex":
                yield self._codex(folder, prompt, images)
            else:
                yield self._gemini(folder, prompt, images)

    def _codex(self, folder, prompt, images):
        output = Path(folder) / "answer.txt"
        args = [
            "codex",
            "exec",
            "--model",
            self.name,
            "--sandbox",
            "read-only",
            "--ephemeral",
            "--ignore-user-config",
            "--ignore-rules",
            "--skip-git-repo-check",
            "--disable",
            "shell_tool",
            "--disable",
            "apps",
            "--output-last-message",
            str(output),
        ]
        if self.effort:
            args.extend(["-c", "model_reasoning_effort=" + json.dumps(self.effort)])
        for i, data in enumerate(images):
            path = Path(folder) / f"view-{i}.jpg"
            path.write_bytes(base64.b64decode(data))
            args.extend(["--image", str(path)])
        result = subprocess.run(
            [*args, "-"],
            input=prompt,
            text=True,
            cwd=folder,
            capture_output=True,
            timeout=180,
            check=False,
        )
        if result.returncode or not output.is_file():
            raise ValueError("Codex 未返回结果，请检查登录、模型权限或额度")
        return output.read_text(encoding="utf-8")

    def _gemini(self, folder, prompt, images):
        with rpc(
            ["agy", "acp", "--sandbox", "--include-default-customizations=false"],
            folder,
            timeout_s=600,
        ) as call:
            info = call(
                1, "initialize", {"protocolVersion": 1, "clientCapabilities": {}}
            )
            if not info["agentCapabilities"]["promptCapabilities"].get("image"):
                raise ValueError("当前 agy 不支持图像输入")
            session = call(
                2, "session/new", {"cwd": os.path.abspath(folder), "mcpServers": []}
            )
            sid = session["sessionId"]
            model = f"{self.name}-{self.effort}" if self.effort else self.name
            call(3, "session/set_model", {"sessionId": sid, "modelId": model})
            parts = [
                {"type": "image", "mimeType": "image/jpeg", "data": data}
                for data in images
            ]
            parts.append({"type": "text", "text": prompt})
            chunks = []
            result = call(
                4, "session/prompt", {"sessionId": sid, "prompt": parts}, chunks.append
            )
            if result.get("stopReason") != "end_turn" or not chunks:
                raise ValueError("Gemini 未返回结果，请检查模型是否可用于多图对话")
            return "".join(chunks)
