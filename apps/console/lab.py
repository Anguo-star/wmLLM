"""Display the loopback console through the existing Jupyter kernel connection."""

import argparse
import json
import os
import subprocess
import sys
import time
from functools import partial
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from uuid import uuid4

HERE = Path(__file__).resolve().parent
PORT = 8768
READ = {
    "/benchmark",
    "/benchmark/collections",
    "/benchmark/paths",
    "/benchmark/info",
    "/benchmark/children",
    "/benchmark/status",
    "/benchmark/results",
    "/benchmark/comparison",
    "/benchmark/result",
    "/production",
    "/calibration",
    "/config",
    "/preview",
    "/events",
    "/catalog",
    "/catalog/coverage",
    "/catalog/verification",
}
WRITE = {
    "/benchmark/check",
    "/benchmark/preview",
    "/benchmark/plan",
    "/benchmark/run",
    "/benchmark/cancel",
    "/benchmark/compare",
    "/catalog/add",
    "/catalog/verify",
    "/catalog/move",
    "/production",
    "/calibrate",
    "/measure",
    "/fit",
    "/run",
    "/pause",
    "/resume",
    "/stop",
    "/hint",
    "/retry",
    "/refresh",
    "/login",
}


def request(port, url, body=None):
    """Use loopback only. Never follow redirects or contact an external host."""
    conn = HTTPConnection("127.0.0.1", port, timeout=375 if url.partition("?")[0] == "/preview" else 75)
    try:
        if body is None:
            conn.request("GET", url)
        else:
            conn.request("POST", url, json.dumps(body), {"Content-Type": "application/json"})
        response = conn.getresponse()
        if url == "/":
            return response.read().decode("utf-8")
        return json.load(response)
    finally:
        conn.close()


def connect(comm, msg, *, port, page):
    """Each notebook view stays attached to its own backend."""

    @comm.on_msg
    def handle(message):
        data = message["content"]["data"]
        url, body = data["url"], data.get("body")
        routes = READ if body is None else WRITE
        try:
            if url.partition("?")[0] not in routes:
                raise ValueError("操作台请求无效")
            response = request(port, url, body)
            if url.partition("?")[0] == "/benchmark/paths":
                response["editable"] = False
        except (OSError, HTTPException, ValueError):
            response = {"error": "操作台服务未响应，请重新运行单元格"}
        comm.send({"id": data["id"], "response": response})

    comm.send({"page": page})


def config(port):
    try:
        data = request(port, "/config")
        if isinstance(data, dict) and {"models", "views", "scenes"} <= data.keys():
            return data
    except ConnectionRefusedError:
        return None
    except ValueError as exc:
        raise RuntimeError(f"{port} 端口未返回有效的操作台配置") from exc
    raise RuntimeError(f"{port} 端口已由其他服务占用，请检查后再试")


def ensure(port, *, explicit=False):
    """A service upgrades itself on its own port. Never scan or evict a listener."""
    current = config(port)
    process = None
    if current is None:
        print("正在启动仿真服务，读取模型列表…")
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "apps.console.server",
                "--port",
                str(port),
            ],
            cwd=HERE.parents[1],
            env=dict(
                os.environ,
                PATH=os.environ["PATH"] + os.pathsep + str(Path.home() / ".local/bin"),
            ),
            stdout=subprocess.DEVNULL,
            start_new_session=True,
        )
    elif not current.get("console_id"):
        if explicit:
            return
        raise RuntimeError(f"{port} 上的旧版不支持自动升级，请先保存回放并关闭旧服务")
    else:
        result = request(port, "/_sync", {"workspace": str(HERE)})
        if result.get("state") == "ready":
            return
        if result.get("state") == "busy":
            print("当前任务已保留。结束后重新运行单元格即可升级。")
            return
        if result.get("state") != "updating":
            raise RuntimeError(result.get("error", "无法检查操作台版本"))
        print("正在原端口升级操作台…")

    wait_ready(port, current, process)


def wait_ready(port, current, process):
    for _ in range(120):
        time.sleep(0.5)
        try:
            active = config(port)
        except (ConnectionResetError, HTTPException):
            continue
        if (
            active
            and active.get("console_id")
            and (not current or active["console_id"] != current["console_id"])
        ):
            return
        if process and process.poll() is not None:
            raise RuntimeError("启动失败，请检查仿真环境与端口占用")
    raise TimeoutError("启动较慢，请稍后重试")


def show(port=None):
    from ipykernel.connect import get_connection_file
    from IPython import get_ipython
    from IPython.display import HTML, display

    target = PORT if port is None else port
    ensure(target, explicit=port is not None)
    kernel = Path(get_connection_file()).stem.removeprefix("kernel-")
    handler = partial(connect, port=target, page=request(target, "/"))
    get_ipython().kernel.comm_manager.register_target("wmllm.console", handler)
    html = (HERE / "lab.html").read_text(encoding="utf-8")
    display(HTML(html.replace("__KERNEL__", kernel).replace("__VIEW__", uuid4().hex)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    show(parser.parse_args().port)
