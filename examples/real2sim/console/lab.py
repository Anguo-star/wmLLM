"""Display the loopback console through the existing Jupyter kernel connection."""

import argparse
import json
import os
import subprocess
import sys
import time
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from uuid import uuid4

from ipykernel.connect import get_connection_file
from IPython import get_ipython
from IPython.display import HTML, display

HERE = Path(__file__).resolve().parent
PORT = 8765
READ = {"/calibration", "/config", "/preview", "/events"}
WRITE = {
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


def request(url, body=None):
    """Only the console's own routes, always on the kernel host. Never follow redirects."""
    if url.partition("?")[0] not in (READ if body is None else WRITE):
        raise ValueError("操作台请求无效")
    conn = HTTPConnection("127.0.0.1", PORT, timeout=75)
    try:
        if body is None:
            conn.request("GET", url)
        else:
            conn.request(
                "POST", url, json.dumps(body), {"Content-Type": "application/json"}
            )
        return json.load(conn.getresponse())
    finally:
        conn.close()


def connect(comm, msg):
    """The browser can request only the fixed local API, never Python or shell code."""

    @comm.on_msg
    def handle(message):
        data = message["content"]["data"]
        try:
            response = request(data["url"], data.get("body"))
        except (OSError, HTTPException, ValueError):
            response = {"error": "操作台服务未响应，请重新运行单元格"}
        comm.send({"id": data["id"], "response": response})

    comm.send({"page": (HERE / "index.html").read_text(encoding="utf-8")})


def show(port=None):
    global PORT
    PORT = port if port is not None else 8765
    try:
        config = request("/config")
        while (
            port is None
            and {"models", "views", "scenes"} <= config.keys()
            and "visual" not in config
        ):
            print(f"保留旧版 {PORT}，检查新版端口 {PORT + 1}。")
            PORT += 1
            config = request("/config")
    except ConnectionRefusedError:
        print("正在启动仿真服务，读取模型列表…")
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "examples.real2sim.console.server",
                "--port",
                str(PORT),
            ],
            cwd=HERE.parents[2],
            env=dict(
                os.environ,
                PATH=os.environ["PATH"] + os.pathsep + str(Path.home() / ".local/bin"),
            ),
            stdout=subprocess.DEVNULL,
            start_new_session=True,
        )
        for _ in range(120):
            time.sleep(0.5)
            if process.poll() is not None:
                raise RuntimeError(
                    "启动失败，请确认已运行 bash scripts/env/setup_inspatio_env.sh"
                )
            try:
                config = request("/config")
                break
            except ConnectionRefusedError:
                continue
        else:
            raise TimeoutError("启动较慢，请稍后再运行本单元格")
    if not {"models", "views", "scenes"} <= config.keys():
        raise RuntimeError(f"{PORT} 端口已由其他服务占用")
    kernel = Path(get_connection_file()).stem.removeprefix("kernel-")
    get_ipython().kernel.comm_manager.register_target("wmllm.console", connect)
    html = (HERE / "lab.html").read_text(encoding="utf-8")
    display(HTML(html.replace("__KERNEL__", kernel).replace("__VIEW__", uuid4().hex)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int)
    show(parser.parse_args().port)
