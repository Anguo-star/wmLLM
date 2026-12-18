"""Local console lifecycle. Only standard-library modules are needed to bootstrap."""

import argparse
import os
import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sibling = ROOT.parent / "wm_runtime"
if not (os.getenv("WM_RUNTIME") or os.getenv("WM_AG_DATA")) and (
    sibling / "envs/inspatio-py312"
).is_dir():
    os.environ["WM_RUNTIME"] = str(sibling)

from examples.real2sim.console import lab  # noqa: E402
from scripts.env import setup_inspatio_env as setup  # noqa: E402


def prepare():
    runtime = setup.RUNTIME
    uv = os.getenv("UV") or shutil.which("uv")
    if not uv:
        name = "uv.exe" if os.name == "nt" else "uv"
        uv = next(
            (str(p) for p in (runtime / "bin" / name, runtime / ".uv-tools/bin" / name,
                              Path.home() / ".local/bin" / name) if p.is_file()), None
        )
    if not uv:
        raise RuntimeError("请先安装 uv 或设置 UV 指向可执行文件")
    os.environ.update(UV=uv, PYTHONUTF8="1", WM_RUNTIME=str(runtime))
    os.environ.setdefault("UV_LINK_MODE", "copy")
    manifest = setup.ASSETS / "public.sha256"
    if not manifest.is_file() or not setup.SRC.is_dir():
        setup.run(uv, "run", "--no-project", "--python", "3.12", setup.__file__)
    else:
        setup.checkout()
        setup.sync(uv)
        setup.verify_manifest(manifest)
    setup.run(setup.PYTHON, "-c", "import cv2, mujoco, r2s2r")


def manage(port, action):
    current = lab.config(port)
    if not current:
        return False
    if not current.get("launcher") or not current.get("console_id"):
        raise RuntimeError("旧版服务不支持管理，请先保存回放并手动关闭")
    result = lab.request(port, "/_sync", {
        "workspace": str(lab.HERE), "action": action,
        "console_id": current["console_id"],
    })
    state = result.get("state")
    if state == "busy":
        raise RuntimeError("任务、标定或登录尚未结束，已保留当前服务，请稍后重试")
    if state == "ready" and action == "start":
        return True
    if state != "stopping":
        raise RuntimeError(result.get("error", "无法安全停止当前服务"))
    for _ in range(100):
        time.sleep(0.1)
        try:
            if lab.config(port) is None:
                return False
        except (ConnectionResetError, lab.HTTPException):
            continue
    raise RuntimeError("等待关闭超时，未启动新进程")


def launch(port):
    prepare()
    log = setup.RUNTIME / "cache/console" / f"{port}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    print(f"启动日志 {log}", flush=True)
    with log.open("ab") as stream:
        process = subprocess.Popen(
            [setup.PYTHON, "-m", "examples.real2sim.console.server", "--port", str(port)],
            cwd=ROOT, stdin=subprocess.DEVNULL, stdout=stream, stderr=stream,
            start_new_session=os.name != "nt",
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
        )
    lab.wait_ready(port, None, process)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", nargs="?", default="start",
                        choices=("start", "stop", "restart", "status"))
    parser.add_argument("--port", type=int, default=lab.PORT)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    port = args.port
    if not 1 <= port <= 65535:
        parser.error("端口必须在 1 到 65535 之间")
    if args.action == "status":
        data = lab.config(port)
        if not data:
            print(f"{port} 未运行")
            return
    else:
        reuse = manage(port, args.action)
        if args.action == "stop":
            print(f"{port} 已停止")
            return
        if not reuse:
            launch(port)
        data = lab.config(port)
    url = f"http://127.0.0.1:{port}/"
    print(url, data.get("accounts", {}), flush=True)
    if args.action != "status" and not args.no_browser:
        if os.name == "nt" or os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY"):
            webbrowser.open(url)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, subprocess.CalledProcessError, lab.HTTPException) as exc:
        sys.exit(f"wmLLM 启动器错误：{exc}")
