import json
import os
import re
import signal
import socket
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from wmllm.eval import vqa_benchmarks as vqa
from wmllm.trainer.sft import read_options, read_recipe

ROOT = Path(__file__).resolve().parents[1]


def test_local_staging_reports_time_only_on_extraction(tmp_path):
    script = r"""
set -e
source "$CODE_DIR/scripts/env/wm_env.sh"
df() { printf 'header\nlocal 0 0 30000000\n'; }
mkdir -p "$WM_RUNTIME/overlays" bundle/{envs/test/bin,python/cpython/bin}
touch bundle/python/cpython/bin/python3
chmod +x bundle/python/cpython/bin/python3
tar -C bundle -cf "$WM_RUNTIME/overlays/test.tar" .
echo stamp > "$WM_RUNTIME/overlays/test.stamp"
wm_stage_local test
test -x "$WM_VENV/bin/python"
wm_stage_local test
"""
    env = dict(os.environ, WM_LOCAL_ENV_ROOT=str(tmp_path / "cache"), WM_LOCAL_ENV_CACHE="auto",
               RUNTIME_DIR=str(tmp_path / "runtime"), WM_VENV="", CODE_DIR=str(ROOT))
    result = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True, text=True, check=True)
    assert not result.stdout
    assert result.stderr.count("Staging local NVMe") == result.stderr.count("Staged local NVMe") == 1
    assert re.search(r"Staged local NVMe test -> .*cache/test in \d+s\n", result.stderr)


def test_eval_launcher_ignores_changes_after_main_starts(tmp_path):
    # While main is busy printing help, simulate another writer extending the script.
    script = tmp_path / "run_eval.sh"
    script.write_bytes((ROOT / "scripts/eval/run_eval.sh").read_bytes())
    hook = tmp_path / "hook.sh"
    hook.write_text("""cat() { printf '"' >> "$0"; command cat; }\n""")
    result = subprocess.run(["bash", str(script), "--help"], check=False, env={**os.environ, "BASH_ENV": str(hook)},
                            capture_output=True, text=True)
    assert script.read_bytes().endswith(b'"')
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(("backend", "venv", "parallel", "memory"), [
    ("sglang", "areal", "--tp-size", "--mem-fraction-static"),
    ("vllm", "vllm", "--tensor-parallel-size", "--gpu-memory-utilization"),
])
def test_serve_model_dry_run(tmp_path, backend, venv, parallel, memory):
    args = [sys.executable, "-m", "wmllm.serving", f"--MODEL_DIR={tmp_path}", f"--BACKEND={backend}",
            "--GPU=2,3", "--TP=2", "--MEM_FRACTION=0.65", "--dry-run"]
    env = {"PATH": os.environ["PATH"], "WM_RUNTIME": str(tmp_path)}
    output = subprocess.check_output(args, text=True, env=env)
    assert f"/{venv}-py312/bin/python" in output and "CUDA_VISIBLE_DEVICES=2,3" in output
    assert f"{parallel} 2 {memory} 0.65" in output and "wmllm.eval " not in output
    (tmp_path / "config.json").write_text('{"model_type": "qwen4_moe"}')
    output = subprocess.check_output([*args, "--SERVER_ARG=--custom=false"], text=True, env=env)
    assert f"/{backend}-qwen4-py312/bin/python" in output and "wmllm.eval.serving" in output
    assert "--custom=false" in output
    output = subprocess.check_output(args, text=True, env=dict(env, WM_EVAL_CONTROL_TOKEN="secret"))
    assert "wmllm.eval.serving" in output and "secret" not in output


@pytest.mark.parametrize("backend,tp,config,native,protected", [
    ("sglang", 4, {"model_type": "qwen3_5"}, [], (1, 1)),
    ("sglang", 2, {"text_config": {"model_type": "qwen3_5"}}, [], (1, 1)),
    ("sglang", None, {"model_type": "qwen3_5"}, ["--tp-size", "4"], (1, 1)),
    ("sglang", None, {"model_type": "qwen3_5"}, ["--tensor-parallel-size=4"], (1, 1)),
    ("sglang", 4, {"model_type": "qwen3_5"}, ["--tp-size=1"], (1, 0)),
    ("sglang", 1, {"model_type": "qwen3_5"}, [], (1, 0)),
    ("sglang", 1, {"model_type": "qwen3_5"}, ["--disable-cuda-graph=false"], (0, 0)),
    ("sglang", 1, {"model_type": "qwen3_5"}, ["--cuda-graph-max-bs=4"], (0, 0)),
    ("sglang", None, {"text_config": {"model_type": "qwen3_5"}}, [], (1, 0)),
    ("sglang", 4, {"model_type": "qwen3_5_moe"}, [], (0, 0)),
    ("sglang", 4, None, [], (0, 0)),
    ("vllm", 4, {"model_type": "qwen3_5"}, [], (0, 0)),
])
def test_qwen_sglang_tp_defaults(tmp_path, backend, tp, config, native, protected):
    from wmllm import serving

    if config is not None:
        (tmp_path / "config.json").write_text(json.dumps(config))
    args = serving._parse_args([f"--model-dir={tmp_path}", f"--backend={backend}", "--dry-run",
                                *([f"--tp={tp}"] if tp else []), *(f"--server-arg={arg}" for arg in native)])
    cmd = serving._backend_args(args)
    assert (cmd.count("--disable-cuda-graph"), cmd.count("--disable-custom-all-reduce")) == protected
    assert "--disable-decode-cuda-graph" not in cmd
    assert args.server_arg == native


@pytest.mark.parametrize("native,added", [
    (["--disable-cuda-graph", "--disable-custom-all-reduce"], []),
    (["--disable-cuda-graph=false"], ["--disable-custom-all-reduce"]),
    (["--cuda-graph-max-bs=4"], ["--disable-custom-all-reduce"]),
    (["--disable-custom-all-reduce=false"], ["--disable-cuda-graph"]),
])
def test_qwen_sglang_respects_explicit_server_flags(tmp_path, native, added):
    from wmllm import serving

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    args = serving._parse_args([f"--model-dir={tmp_path}", "--tp=4", "--dry-run",
                                *(f"--server-arg={arg}" for arg in native)])
    cmd = serving._backend_args(args)
    assert cmd[-len(native):] == native
    assert [flag for flag in cmd[:-len(native)] if flag.startswith("--disable-")] == added


@pytest.fixture
def fake_server(tmp_path, monkeypatch):
    # Exercise both real launchers, including staging and cleanup, using only a loopback HTTP stub.
    for name in ("WM_VENV", "RUNTIME_DIR", "CUDA_VISIBLE_DEVICES", "WM_EVAL_BACKEND_ARGS", "WM_EVAL_SERVER_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    for key, value in {
        "CODE_DIR": ROOT, "WM_ROOT": ROOT, "TMPDIR": tmp_path, "WM_RUNTIME": tmp_path,
        "WM_LOCAL_ENV_CACHE": "off", "EVAL_BACKEND": "sglang", "WM_SGLANG_START_TIMEOUT": 12,
        "WM_BENCHMARK_PYTHON": tmp_path / "envs/vqa-eval-py312/bin/python",
    }.items():
        monkeypatch.setenv(key, str(value))

    def executable(path, body):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("#!/bin/bash\nset -eu\n" + body)
        path.chmod(0o755)

    executable(tmp_path / "bin/nvidia-smi", "printf '0, 120, 0\\n1, 350, 1\\n'")
    monkeypatch.setenv("PATH", f"{tmp_path}/bin:{os.environ['PATH']}")
    monkeypatch.setenv("http_proxy", "http://127.0.0.1:1")
    monkeypatch.setenv("no_proxy", "")
    for profile in ("areal", "vqa-eval", "sglang-qwen4", "vllm"):
        path = tmp_path / f"envs/{profile}-py312/bin/python"
        path.parent.mkdir(parents=True)
        path.write_text(f"#!{sys.executable}\n" + r"""
import os, signal, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

root = Path(os.environ["TMPDIR"])
args = sys.argv[1:]
if args[0] == "-c":
    print(root / "empty")
    sys.exit()
if args[:2] == ["-m", "wmllm.serving"]:
    os.execv(sys.executable, [sys.executable, *args])
if args[0] == "-m":
    assert args[1:3] == ["wmllm.eval", "vqa-benchmarks"] and "LD_LIBRARY_PATH" not in os.environ
    (root / "scored").write_text("\n".join(args))
    (root / "summary.json").write_text('{"accuracy":{"erqa":0.5}}')
    sys.exit()
if (root / "retry").exists():
    (root / "retry").unlink()
    sys.exit("DistNetworkError: EADDRINUSE")

print("loading", os.getenv("WM_EVAL_CONTROL_TOKEN", ""), flush=True)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        print("handling", self.path, flush=True)
        (root / "health").write_text("http://" + self.headers["Host"] + self.path)
        if (root / "interrupt").exists():
            os.kill(os.getppid(), signal.SIGHUP)
        self.send_response(200)
        self.end_headers()

server = HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler)
(root / "started").write_text("\n".join([sys.argv[0], os.environ["CUDA_VISIBLE_DEVICES"], *args]))
worker = os.fork()
def stop(*_):
    if worker:
        os.waitpid(worker, 0)
    (root / ("stopped" if worker else "worker-stopped")).touch()
    sys.exit()
signal.signal(signal.SIGTERM, stop)
if worker:
    server.serve_forever()
else:
    signal.pause()
""")
        path.chmod(0o755)
        path.with_name("activate").touch()


@pytest.mark.parametrize(("stamp", "profile"), [("uv-test", "vqa-eval"), ("legacy", "areal")])
def test_router_environment(tmp_path, fake_server, stamp, profile):
    (tmp_path / "envs/vqa-eval-py312/.wm-ready").write_text(stamp)
    output = subprocess.check_output([
        sys.executable, "-m", "wmllm.serving", "--ROUTER_CONFIG=router.yaml", "--MODEL=test", "--dry-run",
    ], text=True)
    assert f"{profile}-py312/bin/python -u -c 'from litellm" in output
    assert "WM_SERVER_MODEL=test" in output


@pytest.fixture
def port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.mark.parametrize("mode", ["off", "low-disk"])
def test_serve_relocates_shared_venv_across_restart(tmp_path, fake_server, port, monkeypatch, mode):
    from wmllm import serving

    shared = tmp_path / "envs/areal-py312"
    python = shared / "bin/python"
    python.unlink()
    py = f"python{sys.version_info.major}.{sys.version_info.minor}"
    relative = f"python/c{py}/bin/{py}"
    python.symlink_to(f"/old/python/mount/wm_runtime/{relative}")
    base = tmp_path / relative
    base.parent.mkdir(parents=True)
    base.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n')
    base.chmod(0o755)
    packages = shared / "lib" / py / "site-packages"
    (packages / "nvidia/cu13/lib").mkdir(parents=True)
    for name in ("compat", "cuda-link"):
        (shared / "lib" / name).mkdir()
    (shared / ".wm-ready").write_text("shared")
    if mode == "low-disk":
        monkeypatch.setenv("WM_LOCAL_ENV_CACHE", "auto")
        monkeypatch.setenv("WM_LOCAL_ENV_ROOT", str(tmp_path / "cache"))
        (tmp_path / "overlays").mkdir()
        (tmp_path / "overlays/areal-py312.tar").write_text("unused")
        df = tmp_path / "bin/df"
        df.write_text("#!/bin/sh\nprintf 'header\\nlocal 0 0 1000\\n'\n")
        df.chmod(0o755)

    # Exit after each successful health probe so the supervisor must reuse the venv.
    (packages / "serve_probe.py").write_text(r"""
import os, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

venv = Path(sys.prefix)
assert os.environ["WM_VENV"] == os.environ["VIRTUAL_ENV"] == str(venv)
assert "PYTHONHOME" not in os.environ
assert str(venv / "bin") in os.environ["PATH"].split(":")
assert (venv / ".wm-ready").read_text() == "shared"
assert (venv / "lib/compat").is_symlink() and (venv / "lib/cuda-link").is_symlink()
assert os.environ["LD_LIBRARY_PATH"].split(":")[0] == str(venv / "lib/compat")
assert str(venv / "lib/cuda-link") in os.environ["LIBRARY_PATH"].split(":")
with (Path(os.environ["TMPDIR"]) / "starts").open("a") as stream:
    print(venv, file=stream)

class Health(BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()

with HTTPServer(("127.0.0.1", int(sys.argv[1])), Health) as server:
    server.handle_request()
time.sleep(0.2)
sys.exit(7)
""")
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONHOME", "/bad/python")
    monkeypatch.setenv("WM_SERVE_MAX_RESTARTS", "1")
    monkeypatch.setattr(serving, "_backend_args", lambda args: ["-m", "serve_probe", args.port])
    assert serving.main([f"--MODEL_DIR={tmp_path}", f"--PORT={port}", "--GPU=0",
                         f"--LOG_DIR={tmp_path}"]) == 7
    first, second = (tmp_path / "starts").read_text().splitlines()
    assert first == second and Path(first).parent.name.startswith("wm-serve-venv-")
    assert not Path(first).parent.exists()
    assert python.is_symlink() and not python.exists() and packages.is_dir()


@pytest.mark.parametrize("standalone", [False, True])
def test_stop_during_probe_does_not_publish_or_score(tmp_path, fake_server, port, standalone):
    ready = tmp_path / "endpoint"
    (tmp_path / "interrupt").touch()
    (tmp_path / "config.json").write_text('{"model_type": "qwen4_moe"}')
    launcher = ["bash", str(ROOT / "scripts/eval/run_eval.sh")] if standalone else [sys.executable, "-m", "wmllm.serving"]
    command = [] if standalone else ["--", "touch", str(tmp_path / "scored")]
    result = subprocess.run([
        *launcher, f"--model-dir={tmp_path}", f"--PORT={port}", f"--READY_FILE={ready}", *command,
    ], timeout=20, check=False)
    assert result.returncode == 128 + signal.SIGHUP
    assert "sglang-qwen4-py312" in (tmp_path / "started").read_text()
    assert not ready.exists() and not (tmp_path / "scored").exists()
    assert (tmp_path / "worker-stopped").exists()


def test_group_escalation_after_leader_exits(monkeypatch):
    from wmllm import serving

    process = Mock(pid=123, returncode=0)
    kill = Mock()
    monkeypatch.setattr(os, "killpg", kill)
    monkeypatch.setattr(serving, "monotonic", Mock(side_effect=[0, 1, 20]))
    monkeypatch.setattr(serving, "sleep", Mock())
    serving._stop_group(process)
    assert [call.args for call in kill.call_args_list] == [(123, signal.SIGTERM), (123, 0), (123, signal.SIGKILL)]
    process.wait.assert_called_once()


def test_serve_ready_retry_and_command_cleanup(tmp_path, fake_server, port):
    ready = tmp_path / "endpoint"
    (tmp_path / "retry").touch()
    result = subprocess.run([
        sys.executable, "-m", "wmllm.serving", f"--MODEL_DIR={tmp_path}", f"--READY_FILE={ready}",
        f"--SERVER_ARG=--port={port}", "--SERVER_ARG=--host", "--SERVER_ARG=0.0.0.0",
        "--SERVER_ARG=--served-model-name=served", "--", "bash", "-c",
        'printf "%s\\n" "$WM_SERVER_URL" "$WM_SERVER_MODEL"; exit 17',
    ], check=False, text=True, capture_output=True, timeout=20)
    assert result.returncode == 17, (result.stdout, result.stderr)
    assert result.stdout.count("Retrying once") == 1
    assert ready.read_text() == f"http://127.0.0.1:{port}/v1\nserved\n"
    assert ready.read_text() in result.stdout and not ready.with_suffix(".tmp").exists()
    assert (tmp_path / "health").read_text().strip() == f"http://127.0.0.1:{port}/health"
    assert (tmp_path / "started").read_text().splitlines()[1] == "1,0"
    assert (tmp_path / "stopped").exists() and (tmp_path / "worker-stopped").exists()


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_native_startup_stream_then_file_only(tmp_path, fake_server, port, backend):
    logs = tmp_path / "native logs"
    if backend == "sglang":
        (tmp_path / "retry").touch()
    command = [
        sys.executable, "-m", "wmllm.serving", f"--MODEL_DIR={tmp_path}", f"--BACKEND={backend}",
        f"--PORT={port}", f"--LOG_DIR={logs}", f"--LOG_PREFIX=node-00-{backend}-00_", "--STREAM_STARTUP",
        "--", sys.executable, "-c",
        (f"from http.client import HTTPConnection; c=HTTPConnection('127.0.0.1',{port}); "
         "c.request('GET','/request'); c.getresponse().read()"),
    ]
    env = dict(os.environ, WM_EVAL_CONTROL_TOKEN="private-key", WM_SERVE_LOG_DIR=str(tmp_path / "unused"))
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=20, check=False)
    assert result.returncode == 0, (result.stdout, result.stderr)
    assert not (tmp_path / "unused").exists()
    files = list(logs.glob(f"node-00-{backend}-00_*.log"))
    assert len(files) == (2 if backend == "sglang" else 1)
    if backend == "sglang":
        assert result.stdout.count("DistNetworkError: EADDRINUSE") == 1
    assert "private-key" not in result.stdout + result.stderr
    assert result.stdout.count("loading [REDACTED]") == 1
    assert result.stdout.index("handling /health") < result.stdout.index("ready at")
    assert "/request" not in result.stdout + result.stderr
    assert sum("handling /request" in path.read_text() for path in files) == 1


def test_incremental_native_output_redacts_split_tokens(tmp_path, capsys, monkeypatch):
    from wmllm import serving

    monkeypatch.setenv("WM_SERVE_LOG_DIR", str(tmp_path))
    for spelling in ("--stream-startup", "--stream_startup", "--STREAM_STARTUP"):
        args = serving._parse_args(["--MODEL_DIR=model", "--GPU=0", spelling])
        assert args.log_dir == tmp_path and args.stream_startup and args.log_prefix is None
    path = tmp_path / "server.log"
    with path.open("wb", buffering=0) as output, serving._startup_log(path, "secret") as drain:
        output.write(b"starting\nkey=sec")
        drain()
        assert capsys.readouterr().out == "starting\nkey="
        output.write(b"ret\n" + "完成".encode()[:2])
        drain()
        assert capsys.readouterr().out == "[REDACTED]\n"
        output.write("完成".encode()[2:])
    assert capsys.readouterr().out == "完成"


def test_node_replica_serves_until_terminated(tmp_path, fake_server):
    from wmllm.eval.serving import node_replica

    with node_replica(tmp_path, tmp_path, "0", model_name="test", loopback=True,
                      control_token="secret") as (url, model):
        assert model == "test" and url.startswith("http://127.0.0.1:")
        assert "wmllm.eval.serving" in (tmp_path / "started").read_text()
        assert not (tmp_path / "stopped").exists()
    assert (tmp_path / "stopped").exists() and not (tmp_path / "scored").exists()


@pytest.mark.parametrize("flags", [
    ["--tp-size", "2", "--data-parallel-size=2"],
    ["--tp=2", "--dp-size", "2"],
    ["-tp", "2", "-dp=2"],
    ["--tensor-parallel-size=2", "--data-parallel-size", "2"],
])
def test_node_tp_pool_topology_and_cleanup(tmp_path, monkeypatch, flags):
    from wmllm.eval import serving

    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv("EVAL_BACKEND", "sglang")
    monkeypatch.setenv("WM_EVAL_BACKEND_ARGS", json.dumps({"sglang": [*flags, "--dtype", "bfloat16"]}))
    monkeypatch.setenv("WM_EVAL_CONTROL_TOKEN", "resident-secret")
    monkeypatch.setenv("WM_BENCHMARK_SAVE_LOGS", "true")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    children = []

    def launch(args, *, env, cwd):
        i = len(children)
        assert args[:3] == [sys.executable, "-m", "wmllm.serving"]
        assert "WM_EVAL_CONTROL_TOKEN" not in env and env["PYTORCH_ALLOC_CONF"] == "expandable_segments:False"
        assert ("--STREAM_STARTUP" in args) == (i == 0)
        assert f"--LOG_PREFIX=sglang-{i:02d}_" in args
        assert f"--GPU={('5,2', '4,7')[i]}" in args and "--TP=2" in args
        assert [s.split("=", 1)[1] for s in args if s.startswith("--SERVER_ARG=")] == [
            "--context-length", "2048", "--dtype", "bfloat16"
        ]
        opts = dict(s.split("=", 1) for s in args if "=" in s)
        assert opts["--LISTEN_HOST"] == "127.0.0.1" and opts["--MODEL_DIR"] == str(tmp_path)
        Path(opts["--READY_FILE"]).write_text(f"http://127.0.0.1:{opts['--PORT']}/v1\nmodel\n")
        children.append(Mock(poll=lambda: None))
        return children[-1]

    monkeypatch.setattr(serving.subprocess, "Popen", launch)
    with pytest.raises(ValueError, match="TP"), serving.node_tp_pool(tmp_path, tmp_path, "0,1,2"):
        pytest.fail("invalid group size")
    with serving.node_tp_pool(tmp_path, tmp_path, "5, 2,4,7", max_length=2048) as pool:
        first, second = pool.endpoints
        assert pool.url == first != second
        assert (pool.model, pool.api_key) == ("model", "EMPTY")
        assert pool.client_gpus == ("5", "4", "2", "7")
        assert pool.gpu_endpoints == {"5": first, "2": first, "4": second, "7": second}
    for child in children:
        child.terminate.assert_called_once()
        child.wait.assert_called_once()


def test_node_tp_pool_reaps_peers_on_start_failure(tmp_path, monkeypatch):
    from wmllm.eval import serving

    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv("WM_EVAL_BACKEND_ARGS", "{}")
    live, dead = Mock(poll=lambda: None), Mock(poll=lambda: 1, returncode=1)
    monkeypatch.setattr(serving.subprocess, "Popen", Mock(side_effect=[live, dead]))
    with pytest.raises(RuntimeError, match="status 1"), serving.node_tp_pool(tmp_path, None, "0,1"):
        pytest.fail("failed startup")
    live.terminate.assert_called_once()
    live.wait.assert_called_once()
    dead.wait.assert_called_once()


@pytest.mark.parametrize("replicas", [0, 1, 2])
def test_checkpoint_launcher_paths(tmp_path, fake_server, replicas):
    from wmllm.eval.serving import Endpoint, run_checkpoint

    endpoints = [Endpoint(f"http://node{i}/v1", "served") for i in range(replicas)]
    result = run_checkpoint(tmp_path, tmp_path, ["erqa"], gpu="0", replicas=endpoints)
    assert result == {"erqa": 0.5}
    args = (tmp_path / "scored").read_text().splitlines()
    assert args[args.index("--tasks") + 1] == "erqa"
    assert args[args.index("--model") + 1] == ("served" if replicas else tmp_path.name)
    url = args[args.index("--base-url") + 1]
    if replicas == 1:
        assert url == endpoints[0].url and not (tmp_path / "started").exists()
    else:
        assert url.startswith("http://127.0.0.1:")
        health = url + "/models" if replicas else url.removesuffix("/v1") + "/health"
        assert (tmp_path / "health").read_text().strip() == health
        expected = "vqa-eval" if replicas else "areal"
        assert f"/{expected}-py312/bin/python" in (tmp_path / "started").read_text()
        assert (tmp_path / "stopped").exists()


def test_benchmark_recipe_preserves_loss_and_cli_override(tmp_path):
    path = tmp_path / "recipe.json"
    loss = [{"name": "fineart_fast", "samples": 960}]
    path.write_text(json.dumps({
        "benchmark_interval": 100, "val_before_train": True,
        "datasets": {"validation": {"loss": loss, "benchmarks": ["erqa"]}},
    }))
    env = {"TRAIN_CONFIG": str(path)}
    _, extra = read_options(["--benchmark_interval=250"], env)
    _, _, swift, _, sources = read_recipe(env, ROOT)
    assert extra == [] and sources["validation"] == loss
    assert "benchmark_interval" not in swift and "val_before_train" not in swift
    assert env["EVALUATION_INTERVAL"] == "250"
    assert env["EVALUATION_BEFORE_TRAIN"] == "true"
    assert json.loads(env["WM_VQA_TASKS"]) == ["erqa"]


def test_optional_evaluation_block_and_schedule_override(tmp_path):
    recipe = tmp_path / "sft.json"
    recipe.write_text(json.dumps({
        "datasets": {"validation": [{"name": "fineart_fast"}]},
        "evaluation": {"enabled": False, "before_train": True, "interval": 200,
                       "tasks": ["erqa"], "concurrency": 4},
    }))
    env = {"TRAIN_CONFIG": str(recipe)}
    _, _, swift, _, datasets = read_recipe(env, ROOT)
    assert "evaluation" not in swift
    assert datasets["validation"][0]["name"] == "fineart_fast"
    assert env["EVALUATION_ENABLED"] == "false"
    assert env["EVALUATION_BEFORE_TRAIN"] == "true"
    assert env["EVALUATION_INTERVAL"] == "200"
    assert env["WM_VQA_CONCURRENCY"] == "4"
    assert json.loads(env["WM_VQA_TASKS"]) == ["erqa"]

    override = {"TRAIN_CONFIG": str(recipe)}
    _, extra = read_options(["--benchmark_interval=37"], override)
    read_recipe(override, ROOT)
    assert not extra
    assert override["EVALUATION_ENABLED"] == "true" and override["EVALUATION_INTERVAL"] == "37"


@pytest.mark.parametrize(("cli", "expected"), [
    ([], "100"), (["--EVAL_INTERVAL=25"], "25"), (["--eval_steps", "50"], "50"),
    (["--eval_interval=25", "--benchmark_interval=0"], "0"),
])
def test_benchmark_interval_inherits_resolved_validation_interval(tmp_path, cli, expected):
    recipe = tmp_path / "interval.json"
    recipe.write_text(json.dumps({"eval_interval": 100, "evaluation": {"interval": "${eval_interval}"}}))
    env = {"TRAIN_CONFIG": str(recipe)}
    read_options(cli, env)
    read_recipe(env, ROOT)
    assert env["EVALUATION_INTERVAL"] == expected


@pytest.mark.parametrize(("backend", "flags", "dp"), [
    ("sglang", [], 8), ("vllm", [], 8),
    ("sglang", ["--tp-size=2", "--pp-size", "2"], 2),
    ("vllm", ["-tp", "2", "--pipeline-parallel-size=2"], 2),
    ("vllm", ["-tp", "2", "-pcp", "2"], 2),
    ("sglang", ["--tp-size", "2", "--dp-size", "2"], 2),
    ("sglang", ["--tp-size", "8", "--enable-dp-attention"], 8),
])
def test_eval_parallelism_from_allocation(backend, flags, dp):
    from wmllm.eval.serving import configure_eval_parallelism
    env = {"EVAL_BACKEND": backend, "NNODES": "6", "NPROC_PER_NODE": "8",
           "WM_EVAL_BACKEND_ARGS": json.dumps({backend: flags})}
    configure_eval_parallelism(env)
    resolved = json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend]
    assert resolved == (flags if "--dp-size" in flags else [*flags, "--data-parallel-size", str(dp)])
    assert int(env["WM_VQA_CONCURRENCY"]) == 2 * 6 * dp
    env["WM_VQA_CONCURRENCY"] = "12"
    configure_eval_parallelism(env)
    assert json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend] == resolved
    assert env["WM_VQA_CONCURRENCY"] == "12"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_qwen4_recipes_use_all_gpus_for_benchmarks(backend):
    from wmllm.eval.serving import configure_eval_parallelism

    for trainer in ("fsdp2", "megatron"):
        name = f"v8_qwen4_35b_a3b_{trainer}_bf16_action_events_honey_vqa_num_loss.yaml"
        env = {"TRAIN_CONFIG": f"configs/training/sft/fast_action/{name}", "EVAL_BACKEND": backend,
               "NPROC_PER_NODE": "8", "NNODES": "6"}
        read_recipe(env, ROOT)
        configure_eval_parallelism(env)
        flags = json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend]
        assert env["EVALUATION_ENABLED"] == env["WM_EVAL_REUSE_SERVICE"] == "true"
        assert env["EVALUATION_INTERVAL"] == "500"
        assert flags[flags.index("--data-parallel-size") + 1] == "2"
        assert json.loads(flags[flags.index("--default-chat-template-kwargs") + 1]) == {"reasoning_effort": "off"}


def test_eval_parallelism_rejects_partial_replica():
    from wmllm.eval.serving import configure_eval_parallelism
    with pytest.raises(ValueError, match="Cannot divide"):
        configure_eval_parallelism({"NPROC_PER_NODE": "8", "WM_EVAL_BACKEND_ARGS": '{"sglang":["--tp-size","3"]}'})


def test_cv_bench_weights_sources_and_rejects_failed_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(vqa, "version", lambda _: "test")
    rows = []
    for source, correct in [("COCO", True), ("COCO", True), ("ADE20K", False), ("Omni3D", True)]:
        rows.append({"doc_id": len(rows), "filtered_resps": ["A"], "target": "A",
                     "cv_bench_acc": {"source": source, "is_correct": correct}})
    result = {"samples": {"cv_bench": rows}, "n-samples": {"cv_bench": {"effective": 4}}}
    vqa.save_results(result, ["cv_bench"], tmp_path, "model")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["accuracy"] == {"cv_bench_2d": 0.5, "cv_bench_3d": 1.0}
    assert summary["counts"] == {"cv_bench_2d": 3, "cv_bench_3d": 1}
    rows[0]["filtered_resps"] = ["[LMMS_EVAL_REQUEST_FAILED] HTTP 400: input too long"]
    vqa.save_results(result, ["cv_bench"], tmp_path / "overflow", "model")
    summary = json.loads((tmp_path / "overflow/summary.json").read_text())
    assert summary["counts"] == {"cv_bench_2d": 3, "cv_bench_3d": 1}
    assert summary["accuracy"] == {"cv_bench_2d": 0.25, "cv_bench_3d": 1.0}
    assert summary["context_overflows"] == {"cv_bench": 1}

    rows[0]["filtered_resps"] = ["[LMMS_EVAL_REQUEST_FAILED after 5 retries] HTTP 400: invalid image"]
    with pytest.raises(RuntimeError, match="Failed inference for cv_bench sample 0: .*HTTP 400: invalid image"):
        vqa.save_results(result, ["cv_bench"], tmp_path / "failed", "model")
    assert not (tmp_path / "failed/summary.json").exists()


def test_callback_scores_baseline_interval_and_final_step(tmp_path, monkeypatch):
    pytest.importorskip("swift.megatron")
    from wmllm.trainer.backends.swift import sft_eval_callback as benchmarks

    state = SimpleNamespace(iteration=0, should_save=False)
    trainer = SimpleNamespace(state=state, args=SimpleNamespace(train_iters=5, output_dir=tmp_path),
                              call_event=Mock())
    scores = {"eval_vqa_erqa": 0.5}
    evaluate = Mock(return_value=scores)
    monkeypatch.setattr(benchmarks, "evaluate_checkpoint", evaluate)
    callback = benchmarks.BenchmarkCallback(trainer, ["erqa"], 3, None, scores)
    callback.on_train_begin()
    trainer.call_event.assert_called_once_with("on_log", logs=scores)
    for step in range(1, 6):
        state.iteration, state.should_save = step, False
        callback.on_step_end()
        assert state.should_save == (step in {3, 5})
        callback.on_save(f"checkpoint-{step}")  # Regular saves may fall between evaluation steps.
    assert [call.args[0] for call in evaluate.call_args_list] == ["checkpoint-3", "checkpoint-5"]
    assert trainer.call_event.call_count == 3


def test_fsdp2_export_publishes_only_complete_weights(tmp_path, monkeypatch):
    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift.transformers_eval_callback import _export_hf

    target = tmp_path / "hf"

    def write_shard(directory, state_dict):
        (Path(directory) / "weights").write_text(state_dict)
        if state_dict == "partial":
            assert not target.exists()
            raise OSError("interrupted export")

    trainer = SimpleNamespace(_save=write_shard)
    monkeypatch.setattr(Path, "rename", Mock(side_effect=PermissionError("directory rename denied")))
    with pytest.raises(OSError, match="interrupted export"):
        _export_hf(trainer, "partial", target)
    assert list(tmp_path.iterdir()) == []

    _export_hf(trainer, "complete", target)
    assert not target.readlink().is_absolute()
    _export_hf(trainer, "concurrent export", target)
    assert (target / "weights").read_text() == "complete"
    assert set(tmp_path.iterdir()) == {target, target.resolve()}


def test_transformers_benchmark_schedule(tmp_path, monkeypatch):
    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift import transformers_eval_callback as benchmarks

    monkeypatch.setenv("WM_VQA_TASKS", '["erqa"]')
    monkeypatch.setenv("EVALUATION_INTERVAL", "2")
    monkeypatch.setenv("EVALUATION_BEFORE_TRAIN", "true")
    args = SimpleNamespace(output_dir=tmp_path, save_steps=5, resume_from_checkpoint=None)
    pipeline = SimpleNamespace(model_dir=tmp_path / "base", max_length=8192, tuner_type="full")
    callback = benchmarks.TransformersEvalCallback(SimpleNamespace(args=args), pipeline)
    callback.evaluate = Mock()
    state = SimpleNamespace(global_step=0, max_steps=5)
    control = SimpleNamespace(should_save=False)
    callback.on_train_begin(args, state, control)
    for step in range(1, 6):
        state.global_step, control.should_save = step, False
        callback.on_step_end(args, state, control)
        assert control.should_save == (step in {2, 4, 5})
        callback.on_save(args, state, control)
    assert [call.args[2].name for call in callback.evaluate.call_args_list] == [
        "base", "checkpoint-2", "checkpoint-4", "checkpoint-5",
    ]
    args.resume_from_checkpoint = str(tmp_path / "checkpoint-4")
    callback.on_train_begin(args, state, control)
    assert callback.evaluate.call_args.args[2] == tmp_path / "checkpoint-4"


def test_lora_evaluation_keeps_adapter_and_cleans_temporary_hf(tmp_path, monkeypatch):
    from contextlib import nullcontext

    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift import transformers_eval_callback as benchmarks

    monkeypatch.setenv("WM_VQA_TASKS", '["erqa"]')
    monkeypatch.setenv("NNODES", "2")
    monkeypatch.setattr(benchmarks, "pause_training", lambda trainer: nullcontext())
    monkeypatch.setattr(benchmarks.torch.random, "fork_rng", lambda **kwargs: nullcontext())
    args = SimpleNamespace(save_steps=2, device="cpu", output_dir=tmp_path)
    trainer = SimpleNamespace(args=args, is_world_process_zero=lambda: True)
    pipeline = SimpleNamespace(model_dir=tmp_path / "base", max_length=8192, tuner_type="lora")
    callback = benchmarks.TransformersEvalCallback(trainer, pipeline)
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text("{}")
    adapter = checkpoint / "adapter_model.safetensors"
    adapter.write_bytes(b"trained")
    merge = Mock()
    monkeypatch.setattr(benchmarks, "_merge_lora", merge)

    def fail_scoring(target, *args, training_pause, **kwargs):
        assert kwargs["source_checkpoint"] == checkpoint
        with training_pause:
            assert target.parent == checkpoint and target.is_dir()
            merge.assert_called_once_with(trainer, callback.base, checkpoint, target)
            raise RuntimeError("scoring failed")

    monkeypatch.setattr(benchmarks, "evaluate_training_checkpoint", fail_scoring)
    with pytest.raises(RuntimeError, match="scoring"):
        callback.evaluate(args, SimpleNamespace(global_step=2), checkpoint)
    assert not merge.call_args.args[-1].exists() and adapter.read_bytes() == b"trained"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_native_backend_parameters_reach_serving_launcher(backend, tmp_path, monkeypatch):
    from wmllm.eval.serving import _launch

    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"evaluation": {"backend": "sglang", "backend_args": {
        "sglang": {"context_length": 3072, "future_option": "value with spaces", "disable_cuda_graph": True},
        "vllm": ["--max-model-len=4096", "--some-future-option", '{"key": 2}'],
    }}}))
    env = {"TRAIN_CONFIG": str(recipe)}
    read_options([f"--eval_backend={backend}"], env)
    read_recipe(env, ROOT)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    args, child = _launch("checkpoint", tmp_path, "0,1")
    assert f"--BACKEND={backend}" in args
    tokens = [arg.removeprefix("--SERVER_ARG=") for arg in args if arg.startswith("--SERVER_ARG=")]
    expected = (["--context-length", "3072", "--future-option", "value with spaces", "--disable-cuda-graph=true"]
                if backend == "sglang" else ["--max-model-len=4096", "--some-future-option", '{"key": 2}'])
    assert tokens == expected
    assert "TORCHELASTIC_USE_AGENT_STORE" not in child and "TORCHDYNAMO_DISABLE" not in child


@pytest.mark.parametrize("backend,option", [("sglang", "--context-length"), ("vllm", "--max-model-len")])
def test_context_length_inherits_effective_training_value(backend, option):
    from wmllm.eval.serving import _server_options

    assert _server_options(backend, [], 4096) == [option, "4096"]
    assert _server_options(backend, [option, "${max_length}"], 4096) == [option, "4096"]
    assert _server_options(backend, [option + "=2048"], 4096) == [option + "=2048"]
    assert _server_options(backend, [], None) == []


def _rank_switch(rank, init_file):
    from contextlib import contextmanager

    from torch import distributed as dist

    from wmllm.trainer.train_eval_switch import run_evaluation

    dist.init_process_group("gloo", init_method=init_file, rank=rank, world_size=2)
    events = []

    @contextmanager
    def pause():
        events.append("offload")
        try:
            yield
        finally:
            events.append("restore")

    @contextmanager
    def service():
        events.append("start")
        try:
            yield f"node-{rank}"
        finally:
            events.append("stop")

    def evaluate(*, replicas):
        assert rank == 0 and replicas == ["node-0", "node-1"]
        return {"erqa": 0.5}

    def fail_scoring(*, replicas):
        raise ValueError("scoring interrupted")

    try:
        assert run_evaluation(evaluate, training_pause=pause(), group=dist.group.WORLD,
                              replica=service()) == {"erqa": 0.5}
        with pytest.raises(RuntimeError, match="scoring interrupted"):
            run_evaluation(fail_scoring, training_pause=pause(), group=dist.group.WORLD, replica=service())
        assert events == ["offload", "start", "stop", "restore"] * 2
    finally:
        dist.destroy_process_group()


def test_distributed_switch_restores_every_rank(tmp_path):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(_rank_switch, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)

def test_native_bool_forms_preserve_false_and_typed_values():
    import argparse

    from wmllm.eval.serving import _native_booleans

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--literal")
    argv = _native_booleans(parser, ["--cache=false", "--eager=false", "--literal=false"])
    assert vars(parser.parse_args(argv)) == {"cache": False, "eager": False, "literal": "false"}
    assert _native_booleans(parser, ["--eager=true", "--unknown"]) == ["--eager", "--unknown"]


@pytest.mark.parametrize("client_key", [None, "configured-client"])
def test_sglang_accepts_dash_prefixed_control_token(monkeypatch, client_key):
    import argparse
    import runpy

    server_args = pytest.importorskip("sglang.srt.server_args").ServerArgs
    from wmllm.eval.serving import _serve

    def check_server_args(module, run_name):
        parser = argparse.ArgumentParser()
        server_args.add_cli_args(parser)
        args = parser.parse_args(sys.argv[1:])
        assert args.api_key == (client_key or "-regression")
        assert args.admin_api_key == "-regression"

    monkeypatch.setattr(runpy, "run_module", check_server_args)
    monkeypatch.setattr(sys, "argv", ["wmllm.eval.serving"])
    monkeypatch.setenv("WM_EVAL_CONTROL_TOKEN", "-regression")
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "0")
    flags = ["--model-path", "stub"]
    if client_key:
        flags.extend(["--api-key", client_key])
    _serve("sglang.launch_server", flags)


@pytest.mark.parametrize("key", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_expandable_segments_disabled_for_all_inference_workers(tmp_path, monkeypatch, key):
    import os

    from wmllm.eval import serving

    def launch(args, *, env, cwd):
        assert args[:3] == [sys.executable, "-m", "wmllm.serving"]
        assert not any(arg.startswith(("--SUITE=", "--OUT_DIR=", "--CONCURRENCY=")) for arg in args)
        Path(args[-1].removeprefix("--READY_FILE=")).write_text("http://localhost/v1\nmodel\n")
        return Mock(poll=lambda: 0)

    start = Mock(side_effect=launch)
    monkeypatch.setattr(serving.subprocess, "Popen", start)
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv("EVAL_BACKEND", "vllm")
    monkeypatch.delenv("WM_BENCHMARK_SAVE_LOGS", raising=False)
    monkeypatch.setenv(key, "max_split_size_mb:128,expandable_segments:True")
    for token in (None, "test"):
        with serving.node_replica("model", tmp_path, "0", control_token=token):
            assert start.call_args.kwargs["env"][key] == "max_split_size_mb:128,expandable_segments:False"
            args = start.call_args.args[0]
            assert {f"--LOG_DIR={tmp_path / 'logs'}", "--LOG_PREFIX=vllm-00_", "--STREAM_STARTUP"} <= set(args)
    monkeypatch.setenv("WM_BENCHMARK_SAVE_LOGS", "False")
    with serving.node_replica("model", tmp_path, "0"):
        assert not any(arg.startswith(("--LOG_", "--STREAM_STARTUP")) for arg in start.call_args.args[0])
    assert os.environ[key] == "max_split_size_mb:128,expandable_segments:True"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
@pytest.mark.parametrize("seconds", [None, 1800])
def test_resident_weight_load_timeout(monkeypatch, backend, seconds):
    from io import BytesIO

    from wmllm.eval import resident_inference as inference

    monkeypatch.setenv("EVAL_BACKEND", backend)
    monkeypatch.delenv("WM_SGLANG_START_TIMEOUT", raising=False)
    if seconds:
        monkeypatch.setenv("WM_SGLANG_START_TIMEOUT", str(seconds))
    opener = Mock()
    monkeypatch.setattr(inference, "build_opener", lambda *_: opener)
    service = inference.ResidentInference(None)
    service.url = "http://localhost:30000/v1"
    replies = [BytesIO()] if backend == "sglang" else []
    opener.open.side_effect = [*replies, TimeoutError()]
    endpoint = "/update_weights_from_disk" if backend == "sglang" else "/wm-eval/reload"
    with pytest.raises(TimeoutError, match=f"{endpoint} timed out after {seconds or 600}s"):
        service.reload("/checkpoint-500")
    assert opener.open.call_args.kwargs["timeout"] == (seconds or 600)


def test_resident_service_scores_only_after_current_weights_load(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from wmllm.eval import resident_inference as inference

    events = []

    @contextmanager
    def replica(checkpoint, *args, **kwargs):
        events.append(("start", Path(checkpoint).name))
        try:
            yield "http://localhost:30000/v1", "model"
        finally:
            events.append(("exit", None))

    def request(self, path, body=None, *, timeout=600):
        if path == "/update_weights_from_disk":
            step = Path(body["model_path"]).name
            assert body["flush_cache"]
            events.append(("load", step))
            return {"success": step != "bad", "message": "Incomplete checkpoint"}
        if path == "/v1/models":
            return {"data": [{"id": "updated"}]}
        events.append((path, None))

    monkeypatch.setenv("EVAL_BACKEND", "sglang")
    monkeypatch.setenv("WM_EVAL_REUSE_SERVICE", "true")
    monkeypatch.setattr(inference, "node_replica", replica)
    monkeypatch.setattr(inference.ResidentInference, "request", request)
    with inference.training_inference_service() as service:
        for name in ("base", "checkpoint-2"):
            with service.active(tmp_path / name, tmp_path, "0", max_length=512) as endpoint:
                events.append(("score", endpoint.model))
        with (
            pytest.raises(RuntimeError, match="Incomplete checkpoint"),
            service.active(tmp_path / "bad", tmp_path, "0", max_length=512),
        ):
            pytest.fail("Scored after a failed weight update")
    assert events == [
        ("start", "base"), ("score", "model"), ("/release_memory_occupation", None),
        ("/resume_memory_occupation", None), ("load", "checkpoint-2"), ("score", "updated"),
        ("/release_memory_occupation", None), ("/resume_memory_occupation", None), ("load", "bad"), ("exit", None),
    ]


def test_vllm_reloads_weights_before_waking_kv_cache(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, call
    pytest.importorskip("starlette")
    from wmllm.eval.resident_inference import vllm_control

    monkeypatch.setenv("WM_EVAL_CONTROL_TOKEN", "test")
    engine = AsyncMock()
    request = SimpleNamespace(method="POST", url=SimpleNamespace(path="/wm-eval/reload"),
                              headers={"authorization": "Bearer test"},
                              app=SimpleNamespace(state=SimpleNamespace(engine_client=engine)),
                              json=AsyncMock(return_value={"checkpoint": "/checkpoint-8"}))
    assert asyncio.run(vllm_control(request, None)).status_code == 204
    assert engine.mock_calls == [
        call.wake_up(tags=["weights"]),
        call.collective_rpc("reload_weights", kwargs={"weights_path": "/checkpoint-8"}),
        call.wake_up(tags=["kv_cache"]),
    ]


FAST_ACTION = sorted((ROOT / "configs/training/sft/fast_action").glob("v*.yaml"))
SPAR_RECIPES = sorted((ROOT / "configs/training/sft/spar").glob("v*.yaml"))


@pytest.mark.parametrize("path", [*FAST_ACTION, *SPAR_RECIPES], ids=lambda path: f"{path.parent.name}/{path.stem}")
def test_historical_sft_recipes_keep_vqa_and_validation(tmp_path, monkeypatch, path):
    import yaml

    from wmllm.trainer import sft

    assert len(FAST_ACTION) >= 17 and len(SPAR_RECIPES) >= 3
    original = yaml.safe_load(path.read_bytes())
    config = original["evaluation"]
    model_meta = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256}} if "qwen4" in path.name else {}
    (tmp_path / "config.json").write_text(json.dumps(model_meta))
    env = {"TRAIN_CONFIG": str(path), "MODEL_DIR": str(tmp_path), "SAVE_DIR": str(tmp_path),
           "RESUME": "false", "NNODES": "6", "NPROC_PER_NODE": "8"}
    data = sft.read_recipe(env, ROOT)
    assert data[-1] == original["datasets"]
    assert "evaluation" not in data[2]
    # Keep dataset and loss parsing real. Only suppress access to mounted training data.
    monkeypatch.setattr(sft, "create_dataset_source", Mock())
    _, backend, command, record = sft.build_launch(env, [], data, tmp_path)
    assert "WM_VQA_TASKS" not in env
    assert env["EVALUATION_BEFORE_TRAIN"] == str(config["before_train"]).lower()
    if path in SPAR_RECIPES:
        assert "enabled" not in config
    expected = str(config["interval"])
    for key in ("save_interval", "eval_interval"):
        if key in original:
            expected = expected.replace("${" + key + "}", str(original[key]))
    assert env["EVALUATION_INTERVAL"] == expected
    active = config.get("enabled", True) and bool(
        config.get("before_train", False) or expected != "0" or config.get("after_train", True)
    )
    assert env["EVALUATION_ENABLED"] == str(active).lower()
    callback = "transformers_eval_callback.py" if backend == "swift" else "sft_eval_callback.py"
    if active:
        plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
        if path.parent.name == "spar" or path.stem.startswith("v11_"):
            assert expected == "0" and config["after_train"] is True
            assert not plan["periodic"] and len(plan["after_train"]["tasks"]) == 8
            assert "WM_AFTER_TRAIN_HANDOFF" in env
        else:
            assert [t["request"]["benchmark"] for t in plan["periodic"]] == ["mmmu", "erqa", "cv-bench"]
            assert [t["task"] for t in plan["after_train"]["tasks"]] == ["mmmu", "erqa", "cv-bench"]
    else:
        assert "WM_TRAIN_BENCHMARKS" not in env
    assert any(arg.endswith("/" + callback) for arg in command) == active
    if "eval_interval" in original:
        assert command[command.index("--eval_steps") + 1] == str(original["eval_interval"])
    assert command[command.index("--save_steps") + 1] == str(original["save_interval"])
    if original["datasets"].get("validation"):
        assert [x["samples"] for x in record["datasets"]["val"]] == [
            item["samples"] for item in original["datasets"]["validation"]
        ]
        assert "--val_dataset" in command


def test_legacy_string_vqa_tasks_still_supported(tmp_path):
    recipe = tmp_path / "legacy_vqa.json"
    recipe.write_text(json.dumps({
        "eval_interval": 250,
        "evaluation": {
            "enabled": True,
            "before_train": True,
            "interval": "${eval_interval}",
            "tasks": ["mmmu", "erqa", "cv_bench"],
            "concurrency": "auto",
        },
    }))
    env = {"TRAIN_CONFIG": str(recipe)}
    read_recipe(env, ROOT)
    assert "WM_TRAIN_BENCHMARKS" not in env
    assert json.loads(env["WM_VQA_TASKS"]) == ["mmmu", "erqa", "cv_bench"]
    assert env["EVALUATION_INTERVAL"] == "250"


def test_switch_single_rank_contract(monkeypatch):
    pytest.importorskip("torch")
    from contextlib import contextmanager

    from wmllm.trainer import train_eval_switch as switch

    events = []

    @contextmanager
    def pause():
        events.append("pause")
        try:
            yield
        finally:
            events.append("restore")

    @contextmanager
    def replica():
        events.append("start")
        try:
            yield "local"
        finally:
            events.append("stop")

    def score(*args, replicas, **kwargs):
        assert replicas == ["local"] and args[2] == ["erqa"]
        events.append("score")
        return {"erqa": 0.625}

    monkeypatch.setattr(switch, "run_checkpoint", score)
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    service = SimpleNamespace(active=lambda *a, **kw: replica())
    result = switch.evaluate_training_checkpoint(
        "model", "out", ["erqa"], None, training_pause=pause(), max_length=512, service=service,
    )
    assert result == {"eval_vqa_erqa": 0.625}
    assert events == ["pause", "start", "score", "stop", "restore"]
    with pytest.raises(RuntimeError, match="interrupted"):
        switch.run_evaluation(Mock(side_effect=RuntimeError("interrupted")), training_pause=pause(),
                              group=None, replica=replica())
    assert events[-4:] == ["pause", "start", "stop", "restore"]


@pytest.mark.parametrize("imbalance_check", [None, "1"])
def test_serving_restarts_crashed_backend_and_sets_empty_cache_interval(
    tmp_path, fake_server, port, monkeypatch, imbalance_check
):
    import time

    key = "SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK"
    if imbalance_check is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, imbalance_check)
    ready = tmp_path / "endpoint"
    crash_once = tmp_path / "crash_once"
    crash_once.touch()
    server_bin = tmp_path / "envs/areal-py312/bin/python"
    server_bin.write_text(
        f"#!{sys.executable}\n"
        + r"""
import os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

root = Path(os.environ["TMPDIR"])
args = sys.argv[1:]
if args[0] == "-c":
    print(root / "empty")
    sys.exit()
if args[:2] == ["-m", "wmllm.serving"]:
    os.execv(sys.executable, [sys.executable, *args])

count_file = root / "starts"
starts = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(starts))
(root / "sglang_env").write_text(os.environ.get("SGLANG_EMPTY_CACHE_INTERVAL", ""))
(root / "tp_memory_check").write_text(os.environ.get("SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK", ""))

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if starts >= 2:
            (root / "recovered_health").touch()
        if (root / "crash_once").exists():
            (root / "crash_once").unlink()
            def boom():
                time.sleep(0.2)
                print("CUDA out of memory simulated", flush=True)
                os._exit(1)
            threading.Thread(target=boom, daemon=True).start()

server = HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
server.serve_forever()
"""
    )
    server_bin.chmod(0o755)

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "wmllm.serving",
            f"--MODEL_DIR={tmp_path}",
            f"--PORT={port}",
            f"--READY_FILE={ready}",
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 15
        while time.time() < deadline:
            if (tmp_path / "recovered_health").exists():
                time.sleep(0.15)
                break
            time.sleep(0.05)
        assert (tmp_path / "starts").read_text() == "2"
        assert (tmp_path / "sglang_env").read_text() == "15"
        assert (tmp_path / "tp_memory_check").read_text() == (imbalance_check or "0")
        assert ready.is_file()
    finally:
        proc.terminate()
        out, err = proc.communicate(timeout=10)
    assert "recovered at" in out
    assert "CUDA out of memory simulated" in err


def test_resident_control_token_disables_auto_restart_to_prevent_stale_weights(tmp_path, fake_server, port, monkeypatch):
    ready = tmp_path / "endpoint"
    (tmp_path / "crash_once").touch()
    server_bin = tmp_path / "envs/areal-py312/bin/python"
    server_bin.write_text(
        f"#!{sys.executable}\n"
        + r"""
import os, signal, sys, threading, time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

root = Path(os.environ["TMPDIR"])
args = sys.argv[1:]
if args[0] == "-c":
    print(root / "empty")
    sys.exit()
if args[:2] == ["-m", "wmllm.serving"]:
    os.execv(sys.executable, [sys.executable, *args])

count_file = root / "starts"
starts = int(count_file.read_text()) + 1 if count_file.exists() else 1
count_file.write_text(str(starts))

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        if (root / "crash_once").exists():
            (root / "crash_once").unlink()
            def boom():
                time.sleep(0.15)
                os._exit(7)
            threading.Thread(target=boom, daemon=True).start()

server = HTTPServer(("127.0.0.1", int(args[args.index("--port") + 1])), Handler)
signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
server.serve_forever()
"""
    )
    server_bin.chmod(0o755)
    env = dict(os.environ, WM_EVAL_CONTROL_TOKEN="resident-secret")
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "wmllm.serving",
            f"--MODEL_DIR={tmp_path}",
            f"--PORT={port}",
            f"--READY_FILE={ready}",
        ],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    out, err = proc.communicate(timeout=15)
    assert proc.returncode == 7, (out, err)
    assert (tmp_path / "starts").read_text() == "1"
    assert "Restarting" not in out
