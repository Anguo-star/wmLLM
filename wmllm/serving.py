"""Launch and supervise an OpenAI-compatible endpoint for inference or evaluation."""

import argparse
import codecs
import json
import math
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic, sleep
from typing import NamedTuple
from urllib.request import ProxyHandler, build_opener


class Endpoint(NamedTuple):
    url: str
    model: str
    api_key: str = "EMPTY"


class PoolEndpoints(NamedTuple):
    url: str
    model: str
    api_key: str
    endpoints: tuple[str, ...]
    client_gpus: tuple[str, ...]
    gpu_endpoints: dict[str, str]


def recipe_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def normalize_backend_args(backend_args, *, section="serving"):
    """Translate YAML option mappings or preserve native token lists for each backend."""
    if not isinstance(backend_args, dict) or backend_args.keys() - {"sglang", "vllm"}:
        raise ValueError(f"{section}.backend_args must map sglang or vllm to a list of CLI arguments")
    backend_args = backend_args.copy()
    for backend, args in backend_args.items():
        if isinstance(args, dict):
            argv = []
            for key, value in args.items():
                if not isinstance(key, str) or not key:
                    raise ValueError(f"Invalid option name in {section}.backend_args.{backend}")
                option = "--" + key.removeprefix("--").replace("_", "-")
                if isinstance(value, bool):
                    argv.append(f"{option}={recipe_value(value)}")
                    continue
                argv.append(option)
                if value is None:
                    continue
                values = value if isinstance(value, list) else [value]
                argv.extend(recipe_value(item) for item in values)
            backend_args[backend] = argv
        elif not isinstance(args, list) or not all(isinstance(arg, str) for arg in args):
            raise ValueError(f"{section}.backend_args.{backend} must be a mapping or a list of CLI tokens")
    return backend_args


def configure_eval_parallelism(env):
    """Size each node's inference service from the training allocation and native model parallelism."""
    backend = env.get("EVAL_BACKEND", "sglang")
    options = json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}"))
    flags = options.setdefault(backend, [])
    local = int(env.get("NPROC_PER_NODE", 1))
    nodes = int(env.get("NNODES", 1))
    reuse = env.get("WM_EVAL_REUSE_SERVICE", "true").lower() in ("true", "force") and env.get("EVALUATION_INTERVAL") != "0"
    dp, automatic = replica_count(backend, flags, local, nodes, reuse=reuse)
    if automatic:
        flags.extend(["--data-parallel-size", str(dp)])
    env["WM_EVAL_BACKEND_ARGS"] = json.dumps(options)
    if env.get("WM_VQA_CONCURRENCY", "auto") == "auto":
        env["WM_VQA_CONCURRENCY"] = str(max(8, 2 * nodes * dp))


def replica_count(backend, flags, local, nodes=1, *, reuse=False):
    """Validate one service's topology and return the DP size and whether it was inferred."""
    # Read only topology options. All original CLI tokens still go to the native server.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name, short in (("tensor", "tp"), ("pipeline", "pp"), ("data", "dp")):
        alias = f"--{short}-size" if backend == "sglang" else f"-{short}"
        parser.add_argument(f"--{name}-parallel-size", alias, type=int, dest=short)
    if backend == "vllm":
        parser.add_argument("--prefill-context-parallel-size", "-pcp", type=int, default=1, dest="pcp")
    tokens = [token.replace("_", "-") if token.startswith("-") else token for token in flags]
    sleep_flag = "--enable-memory-saver" if backend == "sglang" else "--enable-sleep-mode"
    if reuse and any(token in {sleep_flag + "=false", "--no-" + sleep_flag[2:]} for token in tokens):
        raise ValueError(f"evaluation.reuse_service requires {sleep_flag}")
    sizes, _ = parser.parse_known_args(tokens)
    factors = [value for value in (sizes.tp, sizes.pp, getattr(sizes, "pcp", None)) if value is not None]
    if min([local, nodes, *factors]) < 1 or (sizes.dp is not None and sizes.dp < 1):
        raise ValueError("Evaluation parallel sizes must be positive")
    model_size = math.prod(factors)
    replicas, remainder = divmod(local, model_size)
    shared_attention = backend == "sglang" and any(
        token in ("--enable-dp-attention", "--enable-dp-attention=true") for token in tokens
    )
    if shared_attention:
        # SGLang partitions attention inside TP; these ranks are not extra model replicas.
        if model_size != local:
            raise ValueError("SGLang DP attention requires TP × PP to span this node's evaluation GPUs")
        dp = sizes.dp or sizes.tp or 1
    else:
        if sizes.dp is None and remainder:
            raise ValueError(f"Cannot divide {local} evaluation GPUs per node into model replicas of {model_size}")
        dp = sizes.dp or replicas
        if dp < 1 or dp * model_size > local:
            raise ValueError(f"Evaluation DP={dp} × model parallel size {model_size} exceeds {local} GPUs per node")
    return dp, sizes.dp is None


def _server_options(backend, flags, max_length):
    """Inherit the effective training length unless the native CLI sets its own."""
    if max_length is None:
        if any("${max_length}" in token for token in flags):
            raise ValueError("evaluation references ${max_length} but training has no resolved max_length")
        return flags
    option = "--context-length" if backend == "sglang" else "--max-model-len"
    resolved = [token.replace("${max_length}", str(max_length)) for token in flags]
    if any(token.partition("=")[0].replace("_", "-") == option for token in resolved):
        return resolved
    return [option, str(max_length), *resolved]


def _launch(model_dir, out_dir, gpu, *, max_length=None, backend_options=True, model_name=None, port=None):
    root = Path(os.environ["CODE_DIR"])
    env = os.environ.copy()
    for key in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "LOCAL_WORLD_SIZE", "GROUP_RANK", "ROLE_RANK",
                "ROLE_WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT", "NNODES", "NODE_RANK", "NPROC_PER_NODE",
                "WM_VENV", "WM_SWIFT_OVERLAY", "PYTHONPATH", "VIRTUAL_ENV", "HF_DATASETS_CACHE",
                "TORCHDYNAMO_DISABLE", "WM_EVAL_CONTROL_TOKEN"):
        env.pop(key, None)
    for key in list(env):
        if key.startswith("TORCHELASTIC_"):
            env.pop(key)
    env["WM_RUNTIME_PROFILE"] = "areal"
    if port is None:
        with socket.socket() as sock:
            sock.bind(("", 0))
            port = sock.getsockname()[1]
    if out_dir is None:
        args = [sys.executable, "-m", "wmllm.serving"]
    else:
        args = ["bash", str(root / "scripts/eval/run_eval.sh"), "--SUITE=vqa-benchmarks",
                f"--OUT_DIR={out_dir}", "--CONCURRENCY=" + env.get("WM_VQA_CONCURRENCY", "8")]
    args.extend([f"--MODEL_DIR={model_dir}", f"--GPU={gpu}", f"--PORT={port}"])
    if model_name:
        args.append(f"--MODEL={model_name}")
    if backend_options:
        backend = env.get("EVAL_BACKEND", "sglang")
        flags = json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}")).get(backend, [])
        flags = _server_options(backend, flags, max_length)
        args.extend([f"--BACKEND={backend}", *(f"--SERVER_ARG={flag}" for flag in flags)])
    return args, env


def inference_allocator(env):
    """Keep other allocator settings while disabling expandable segments for CUDA graphs."""
    return {
        key: env[key].replace("expandable_segments:True", "expandable_segments:False")
        for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
        if key in env
    }


def _listen_host(loopback):
    host = "127.0.0.1"
    if not loopback and int(os.environ.get("WORLD_SIZE", "1")) > int(
        os.environ.get("LOCAL_WORLD_SIZE", "1")
    ):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])))
            host = sock.getsockname()[0]
    return host


@contextmanager
def node_replica(model_dir, out_dir, gpu, *, max_length=None, control_token=None, loopback=False, model_name=None):
    """One node leader owns its inference service until global scoring finishes."""
    host = _listen_host(loopback)
    with TemporaryDirectory() as tmp:
        ready = Path(tmp) / "endpoint"
        args, env = _launch(model_dir, None, gpu, max_length=max_length, model_name=model_name)
        env.update(inference_allocator(env))
        if out_dir is not None and os.environ.get("WM_BENCHMARK_SAVE_LOGS", "true").lower() != "false":
            args.extend([
                f"--LOG_DIR={Path(out_dir) / 'logs'}",
                f"--LOG_PREFIX={env.get('EVAL_BACKEND', 'sglang')}-00_",
                "--STREAM_STARTUP",
            ])
        if control_token:
            env["WM_EVAL_CONTROL_TOKEN"] = control_token
            env["VLLM_SERVER_DEV_MODE"] = "0"
        process = subprocess.Popen([*args, f"--LISTEN_HOST={host}", f"--READY_FILE={ready}"], env=env, cwd=env["CODE_DIR"])
        try:
            deadline = monotonic() + int(env.get("WM_SGLANG_START_TIMEOUT", 600)) + 120
            while not ready.exists():
                if process.poll() is not None:
                    raise RuntimeError(f"Inference service exited on {host} with status {process.returncode}")
                if monotonic() >= deadline:
                    raise TimeoutError(f"Inference service startup timed out on {host}")
                sleep(0.5)
            url, model = ready.read_text().splitlines()
            # A wildcard bind is probed on loopback locally; advertise the job interface.
            yield url.replace("://127.0.0.1:", f"://{host}:"), model
        finally:
            if process.poll() is None:
                process.terminate()
            process.wait()


def _pool_options(backend, flags, max_length):
    # DP was sized for a single service. Each pool member owns exactly one TP group.
    tp_flags = {"--tp-size", "--tensor-parallel-size", "-tp", "--tp"}
    dp_flags = {"--data-parallel-size", "--dp-size", "-dp"}
    tp, cleaned = 1, []
    tokens = iter(flags)
    for token in tokens:
        flag, eq, value = token.partition("=")
        flag = flag.replace("_", "-")
        if flag not in tp_flags and flag not in dp_flags:
            cleaned.append(token)
            continue
        size = value if eq else next(tokens, "")
        if not re.fullmatch("[1-9][0-9]*", size):
            raise ValueError(f"{flag} requires a positive integer")
        if flag in tp_flags:
            tp = int(size)
    return tp, _server_options(backend, cleaned, max_length)


@contextmanager
def node_tp_pool(model_dir, out_dir, gpu, *, max_length=None, loopback=True, model_name=None):
    """Serve this checkpoint in independently restartable, node-local TP groups."""
    devices = [d.strip() for d in str(gpu).split(",") if d.strip()]
    backend = os.environ.get("EVAL_BACKEND", "sglang")
    flags = json.loads(os.environ.get("WM_EVAL_BACKEND_ARGS", "{}")).get(backend, [])
    tp, flags = _pool_options(backend, flags, max_length)
    if len(devices) < tp or len(devices) % tp or len(set(devices)) != len(devices):
        raise ValueError(f"Cannot partition GPUs {gpu} into distinct groups of TP={tp}")
    groups = [",".join(devices[i:i + tp]) for i in range(0, len(devices), tp)]
    client_gpus = tuple(devices[i] for offset in range(tp) for i in range(offset, len(devices), tp))
    host = _listen_host(loopback)
    save_logs = out_dir is not None and os.getenv("WM_BENCHMARK_SAVE_LOGS", "true").lower() != "false"
    processes = []
    with TemporaryDirectory() as tmp, ExitStack() as reservations:
        sockets = [reservations.enter_context(socket.socket()) for _ in groups]
        for sock in sockets:
            sock.bind((host, 0))
        ready = [Path(tmp) / f"ready-{i}" for i in range(len(groups))]
        try:
            for i, group in enumerate(groups):
                args, env = _launch(model_dir, None, group, backend_options=False, model_name=model_name,
                                    port=sockets[i].getsockname()[1])
                env.update(inference_allocator(env))
                args.extend([f"--BACKEND={backend}", f"--TP={tp}", f"--LISTEN_HOST={host}",
                             f"--READY_FILE={ready[i]}", *(f"--SERVER_ARG={flag}" for flag in flags)])
                if save_logs:
                    args.extend([f"--LOG_DIR={Path(out_dir) / 'logs'}", f"--LOG_PREFIX={backend}-{i:02d}_"])
                    if i == 0:
                        args.append("--STREAM_STARTUP")
                sockets[i].close()
                processes.append(subprocess.Popen(args, env=env, cwd=env["CODE_DIR"]))
            deadline = monotonic() + int(os.getenv("WM_SGLANG_START_TIMEOUT", "600")) + 120
            while True:
                for i, process in enumerate(processes):
                    if process.poll() is not None:
                        raise RuntimeError(f"Inference service {i} exited on {host} with status {process.returncode}")
                if all(path.exists() for path in ready):
                    break
                if monotonic() >= deadline:
                    raise TimeoutError(f"Inference pool startup timed out on {host}")
                sleep(0.5)
            endpoints = []
            resolved_model = model_name
            for path in ready:
                url, model = path.read_text().splitlines()
                resolved_model = resolved_model or model
                if model != resolved_model:
                    raise ValueError("Inconsistent served model names in TP pool")
                endpoints.append(url.replace("://127.0.0.1:", f"://{host}:"))
            gpu_endpoints = {dev: endpoints[(i // tp) % len(endpoints)] for i, dev in enumerate(devices)}
            yield PoolEndpoints(endpoints[0], resolved_model, "EMPTY", tuple(endpoints), client_gpus, gpu_endpoints)
        finally:
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                process.wait()


def run_checkpoint(model_dir, out_dir, tasks, *, gpu, max_length=None, replicas=(), source_checkpoint=None):
    """One scorer covers every question once, using all available node replicas."""
    with TemporaryDirectory() as tmp:
        args, env = _launch(model_dir, out_dir, gpu, max_length=max_length, backend_options=not replicas)
        endpoints = [Endpoint(*replica) for replica in replicas]
        env["WM_EVAL_CHECKPOINT"] = str(Path(source_checkpoint or model_dir).resolve())
        if len(endpoints) == 1:
            endpoint = endpoints[0]
            env["WM_VQA_API_KEY"] = endpoint.api_key
            args.extend([f"--BASE_URL={endpoint.url}", f"--MODEL={endpoint.model}"])
        elif endpoints:
            models = {endpoint.model for endpoint in endpoints}
            if len(models) != 1:
                raise ValueError(f"Inconsistent served model names: {models}")
            model = models.pop()
            deployments = [{"model_name": model, "litellm_params": {
                "model": f"openai/{model}", "api_base": endpoint.url, "api_key": endpoint.api_key
            }} for endpoint in endpoints]
            config = Path(tmp) / "router.yaml"
            config.write_text(json.dumps({"model_list": deployments, "litellm_settings": {"telemetry": False}}))
            args.extend([f"--ROUTER_CONFIG={config}", f"--MODEL={model}"])
        if tasks:
            args.extend(["--", "--tasks", *tasks])
        subprocess.run(args, env=env, cwd=env["CODE_DIR"], check=True)
    return json.loads((Path(out_dir) / "summary.json").read_text())["accuracy"]


def _native_booleans(parser, argv):
    """Translate YAML booleans using the installed backend's argparse actions."""

    actions = {flag: action for action in parser._actions for flag in action.option_strings}
    result = []
    for token in argv:
        flag, _, literal = token.partition("=")
        action = actions.get(flag)
        if literal not in {"true", "false"} or action is None:
            result.append(token)
            continue
        value = literal == "true"
        if isinstance(action, argparse.BooleanOptionalAction):
            positive = not flag.startswith("--no-")
            result.append(flag if value else ("--no-" + flag[2:] if positive else "--" + flag[5:]))
        elif isinstance(action, (argparse._StoreTrueAction, argparse._StoreFalseAction)):
            if value == action.const:
                result.append(flag)
        else:
            result.append(token)
    return result


def _serve(module, argv):
    """Use the native parser for boolean spellings, then run the original entry point."""
    import runpy

    if module == "sglang.launch_server":
        from sglang.srt.server_args import ServerArgs
        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
    else:
        try:
            from vllm.entrypoints.common.cli_args import make_arg_parser
        except ModuleNotFoundError:  # vLLM 0.19
            from vllm.entrypoints.openai.cli_args import make_arg_parser
        from vllm.utils.argparse_utils import FlexibleArgumentParser
        parser = make_arg_parser(FlexibleArgumentParser())
    if token := os.environ.get("WM_EVAL_CONTROL_TOKEN"):
        if module == "sglang.launch_server":
            # Vision embeddings depend on the encoder weights and survive SGLang's KV flush.
            os.environ["SGLANG_VLM_CACHE_SIZE_MB"] = "0"
            if not any(arg.partition("=")[0] == "--api-key" for arg in argv):
                argv = [*argv, f"--api-key={token}"]
            argv = [*argv, "--enable-memory-saver", f"--admin-api-key={token}"]
        else:
            argv = [*argv, "--enable-sleep-mode", "--middleware", "wmllm.eval.resident_inference.vllm_control"]
    sys.argv = [module, *_native_booleans(parser, argv)]
    if token and module == "sglang.launch_server" and os.getenv("WM_TRAIN_BENCHMARKS"):
        # Engine logs repr(server_args), including both the client and admin tokens.
        original = ServerArgs.__repr__
        ServerArgs.__repr__ = lambda args: original(args).replace(token, "[REDACTED]")
        try:
            runpy.run_module(module, run_name="__main__")
        finally:
            ServerArgs.__repr__ = original
    else:
        runpy.run_module(module, run_name="__main__")


def select_idle_gpus(count):
    """Prefer free memory, then lower utilization. Native parallelism may need all GPUs."""
    try:
        output = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.free,utilization.gpu", "--format=csv,noheader,nounits",
        ], text=True)
    except FileNotFoundError:
        raise SystemExit("nvidia-smi not found, specify --GPU explicitly") from None
    rows = []
    for line in output.splitlines():
        index, free, utilization = map(int, line.split(","))
        rows.append((free, -utilization, index))
    need = len(rows) if count == "all" else int(count)
    if not rows or len(rows) < need:
        raise SystemExit(f"Requested {need} GPUs, only {len(rows)} visible")
    return ",".join(str(row[2]) for row in sorted(rows, reverse=True)[:need])


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        prog="python -m wmllm.serving", description=__doc__, allow_abbrev=False,
        epilog="After --, run a command with WM_SERVER_URL and WM_SERVER_MODEL, then stop the server. "
               "Without a command, serve until stopped.",
    )
    parser.add_argument("--model-dir", "--model_dir", "--MODEL_DIR")
    parser.add_argument("--model", "--MODEL", help="Defaults to the model directory name")
    parser.add_argument("--backend", "--BACKEND", choices=("sglang", "vllm"), default="sglang")
    parser.add_argument("--gpu", "--GPU", default="auto", metavar="auto|ID[,ID...]")
    parser.add_argument("--tp", "--TP", type=int)
    parser.add_argument("--port", "--PORT", default="30189")
    parser.add_argument("--listen-host", "--LISTEN_HOST", default="127.0.0.1")
    parser.add_argument("--mem-fraction", "--mem_fraction", "--MEM_FRACTION")
    parser.add_argument("--server-arg", "--SERVER_ARG", action="append", default=[], help="Repeat for each backend token")
    parser.add_argument("--router-config", "--ROUTER_CONFIG", help="Serve a LiteLLM router")
    parser.add_argument("--ready-file", "--READY_FILE", type=Path, help="Publish the URL and model on two lines")
    parser.add_argument("--log-dir", "--log_dir", "--LOG_DIR", type=Path, default=os.getenv("WM_SERVE_LOG_DIR") or None)
    parser.add_argument("--log-prefix", "--log_prefix", "--LOG_PREFIX")
    parser.add_argument("--stream-startup", "--stream_startup", "--STREAM_STARTUP", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Preview commands without staging or starting services")
    split = argv.index("--") if "--" in argv else len(argv)
    args = parser.parse_args(argv[:split])
    args.command = argv[split + 1:]
    if not (args.model_dir or args.router_config):
        parser.error("Specify --MODEL_DIR or --ROUTER_CONFIG")
    if args.tp is not None and args.tp < 1:
        parser.error("TP must be positive")
    args.model = args.model or Path(args.model_dir or "router").name
    # Keep probes and clients aligned with native endpoint overrides in either spelling.
    keys = {"--host": "listen_host", "--port": "port", "--served-model-name": "model"}
    for i, token in enumerate(args.server_arg):
        flag, sep, value = token.partition("=")
        if flag in keys:
            if not sep:
                if i + 1 == len(args.server_arg):
                    parser.error(f"Missing value for {flag}")
                value = args.server_arg[i + 1]
            setattr(args, keys[flag], value)
    if not re.fullmatch(r"[1-9][0-9]{0,4}", args.port) or int(args.port) > 65535:
        parser.error(f"Invalid port: {args.port}")
    if args.router_config:
        args.backend = "router"
        args.gpu = ""
    elif args.gpu == "auto":
        args.gpu = os.getenv("CUDA_VISIBLE_DEVICES")
        if not args.gpu:
            if args.dry_run:
                args.gpu = ",".join(map(str, range(args.tp or 1)))
            else:
                args.gpu = select_idle_gpus("all" if args.server_arg else args.tp or 1)
    return args


def _sglang_tp_defaults(args):
    # ResidentInference passes TP via native server options, which override --TP.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--tp-size", "--tensor-parallel-size", type=int, default=args.tp or 1)
    native, _ = parser.parse_known_args(args.server_arg)
    if native.tp_size < 1:
        return []
    path = Path(args.model_dir) / "config.json"
    if not path.is_file():
        return []
    try:
        config = json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return []  # Leave model loading diagnostics to the backend.
    if not isinstance(config, dict):
        return []
    text = config.get("text_config")
    text_type = text.get("model_type") if isinstance(text, dict) else None
    if "qwen3_5" not in (config.get("model_type"), text_type):
        return []

    # Qwen3.5's GDN kernel can also fault during CUDA graph replay on a single GPU.
    flags = {token.partition("=")[0].replace("_", "-") for token in args.server_arg if token.startswith("--")}
    defaults = []
    if not any("cuda-graph" in flag for flag in flags):
        defaults.append("--disable-cuda-graph")
    if native.tp_size > 1 and "--disable-custom-all-reduce" not in flags:
        defaults.append("--disable-custom-all-reduce")
    return defaults


def _backend_args(args):
    address = ["--host", args.listen_host, "--port", args.port]
    if args.backend == "router":
        return ["-u", "-c", "from litellm import run_server; run_server()", "--config", args.router_config, *address]
    sglang = args.backend == "sglang"
    cmd = ["-u", "-m"]
    if os.getenv("WM_EVAL_CONTROL_TOKEN") or any(re.fullmatch(r"--.*=(true|false)", arg) for arg in args.server_arg):
        cmd.append("wmllm.eval.serving")
    cmd.extend(["sglang.launch_server", "--model-path"] if sglang else ["vllm.entrypoints.openai.api_server", "--model"])
    cmd.append(args.model_dir)
    if args.tp:
        cmd.extend(["--tp-size" if sglang else "--tensor-parallel-size", str(args.tp)])
    if args.mem_fraction:
        cmd.extend(["--mem-fraction-static" if sglang else "--gpu-memory-utilization", args.mem_fraction])
    if sglang:
        cmd.extend(_sglang_tp_defaults(args))
    return [*cmd, "--served-model-name", args.model, *address, *args.server_arg]


def _interpreter(args, env):
    """Resolve the shared interpreter and optional local bundle without staging."""
    root = Path(env["WM_ROOT"])
    runtime = env.get("RUNTIME_DIR") or env.get("WM_RUNTIME")
    if not runtime and (root / ".wm_runtime/envs").is_dir():
        runtime = root / ".wm_runtime"
    envs = (root / (runtime or Path(env.get("WM_AG_DATA", "../..")) / "wm_runtime") / "envs").resolve()
    bundle = None
    if args.backend == "router":
        bundle = "vqa-eval-py312"
        python = Path(env.get("WM_BENCHMARK_PYTHON") or envs / bundle / "bin/python")
        stamp = python.parent.parent / ".wm-ready"
        # Older offline bundles shipped LiteLLM with AReaL instead of the CPU scorer.
        if stamp.is_file() and not re.search(r"^(uv-|litellm==)", stamp.read_text(), re.MULTILINE):
            env.pop("WM_VENV", None)
            return envs / "areal-py312/bin/python", None
        if python.parent.parent.resolve() != (envs / bundle).resolve():
            bundle = None
    elif env.get("WM_EVAL_SERVER_PYTHON"):
        python = Path(env["WM_EVAL_SERVER_PYTHON"])
    else:
        config = Path(args.model_dir) / "config.json"
        if config.is_file() and re.search(r'"model_type"\s*:\s*"qwen4_moe"', config.read_text()):
            bundle = f"{args.backend}-qwen4-py312"
        elif args.backend == "vllm":
            bundle = "vllm-py312"
        else:
            # Setting WM_VENV before sourcing wm_env.sh disables automatic AReaL staging.
            return Path(env.get("WM_VENV") or envs / "areal-py312") / "bin/python", None
        python = envs / bundle / "bin/python"
    env["WM_VENV"] = str(python.parent.parent)
    return python, bundle


def _stage(env, bundle, relocate_dir=None):
    stage = ["wm_stage_local", bundle] if bundle else ["wm_stage_areal_local"]
    script = """
        set -e
        {
            unset PYTHONHOME
            relocate_dir=$1
            shift
            source "$WM_ROOT/scripts/env/wm_env.sh"
            "$@"
            # With no local bundle, the shared venv may still reference its original mount.
            if [[ -n $relocate_dir && ! -x "$WM_VENV/bin/python" && -L "$WM_VENV/bin/python" ]]; then
                shared=$(realpath -- "$WM_VENV")
                target=$(readlink -- "$shared/bin/python")
                base="$WM_RUNTIME/python/${target##*/python/}"
                packages=("$shared"/lib/python*/site-packages)
                if [[ $target != /*/python/*/bin/python* || ! -f $base || ! -x $base ||
                      $(realpath -- "$base") != "$(realpath -- "$WM_RUNTIME/python")/"* ||
                      ${#packages[@]} != 1 || ! -d ${packages[0]} ]]; then
                    echo "Cannot relocate $WM_VENV/bin/python under $WM_RUNTIME/python"
                    exit 1
                fi
                dest="$relocate_dir/env"
                "$base" -m venv --without-pip "$dest"
                site="$dest/${packages[0]#"$shared"/}"
                rmdir -- "$site"
                ln -s -- "${packages[0]}" "$site"
                for name in compat cuda-link; do
                    if [[ -d "$shared/lib/$name" ]]; then ln -s -- "$shared/lib/$name" "$dest/lib/$name"; fi
                done
                if [[ -f "$shared/.wm-ready" ]]; then cp -- "$shared/.wm-ready" "$dest/"; fi
                export WM_VENV="$dest" VIRTUAL_ENV="$dest" PATH="$dest/bin:$PATH"
            fi
            test -x "$WM_VENV/bin/python" || { echo "Missing $WM_VENV/bin/python"; exit 1; }
            wm_set_cuda_library_path
        } >&2
        env -0
    """
    raw = subprocess.check_output(["bash", "-c", script, "wm-stage", relocate_dir or "", *stage], env=env)
    return dict(entry.split("=", 1) for entry in os.fsdecode(raw).split("\0") if entry)


def _stop_group(process):
    """Reap the leader but also stop workers that outlive it."""
    if process is None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
        deadline = monotonic() + 20
        while monotonic() < deadline:
            process.poll()
            os.killpg(process.pid, 0)
            sleep(0.1)
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    process.wait()


def _dump_log_tail(path, header=None, *, token=None):
    if not path:
        return
    try:
        with open(path, errors="replace") as stream:
            if header:
                print(header, file=sys.stderr, flush=True)
            tail = "".join(deque(stream, maxlen=50))
            sys.stderr.write(tail.replace(token, "[REDACTED]") if token else tail)
            sys.stderr.flush()
    except OSError:
        pass


@contextmanager
def _startup_log(path, token):
    # A health probe can split both a UTF-8 character and a credential across reads.
    decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    pending = ""
    with open(path, "rb") as log:
        def drain(final=False):
            nonlocal pending
            text = pending + decoder.decode(log.read(), final=final)
            pending = ""
            if token:
                text = text.replace(token, "[REDACTED]")
                if not final:
                    for size in range(min(len(text), len(token) - 1), 0, -1):
                        if text.endswith(token[:size]):
                            text, pending = text[:-size], text[-size:]
                            break
            if text:
                print(text, end="", file=sys.stdout, flush=True)

        try:
            yield drain
        finally:
            drain(final=True)


def _supervise(args, cmd, env):
    url = env["WM_SERVER_URL"]
    probe = url + "/models" if args.router_config else url.removesuffix("/v1") + "/health"
    opener = build_opener(ProxyHandler({}))
    timeout = int(env.get("WM_SGLANG_START_TIMEOUT", 600))
    # ResidentInference hot-reloads later checkpoints over HTTP; never auto-restart onto stale step-0 CLI weights.
    token = env.get("WM_EVAL_CONTROL_TOKEN")
    default_restarts = "0" if token else "3"
    max_restarts = int(env.get("WM_SERVE_MAX_RESTARTS", default_restarts))
    if args.log_dir is not None:
        args.log_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.log_prefix or f"wmllm_eval_{args.backend}_{args.port}_"
    deadline = monotonic() + timeout
    server = client = None
    log_path = None
    stopped = 0

    # Defer exit so a signal during Popen cannot orphan a newly created group.
    def stop(signum, frame):
        nonlocal stopped
        stopped = 128 + signum

    def healthy():
        with _startup_log(log_path, token) if args.stream_startup else nullcontext() as drain:
            while not stopped and server.poll() is None and monotonic() < deadline:
                if drain:
                    drain()
                try:
                    with opener.open(probe, timeout=5):
                        return server.poll() is None
                except OSError:
                    sleep(0.5)
        return False

    signals = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
    previous = {sig: signal.signal(sig, stop) for sig in signals}
    server_env = dict(
        env,
        CUDA_VISIBLE_DEVICES=args.gpu,
        no_proxy="127.0.0.1,localhost",
        NO_PROXY="127.0.0.1,localhost",
    )
    if args.backend == "sglang":
        server_env.setdefault("SGLANG_EMPTY_CACHE_INTERVAL", "15")
        # Simulation workers can occupy uneven amounts of VRAM during a warm restart.
        server_env.setdefault("SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK", "0")

    def start_server():
        nonlocal server, log_path
        for attempt in range(2):
            if stopped:
                return False
            with NamedTemporaryFile(prefix=prefix, suffix=".log", dir=args.log_dir, delete=False) as log:
                log_path = log.name
                print(f"[wm-serve] Starting {args.backend} on {url} (log: {log.name})", flush=True)
                server = subprocess.Popen(
                    cmd,
                    env=server_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            if healthy():
                return True
            if stopped:
                return False
            retry = server.returncode is not None and args.backend == "sglang" and attempt == 0
            if retry:
                try:
                    with open(log_path, errors="replace") as stream:
                        conflict = any(
                            re.search(r"DistNetworkError: .*EADDRINUSE", line) for line in stream
                        )
                except OSError:
                    conflict = False
                if conflict:
                    _stop_group(server)
                    server = None
                    if monotonic() < deadline:
                        print(
                            "[wm-serve] SGLang distributed port conflict. Retrying once.",
                            flush=True,
                        )
                        continue
            if not args.stream_startup:
                _dump_log_tail(log_path, token=token)
            if monotonic() >= deadline:
                raise SystemExit(f"[wm-serve] {args.backend} health check timed out after {timeout}s")
            raise SystemExit(f"[wm-serve] {args.backend} startup failed")
        return False

    try:
        if not start_server() or stopped:
            return stopped
        if args.ready_file:
            with NamedTemporaryFile("w", dir=args.ready_file.parent, delete=False) as ready:
                ready.write(f"{url}\n{args.model}\n")
            os.replace(ready.name, args.ready_file)
        print(f"[wm-serve] {args.backend} ready at {url}", flush=True)
        if args.command and not stopped:
            client = subprocess.Popen(args.command, env=env, start_new_session=True)
        restarts = 0
        while not stopped:
            if client is not None:
                rc = client.poll()
                if rc is not None:
                    return rc if rc >= 0 else 128 - rc
            rc = server.poll()
            if rc is not None and not stopped:
                _dump_log_tail(
                    log_path,
                    f"[wm-serve] {args.backend} on {url} exited unexpectedly (rc={rc}); last log lines:",
                    token=token,
                )
                _stop_group(server)
                server = None
                if restarts >= max_restarts:
                    return rc if rc >= 0 else 128 - rc
                restarts += 1
                print(
                    f"[wm-serve] Restarting {args.backend} on {url} ({restarts}/{max_restarts}) ...",
                    flush=True,
                )
                deadline = monotonic() + timeout
                if not start_server():
                    return stopped or (rc if rc >= 0 else 128 - rc)
                print(f"[wm-serve] {args.backend} recovered at {url}", flush=True)
                continue
            target = client or server
            try:
                target.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                pass
        return stopped
    finally:
        _stop_group(client)
        _stop_group(server)
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def main(argv):
    args = _parse_args(argv)
    host = "127.0.0.1" if args.listen_host == "0.0.0.0" else args.listen_host
    env = dict(os.environ, WM_RUNTIME_PROFILE="areal", WM_SERVER_URL=f"http://{host}:{args.port}/v1",
               WM_SERVER_MODEL=args.model, PYTHONUNBUFFERED="1")
    env.setdefault("WM_ROOT", str(Path(__file__).resolve().parents[1]))
    env.setdefault("HF_HUB_OFFLINE", "1")
    env.setdefault("TRANSFORMERS_OFFLINE", "1")
    if args.router_config:
        env.update(LITELLM_LOCAL_MODEL_COST_MAP="True", LITELLM_TELEMETRY="False")
        for key in ("ALL_PROXY", "HTTPS_PROXY", "HTTP_PROXY"):
            env.pop(key, None)
            env.pop(key.lower(), None)
    python, bundle = _interpreter(args, env)
    backend = _backend_args(args)
    if args.dry_run:
        print(f"[wm-serve] Dry-run {args.backend} server (CUDA_VISIBLE_DEVICES={args.gpu}): {python} {shlex.join(backend)}")
        print(f"[wm-serve] WM_SERVER_URL={env['WM_SERVER_URL']} WM_SERVER_MODEL={args.model}")
        if args.command:
            print(f"[wm-serve] Dry-run command: {shlex.join(args.command)}")
        return 0
    if args.router_config:
        if not Path(args.router_config).is_file():
            raise SystemExit(f"Missing router config: {args.router_config}")
    elif not Path(args.model_dir).is_dir():
        raise SystemExit(f"MODEL_DIR does not exist: {args.model_dir}")
    with TemporaryDirectory(prefix="wm-serve-venv-") as relocate_dir:
        env = _stage(env, bundle, relocate_dir)
        return _supervise(args, [env["WM_VENV"] + "/bin/python", *backend], env)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
