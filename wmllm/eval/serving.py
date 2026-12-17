"""Start checkpoint inference and score it through the standalone evaluation launcher."""

import argparse
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import NamedTuple


class Endpoint(NamedTuple):
    url: str
    model: str
    api_key: str = "EMPTY"


def configure_eval_parallelism(env):
    """Size each node's inference service from the training allocation and native model parallelism."""
    backend = env.get("EVAL_BACKEND", "sglang")
    options = json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}"))
    flags = options.setdefault(backend, [])
    local = int(env.get("NPROC_PER_NODE", 1))
    nodes = int(env.get("NNODES", 1))
    # Read only topology options. All original CLI tokens still go to the native server.
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name, short in (("tensor", "tp"), ("pipeline", "pp"), ("data", "dp")):
        alias = f"--{short}-size" if backend == "sglang" else f"-{short}"
        parser.add_argument(f"--{name}-parallel-size", alias, type=int, dest=short)
    if backend == "vllm":
        parser.add_argument("--prefill-context-parallel-size", "-pcp", type=int, default=1, dest="pcp")
    tokens = [token.replace("_", "-") if token.startswith("-") else token for token in flags]
    sleep_flag = "--enable-memory-saver" if backend == "sglang" else "--enable-sleep-mode"
    if (env.get("WM_EVAL_REUSE_SERVICE", "true").lower() == "true"
            and env.get("BENCHMARK_INTERVAL") != "0"
            and any(token in {sleep_flag + "=false", "--no-" + sleep_flag[2:]} for token in tokens)):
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
    if sizes.dp is None:
        flags.extend(["--data-parallel-size", str(dp)])
    env["WM_EVAL_BACKEND_ARGS"] = json.dumps(options)
    if env.get("WM_VQA_CONCURRENCY", "auto") == "auto":
        env["WM_VQA_CONCURRENCY"] = str(max(8, 2 * nodes * dp))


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


def _launch(model_dir, out_dir, gpu, *, max_length=None, backend_options=True):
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
    with socket.socket() as sock:
        sock.bind(("", 0))
        port = sock.getsockname()[1]
    args = ["bash", str(root / "scripts/eval/run_eval.sh"), "--SUITE=vqa-benchmarks",
            f"--MODEL_DIR={model_dir}", f"--OUT_DIR={out_dir}", f"--GPU={gpu}", f"--PORT={port}",
            "--CONCURRENCY=" + env.get("WM_VQA_CONCURRENCY", "8")]
    if backend_options:
        backend = env.get("EVAL_BACKEND", "sglang")
        flags = json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}")).get(backend, [])
        flags = _server_options(backend, flags, max_length)
        args.extend([f"--BACKEND={backend}", *(f"--SERVER_ARG={flag}" for flag in flags)])
    return args, env


@contextmanager
def node_replica(model_dir, out_dir, gpu, *, max_length=None, control_token=None):
    """One node leader owns its inference service until global scoring finishes."""
    host = "127.0.0.1"
    if int(os.environ.get("WORLD_SIZE", 1)) > int(os.environ.get("LOCAL_WORLD_SIZE", 1)):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect((os.environ["MASTER_ADDR"], int(os.environ["MASTER_PORT"])))
            host = sock.getsockname()[0]
    with TemporaryDirectory() as tmp:
        ready = Path(tmp) / "endpoint"
        args, env = _launch(model_dir, out_dir, gpu, max_length=max_length)
        if control_token:
            # Sleeping inference workers need a memory pool without expandable segments.
            for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
                if key in env:
                    env[key] = env[key].replace("expandable_segments:True", "expandable_segments:False")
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
    import sys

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
    runpy.run_module(module, run_name="__main__")


if __name__ == "__main__":
    import sys
    _serve(sys.argv[1], sys.argv[2:])
