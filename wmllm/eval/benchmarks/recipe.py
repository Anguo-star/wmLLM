"""Resolve a benchmark YAML for the launcher and the foreground benchmark client."""

import argparse
import math
import os
import re
import sys
from dataclasses import dataclass, fields
from pathlib import Path

import yaml

from wmllm._yaml import UniqueKeyLoader
from wmllm.eval.serving import normalize_backend_args, recipe_value
from wmllm.paths import ROOT, path_environment, resolve_paths

from . import recipe_layout, registry
from .collections import collection_requests
from .distributed import validate_execution
from .model_protocol import check_checkpoint
from .recipe_summary import expected_count, report_dir
from .service import COMMON, BenchmarkService, validate
from .types import (
    RECORDING,
    BenchmarkError,
    ExecutionOptions,
    RunRequest,
    recording_bool,
    require,
    resolve_recording,
)

TOP = {
    "layout", "name", "iter",
    "ENV", "model", "model_name", "model_family", "run_key", "purpose", "output_dir", "download_dir",
    "on_unavailable", "serving", "distributed", "recording", "tasks",
}
SERVING = {
    "backend", "serve_mode", "base_url", "gpus", "tp", "mem_fraction", "enable_thinking",
    "backend_args",
}
DISTRIBUTED = {
    "workers_per_node", "stagger_seconds", "min_free_gpu_mb", "resume", "node_timeout",
    "poll_interval", "attempt_id",
}
MANAGED = {
    "EVAL_CONFIG", "COLLECTION", "MODEL", "MODEL_DIR", "WM_BENCHMARK_MODELS",
    "WM_BENCHMARK_BASE_URL", "WM_BENCHMARK_ENABLE_THINKING", "WM_EVAL_OUTPUT",
    "WM_EVAL_BACKEND_ARGS", "WM_DOWNLOAD_DIR", "WM_AG_DATA", "CODE_DIR", "MODELS_DIR",
    "DATA_DIR", "WM_RUNTIME", "RUNTIME_DIR", "WM_ROOT", "WM_VENV", "WM_BENCHMARK_PYTHON",
    "CUDA_VISIBLE_DEVICES", "GPU", "NNODES", "NODE_RANK", "NPROC_PER_NODE", "RUN_ID",
    "MASTER_ADDR", "MASTER_PORT", "MA_NUM_HOSTS", "MA_NUM_GPUS", "VC_TASK_INDEX",
    "VC_WORKER_HOSTS", "WM_PLATFORM_LAUNCH", "WORLD_SIZE", "RANK", "LOCAL_RANK",
    "PATH", "PYTHONPATH", "BASH_ENV", "IFS", "SHELLOPTS", "BASHOPTS",
    "work_dir", "run_shell_script", "ag_data", "np", "LOG_DIR", "wm_share", "ag_models_nlp",
    "END_POINT", "SERVER_ARG", "WM_EVAL_CONTROL_TOKEN", "OPENAI_BASE_URL",
    "OPENAI_API_KEY", "WM_BENCHMARK_CHECKPOINT_IDENTITY", "WM_BENCHMARK_SUPERVISOR_GROUP",
    "WM_TRAIN_BENCHMARKS", "WM_AFTER_TRAIN_HANDOFF", "WM_VQA_TASKS", "WM_SWIFT_OVERLAY",
} | {name.upper() for name in TOP | SERVING | DISTRIBUTED}
OWNED_FLAGS = {
    "--host", "--port", "--api-key", "--admin-api-key", "--served-model-name",
    "--model", "--model-path", "--tp-size", "--tensor-parallel-size", "-tp", "--tp",
}
MEMORY_FLAGS = {"sglang": "--mem-fraction-static", "vllm": "--gpu-memory-utilization"}
SCOPE = {"all", "manifest", "subtask", "case", "question_id", "question_type", "event", "pairs"}
TASK_KEYS = {f.name for f in fields(RunRequest)} - {"benchmark", "model", *RECORDING} | {"subtask"}


@dataclass(frozen=True)
class Recipe:
    items: list[tuple[dict, str]]
    execution: ExecutionOptions
    environment: dict[str, str]
    server_args: list[str]


class _RecipeLoader(UniqueKeyLoader):
    def construct_mapping(self, node, deep=False):
        # PyYAML otherwise treats YAML 1.1 aliases such as "yes" and "off" as booleans.
        for key, value in node.value:
            if isinstance(key, yaml.ScalarNode) and key.value in RECORDING:
                require(
                    value.tag == "tag:yaml.org,2002:bool" and value.value.lower() in ("true", "false"),
                    f"recording.{key.value} 必须为 true 或 false",
                )
        return super().construct_mapping(node, deep)


def _mapping(value, name, allowed=None):
    require(
        isinstance(value, dict) and all(isinstance(k, str) for k in value), f"{name} 必须是映射"
    )
    if allowed is not None and (extra := value.keys() - allowed):
        raise BenchmarkError(f"{name} 未知字段：{', '.join(sorted(extra))}")
    return value


def _text(value, name):
    require(
        isinstance(value, str) and value.strip() and not re.search(r"[\0\r\n]", value),
        f"{name} 必须为非空单行字符串",
    )
    return value


def _expand(value, paths):
    def replace(match):
        name = match[1]
        require(name in paths, f"未知路径变量：{name}")
        return paths[name]

    return re.sub(r"\$\{([^}]*)\}", replace, value)


def _paths(download, environ):
    def variables(resolved):
        root = str(resolved.download_dir)
        return {
            **path_environment(resolved),
            "CODE_DIR": environ.get("CODE_DIR") or str(ROOT),
            "WM_AG_DATA": root,
            "MODELS_DIR": environ.get("MODELS_DIR") or str(resolved.download_dir / "models"),
        }

    if download is not None and not (environ.get("WM_DOWNLOAD_DIR") or environ.get("WM_AG_DATA")):
        download = _text(download, "download_dir")
        if "${" in download:
            download = _expand(download, variables(resolve_paths()))
        return variables(resolve_paths(download))
    return variables(resolve_paths())


def model_name(path):
    """Use the lexical checkpoint name, even when hf points to a temporary export."""
    folder = Path(path)
    if folder.name == "hf":
        folder = folder.parent
    if match := re.fullmatch(r"checkpoint-(\d+)", folder.name):
        run = folder.parent
        prefix = f"{run.parent.name}-" if re.fullmatch(r"v\d+-[\d-]+", run.name) else ""
        return f"{prefix}{run.name}-step{match[1]}"
    return folder.name


def _backend_args(serving, backend, paths, environ):
    options = normalize_backend_args(serving.get("backend_args", {}))
    memory = serving.get("mem_fraction")
    selected_memory = None
    for name, tokens in options.items():
        output = []
        native = None
        args = iter(tokens)
        for token in args:
            flag, equals, value = token.partition("=")
            flag = flag.replace("_", "-")
            require(
                flag not in OWNED_FLAGS and not re.fullmatch(r"-tp[0-9]+|---tp", flag),
                f"启动器管理的参数不能重复设置：{flag}",
            )
            if flag in MEMORY_FLAGS.values():
                require(flag == MEMORY_FLAGS[name], f"{name} 不支持 {flag}")
                require(memory is None and native is None, f"mem_fraction 重复设置：{flag}")
                native = value if equals else next(args, None)
                require(native, f"{flag} 缺少数值")
                continue
            output.append(_expand(_text(token, name), paths))
        options[name] = output
        if native is not None:
            require(0 < float(native) <= 1, f"{MEMORY_FLAGS[name]} 应在 (0, 1] 内")
            if name == backend:
                selected_memory = native
    memory = environ.get("MEM_FRACTION", memory if memory is not None else selected_memory)
    if memory is not None:
        require(
            type(memory) in (str, float, int) and 0 < float(memory) <= 1,
            "mem_fraction 应在 (0, 1] 内",
        )
    return options.get(backend, []), memory


def normalize_task_entry(entry):
    """Translate public task/subtask names and fill only unspecified defaults."""
    request = _mapping(entry, "tasks[]", TASK_KEYS).copy()
    benchmark = _text(request.pop("task", None), "task")
    request["benchmark"] = benchmark
    if "subtask" in request:
        request["task"] = _text(request.pop("subtask"), "subtask")
    if "protocol" not in request:
        request["protocol"] = (
            "nanoastra" if benchmark == "robotwin" else registry.protocol(benchmark).id
        )
    protocol = _text(request["protocol"], "protocol")
    if SCOPE.isdisjoint(entry):
        custom_run = "episodes" in entry or "seed" in entry
        if (benchmark, protocol) == ("robotwin", "nanoastra") and not (custom_run or "config" in entry):
            request["manifest"] = "full500"
        elif (benchmark, protocol) == ("libero", "libero_plus") and not custom_run:
            request["manifest"] = "sampled56"
        else:
            request["all"] = True
    if request.get("all") and "manifest" not in request and "episodes" not in request:
        if benchmark == "libero" and protocol in registry.SUITES:
            request["episodes"] = 50
        elif (benchmark, protocol) == ("robotwin", "official"):
            request["episodes"] = registry.ROBOTWIN_EPISODES.default
        elif (benchmark, protocol) == ("robotwin", "nanoastra"):
            spec = registry.protocol(benchmark, protocol)
            config = request.get("config", spec.configs[0])
            require(config in spec.configs, "robotwin/nanoastra 的 config 无效")
            request["episodes"] = spec.episode_defaults[config]
    return request


def task_entry(request, policy):
    """Serialize an expanded request back to a recipe, keeping recording at the top level."""
    entry = {"task": request["benchmark"], "on_unavailable": policy}
    if request.get("task") is not None:
        entry["subtask"] = request["task"]
    for key, value in request.items():
        if key in TASK_KEYS and key != "task" and value is not None:
            entry[key] = value
    if SCOPE.isdisjoint(entry):  # A collection may deliberately leave the scope to its adapter.
        entry["all"] = False
    return entry


def _requests(entry):
    require("benchmark" not in entry, "请使用 task 指定评测集名称，单子任务请使用 subtask")
    if "collection" not in entry:
        yield normalize_task_entry(entry)
        return
    _mapping(entry, "collection", {"collection", "exclude", "overrides"})
    overrides = _mapping(
        entry.get("overrides", {}), "overrides", COMMON - {"benchmark", "protocol", "all", "model"}
    )
    exclude = entry.get("exclude", [])
    require(
        isinstance(exclude, list) and all(isinstance(x, str) for x in exclude),
        "exclude 必须为字符串列表",
    )
    unmatched = set(exclude)
    for preset in collection_requests(entry["collection"]):
        names = {preset.get("manifest"), f"{preset['benchmark']}/{preset['protocol']}"}
        unmatched.difference_update(names)
        if names.isdisjoint(exclude):
            yield {**preset, **overrides}
    require(not unmatched, f"exclude 未匹配到评测项：{sorted(unmatched)}")


def parse_task_entries(data, model, recording, *, indices=None):
    """Expand, validate and deduplicate once. Optionally keep the schedule's source indices."""
    entries = data.get("tasks")
    require(isinstance(entries, list) and entries, "tasks 必须为非空列表")
    purpose = data.get("purpose", "experiment")
    require(purpose in ("experiment", "official", "smoke"), "purpose 无效")
    default = data.get("on_unavailable", "fail")
    require(default in ("fail", "skip"), "on_unavailable 必须为 fail 或 skip")
    items, seen = [], set()
    for index, entry in enumerate(entries):
        entry = _mapping(entry, "tasks[]").copy()
        policy = entry.pop("on_unavailable", default)
        require(policy in ("fail", "skip"), "on_unavailable 必须为 fail 或 skip")
        for request in _requests(entry):
            request.setdefault("purpose", purpose)
            for key, value in request.items():
                require(
                    type(value) in (str, int, bool),
                    f"tasks[].{key} 必须是字符串、整数或布尔值，不能为 null 或容器",
                )
            # The operator registers the resolved model at the CLI boundary.
            request.update(recording)
            req = validate(request)
            spec = registry.protocol(req.benchmark, req.protocol)
            if req.config is not None:
                require(req.config in spec.configs, f"{req.benchmark}/{req.protocol} 的 config 无效")
                request["config"] = req.config
            if req.benchmark == "libero" and req.protocol == "libero_plus":
                require(req.episodes in (None, 1), "libero_plus 每任务仅允许 episodes: 1")
            require(req not in seen, f"重复评测项：{req.benchmark}/{req.protocol}")
            seen.add(req)
            items.append((dict(request, protocol=req.protocol, model=model), policy))
            if indices is not None:
                indices.append(index)
    require(items, "排除后没有可执行的评测项")
    return items


def _execution(data, overrides, environ):
    settings = _mapping(data.get("distributed", {}), "distributed", DISTRIBUTED).copy()
    settings["run_key"] = environ.get("RUN_KEY", data.get("run_key"))
    settings["run_id"] = environ.get("RUN_ID")
    for key in DISTRIBUTED:
        value = environ.get(key.upper())
        if value is None:
            continue
        if key == "resume":
            require(value.lower() in ("true", "false"), "resume 必须为布尔值")
            value = value.lower() == "true"
        elif key != "attempt_id":
            value = int(value) if key in ("workers_per_node", "min_free_gpu_mb") else float(value)
        settings[key] = value
    nodes = environ.get("NNODES") or environ.get("MA_NUM_HOSTS") or "1"
    settings["nnodes"] = int(overrides.get("nnodes", nodes))
    rank = environ.get("NODE_RANK") or environ.get("VC_TASK_INDEX")
    require(
        rank or settings["nnodes"] == 1 or "node_rank" in overrides,
        "多节点需要 NODE_RANK 或 VC_TASK_INDEX",
    )
    settings["node_rank"] = int(overrides.get("node_rank", rank or 0))
    settings.update(overrides)
    options = recipe_layout.with_run_key(ExecutionOptions(**settings))
    validate_execution(options)
    return options


def _environment(data, paths, environ):
    env = dict(paths)
    for key, value in _mapping(data.get("ENV", {}), "ENV").items():
        require(
            re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", key)
            and key not in MANAGED
            and key not in paths
            and not key.startswith(("WM_BENCHMARK_SAVE_", "SAVE_")),
            f"ENV 不能设置 {key}，请使用对应配置字段或启动参数",
        )
        require(
            type(value) in (str, int, float, bool)
            and (not isinstance(value, float) or math.isfinite(value)),
            f"ENV.{key} 必须为标量",
        )
        env[key] = environ[key] if key in environ else _expand(recipe_value(value), paths)
    timeout = environ.get("WM_SGLANG_START_TIMEOUT", env.get("WM_SGLANG_START_TIMEOUT", "600"))
    require(re.fullmatch("[1-9][0-9]*", timeout), "WM_SGLANG_START_TIMEOUT 无效")

    output = environ.get("WM_EVAL_OUTPUT", data.get("output_dir"))
    if output is not None:
        env["WM_EVAL_OUTPUT"] = _expand(_text(output, "output_dir"), paths)
    return env


def _serving(data, serving, paths, model, recording, environ, indices):
    def option(name, default=None, variable=None):
        return environ.get(variable or name.upper(), serving.get(name, default))

    backend = option("backend", "sglang")
    mode = option("serve_mode", "auto")
    require(backend in ("sglang", "vllm"), "backend 必须为 sglang 或 vllm")
    require(mode in ("auto", "tp_pool", "single", "none"), "serve_mode 无效")
    url = environ.get("BASE_URL", environ.get("WM_BENCHMARK_BASE_URL", serving.get("base_url")))
    if url is not None and url != "":
        require(re.fullmatch(r"https?://[^\s,]+", _text(url, "base_url")), "base_url 无效")
        mode = "none"
    location = environ.get("MODEL_DIR") or data.get("model")
    require(location is not None or mode == "none", "启动本地服务需要 model")
    checkpoint = _expand(_text(location, "model"), paths) if location is not None else ""
    name = (
        model
        or environ.get("MODEL")
        or environ.get("WM_BENCHMARK_MODELS", "").split(",")[0]
        or data.get("model_name")
    )
    if name is None and checkpoint:
        name = model_name(checkpoint)
    require(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.: -]{0,127}", _text(name, "model_name"))
        and ".." not in name
        and name != "mock",
        "model_name 无效",
    )
    items = parse_task_entries(data, name, recording, indices=indices)
    args, memory = _backend_args(serving, backend, paths, environ)
    tp = option("tp", 1)
    require(type(tp) in (int, str) and re.fullmatch("[1-9][0-9]*", str(tp)), "tp 必须为正整数")
    thinking = serving.get("enable_thinking")
    require(thinking is None or type(thinking) is bool, "enable_thinking 必须为布尔值或 null")
    thinking = environ.get(
        "ENABLE_THINKING",
        environ.get(
            "WM_BENCHMARK_ENABLE_THINKING", "" if thinking is None else recipe_value(thinking)
        ),
    ).lower()
    require(thinking in ("", "true", "false"), "ENABLE_THINKING 必须为 true 或 false")
    gpus = option("gpus", "auto", "GPU")
    if isinstance(gpus, list):
        require(all(type(g) in (int, str) for g in gpus), "gpus 无效")
        gpus = ",".join(map(str, gpus))
    require(type(gpus) in (str, int) and re.fullmatch(r"[\w-]+(,[\w-]+)*", str(gpus)), "gpus 无效")
    devices = str(gpus).split(",")
    require(len(set(devices)) == len(devices), "gpus 包含重复设备")
    if mode == "auto":
        simulation = any(
            registry.protocol(r["benchmark"], r["protocol"]).kind == "simulation" for r, _ in items
        )
        mode = "tp_pool" if simulation else "single"
    env = {
        "MODEL_DIR": checkpoint,
        "MODEL": name,
        "WM_BENCHMARK_MODELS": name,
        "BASE_URL": url or "",
        "BACKEND": backend,
        "SERVE_MODE": mode,
        "TP": str(tp),
        "GPU": str(gpus),
        "WM_BENCHMARK_ENABLE_THINKING": thinking,
    }
    if url:
        env["WM_BENCHMARK_BASE_URL"] = url
    if memory is not None:
        env["MEM_FRACTION"] = str(memory)
    return items, env, args


def _recording(data, overrides, environ):
    values = {**RECORDING, **_mapping(data.get("recording", {}), "recording", RECORDING)}
    for key, value in values.items():
        require(type(value) is bool, f"recording.{key} 必须为布尔值")
        variable = "WM_BENCHMARK_" + key.upper()
        if key in overrides:
            values[key] = overrides.pop(key)
        elif variable in environ:
            values[key] = recording_bool(environ[variable])
    return resolve_recording(values)


def load_recipe(path, **overrides):
    return resolve_recipe_data(load_recipe_data(path), recipe_path=path, **overrides)


def load_recipe_data(path):
    try:
        return yaml.load(Path(path).read_text(encoding="utf8"), Loader=_RecipeLoader)
    except yaml.YAMLError as exc:
        raise BenchmarkError(f"评测 YAML 格式错误：{exc}") from exc


def resolve_recipe_data(data, *, model=None, environ=None, indices=None, recipe_path=None, **overrides):
    """Resolve in memory. Training can preflight with isolated launcher overrides."""
    environ = os.environ if environ is None else environ
    if isinstance(data, dict) and "benchmarks" in data:
        raise BenchmarkError("请使用 tasks 替代 benchmarks（每项使用 - task: ...，单子任务使用 subtask: ...）")
    _mapping(data, "评测配置", TOP)
    serving = _mapping(data.get("serving", {}), "serving", SERVING)
    paths = _paths(data.get("download_dir"), environ)
    env = _environment(data, paths, environ)
    recording = _recording(data, overrides, environ)
    for key, value in recording.items():
        env["WM_BENCHMARK_" + key.upper()] = recipe_value(value)
    items, deployment, args = _serving(data, serving, paths, model, recording, environ, indices)
    env.update(deployment)
    checkpoint = env["MODEL_DIR"]
    layout = data.get("layout", "named")
    require(layout in ("named", "legacy"), "layout 必须为 named 或 legacy")
    overrides["layout"] = layout
    if layout == "named":
        name, iteration = recipe_layout.resolve_labels(
            checkpoint,
            name=overrides.pop("name", data.get("name")),
            iteration=overrides.pop("iter", data.get("iter")),
            model_name=model or data.get("model_name"),
            recipe_path=recipe_path,
        )
        overrides.update(name=name, iter=iteration, checkpoint=checkpoint)
        # A previously exported environment variable must never mask a repointed hf.
        if checkpoint:
            overrides["checkpoint_identity"] = str(Path(checkpoint).resolve())
        else:
            overrides.setdefault(
                "checkpoint_identity",
                environ.get("WM_BENCHMARK_CHECKPOINT_IDENTITY") or f"model:{env['MODEL']}",
            )
    else:
        overrides.pop("name", None)
        overrides.pop("iter", None)
        if identity := environ.get("WM_BENCHMARK_CHECKPOINT_IDENTITY"):
            overrides.setdefault("checkpoint_identity", identity)
        elif env["SERVE_MODE"] != "none":
            overrides.setdefault("checkpoint_identity", checkpoint)
    key = check_checkpoint(checkpoint, data.get("model_family"), items)
    if layout == "legacy" and key and "run_key" not in data and not environ.get("RUN_ID"):
        data = dict(data, run_key=key)
    if env["GPU"] != "auto":
        overrides.setdefault("gpus", tuple(env["GPU"].split(",")))
    options = _execution(data, overrides, environ)
    if options.checkpoint_identity:
        env["WM_BENCHMARK_CHECKPOINT_IDENTITY"] = options.checkpoint_identity
    if options.run_key:
        env["RUN_KEY"] = options.run_key
    for field in ("workers_per_node", "stagger_seconds", "min_free_gpu_mb"):
        if field in data.get("distributed", {}):
            env[field.upper()] = recipe_value(getattr(options, field))
    for key, value in env.items():
        require(not re.search(r"[\r\n\0]", value), f"{key} 不能包含换行或空字符")
    return Recipe(items, options, env, args)


def recording_summary(request):
    flags = resolve_recording(request)
    return "recording " + " ".join(f"{k}={str(v).lower()}" for k, v in flags.items())


def task_summary(request, plan=None):
    """Use the concrete plan when available and catalog counts for offline previews."""
    benchmark = request["benchmark"]
    spec = registry.protocol(benchmark, request["protocol"])
    req = request.copy()
    count, unit = expected_count(req), "题" if spec.kind == "vqa" else spec.unit
    if req.get("manifest"):
        unit = "局"
    elif benchmark in ("robotwin", "libero"):
        if spec.episode_defaults:
            config = req.setdefault("config", spec.configs[0])
            req.setdefault("episodes", spec.episode_defaults.get(config))
        else:
            req.setdefault("episodes", 1)
        tasks = spec.count if req.get("all") else 1
        count, unit = tasks * req["episodes"] if req["episodes"] else None, "局"
    elif benchmark == "simpler" or req.get("question_type"):
        # Only the installed matrix or question index can supply this count.
        count, unit = None, "局" if benchmark == "simpler" else "题"
        if plan is None and spec.evaluator:
            try:
                _, selection = registry.adapter(benchmark).normalize(RunRequest(**req))
                count = len(selection)
            except (OSError, ImportError, ValueError, KeyError):
                pass
    elif benchmark == "libero-max":
        count, unit = req.get("pairs", count), "对"
        if count is None and req.get("event"):
            events = registry.adapter(benchmark).nodes(spec.id, None)
            count = next((e.count for e in events if e.id == req["event"]), None)
    elif benchmark == "track-b":
        count = spec.count
    elif benchmark == "mail-bench":
        unit = "场景"
    elif req.get("case") or req.get("question_id") or (not req.get("all") and spec.evaluator):
        count = 1
    if plan is not None:
        count = plan.expected
    parts = [f"{benchmark}/{spec.id}"]
    if req.get("model_protocol", "native") != "native":
        parts.append(f"model_protocol={req['model_protocol']}")
    for key in (
        "manifest", "all", "task", "case", "question_id", "question_type", "event",
        "pairs", "config", "episodes", "seed", "execution_mode", "budget_profile", "tool_profile",
    ):
        if req.get(key) is not None:
            name = "subtask" if key == "task" else key
            parts.append(f"{name}={recipe_value(req[key])}")
    return " ".join(parts) + f" count={count if count is not None else '?'} {unit}"


def _summary(recipe):
    env = recipe.environment
    yield f"model={env['MODEL_DIR'] or 'null'} model_name={env['MODEL']}"
    yield f"run_key={recipe.execution.run_id or recipe.execution.run_key} enable_thinking={env['WM_BENCHMARK_ENABLE_THINKING'] or 'null'}"
    yield recording_summary(recipe.items[0][0])
    result = BenchmarkService().run_recipe(recipe.items, dry_run=True, execution=recipe.execution)
    for item in result["items"]:
        label = task_summary(item["request"], item.get("plan"))
        status = item["status"]
        if "failure" in item:
            checks = item["failure"].get("availability", {}).get("checks", [])
            missing = [c["name"] for c in checks if c["required"] and not c["ok"]]
            if missing:
                status += " · 缺少 " + ", ".join(missing)
        yield f"{label} [{status}]"


def main():
    """One checked key=value per line. The shell never evaluates YAML as code."""
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("path")
    parser.add_argument("--model")
    parser.add_argument("--name", default=argparse.SUPPRESS)
    parser.add_argument("--iter", default=argparse.SUPPRESS)
    parser.add_argument("--prepare-logs", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    try:
        overrides = {k: v for k, v in vars(args).items() if k in ("model", "name", "iter")}
        recipe = load_recipe(args.path, **overrides)
        env = recipe.environment
        os.environ.update(env)
        directory = report_dir(recipe.execution)
        if args.prepare_logs and not args.dry_run and env["WM_BENCHMARK_SAVE_LOGS"] == "true":
            recipe_layout.check_identity(directory, recipe.execution, create=True)
        for key, value in env.items():
            print(f"{key}={value}")
        print(f"@directory={directory}")
        for token in recipe.server_args:
            print(f"@arg={token}")
        if args.dry_run:
            for line in _summary(recipe):
                print("@summary=" + " ".join(line.splitlines()))
    except (ValueError, OSError, ImportError) as exc:
        code = f"{exc.code} " if isinstance(exc, BenchmarkError) else ""
        print(f"[benchmark] {code}{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
