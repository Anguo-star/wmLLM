"""Schedule shared benchmark recipes around Swift saves. Only callbacks import torch."""

import json
import math
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from contextlib import ExitStack, contextmanager
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory

import yaml

from wmllm.eval.benchmarks import metrics, recipe, registry, results
from wmllm.eval.benchmarks.recording import safe_name
from wmllm.eval.benchmarks.types import require
from wmllm.eval.serving import (
    Endpoint,
    PoolEndpoints,
    configure_eval_parallelism,
    node_replica,
    node_tp_pool,
    replica_count,
)
from wmllm.eval.vqa_benchmarks import TASKS
from wmllm.serving import inference_allocator
from wmllm.trainer.checkpoints import has_model_weights

MODEL = "wm-training"
SHARED = {"purpose", "on_unavailable", "recording", "distributed", "download_dir"}
AFTER = SHARED | {"config", "serving", "enable_thinking", "ENV"}
TRAIN_DISTRIBUTED = recipe.DISTRIBUTED - {"resume", "attempt_id"}


def current_plan():
    value = os.getenv("WM_TRAIN_BENCHMARKS")
    return json.loads(value) if value else None


def _period(value, variables, *, global_interval=False):
    if isinstance(value, str):
        value = Template(value).safe_substitute(variables)
        if global_interval and value == "after_train":
            return 0  # Legacy interval: after_train.
        if re.fullmatch("[0-9]+", value):
            value = int(value)
    require(
        type(value) is int and (value > 0 or global_interval and value == 0),
        "interval 必须为正整数，全局还支持 0 或 after_train",
    )
    return value


def _schedule(entries, interval, variables):
    require(isinstance(entries, list), "evaluation.tasks 必须为对象列表，如 - task: robotwin")
    if entries and all(isinstance(x, str) and x in TASKS for x in entries):
        entries = [{"task": x.replace("_", "-")} for x in entries]
    tasks, schedules = [], []
    for item in entries:
        require(isinstance(item, dict), "evaluation.tasks 请统一使用对象列表，如 - task: robotwin")
        task = item.copy()
        when = interval
        if "when" in task:
            require("interval" not in task, "同一项 interval 与 when 互斥")
            when = task.pop("when")
            require(when == "after_train", "when 仅支持 after_train")
        if "interval" in task:
            when = _period(task.pop("interval"), variables)
        tasks.append(task)
        schedules.append(when)
    return tasks, schedules


def _metric_names(req, multiple_cv):
    name, protocol = req["benchmark"], req["protocol"]
    spec = registry.protocol(name, protocol)
    scope = [
        req[k]
        for k in ("manifest", "config", "task", "case", "question_type", "question_id", "event")
        if req.get(k)
    ]
    for key, default in (
        ("execution_mode", "native"),
        ("budget_profile", spec.budgets[0]),
        ("tool_profile", "default"),
    ):
        if req.get(key, "default") not in ("default", default):
            scope.append(req[key])

    def label(*parts):
        return "eval_bench_" + re.sub(r"[^a-z0-9]+", "_", "_".join(parts).lower()).strip("_")

    if name == "cv-bench":
        suffix = scope if multiple_cv else []
        return {key: label("cv_bench", key, *suffix) for key in ("2d", "3d", "weighted", "subset_accuracy")}
    metric = "accuracy" if spec.kind == "vqa" else "success_rate"
    if name == "track-b":
        metric = metrics.track_metric(protocol, req.get("config"))
    return {metric: label(name, protocol, *scope, metric)}


def _preflight(data):
    # Family verification happens against the actual base config and again on the exported weights.
    placeholder = {k: v for k, v in data.items() if k != "model_family"}
    return recipe.resolve_recipe_data(placeholder, environ={})


def _inherited_serving(env, variables, active_backend):
    """Translate evaluation.backend_args into standalone serving fields for inline after_train recipes."""
    raw = json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}"))
    if not raw:
        return {}
    tp_flags = {"--tp", "-tp", "--tp-size", "--tensor-parallel-size"}
    tp_by_backend = {}
    mem_by_backend = {}
    cleaned = {}
    max_len = variables.get("max_length")
    for name, tokens in raw.items():
        if not isinstance(tokens, list):
            continue
        out = []
        it = iter(tokens)
        for token in it:
            if "${max_length}" in token:
                require(max_len is not None, "evaluation references ${max_length} but training has no resolved max_length")
                token = token.replace("${max_length}", str(max_len))
            key, eq, value = token.partition("=")
            norm = key.replace("_", "-")
            if norm in tp_flags:
                raw_val = value if eq else next(it, "")
                if "${max_length}" in raw_val:
                    require(max_len is not None, "evaluation references ${max_length} but training has no resolved max_length")
                    raw_val = raw_val.replace("${max_length}", str(max_len))
                require(re.fullmatch(r"[1-9][0-9]*", str(raw_val)), f"{key} 必须为正整数")
                tp_by_backend[name] = int(raw_val)
                continue
            if norm in recipe.MEMORY_FLAGS.values():
                raw_val = value if eq else next(it, "")
                require(norm == recipe.MEMORY_FLAGS.get(name) and raw_val, f"{key} 无效")
                val = float(raw_val)
                require(0 < val <= 1, f"{key} 无效")
                mem_by_backend[name] = val
                continue
            out.append(token)
        if out:
            cleaned[name] = out
    inherited = {}
    if active_backend in tp_by_backend:
        inherited["tp"] = tp_by_backend[active_backend]
    if active_backend in mem_by_backend:
        inherited["mem_fraction"] = mem_by_backend[active_backend]
    if cleaned:
        inherited["backend_args"] = cleaned
    return inherited


def _has_explicit_memory(serving, backend):
    if serving.get("mem_fraction") is not None:
        return True
    bargs = serving.get("backend_args")
    if not isinstance(bargs, dict):
        return False
    target = recipe.MEMORY_FLAGS.get(backend)
    entry = bargs.get(backend)
    if isinstance(entry, dict):
        return any(
            "--" + str(k).removeprefix("--").replace("_", "-") == target for k in entry
        )
    if isinstance(entry, list):
        return any(str(tok).partition("=")[0].replace("_", "-") == target for tok in entry)
    return False


def _after_recipe(options, tasks, defaults, root, variables, env=None):
    options = options.copy()
    recipe._mapping(options.get("distributed", {}), "after_train_options.distributed", TRAIN_DISTRIBUTED)
    external = "config" in options
    if external:
        path = Template(recipe._text(options.pop("config"), "after_train_options.config")).safe_substitute(variables)
        data = recipe._mapping(recipe.load_recipe_data(root / path), "after_train_options.config").copy()
    else:
        data = {**defaults, "tasks": tasks}
        if allocator := inference_allocator(env or {}):
            data["ENV"] = allocator
        opt_serving = recipe._mapping(options.get("serving", {}), "serving") if "serving" in options else {}
        active_backend = opt_serving.get("backend") or defaults["serving"]["backend"]
        inherited = _inherited_serving(env or {}, variables, active_backend)
        if inherited:
            merged_serving = dict(defaults["serving"])
            for key, value in inherited.items():
                if key == "mem_fraction" and _has_explicit_memory(opt_serving, active_backend):
                    continue
                merged_serving.setdefault(key, value)
            data["serving"] = merged_serving
    for key in ("ENV", "recording", "distributed", "serving"):
        if key in options:
            data[key] = {**recipe._mapping(data.get(key, {}), key), **recipe._mapping(options.pop(key), key)}
    if "enable_thinking" in options:
        serving = recipe._mapping(data.get("serving", {}), "serving")
        data["serving"] = dict(serving, enable_thinking=options.pop("enable_thinking"))
    data.update(options)
    # The parent will bind the real weights, output and run key after Swift exits.
    data.pop("name", None)
    data.pop("iter", None)
    data.update(layout="legacy", model="checkpoint", model_name=MODEL, run_key="preflight")
    resolved = _preflight(data)
    require(
        resolved.environment["SERVE_MODE"] != "none",
        "after_train 必须启动本次最终权重，不能使用外部 base_url 或 serve_mode: none",
    )
    if not external:
        serving = dict(recipe._mapping(data.get("serving", {}), "serving"))
        active_backend = serving.get("backend", "sglang")
        min_free = recipe._mapping(data.get("distributed", {}), "distributed").get("min_free_gpu_mb") or 0
        simulation = any(
            registry.protocol(req["benchmark"], req["protocol"]).kind == "simulation"
            for req, _ in resolved.items
        )
        if not _has_explicit_memory(serving, active_backend) and (min_free > 0 or simulation):
            serving["mem_fraction"] = 0.60 if simulation else 0.75
            data["serving"] = serving
            resolved = _preflight(data)
    if "download_dir" in data:
        data["download_dir"] = resolved.environment["WM_DOWNLOAD_DIR"]
    data["tasks"] = [recipe.task_entry(*item) for item in resolved.items]
    return data


def build_plan(evaluation, env, variables, root, *, recipe_env_keys=()):
    """Strip only training schedule keys, then let the standalone parser own the requests."""
    if "data_dir" in evaluation:
        recipe._text(evaluation["data_dir"], "evaluation.data_dir")
    if "backend" in evaluation:
        require(evaluation["backend"] in ("sglang", "vllm"), "evaluation.backend 无效")
    timeout = evaluation.get("round_timeout", 7200)
    require(type(timeout) is int and timeout > 0, "round_timeout 必须为正整数秒")
    before = env.get("EVALUATION_BEFORE_TRAIN", "false").lower() == "true"
    after = env.get("EVALUATION_AFTER_TRAIN", "true").lower() == "true"
    interval = _period(env.get("EVALUATION_INTERVAL", "0"), variables, global_interval=True)
    tasks, schedules = _schedule(evaluation.get("tasks", []), interval, variables)
    defaults = {key: evaluation[key] for key in SHARED if key in evaluation}
    defaults["layout"] = "legacy"
    recipe._mapping(defaults.get("distributed", {}), "distributed", TRAIN_DISTRIBUTED)
    defaults["serving"] = {
        "backend": env.get("EVAL_BACKEND", "sglang"),
        "enable_thinking": evaluation.get("enable_thinking"),
    }
    plan = {
        "before_train": before,
        "round_timeout": timeout,
        "periodic": [],
        "recipe": defaults,
        "after_train_enabled": after,
        "after_train": None,
        "final_recipe": None,
        "recipe_env_keys": sorted(set(recipe_env_keys)),
    }
    options = recipe._mapping(evaluation.get("after_train_options", {}), "after_train_options", AFTER)
    require(tasks or "config" in options, "请指定 evaluation.tasks 或 after_train_options.config")
    if after:
        # A separate recipe replaces the final suite. Explicit post-only tasks cannot be combined with it.
        if "config" in options:
            require("after_train" not in schedules, "after_train_options.config 与内联训后任务互斥")
            plan["external_final"] = True
        plan["after_train"] = _after_recipe(
            options, [] if "config" in options else tasks, defaults, root, variables, env=env
        )
    if not tasks:
        return plan
    indices = []
    data = dict(defaults, model="checkpoint", model_name=MODEL, tasks=tasks)
    resolved = recipe.resolve_recipe_data(data, environ={}, indices=indices)
    if "download_dir" in defaults:
        defaults["download_dir"] = resolved.environment["WM_DOWNLOAD_DIR"]
    for position, ((request, policy), index) in enumerate(zip(resolved.items, indices, strict=True)):
        when = schedules[index]
        if when != "after_train" and (when or before):
            # Keep the expanded position: collections and multiple protocols can share a name.
            plan["periodic"].append({"request": request, "policy": policy, "interval": when, "index": position})
    periodic = plan["periodic"]
    if not after and any(t["interval"] for t in periodic):
        # A disabled external suite must not replace an inline interval hit.
        inline = {key: value for key, value in options.items() if key != "config"}
        plan["final_recipe"] = _after_recipe(inline, tasks, defaults, root, variables, env=env)
    multiple_cv = sum(x["request"]["benchmark"] == "cv-bench" for x in periodic) > 1
    names = set()
    for task in periodic:
        task["metrics"] = _metric_names(task["request"], multiple_cv)
        for name in task["metrics"].values():
            require(name not in names, f"SwanLab 指标名重复：{name}")
            names.add(name)
    return plan


def due_tasks(plan, step, last, *, baseline=False):
    if baseline:
        return plan["periodic"] if plan["before_train"] else []
    # The last weights are evaluated by the parent after Swift releases the GPUs.
    if step <= 0 or (last and last > 0 and step >= last):
        return []
    return [t for t in plan["periodic"] if t["interval"] and step % t["interval"] == 0]


def final_recipe(plan):
    return plan["after_train"] or plan.get("final_recipe")


def _final_indices(plan, step, scored_step=None, scored_indices=None):
    data = final_recipe(plan)
    if not data or step <= 0:
        return []
    if plan.get("external_final"):
        return range(len(data["tasks"]))
    due = {t["index"] for t in due_tasks(plan, step, None)}
    after = plan.get("after_train_enabled", plan["after_train"] is not None)
    selected = set(range(len(data["tasks"]))) if after else due
    if scored_step == step:
        selected = selected - (due if scored_indices is None else scored_indices)
    return sorted(selected)


def final_tasks(plan, step, *, scored_step=None, scored_indices=None):
    """Select standalone entries once, in recipe order, including an actual early stop."""
    positions = _final_indices(plan, step, scored_step, scored_indices)
    return [final_recipe(plan)["tasks"][index] for index in positions]


class BenchmarkSchedule:
    """Shared save/stop decisions for Swift's two callback APIs."""

    def __init__(self, plan):
        self.plan = plan
        self.scored_step = self.handoff_step = None
        self.scored_indices = None

    def record_scores(self, step, tasks, scores):
        # A partially failed periodic round only satisfies its successful items.
        self.scored_step = step
        self.scored_indices = {t["index"] for t in tasks if any(name in scores for name in t["metrics"].values())}

    def pending(self, step, last, stopping=False):
        """Return (tasks, final). An empty final selection still requires a skip handoff."""
        if self.handoff_step == step:
            return None, False
        if stopping or (last and last > 0 and step >= last):
            if not final_recipe(self.plan):
                return None, False
            tasks = final_tasks(self.plan, step, scored_step=self.scored_step, scored_indices=self.scored_indices)
            return tasks or None, True
        if self.scored_step == step:
            return None, False
        return due_tasks(self.plan, step, last) or None, False

    def handoff(self, version, step, model, checkpoint, group, tasks):
        write_handoff(self.plan, version, step, model, checkpoint, group, tasks=tasks or [])
        self.handoff_step = step


def planned_steps(plan, max_steps):
    """Return per-task and global step unions for a known training horizon."""
    require(type(max_steps) is int and max_steps > 0, "max_steps 必须为正整数")
    external = plan.get("external_final")
    data = final_recipe(plan)
    entries = [] if external or not data else data["tasks"]
    rows = {i: dict(entry, steps=[]) for i, entry in enumerate(entries)}
    for task in plan["periodic"]:
        index = task["index"]
        if index not in rows:
            rows[index] = recipe.task_entry(task["request"], task["policy"])
        steps = [0] if plan["before_train"] else []
        if interval := task["interval"]:
            steps.extend(range(interval, max_steps, interval))
        rows[index]["steps"] = steps
    tasks = list(rows.values())
    if external:
        tasks.extend(dict(entry, steps=[max_steps]) for entry in data["tasks"])
    else:
        for index in _final_indices(plan, max_steps):
            rows[index]["steps"].append(max_steps)
    return {"tasks": tasks, "steps": sorted({step for task in tasks for step in task["steps"]})}


def legacy_due(step, last, interval):
    """The original string-list VQA callback scores the final weights in place."""
    after = step == last and os.getenv("EVALUATION_AFTER_TRAIN", "true").lower() == "true"
    return step > 0 and (after or (interval > 0 and step % interval == 0))


def check_server_flags(env):
    # All backends are recorded by the launcher, including those not selected for this run.
    managed = recipe.OWNED_FLAGS - {"--tp", "-tp", "--tp-size", "--tensor-parallel-size"}
    for flags in json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}")).values():
        for token in flags:
            key = token.partition("=")[0].replace("_", "-")
            require(key not in managed, f"评测服务管理的参数不能重复设置：{key}")


def _has_simulation(tasks):
    return any(
        registry.protocol(t["request"]["benchmark"], t["request"]["protocol"]).kind == "simulation"
        for t in tasks
    )


def should_reuse_service(plan, env=None):
    """Start fresh simulation pools so a restart always reloads this round's checkpoint."""
    if (env or os.environ).get("WM_EVAL_REUSE_SERVICE", "").lower() != "force" and _has_simulation(plan["periodic"]):
        return False
    return any(t["interval"] for t in plan["periodic"])


def _configure_service(plan, env):
    """Size the node-local service only if Swift itself has work to run."""
    env.setdefault("WM_BENCHMARK_PYTHON", sys.executable)
    backend = env.get("EVAL_BACKEND", "sglang")
    options = json.loads(env.get("WM_EVAL_BACKEND_ARGS", "{}"))
    flags = list(options.get(backend, []))
    simulation = _has_simulation(plan["periodic"])
    has_memory = False
    tokens = iter(flags)
    for token in tokens:
        key, eq, value = token.partition("=")
        key = key.replace("_", "-")
        if key in recipe.MEMORY_FLAGS.values():
            has_memory = True
            value = value if eq else next(tokens, "")
            require(key == recipe.MEMORY_FLAGS[backend] and 0 < float(value) <= 1, f"{key} 无效")
            if simulation and float(value) > 0.65:
                print(f"[wm-eval] 仿真需要显存，建议 {key} 调至 <= 0.60 或改用 when: after_train")
    if not has_memory and backend in recipe.MEMORY_FLAGS:
        # Leave headroom for paused training CUDA/NCCL state, min_free_gpu_mb, and simulation workers.
        flags.extend([recipe.MEMORY_FLAGS[backend], "0.60" if simulation else "0.75"])
        options[backend] = flags
        env["WM_EVAL_BACKEND_ARGS"] = json.dumps(options)
    # The global interval can be zero while individual tasks still recur.
    effective = dict(env, EVALUATION_INTERVAL="1" if should_reuse_service(plan, env) else "0")
    configure_eval_parallelism(effective)
    env["WM_EVAL_BACKEND_ARGS"] = effective["WM_EVAL_BACKEND_ARGS"]


def configure(plan, env, *, max_steps=None):
    """Check the final allocation and print the schedule in both dry and live launches."""
    if plan["periodic"]:
        _configure_service(plan, env)
        if "save_logs" in plan["recipe"].get("recording", {}):
            env.setdefault("WM_BENCHMARK_SAVE_LOGS", str(plan["recipe"]["recording"]["save_logs"]).lower())
    for task in plan["periodic"]:
        when = "before_train " if plan["before_train"] else ""
        if task["interval"]:
            when += f"interval={task['interval']}"
        print(f"[wm-eval] {recipe.task_summary(task['request'])} {when}".rstrip())
    if data := final_recipe(plan):
        post = _preflight(data)
        serving = post.environment
        mask = serving["GPU"] if serving["GPU"] != "auto" else env.get("CUDA_VISIBLE_DEVICES")
        count = len(mask.split(",")) if mask else int(env.get("NPROC_PER_NODE", "1"))
        tp = int(serving["TP"])
        require(tp <= count, "after_train.serving.tp 超过所选显卡数")
        if serving["SERVE_MODE"] == "tp_pool":
            require(count % tp == 0, "after_train 的 tp_pool 要求显卡数能被 tp 整除")
        else:
            flags = ["--tensor-parallel-size", serving["TP"], *post.server_args]
            replica_count(serving["BACKEND"], flags, count)
        if plan["after_train"]:
            for req, _ in post.items:
                print(f"[wm-eval] {recipe.task_summary(req)} when=after_train")
    if max_steps is None:
        max_steps = env.get("MAX_STEPS") or env.get("TRAIN_ITERS")
    if re.fullmatch("[1-9][0-9]*", str(max_steps)):
        schedule = planned_steps(plan, int(max_steps))
        for task in schedule["tasks"]:
            print(f"[wm-eval] {task['task']}/{task['protocol']} steps={task['steps']}")
        print(f"[wm-eval] steps={schedule['steps']}")


def _clean_env(env, data, *, recipe_env_keys=()):
    # A Swift RESUME path, model override or torchrun rendezvous must never reach the recipe.
    drop = {
        "RANK",
        "WORLD_SIZE",
        "LOCAL_RANK",
        "LOCAL_WORLD_SIZE",
        "GROUP_RANK",
        "ROLE_RANK",
        "ROLE_WORLD_SIZE",
        "MASTER_ADDR",
        "MASTER_PORT",
        "WM_VENV",
        "VIRTUAL_ENV",
        "PYTHONPATH",
        "SWIFT_DIR",
        "SWIFT_CONFIG_FILE",
        "TRAIN_CONFIG",
        "TRAIN_BACKEND",
        "TRAIN_PRECISION",
        "WM_FSDP2_EP_SIZE",
        "WM_TRAIN_BENCHMARKS",
        "WM_AFTER_TRAIN_HANDOFF",
        "WM_DATASET_SPECS",
        "WM_VQA_TASKS",
        "WM_VQA_CONCURRENCY",
        "EVALUATION_BEFORE_TRAIN",
        "EVALUATION_AFTER_TRAIN",
        "VAL_BEFORE_TRAIN",
        "VAL_AFTER_TRAIN",
        "EVAL_BACKEND",
        "EVALUATION_INTERVAL",
        "EVALUATION_ENABLED",
        "EVAL_CONFIG",
        "MODEL_DIR",
        "RUN_ID",
        "COLLECTION",
        "GPU",
        "OPENAI_BASE_URL",
        "OPENAI_API_KEY",
        "SWANLAB_API_KEY",
        "HF_DATASETS_CACHE",
        "TORCHDYNAMO_DISABLE",
        "work_dir",
        "run_shell_script",
        "WM_BENCHMARK_MODELS",
        "WM_BENCHMARK_BASE_URL",
        "WM_BENCHMARK_ENABLE_THINKING",
        "WM_BENCHMARK_CHECKPOINT_IDENTITY",
        "WM_BENCHMARK_SUPERVISOR_GROUP",
        "WM_BENCHMARK_PYTHON",
        "WM_VQA_API_KEY",
    } | {k.upper() for k in recipe.TOP | recipe.SERVING | recipe.DISTRIBUTED}
    if "download_dir" in data:
        drop.update(
            {
                "WM_DOWNLOAD_DIR",
                "WM_AG_DATA",
                "DATA_DIR",
                "WM_RUNTIME",
                "RUNTIME_DIR",
                "WM_TRACK_B_BUNDLE",
                "WM_BENCHMARK_ERQA_DIR",
            }
        )
    if recipe_env_keys and isinstance(data.get("ENV"), dict):
        # Let after_train_options.ENV override training-YAML ENV without masking explicit outer env.
        drop.update(set(recipe_env_keys) & set(data["ENV"]))
    prefixes = ("TORCHELASTIC_", "WM_BENCHMARK_SAVE_", "WM_SWIFT_", "WM_EVAL_")
    clean = {k: v for k, v in env.items() if k not in drop and not k.startswith(prefixes)}
    clean.update(inference_allocator(clean))
    clean.update(NNODES=env.get("NNODES", "1"), NODE_RANK=env.get("NODE_RANK", "0"))
    bypass = clean.get("no_proxy") or clean.get("NO_PROXY") or ""
    clean["no_proxy"] = clean["NO_PROXY"] = f"127.0.0.1,localhost,{bypass}".rstrip(",")
    return clean


@contextmanager
def _startup_timeout(deadline):
    # Bound cold start and resident reload independently of the backend's HTTP timeouts.
    def expire(*_):
        raise TimeoutError("inference startup")

    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("inference startup")
    if threading.current_thread() is not threading.main_thread() or not hasattr(signal, "setitimer"):
        yield
        return
    previous = signal.signal(signal.SIGALRM, expire)
    timer = signal.setitimer(signal.ITIMER_REAL, remaining)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, *timer)
        signal.signal(signal.SIGALRM, previous)


def _supervise(command, env, timeout):
    from wmllm.eval.benchmarks.execution import stop

    if timeout <= 0:
        raise TimeoutError
    process = subprocess.Popen(command, cwd=env["CODE_DIR"], env=env, start_new_session=True)
    try:
        status = process.wait(timeout=timeout)
        if status:
            raise subprocess.CalledProcessError(status, command)
    except BaseException:
        stop(process)
        raise


def _normalize_gpus(gpu):
    devices = [token.strip() for token in str(gpu).split(",")]
    require(
        devices
        and all(
            re.fullmatch(r"(0|[1-9][0-9]*|GPU-[A-Za-z0-9-]+|MIG-[A-Za-z0-9_-]+)", token)
            for token in devices
        )
        and len(set(devices)) == len(devices),
        f"无效的评测显卡列表：{gpu}",
    )
    return ",".join(devices), len(devices)


def _run_node(plan, tasks, endpoint, gpu, version, run_key, identity, deadline, *, model_dir=None):
    normalized_gpu, gpu_count = _normalize_gpus(gpu)
    data = dict(plan["recipe"], layout="legacy", tasks=[recipe.task_entry(t["request"], t["policy"]) for t in tasks])
    data["distributed"] = {**recipe._mapping(data.get("distributed", {}), "distributed"), "resume": True}
    # Use the active checkpoint for template selection, never the parent training override.
    if model_dir and any(t.get("model_protocol", "native") != "native" for t in data["tasks"]):
        data["model"] = str(Path(model_dir).absolute())
    env = _clean_env(os.environ, data, recipe_env_keys=plan.get("recipe_env_keys", ()))
    python = os.getenv("WM_BENCHMARK_PYTHON") or sys.executable
    env.update(
        WM_EVAL_OUTPUT=str(version),
        RUN_KEY=run_key,
        SERVE_MODE="none",
        BASE_URL=endpoint.url,
        MODEL=MODEL,
        OPENAI_API_KEY=endpoint.api_key,
        WM_BENCHMARK_PYTHON=python,
        WM_BENCHMARK_CHECKPOINT_IDENTITY=identity,
        WM_BENCHMARK_SUPERVISOR_GROUP="1",
        GPU=normalized_gpu,
    )
    if "workers_per_node" not in data["distributed"]:
        # Match run_eval.sh: scale node workers to visible GPUs unless explicitly capped in YAML.
        env["WORKERS_PER_NODE"] = str(gpu_count)
    command = [python, "-m", "wmllm.eval", "benchmark", "recipe", "--continue-on-error"]
    if isinstance(endpoint, PoolEndpoints):
        env["GPU"] = ",".join(endpoint.client_gpus)
        command.extend([
            "--gpus", env["GPU"], "--endpoints", ",".join(endpoint.endpoints),
            "--gpu-endpoints", json.dumps(endpoint.gpu_endpoints),
        ])
    with TemporaryDirectory(prefix="wm-eval-") as tmp:
        path = Path(tmp) / "recipe.yaml"
        path.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf8")
        _supervise([*command, str(path)], env, deadline - time.monotonic())


def _summary_path(version, key):
    return Path(version) / "benchmarks" / "recipes" / safe_name(key) / "summary.json"


def _publish(version, step, key, phase):
    folder = Path(version) / "benchmarks" / f"step-{step}"
    folder.mkdir(parents=True, exist_ok=True)
    target = Path("..") / "recipes" / safe_name(key)
    # Only rename a link, never a directory on the shared mount.
    tmp = folder / f".{phase}-{uuid.uuid4().hex}"
    try:
        tmp.symlink_to(target, target_is_directory=True)
        tmp.replace(folder / phase)
    finally:
        tmp.unlink(missing_ok=True)


def _scores(tasks, version, step, key):
    report = results.read(_summary_path(version, key))
    require(report["run_key"] == key, "评测结果与本轮不匹配")
    _publish(version, step, key, "periodic")
    scores = {}
    for task, row in zip(tasks, report["items"]):
        summary = row.get("summary") or {}
        if row["status"] != "completed" or summary.get("score") is None:
            continue
        values = {summary["metric"]: summary["score"]}
        cv = task["request"]["benchmark"] == "cv-bench"
        if cv:
            values.update(summary.get("breakdown") or {})
        for metric, value in values.items():
            if cv:
                metric = metric.removeprefix("cv_bench_")
                if metric == "subset_accuracy" and task["request"].get("question_type") == "3D":
                    metric = "3d"
            if metric in task["metrics"] and type(value) in (int, float) and math.isfinite(value):
                scores[task["metrics"][metric]] = value
    return scores


def _all(action, group, phase):
    if group is None:
        return [action()]
    from wmllm.trainer.train_eval_switch import _on_all_ranks

    return _on_all_ranks(action, group, phase)


def _run_key(plan, step, phase, group):
    from wmllm.trainer.train_eval_switch import on_rank_zero

    if "launch_id" not in plan:
        plan["launch_id"] = on_rank_zero(lambda: uuid.uuid4().hex, group, "launch id")
    return f"{plan['launch_id']}-step-{step}-{phase}"


def evaluate(
    plan, tasks, *, step, model_dir, version_dir, source_checkpoint, group, training_pause, max_length, service
):
    """Keep endpoints and credentials local. Only operational failures are recoverable."""
    from wmllm.trainer.train_eval_switch import _across_ranks, on_rank_zero

    key = _run_key(plan, step, "periodic", group)
    version = Path(version_dir).absolute()
    leader = int(os.getenv("LOCAL_RANK", "0")) == 0
    node = os.getenv("NODE_RANK", "0")
    services = ExitStack()
    endpoint = None
    errors = []
    deadline = time.monotonic() + plan["round_timeout"]

    def start():
        nonlocal endpoint, gpu
        if node == "0":
            print(f"[wm-eval] step={step} 准备推理服务，等待各节点就绪，共 {len(tasks)} 项评测", flush=True)
        gpu, _ = _normalize_gpus(raw_gpu)
        if service is not None:
            serve = service.active
        else:
            serve = node_tp_pool if _has_simulation(tasks) else node_replica
        out = version / "benchmarks" / f"step-{step}" / f"node-{node}"
        with _startup_timeout(deadline):
            replica = serve(model_dir, out, gpu, max_length=max_length, loopback=True, model_name=MODEL)
            active = services.enter_context(replica)
            endpoint = active if isinstance(active, PoolEndpoints) else Endpoint(*active)
        require(endpoint.model == MODEL, "推理服务返回的模型名不匹配")

    def run():
        if node == "0":
            print(f"[wm-eval] step={step} 各节点推理服务已就绪，开始评测", flush=True)
        identity = f"{Path(source_checkpoint).resolve()}#step-{step}"
        _run_node(plan, tasks, endpoint, gpu, version, key, identity, deadline, model_dir=model_dir)

    def sync(action, phase):
        def local():
            if leader:
                try:
                    action()
                except Exception as exc:  # noqa: BLE001 - isolate local services, never collectives
                    # Do not serialize exception text, URLs, credentials or the endpoint.
                    detail = type(exc).__name__
                    if isinstance(exc, subprocess.CalledProcessError):
                        detail += f" exit={exc.returncode}"
                    return f"node={node} {phase}: {detail}"

        errors.extend(error for error in _all(local, group, phase) if error)

    def publish():
        scores = {}
        if ready:
            try:
                scores = _scores(tasks, version, step, key)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                errors.append(f"summary: {type(exc).__name__}")
        if errors:
            print(f"[wm-eval] step={step} 评测未完成，尝试继续训练 ({', '.join(errors)})", flush=True)
        return scores

    local_size = int(os.getenv("LOCAL_WORLD_SIZE") or os.getenv("NPROC_PER_NODE", "1"))
    devices = os.getenv("CUDA_VISIBLE_DEVICES")
    raw_gpu = ",".join(
        [token.strip() for token in devices.split(",")][:local_size]
        if devices
        else map(str, range(local_size))
    )
    gpu = raw_gpu
    pause = training_pause if group is None else _across_ranks(training_pause, group, "offload", "restore")
    with pause:
        try:
            sync(start, "start inference")
            ready = not errors
            if ready:
                sync(run, "benchmark")
        finally:
            sync(services.close, "stop inference")
    return on_rank_zero(publish, group, "publish scores")


def write_handoff(plan, version_dir, final_step, model_dir, source_checkpoint, group, *, tasks=None):
    from wmllm.trainer.train_eval_switch import on_rank_zero

    if tasks is None:
        tasks = final_tasks(plan, final_step)
    payload = {"skip": True, "final_step": final_step}

    def check_weights():
        require(
            (model_dir / "config.json").is_file() and has_model_weights(model_dir),
            f"最终 HF 权重不完整：{model_dir}",
        )

    if tasks:
        model_dir = Path(model_dir).absolute()
        on_rank_zero(check_weights, group, "check final weights")
        payload = {
            "version_dir": str(Path(version_dir).absolute()),
            "final_step": final_step,
            "model_dir": str(model_dir),
            "source_checkpoint": str(Path(source_checkpoint).absolute()),
            "run_key": _run_key(plan, final_step, "after_train", group),
            "tasks": tasks,
        }

    def write():
        if int(os.getenv("LOCAL_RANK", "0")) == 0:
            path = Path(os.environ["WM_AFTER_TRAIN_HANDOFF"])
            path.parent.mkdir(parents=True, exist_ok=True)
            results.atomic(path, payload)

    _all(write, group, "write final weights handoff")


def run_after_train(env, console):
    """Called by the parent only after a successful Swift exit."""
    final = results.read(Path(env["WM_AFTER_TRAIN_HANDOFF"]))
    if final.get("skip") is True:
        return 0
    root = Path(env["CODE_DIR"])
    version, step, key = Path(final["version_dir"]), final["final_step"], final["run_key"]
    summary = _summary_path(version, key)
    report = results.read(summary) if summary.is_file() else {}
    if report.get("run_key") == key and report.get("status") == "completed":
        print(f"[wm-eval] {key} 已完成，跳过重复评测")
    else:
        plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
        data = final_recipe(plan)
        data.update(
            tasks=final.get("tasks", data["tasks"]),
            layout="legacy", model=final["model_dir"], model_name=f"wm-final-{key}",
            run_key=key, output_dir=str(version),
        )
        clean = _clean_env(env, data, recipe_env_keys=plan.get("recipe_env_keys", ()))
        clean["WM_BENCHMARK_PYTHON"] = sys.executable
        if int(clean["NNODES"]) > 1 and not clean.get("VC_WORKER_HOSTS"):
            # The standalone launcher also accepts a host list instead of MASTER_ADDR.
            clean["MASTER_ADDR"] = env["MASTER_ADDR"]
        path = summary.parent / f"after_train-node-{clean['NODE_RANK']}.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        results.atomic_text(path, yaml.safe_dump(data, allow_unicode=True, sort_keys=False))
        command = ["bash", str(root / "scripts/eval/run_eval.sh"), f"--EVAL_CONFIG={path}"]
        try:
            status = console.run(command, root, clean)
        except OSError as exc:
            print(f"[wm-eval] 无法启动评测脚本：{exc}")
            status = 1
        if status:
            print(
                f"[wm-eval] 训练已成功，最终权重 {final['model_dir']}。训后评测失败 ({status})，"
                f"可续跑 bash scripts/eval/run_eval.sh --EVAL_CONFIG={path}"
            )
            return status
    if int(env.get("NODE_RANK", "0")) == 0:
        _publish(version, step, key, "after_train")
    return 0
