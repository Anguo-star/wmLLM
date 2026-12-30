"""Configure SFT training tasks and hand them off to ms-swift / Megatron-SWIFT."""

import argparse
import hashlib
import json
import math
import os
import re
import shlex
import signal
import subprocess
import sys
import traceback
from collections import deque
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile, mkdtemp
from time import gmtime, strftime

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.dataset import (
    create_dataset_source,
    parse_datasets_config,
    serialize_dataset_specs,
)
from wmllm.eval.serving import normalize_backend_args, recipe_value
from wmllm.trainer.checkpoints import resolve_checkpoint, swanlab_run_id
from wmllm.trainer.intervals import SWIFT_INTERVALS, translate_intervals
from wmllm.trainer.node_monitor import monitor_node
from wmllm.trainer.parallel import (
    PARALLEL_HELP,
    PARALLEL_OPTIONS,
    configure_parallelism,
)

# Override names in Swift SFT and Megatron-SWIFT, in that order.
OVERRIDES = {
    **{name.upper(): (flag, flag) for name, flag in SWIFT_INTERVALS.items()},
    "SAVE_TOTAL_LIMIT": ("save_total_limit", "save_total_limit"),
    "SAVE_STRATEGY": ("save_strategy", None),
    "EVAL_STRATEGY": ("eval_strategy", None),
    "LEARNING_RATE": ("learning_rate", "lr"),
    "OPTIMIZER": ("optim", "optimizer"),
    "LR_SCHEDULER_TYPE": ("lr_scheduler_type", "lr_decay_style"),
    "WEIGHT_DECAY": ("weight_decay", "weight_decay"),
    "WARMUP_RATIO": ("warmup_ratio", "lr_warmup_fraction"),
    "WARMUP_STEPS": ("warmup_steps", "lr_warmup_iters"),
    "ADAM_BETA1": ("adam_beta1", "adam_beta1"),
    "ADAM_BETA2": ("adam_beta2", "adam_beta2"),
    "ADAM_EPSILON": ("adam_epsilon", "adam_eps"),
    "MAX_GRAD_NORM": ("max_grad_norm", "clip_grad"),
    "MAX_STEPS": ("max_steps", "train_iters"),
    "NUM_TRAIN_EPOCHS": ("num_train_epochs", "num_train_epochs"),
    "MAX_LENGTH": ("max_length", "max_length"),
    "PER_DEVICE_TRAIN_BATCH_SIZE": ("per_device_train_batch_size", "micro_batch_size"),
    "PER_DEVICE_EVAL_BATCH_SIZE": ("per_device_eval_batch_size", None),
    "GRADIENT_ACCUMULATION_STEPS": ("gradient_accumulation_steps", None),
    "GLOBAL_BATCH_SIZE": ("global_batch_size", "global_batch_size"),
    "MAX_GLOBAL_BATCH_SIZE": ("max_global_batch_size", None),
    "GRADIENT_CHECKPOINTING": ("gradient_checkpointing", None),
    "TUNER_TYPE": ("tuner_type", "tuner_type"),
    "LORA_RANK": ("lora_rank", "lora_rank"),
    "LORA_ALPHA": ("lora_alpha", "lora_alpha"),
    "DATALOADER_NUM_WORKERS": ("dataloader_num_workers", "dataloader_num_workers"),
    "DATASET_NUM_PROC": ("dataset_num_proc", "dataset_num_proc"),
    "STREAMING": ("streaming", "streaming"),
    "SEED": ("seed", "seed"),
    "LOG_BACKEND": ("report_to", "report_to"),
    "INTERLEAVE_PROB": ("interleave_prob", "interleave_prob"),
    "STOPPING_STRATEGY": ("stopping_strategy", "stopping_strategy"),
    "SWANLAB_PROJECT": ("swanlab_project", "swanlab_project"),
    "SWANLAB_EXP_NAME": ("swanlab_exp_name", "swanlab_exp_name"),
    "DEEPSPEED": ("deepspeed", None),
    "LOSS_TYPE": ("loss_type", None),
}
PARALLEL_SETTINGS = set(PARALLEL_OPTIONS.values())
EVALUATION_FIELDS = {
    "enabled": "EVALUATION_ENABLED",
    "before_train": "EVALUATION_BEFORE_TRAIN",
    "after_train": "EVALUATION_AFTER_TRAIN",
    "interval": "EVALUATION_INTERVAL",
    "concurrency": "WM_VQA_CONCURRENCY",
    "backend": "EVAL_BACKEND",
    "reuse_service": "WM_EVAL_REUSE_SERVICE",
    "data_dir": "WM_VQA_DATA_DIR",
}
EVALUATION_OPTIONS = {f"evaluation_{key}": value for key, value in EVALUATION_FIELDS.items()}
CLOUD_OPTIONS = EVALUATION_OPTIONS | {
    "global_batch_size": "GLOBAL_BATCH_SIZE",
    "max_global_batch_size": "MAX_GLOBAL_BATCH_SIZE",
}
EVALUATION_ALIASES = {
    "BENCHMARK_ENABLED": "EVALUATION_ENABLED",
    "BENCHMARK_INTERVAL": "EVALUATION_INTERVAL",
    "VAL_BEFORE_TRAIN": "EVALUATION_BEFORE_TRAIN",
    "VAL_AFTER_TRAIN": "EVALUATION_AFTER_TRAIN",
}
SETTINGS = OVERRIDES.keys() | PARALLEL_SETTINGS | set(EVALUATION_FIELDS.values()) | {
    "CODE_DIR",
    "DATA_DIR",
    "MODELS_DIR",
    "RUNTIME_DIR",
    "WM_RUNTIME",
    "MODEL_DIR",
    "SAVE_DIR",
    "RESUME",
    "DATASET_PATH",
    "prepared_data_dir",
    "rebuild_dataset",
    "DATASET_SAMPLES",
    "TRAIN_CONFIG",
    "TRAIN_BACKEND",
    "TRAIN_PRECISION",
    "FP8_FORMAT",
    "FP8_RECIPE",
    "NUM_LOSS_WEIGHT",
    "SWIFT_DIR",
    "WM_SWIFT_OVERLAY",
    "HF_DATASETS_CACHE",
    "IMAGE_MAX_TOKEN_NUM",
    "OMP_NUM_THREADS",
    "TORCHDYNAMO_DISABLE",
    "SWANLAB_MODE",
    "SWANLAB_RUN_ID",
    "SWANLAB_RESUME",
}
BACKENDS = {
    "swift": ("swift.cli.main", "swift_sft.yaml"),
    "megatron": ("swift.cli._megatron.main", "megatron_sft.yaml"),
}
NATIVE_INPUTS = {
    "model": "MODEL_DIR",
    "output_dir": "SAVE_DIR",
    "resume": "RESUME",
    "tuner_type": "TUNER_TYPE",
}
CSV_SETTINGS = {"LOG_BACKEND", "INTERLEAVE_PROB"}


def fail(message, code=1):
    print(message, file=sys.stderr)
    raise SystemExit(code)


def _is_dataset_override_key(name: str) -> bool:
    return name in {"DATASET_PATH", "DATASET_SAMPLES"} or name.startswith(
        ("DATASET_PATH.", "DATASET_SAMPLES.")
    )


def _normalize_cloud_options(settings):
    """Cloud launchers provide lowercase YAML paths. Empty variables keep the recipe value."""
    for key, name in (CLOUD_OPTIONS | EVALUATION_ALIASES).items():
        value = settings.pop(key, "")
        if value == "":
            continue
        if name in settings and settings[name] != "":
            fail(f"Configure only one of {key} and {name}", 2)
        settings[name] = value


def read_options(argv, env, *, show_help=True):
    if any(arg.split("=", 1)[0] in {"--SWANLAB_API_KEY", "--swanlab_api_key"} for arg in argv):
        fail(
            "Pass --SWANLAB_API_KEY to scripts/train/run_sft.sh before --, or set the environment variable.",
            2,
        )
    _normalize_cloud_options(env)
    dry_run = False
    swift_args = []
    native_only = False
    native_intervals = {}
    parallel_options = {}
    evaluation_options = {}
    remaining = deque(argv)
    while remaining:
        argument = remaining.popleft()
        if argument == "--" and not native_only:
            native_only = True
            continue
        if argument in {"--help", "-h"} and not native_only:
            if not show_help:
                continue
            print(
                "Usage: bash scripts/train/run_sft.sh [--TRAIN_CONFIG=recipe.yaml] [--dry-run] [--NAME=value]"
            )
            print("Set TRAIN_PRECISION=fp8 to select Megatron-SWIFT.")
            print(
                "Dataset overrides: --DATASET_PATH[.<name|train|val>]=/path "
                "--DATASET_SAMPLES[.<name|train|val>]=N"
            )
            print(f"Training parallelism: {PARALLEL_HELP}")
            print("Evaluation options (evaluation.<key> in YAML):")
            print(*(f"  --{key}" for key in EVALUATION_OPTIONS), sep="\n")
            print("SFT settings (environment or CLI):")
            other = SETTINGS - PARALLEL_SETTINGS - set(EVALUATION_FIELDS.values())
            print(*(f"  {name}" for name in sorted(other)), sep="\n")
            raise SystemExit(0)
        if argument == "--dry-run" and not native_only:
            dry_run = True
            continue
        option, equals, value = argument.partition("=")
        name = option.removeprefix("--")
        key = name.replace("-", "_")
        native_name = NATIVE_INPUTS.get(key)
        if key in PARALLEL_OPTIONS and (option.startswith("--") or name in PARALLEL_SETTINGS):
            native_name = PARALLEL_OPTIONS[key]
            if previous := parallel_options.get(native_name):
                fail(f"Conflicting parallel options {previous} and {option}. Specify {native_name} only once.", 2)
            parallel_options[native_name] = option
            # Legacy Megatron accepts --sequence_parallel without an explicit value.
            next_key = remaining[0].partition("=")[0] if remaining else ""
            if key == "sequence_parallel" and not equals and (
                not remaining or next_key.startswith("--") or next_key in SETTINGS
            ):
                equals, value = "=", "true"
        elif option.startswith("--") and (key == "parallel" or key.startswith("parallel.")):
            fail(f"Unknown parallel option {option}. Use --parallel.<dimension>=<value>.", 2)
        if option.startswith("--") and key in SWIFT_INTERVALS.values():
            if not equals and (not remaining or remaining[0].startswith("--")):
                fail(f"Missing value for {option}", 2)
            swift_args.append(argument)
            if not equals:
                value = remaining.popleft()
                swift_args.append(value)
            native_intervals[next(name.upper() for name, flag in SWIFT_INTERVALS.items() if flag == key)] = value
            continue
        if key in SWIFT_INTERVALS or key == "eval_backend":
            native_name = key.upper()
        if key == "LOGGING_STEPS":
            native_name = "LOGGING_INTERVAL"
        if option.startswith("--") and native_name:
            name = native_name
        if not native_only:
            options = EVALUATION_OPTIONS if option.startswith("--") else CLOUD_OPTIONS
            name = options.get(key.lower(), EVALUATION_ALIASES.get(key.upper(), name))
            if name in EVALUATION_FIELDS.values():
                if name in evaluation_options:
                    fail(f"Conflicting evaluation options {evaluation_options[name]} and {option}", 2)
                evaluation_options[name] = option
            elif key.lower().startswith("evaluation_"):
                fail(f"Unknown evaluation option {option}", 2)
        is_ds_override = option.startswith("--") and not native_only and _is_dataset_override_key(name)
        if (name not in SETTINGS and not is_ds_override) or (native_only and not native_name):
            swift_args.append(argument)
            continue
        if not equals:
            if not remaining or remaining[0].startswith("--"):
                fail(f"Missing value for {name}", 2)
            value = remaining.popleft()
            if native_name and name in CSV_SETTINGS:
                values = [value]
                while remaining and not remaining[0].startswith("--"):
                    values.append(remaining.popleft())
                value = ",".join(values)
        if is_ds_override and "__" in name:
            prefix, selector = name.split("__", 1)
            name = f"{prefix}.{selector}"
        env[name] = value
    env.update(native_intervals)
    return dry_run, swift_args


def require_file(path, description="file"):
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"Missing or empty {description}: {path}")
    return path.resolve()


def comma_values(value):
    return [item for part in value.split(",") if (item := part.strip())]


def expand(value, env):
    return Template(value).safe_substitute(env)


EVALUATION_EXTENSIONS = {
    "after_train_options", "recording", "distributed", "on_unavailable", "enable_thinking",
    "purpose", "download_dir", "round_timeout",
}


def _unified(evaluation, env):
    tasks = evaluation.get("tasks", [])
    return (bool(EVALUATION_EXTENSIONS.intersection(evaluation))
            or isinstance(evaluation.get("after_train"), dict)
            or not isinstance(tasks, list) or any(not isinstance(x, str) for x in tasks)
            or evaluation.get("interval") == "after_train"
            or env.get("EVALUATION_INTERVAL") == "after_train")


def read_evaluation(recipe, datasets, settings, env=None):
    """Translate the optional evaluation block to launcher settings, keeping Swift's validation data intact."""
    evaluation = recipe.pop("evaluation", {})
    if not isinstance(evaluation, dict):
        fail("evaluation must be a mapping", 2)
    if isinstance(evaluation.get("after_train"), dict):
        if "after_train_options" in evaluation:
            fail("Configure after_train options only once", 2)
        evaluation["after_train_options"] = evaluation.pop("after_train")
    unified = _unified(evaluation, env or {})
    tasks = evaluation.get("tasks", [])
    if not isinstance(tasks, list):
        fail("evaluation.tasks 请使用对象列表，如 - task: robotwin", 2)
    unknown = evaluation.keys() - EVALUATION_FIELDS.keys() - {"tasks", "backend_args"} - EVALUATION_EXTENSIONS
    if unknown or any(not isinstance(k, str) for k in evaluation):
        fail(f"Unknown evaluation settings: {sorted(map(str, unknown))}", 2)
    if any(isinstance(x, str) for x in tasks) and not all(isinstance(x, str) for x in tasks):
        fail("evaluation.tasks 请统一使用对象列表，如 - task: robotwin", 2)
    if _unified(evaluation, {}) and "concurrency" in evaluation:
        fail("新评测请用 evaluation.distributed.workers_per_node 设置并发", 2)
    if evaluation:
        evaluation.setdefault("enabled", True)

    # Older recipes placed the schedule at the top level and tasks under datasets.validation.
    for old, new in (
        ("benchmark_interval", "interval"), ("val_before_train", "before_train"), ("val_after_train", "after_train"),
    ):
        if old in recipe:
            if new in evaluation:
                fail(f"Configure only one of {old} and evaluation.{new}", 2)
            evaluation[new] = recipe.pop(old)
    validation = datasets.get("validation") if isinstance(datasets, dict) else None
    if isinstance(validation, dict):
        unknown = validation.keys() - {"loss", "benchmarks"}
        if unknown:
            fail(f"Unknown validation settings: {sorted(unknown)}", 2)
        if "benchmarks" in validation:
            if unified:
                fail("datasets.validation.benchmarks 仅支持旧模式，请改用 evaluation.tasks", 2)
            if "tasks" in evaluation:
                fail("Configure only one of validation.benchmarks and evaluation.tasks", 2)
            evaluation["tasks"] = validation["benchmarks"]
        datasets["validation"] = validation.get("loss", [])

    try:
        backend_args = normalize_backend_args(evaluation.pop("backend_args", {}), section="evaluation")
    except ValueError as exc:
        fail(str(exc), 2)
    if backend_args:
        settings["WM_EVAL_BACKEND_ARGS"] = json.dumps(backend_args)
    for key in ("enabled", "reuse_service", "before_train", "after_train"):
        if key in evaluation and type(evaluation[key]) is not bool:
            fail(f"evaluation.{key} 必须是布尔值", 2)
    if "interval" in evaluation and type(evaluation["interval"]) not in (int, str):
        fail("evaluation.interval 必须为非负整数", 2)
    if evaluation:
        settings.setdefault("EVALUATION_BEFORE_TRAIN", False)
        settings.setdefault("EVALUATION_INTERVAL", 0)
        settings.setdefault("EVALUATION_AFTER_TRAIN", True)
    if unified:
        settings.update({EVALUATION_FIELDS[k]: v for k, v in evaluation.items() if k in EVALUATION_FIELDS})
        return evaluation
    tasks = evaluation.pop("tasks", [])
    if not isinstance(tasks, list) or any(not isinstance(task, str) for task in tasks):
        fail("evaluation.tasks must be a list of task names", 2)
    if tasks:
        from wmllm.eval.vqa_benchmarks import TASKS

        if len(set(tasks)) != len(tasks) or set(tasks) - TASKS.keys():
            fail(f"Choose distinct evaluation.tasks from {', '.join(TASKS)}，扩展任务请使用 - task: robotwin", 2)
        settings["WM_VQA_TASKS"] = json.dumps(tasks)
    settings.update({EVALUATION_FIELDS[key]: value for key, value in evaluation.items()})


def read_recipe(env, root):
    _normalize_cloud_options(env)
    root = Path(env.get("CODE_DIR", root)).resolve()
    env["CODE_DIR"] = str(root)
    storage = (root / env.get("WM_AG_DATA", "../..")).resolve()
    env["WM_AG_DATA"] = str(storage)
    env["DATA_DIR"] = str((root / env.get("DATA_DIR", storage / "data")).resolve())
    env["MODELS_DIR"] = str((root / env.get("MODELS_DIR", storage / "models")).resolve())
    runtime = env.get("RUNTIME_DIR") or env.get("WM_RUNTIME") or storage / "wm_runtime"
    env["RUNTIME_DIR"] = env["WM_RUNTIME"] = str((root / runtime).resolve())
    recipe_path = env.get("TRAIN_CONFIG")
    if not recipe_path:
        backend, _ = training_mode(env)
        recipe_path = root / "configs/training/sft/defaults" / BACKENDS[backend][1]
    recipe_path = Path(expand(str(recipe_path), env))
    if not recipe_path.is_absolute() and not recipe_path.is_file():
        recipe_path = root / recipe_path
    config = require_file(recipe_path, "training config")
    contents = config.read_bytes()
    try:
        if config.suffix.lower() == ".json":
            recipe = json.loads(contents)
        else:
            recipe = load_yaml(contents, env)
    except ValueError as error:
        fail(f"Invalid training config {config}: {error}", 2)
    if not isinstance(recipe, dict) or any(not isinstance(key, str) for key in recipe):
        fail(f"Expected a mapping in training config {config}", 2)

    translate_intervals(recipe)
    if "LOGGING_STEPS" in env:
        env.setdefault("LOGGING_INTERVAL", env["LOGGING_STEPS"])
    configured_env = recipe.pop("ENV", {})
    if not isinstance(configured_env, dict) or any(
        not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
        for key in configured_env
    ):
        fail(f"Expected an ENV mapping in training config {config}", 2)
    losses = recipe.pop("loss", [])
    if losses == "default":
        losses = []
    if not isinstance(losses, list):
        fail("loss must be default or a list of {type, weight} entries", 2)
    weight_keys = {"num_loss": "NUM_LOSS_WEIGHT"}
    for term in losses:
        if not isinstance(term, dict) or set(term) != {"type", "weight"}:
            fail("Each loss entry must specify type and weight", 2)
        kind, weight = term["type"], term["weight"]
        if not isinstance(kind, str) or kind not in weight_keys:
            fail(f"Unknown loss type {kind!r}. Supported: {', '.join(weight_keys)}", 2)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or not math.isfinite(weight) or weight < 0:
            fail(f"Invalid weight for {kind}: expected a finite nonnegative number", 2)
        key = weight_keys[kind]
        if key in configured_env:
            fail(f"Configure {kind} only once in the recipe", 2)
        configured_env[key] = weight
    has_lower_ds = "datasets" in recipe
    has_upper_ds = "DATASETS" in recipe
    if has_lower_ds and has_upper_ds:
        fail(f"Define only 'datasets' (lowercase) in training config {config}", 2)
    datasets_cfg = recipe.pop("datasets", None) if has_lower_ds else recipe.pop("DATASETS", None)

    _normalize_cloud_options(configured_env)
    evaluation = read_evaluation(recipe, datasets_cfg, configured_env, env)
    # Historical string-list recipes let an explicit schedule opt into VQA.
    if evaluation is None and env.get("EVALUATION_INTERVAL", "0") != "0" and "WM_VQA_TASKS" in configured_env:
        env.setdefault("EVALUATION_ENABLED", "true")

    fields = {
        **{name: recipe.pop(key, None) for key, name in NATIVE_INPUTS.items()},
        **configured_env,
    }
    initial_env_keys = set(env)
    for name, value in fields.items():
        if name.lower() == "swanlab_api_key":
            fail("Set SWANLAB_API_KEY as a secret environment variable.", 2)
        if value is None:
            continue
        if isinstance(value, list):
            if name not in CSV_SETTINGS:
                fail(f"Use a scalar value for {name} in {config}", 2)
            value = ",".join(map(recipe_value, value))
        if not isinstance(value, (str, bool, int, float)):
            fail(f"Use a scalar value for {name} in {config}", 2)
        env.setdefault(name, recipe_value(value))
    if "LOGGING_STEPS" in configured_env:
        env.setdefault("LOGGING_INTERVAL", env["LOGGING_STEPS"])
    recipe_applied_env = sorted(set(env) - initial_env_keys)
    if evaluation is not None or "EVALUATION_INTERVAL" in env:
        # YAML references use recipe names even after conversion to Swift's *_steps flags.
        intervals = {name: env.get(name.upper(), recipe.get(flag)) for name, flag in SWIFT_INTERVALS.items()}
        extra_vars = {name: value for name, value in intervals.items() if value is not None}
        if (max_len := env.get("MAX_LENGTH") or recipe.get("max_length")) is not None:
            extra_vars["max_length"] = max_len
        variables = {**env, **extra_vars}
        interval = expand(env.get("EVALUATION_INTERVAL", "0"), variables)
        env["EVALUATION_INTERVAL"] = "0" if interval == "after_train" else interval
    for key in ("EVALUATION_ENABLED", "EVALUATION_BEFORE_TRAIN", "EVALUATION_AFTER_TRAIN"):
        if key in env and env[key].lower() not in {"true", "false"}:
            fail(f"{key} must be true or false", 2)
    env.pop("WM_TRAIN_BENCHMARKS", None)
    env.pop("WM_AFTER_TRAIN_HANDOFF", None)
    if evaluation is not None:
        env.pop("WM_VQA_TASKS", None)
        from wmllm.eval.benchmarks.model_protocol import check_plan
        from wmllm.trainer.eval_benchmarks import build_plan, check_server_flags
        try:
            check_server_flags(env)
            if env.get("EVALUATION_ENABLED", "").lower() != "false":
                plan = build_plan(
                    evaluation, env, variables, root, recipe_env_keys=sorted(recipe_applied_env)
                )
                check_plan(datasets_cfg, plan)
                if plan["periodic"] or plan["after_train"]:
                    env.pop("OPENAI_API_KEY", None)
                    env["WM_TRAIN_BENCHMARKS"] = json.dumps(plan, ensure_ascii=False)
                else:
                    env["EVALUATION_ENABLED"] = "false"
        except (OSError, TypeError, ValueError) as exc:
            fail(f"[wm-eval] {exc}", 2)
    if any(key.lower() == "swanlab_api_key" for key in recipe):
        fail("Set SWANLAB_API_KEY as a secret environment variable.", 2)
    return config, hashlib.sha256(contents).hexdigest(), recipe, set(configured_env.keys()), datasets_cfg


def load_yaml(contents, env):
    try:
        import yaml
    except ModuleNotFoundError:
        runtime = Path(env["WM_RUNTIME"])
        package = next(runtime.glob("envs/swift-py311/lib/python*/site-packages/yaml"), None)
        if package is None:
            fail("PyYAML is unavailable in Python 3 and the mounted Swift environment.", 2)
        sys.path.append(str(package.parent))
        import yaml
    try:
        from wmllm._yaml import UniqueKeyLoader

        data = yaml.load(contents, Loader=UniqueKeyLoader)
        evaluation = data.get("evaluation") if isinstance(data, dict) else None
        if isinstance(evaluation, dict) and _unified(evaluation, env):
            from wmllm.eval.benchmarks.recipe import _RecipeLoader
            return yaml.load(contents, Loader=_RecipeLoader)
        return data
    except yaml.YAMLError as error:
        raise ValueError(str(error)) from error


def native_flags(arguments):
    return {
        argument[2:].split("=", 1)[0].replace("-", "_")
        for argument in arguments
        if argument.startswith("--")
    }


def resume_swanlab(checkpoint, arguments, env):
    """Follow the selected training checkpoint unless the user overrides tracking."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--report_to", "--report-to", nargs="+", default=[])
    parser.add_argument("--swanlab_mode", "--swanlab-mode", default=env.get("SWANLAB_MODE", "cloud"))
    options, _ = parser.parse_known_args(arguments)
    if not {"swanlab", "all"}.intersection(options.report_to) or options.swanlab_mode not in {"online", "cloud"}:
        return
    if env.get("SWANLAB_RESUME", "").lower() in {"never", "false"}:
        return
    run_id = env.get("SWANLAB_RUN_ID") or swanlab_run_id(checkpoint)
    if run_id:
        env["SWANLAB_RUN_ID"] = run_id
        env.setdefault("SWANLAB_RESUME", "must")
        print(f"[wm-train] Resuming SwanLab run {run_id}")
    else:
        print("[wm-train] No SwanLab run ID for this checkpoint. Starting a new experiment.")


def swift_batch_arguments(arguments, env, batch_record=None):
    """Resolve an exact global batch or a ceiling into whole accumulation steps."""
    if not {"global_batch_size", "max_global_batch_size"}.intersection(native_flags(arguments)):
        return arguments

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for name, default in (
        ("global_batch_size", None), ("max_global_batch_size", None), ("per_device_train_batch_size", 1),
        ("sequence_parallel_size", 1), ("gradient_accumulation_steps", None),
    ):
        parser.add_argument(f"--{name}", "--" + name.replace("_", "-"), type=int, default=default)
    batch, other = parser.parse_known_args(arguments)
    world = int(env.get("NNODES", 1)) * int(env.get("NPROC_PER_NODE", 1))
    micro, sp = batch.per_device_train_batch_size, batch.sequence_parallel_size
    capped = batch.max_global_batch_size is not None
    if capped and (batch.global_batch_size is not None or batch.gradient_accumulation_steps is not None):
        fail("max_global_batch_size cannot be combined with global_batch_size or gradient_accumulation_steps.", 2)
    limit = batch.max_global_batch_size if capped else batch.global_batch_size
    if min(limit, micro, sp, world) < 1:
        fail("Batch sizes and sequence_parallel_size must be positive integers.", 2)
    dp, remainder = divmod(world, sp)
    if remainder:
        fail(f"sequence_parallel_size={sp} must divide the total process count ({world}).", 2)
    unit = dp * micro
    accumulation, remainder = divmod(limit, unit)
    if capped:
        if not accumulation:
            fail(f"max_global_batch_size={limit} is smaller than one distributed microbatch ({unit}).", 2)
        effective = unit * accumulation
        print(f"[wm-train] max_global_batch_size={limit} effective_global_batch_size={effective} "
              f"dp={dp} per_device_train_batch_size={micro} gradient_accumulation_steps={accumulation}")
        if batch_record is not None:
            batch_record.update(max_global_batch_size=limit, effective_global_batch_size=effective,
                                gradient_accumulation_steps=accumulation)
    elif remainder:
        fail(f"global_batch_size={batch.global_batch_size} must be divisible by "
             f"{dp} data-parallel ranks × per_device_train_batch_size={micro}.", 2)
    if batch.gradient_accumulation_steps not in (None, accumulation):
        fail(f"global_batch_size={batch.global_batch_size} requires gradient_accumulation_steps="
             f"{accumulation}, got {batch.gradient_accumulation_steps}.", 2)
    return [*other, "--per_device_train_batch_size", str(micro), "--sequence_parallel_size", str(sp),
            "--gradient_accumulation_steps", str(accumulation)]


def external_plugin_override(arguments):
    """Extract Swift's plugin list so it cannot replace required wmLLM plugins."""
    remaining = deque(arguments)
    plugins, passthrough = None, []
    while remaining:
        argument = remaining.popleft()
        flag, equals, value = argument.partition("=")
        if (
            flag.removeprefix("--").replace("-", "_") != "external_plugins"
            or not flag.startswith("--")
        ):
            passthrough.append(argument)
            continue
        plugins = [value] if equals and value else []
        while remaining and not remaining[0].startswith("--"):
            plugins.append(remaining.popleft())
        if not plugins:
            fail("Missing value for --external_plugins", 2)
    return plugins, passthrough


def recipe_arguments(recipe, overrides):
    args = []
    for name, value in recipe.items():
        if value is None or name.replace("-", "_") in overrides:
            continue
        # Swift reads FSDP options from a nested fsdp_config in its CLI argument.
        if name == "fsdp" and isinstance(value, dict) and not {"fsdp", "fsdp_config"}.intersection(value):
            value = {"fsdp_config": value}
        values = value if isinstance(value, list) else [value]
        if values:
            args.extend([f"--{name}", *map(recipe_value, values)])
    return args


def _retain_params_across_accumulation(recipe, backend, swift_flags):
    """Consume the launcher-only option before Swift forwards fsdp_config to Accelerate."""
    fsdp = recipe.get("fsdp")
    if not isinstance(fsdp, dict):
        return False
    key = "retain_params_across_accumulation"
    config = fsdp.get("fsdp_config", fsdp)
    if isinstance(config, dict) and config is not fsdp and key in config:
        if key in fsdp:
            fail(f"Specify fsdp.{key} only once.", 2)
        enabled = config.pop(key)
    else:
        enabled = fsdp.pop(key, False)
    if not isinstance(enabled, bool):
        fail(f"fsdp.{key} must be true or false.", 2)
    if enabled:
        if (backend != "swift" or not isinstance(config, dict) or config.get("fsdp_version") != 2
                or config.get("reshard_after_forward") is not False):
            fail(f"fsdp.{key} requires TRAIN_BACKEND=swift, fsdp_version: 2 and reshard_after_forward: false.", 2)
        if {"fsdp", "fsdp_config"} & swift_flags:
            fail(f"Configure FSDP in the recipe when using fsdp.{key}, without CLI FSDP overrides.", 2)
    return enabled


def _collect_dataset_overrides(
    env: dict[str, str],
) -> tuple[dict[str, str], dict[str, int], set[str]]:
    path_overrides: dict[str, str] = {}
    sample_overrides: dict[str, int] = {}
    strict_selectors: set[str] = set()

    # Ambient environment overrides (`DATASET_PATH__<name>`, `DATASET_SAMPLES__<name>`)
    # apply when the dataset is present in the active recipe and are ignored otherwise.
    for key in list(env):
        if key.startswith("DATASET_PATH__"):
            path_overrides[key.split("__", 1)[1]] = env.pop(key)
        elif key.startswith("DATASET_SAMPLES__"):
            selector = key.split("__", 1)[1]
            try:
                sample_overrides[selector] = int(env.pop(key))
            except ValueError:
                fail(f"{key} must be a nonnegative integer.", 2)

    # Explicit CLI overrides (`--DATASET_PATH[.<sel>]`, `--DATASET_SAMPLES[.<sel>]`)
    # take precedence over ambient environment vars and must match at least one dataset.
    for key in list(env):
        if key == "DATASET_PATH":
            path_overrides["*"] = env.pop(key)
            strict_selectors.add("*")
        elif key.startswith("DATASET_PATH."):
            selector = key.split(".", 1)[1]
            path_overrides[selector] = env.pop(key)
            strict_selectors.add(selector)
        elif key == "DATASET_SAMPLES":
            try:
                sample_overrides["*"] = int(env.pop(key))
            except ValueError:
                fail("DATASET_SAMPLES must be a nonnegative integer.", 2)
            strict_selectors.add("*")
        elif key.startswith("DATASET_SAMPLES."):
            selector = key.split(".", 1)[1]
            try:
                sample_overrides[selector] = int(env.pop(key))
            except ValueError:
                fail(f"{key} must be a nonnegative integer.", 2)
            strict_selectors.add(selector)
    return path_overrides, sample_overrides, strict_selectors


def configure_data_paths(env):
    prepared_dir = env.get("prepared_data_dir") or "${DATA_DIR}/processed/llm_wm/sft_arrow"
    env["prepared_data_dir"] = str(Path(expand(prepared_dir, env)).resolve())
    if env.get("rebuild_dataset", "false").lower() not in {"true", "false"}:
        fail("rebuild_dataset must be true or false.", 2)
    if cache_dir := env.get("HF_DATASETS_CACHE"):
        env["HF_DATASETS_CACHE"] = expand(cache_dir, env)


def dataset_arguments(datasets_cfg, recipe, env, root, swift_flags):
    path_overrides, sample_overrides, strict_selectors = _collect_dataset_overrides(env)
    native_dataset = "dataset" in swift_flags or "dataset" in recipe
    native_val = "val_dataset" in swift_flags or "val_dataset" in recipe

    if datasets_cfg is None:
        if native_dataset:
            return [], [], None
        fail(
            "Configure a datasets block in the training YAML (with train/val entries specifying name and path).",
            2,
        )

    seed = int(env.get("SEED") or recipe.get("seed") or 42)
    try:
        train_specs, val_specs, interleave_weights = parse_datasets_config(
            datasets_cfg,
            env,
            seed=seed,
            path_overrides=path_overrides,
            sample_overrides=sample_overrides,
            strict_selectors=strict_selectors,
        )
        active_specs = []
        if not native_dataset:
            active_specs.extend(train_specs)
        if not native_val:
            active_specs.extend(val_specs)
        for spec in active_specs:
            create_dataset_source(spec, validate=True)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        fail(str(exc), 2 if isinstance(exc, (TypeError, ValueError)) else 1)

    args: list[str] = []
    plugins: list[str] = []
    if active_specs:
        env["WM_DATASET_SPECS"] = serialize_dataset_specs(active_specs)
        plugins.append(str(root / "wmllm/trainer/backends/swift/dataset_bridge.py"))

    if not native_dataset:
        args.extend(["--dataset", *(spec.swift_id for spec in train_specs)])
        if (
            interleave_weights is not None
            and not env.get("INTERLEAVE_PROB")
            and "interleave_prob" not in swift_flags
            and "interleave_prob" not in recipe
        ):
            recipe["interleave_prob"] = interleave_weights
    if val_specs and not native_val:
        args.extend(["--val_dataset", *(spec.swift_id for spec in val_specs)])

    audit = {
        "train": [spec.to_dict() for spec in train_specs] if not native_dataset else "native_override",
        "val": [spec.to_dict() for spec in val_specs] if not native_val else "native_override",
    }
    if interleave_weights is not None and not native_dataset:
        audit["interleave_prob"] = interleave_weights
    return args, plugins, audit


def swift_runtime(env, root, model_type):
    raw_swift_dir = expand(env.get("SWIFT_DIR", ""), env)
    swift_dir = Path(raw_swift_dir).resolve() if raw_swift_dir else None
    if model_type == "qwen4_moe":
        code = Path(env["WM_AG_DATA"]) / "code"
        if swift_dir is not None and swift_dir == (code / "ms-swift").resolve():
            qwen4_dir = (code / "ms-swift-qwen4").resolve()
            if (qwen4_dir / "swift").is_dir():
                swift_dir = qwen4_dir
            env["WM_SWIFT_OVERLAY"] = env.get("WM_SWIFT_OVERLAY") or str(
                Path(env["WM_RUNTIME"]) / "overlays/swift-qwen4"
            )
        env["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = env.get("TVM_FFI_DISABLE_TORCH_C_DLPACK") or "1"

    python_paths = []
    if swift_dir is not None:
        if not (swift_dir / "swift").is_dir():
            fail(f"Swift source checkout not found: {swift_dir}")
        python_paths.append(str(swift_dir))
        env["SWIFT_DIR"] = str(swift_dir)
    if env.get("WM_SWIFT_OVERLAY"):
        overlay = Path(expand(env["WM_SWIFT_OVERLAY"], env)).resolve()
        if not overlay.is_dir():
            fail(f"Swift dependency overlay not found: {overlay}")
        env["WM_SWIFT_OVERLAY"] = str(overlay)
        python_paths.append(str(overlay))
    python_paths.append(str(root))
    python_paths.extend(env.get("PYTHONPATH", "").split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(path for path in python_paths if path))
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS") or "8"
    env["IMAGE_MAX_TOKEN_NUM"] = env.get("IMAGE_MAX_TOKEN_NUM") or "512"
    return swift_dir


def precision_arguments(env, backend, precision):
    if not precision:
        return []
    if precision == "fp8":
        if backend != "megatron":
            fail("FP8 training requires TRAIN_BACKEND=megatron.", 2)
        return [
            "--fp8_format",
            env.get("FP8_FORMAT") or "hybrid",
            "--fp8_recipe",
            env.get("FP8_RECIPE") or "delayed",
        ]
    if precision not in {"bf16", "fp16"}:
        fail("TRAIN_PRECISION must be bf16, fp16, or fp8.", 2)
    bf16 = precision == "bf16"
    args = ["--torch_dtype", "bfloat16" if bf16 else "float16"]
    if backend == "megatron":
        args.extend(
            ["--bf16", "true" if bf16 else "false", "--fp16", "false" if bf16 else "true"]
        )
    return args


def training_mode(env):
    fp8_settings = env.get("FP8_FORMAT") or env.get("FP8_RECIPE")
    precision = env.get("TRAIN_PRECISION") or ("fp8" if fp8_settings else "")
    if fp8_settings and precision != "fp8":
        fail("FP8_FORMAT and FP8_RECIPE require TRAIN_PRECISION=fp8.", 2)
    backend = env.get("TRAIN_BACKEND") or ("megatron" if precision == "fp8" else "swift")
    if backend not in BACKENDS:
        fail("TRAIN_BACKEND must be swift or megatron.", 2)
    return backend, precision


def output_directory(env):
    platform_launch = env.get("WM_PLATFORM_LAUNCH") == "1"
    save_dir = env.get("SAVE_DIR") or (None if platform_launch else env.get("OUTPUT_DIR"))
    nodes = env.get("NNODES") or "1"
    if not re.fullmatch(r"[1-9][0-9]*", nodes):
        fail("NNODES must be a positive integer.", 2)
    if int(nodes) > 1 and not save_dir:
        fail("Set SAVE_DIR to the same shared directory on every node.", 2)
    timestamp = strftime("%Y%m%dT%H%M%SZ", gmtime())
    return Path(
        expand(save_dir, env)
        if save_dir
        else Path(env["WM_RUNTIME"]) / "outputs" / f"sft-{timestamp}"
    ).resolve()


def build_launch(env, swift_args, recipe_data=None, output=None):
    root = Path(env.get("CODE_DIR") or env.get("WM_ROOT") or _WM_ROOT).resolve()
    config, digest, recipe, recipe_env, datasets_cfg = recipe_data or read_recipe(env, root)
    output = output if output is not None else output_directory(env)
    backend, precision = training_mode(env)
    swift_flags = native_flags(swift_args)
    retain_params = _retain_params_across_accumulation(recipe, backend, swift_flags)
    module, _ = BACKENDS[backend]
    if not env.get("MODEL_DIR"):
        fail("Set model in the recipe or pass MODEL_DIR with a local model directory")
    model = Path(expand(env["MODEL_DIR"], env)).resolve()
    config_file = require_file(model / "config.json", "model config")
    try:
        model_config = json.loads(config_file.read_text())
    except json.JSONDecodeError as error:
        fail(f"Invalid model config {config_file}: {error.msg}")
    if not isinstance(model_config, dict):
        fail(f"Expected a JSON object in model config {config_file}")
    model_type = model_config.get("model_type")
    swift_dir = swift_runtime(env, root, model_type)
    if backend == "megatron" and precision == "fp8" and model_type in {"qwen3_5", "qwen3_5_moe"}:
        env["TORCHDYNAMO_DISABLE"] = env.get("TORCHDYNAMO_DISABLE") or "1"

    precision_args = precision_arguments(env, backend, precision)
    configure_data_paths(env)

    try:
        parallel, parallel_plugin = configure_parallelism(
            backend, recipe, env, recipe_env, model_config, precision, swift_flags
        )
    except (TypeError, ValueError) as exc:
        fail(str(exc), 2)
    data_args, plugins, dataset_audit = dataset_arguments(
        datasets_cfg, recipe, env, root, swift_flags
    )
    if retain_params:
        plugins.append(str(root / "wmllm/trainer/backends/swift/fsdp2_accum_retention.py"))
    enabled = env.get("EVALUATION_ENABLED", "").lower()
    scheduled = bool(env.get("WM_VQA_TASKS")) or env.get("EVALUATION_INTERVAL", "0") != "0" or any(
        env.get(key, "").lower() == "true" for key in ("EVALUATION_BEFORE_TRAIN", "EVALUATION_AFTER_TRAIN")
    )
    if env.get("EVAL_BACKEND", "sglang") not in {"sglang", "vllm"}:
        fail("evaluation.backend must be sglang or vllm", 2)
    if enabled == "true" or (not enabled and scheduled):
        plan = json.loads(env["WM_TRAIN_BENCHMARKS"]) if env.get("WM_TRAIN_BENCHMARKS") else None
        if plan and (family := (plan["after_train"] or {}).get("model_family")):
            from wmllm.eval.benchmarks.model_protocol import check_family

            try:
                check_family(model_config, family)
            except ValueError as exc:
                fail(f"[wm-eval] {exc}", 2)
        if not plan and not re.fullmatch(r"[0-9]+", env.get("EVALUATION_INTERVAL", "0")):
            fail("EVALUATION_INTERVAL must be a nonnegative integer", 2)
        if env.get("WM_EVAL_REUSE_SERVICE", "true").lower() not in {"true", "false", "force"}:
            fail("WM_EVAL_REUSE_SERVICE must be true, false or force", 2)
        from wmllm.eval.serving import configure_eval_parallelism
        try:
            if plan:
                from wmllm.trainer.eval_benchmarks import configure, final_recipe
                flag = "train_iters" if backend == "megatron" else "max_steps"
                parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
                parser.add_argument(f"--{flag}", "--" + flag.replace("_", "-"), dest="steps",
                                    default=env.get("MAX_STEPS") or recipe.get(flag))
                options, _ = parser.parse_known_args(swift_args)
                configure(plan, env, max_steps=options.steps)
                if final_recipe(plan):
                    run = env.get("WM_CONSOLE_RUN") or f"node-{env.get('NODE_RANK', '0')}"
                    env["WM_AFTER_TRAIN_HANDOFF"] = str(output / "logs" / "console" / f"{run}.handoff.json")
            else:
                configure_eval_parallelism(env)
        except ValueError as error:
            fail(str(error), 2)
        if not plan and not re.fullmatch(r"[1-9][0-9]*", env.get("WM_VQA_CONCURRENCY", "8")):
            fail("evaluation.concurrency must be a positive integer", 2)
        if "WM_VQA_DATA_DIR" in env:
            env["WM_VQA_DATA_DIR"] = str((root / expand(env["WM_VQA_DATA_DIR"], env)).resolve())
        if plan:
            audit = {
                "before_train": plan["before_train"],
                "periodic": [dict(t["request"], interval=t["interval"]) for t in plan["periodic"]],
                "after_train": (plan["after_train"] or {}).get("tasks", []),
            }
        else:
            env.setdefault("WM_VQA_TASKS", "[]")
            audit = json.loads(env["WM_VQA_TASKS"]) or "default"
        callback = "transformers_eval_callback.py" if backend == "swift" else "sft_eval_callback.py"
        plugins.append(str(root / "wmllm/trainer/backends/swift" / callback))
        dataset_audit = dict(dataset_audit or {}, benchmarks=audit)
    args = ["--model", str(model), *data_args]
    resume = env.get("RESUME", "false")
    checkpoint = None
    if resume.lower() != "false":
        native_resume = {"resume_from_checkpoint", "mcore_model", "finetune"}
        if native_resume.intersection(swift_flags | recipe.keys()):
            fail("Choose either RESUME or native checkpoint options.", 2)
        try:
            checkpoint = resolve_checkpoint(expand(resume, env), output, backend, model, env.get("TUNER_TYPE", "full"))
        except ValueError as error:
            fail(str(error), 2)
        if checkpoint is None:
            print(f"[wm-train] No complete checkpoint for {model.name} in {output}. Starting from step 0.")
        elif backend == "megatron":
            args.extend(["--mcore_model", str(checkpoint), "--finetune", "false"])
        else:
            args.extend(["--resume_from_checkpoint", str(checkpoint)])
        if checkpoint:
            print(f"[wm-train] Resuming from {checkpoint}")

    if (
        backend == "megatron"
        and precision == "fp8"
        and env.get("TUNER_TYPE") == "lora"
        and not env.get("LORA_RANK")
        and "lora_rank" not in swift_flags
        and recipe.get("lora_rank") is None
    ):
        recipe["lora_rank"] = 16
    if "split_dataset_ratio" not in recipe and "split_dataset_ratio" not in swift_flags:
        args.extend(["--split_dataset_ratio", "0"])
    args.extend(["--output_dir", str(output)])
    log_dir = output / "logs"
    env["WM_LOG_DIR"] = str(log_dir)
    if parallel_plugin:
        plugins.append(str(root / "wmllm/trainer/backends/swift" / parallel_plugin))
    if backend == "megatron":
        plugins.append(str(root / "wmllm/trainer/backends/swift/megatron_logging.py"))
    else:
        plugins.append(str(root / "wmllm/trainer/backends/swift/sft_logging.py"))
        tensorboard_dir = log_dir / "tensorboard"
        if env.get("WM_CONSOLE_RUN"):
            tensorboard_dir /= env["WM_CONSOLE_RUN"]
        if "logging_dir" not in swift_flags and "logging_dir" not in recipe:
            args.extend(["--logging_dir", str(tensorboard_dir)])
        env.pop("TENSORBOARD_LOGGING_DIR", None)
        env["SWANLAB_LOGDIR"] = str(log_dir / "swanlab")
    if backend == "megatron" and (env.get("MAX_STEPS") or "train_iters" in swift_flags):
        recipe.pop("num_train_epochs", None)

    if loss_weight := env.get("NUM_LOSS_WEIGHT"):
        try:
            weight = float(loss_weight)
        except ValueError:
            fail("NUM_LOSS_WEIGHT must be finite and nonnegative.", 2)
        if not math.isfinite(weight) or weight < 0:
            fail("NUM_LOSS_WEIGHT must be finite and nonnegative.", 2)
        if backend == "megatron":
            plugins.append(str(root / "wmllm/loss/num_loss_megatron.py"))
        else:
            if (env.get("LOSS_TYPE") or "fineart_num_loss") != "fineart_num_loss":
                fail("NUM_LOSS_WEIGHT conflicts with LOSS_TYPE.", 2)
            env["LOSS_TYPE"] = "fineart_num_loss"
            plugins.append(str(root / "wmllm/loss/num_loss_sft.py"))
    if plugins:
        custom_plugins = recipe.pop("external_plugins", [])
        cli_plugins, swift_args = external_plugin_override(swift_args)
        if cli_plugins is not None:
            custom_plugins = cli_plugins
        elif isinstance(custom_plugins, str):
            custom_plugins = [custom_plugins]
        args.extend(["--external_plugins", *plugins])
        args.extend(expand(plugin, env) for plugin in custom_plugins or [])

    for name, (swift_flag, megatron_flag) in OVERRIDES.items():
        if value := env.get(name):
            flag = megatron_flag if backend == "megatron" else swift_flag
            if flag is None:
                fail(f"{name} is not supported by TRAIN_BACKEND={backend}.", 2)
            if flag in swift_flags:
                continue
            values = comma_values(value) if name in CSV_SETTINGS else [value]
            if values:
                args.extend([f"--{flag}", *values])
    if backend == "swift":
        fp8_flags = (swift_flags | recipe.keys()) & {
            "fp8",
            "fp8_format",
            "fp8_recipe",
            "fp8_param_gather",
        }
        if fp8_flags:
            fail(f"{min(fp8_flags)} requires TRAIN_BACKEND=megatron.", 2)
    args.extend(precision_args)
    if env.get("WM_PLATFORM_LAUNCH") == "1":
        args.extend(["--ignore_args_error", "true"])

    overridden = native_flags(args) | swift_flags
    if backend == "swift":
        if {"max_global_batch_size", "global_batch_size"}.intersection(overridden):
            overridden.update({"max_global_batch_size", "global_batch_size", "gradient_accumulation_steps"})
        elif "gradient_accumulation_steps" in overridden:
            overridden.add("max_global_batch_size")
    defaults = recipe_arguments(recipe, overridden)
    arguments = [*defaults, *args, *swift_args]
    batch_record = {}
    if backend == "swift":
        arguments = swift_batch_arguments(arguments, env, batch_record)
    if checkpoint:
        resume_swanlab(checkpoint, arguments, env)

    launch_settings = (
        (SETTINGS | recipe_env)
        - OVERRIDES.keys()
        - PARALLEL_SETTINGS
        - {"MODEL_DIR", "SAVE_DIR", "TRAIN_CONFIG", "DATASET_PATH", "DATASET_SAMPLES"}
    )
    launch_record = {
        "recipe": str(config),
        "recipe_sha256": digest,
        "trainer": "sft",
        "backend": backend,
        "precision_override": precision or None,
        "parallel": parallel.configured(),
        "swift_source": str(swift_dir),
        "python": sys.executable,
        "model_dir": str(model),
        "resume_checkpoint": str(checkpoint) if checkpoint else None,
        "save_dir": str(output),
        "log_dir": str(log_dir),
        "datasets": dataset_audit,
        **batch_record,
        "environment": {
            name: env[name]
            for name in sorted(
                launch_settings
                | {
                    "WM_AG_DATA",
                    "WM_RUNTIME",
                    "WM_SWIFT_PROFILE",
                    "NPROC_PER_NODE",
                    "NNODES",
                    "NODE_RANK",
                    "MASTER_ADDR",
                    "MASTER_PORT",
                }
            )
            if name in env
            and not re.search(
                r"(^|_)(KEY|TOKEN|PASSWORD|SECRET|CREDENTIALS?)$", name.upper()
            )
        },
    }
    env.pop("SWANLAB_PROJECT", None)
    env.pop("SWANLAB_EXP_NAME", None)
    command = [sys.executable, "-m", module, "sft", *arguments]
    return swift_dir, backend, command, launch_record


def save_launch_record(record):
    output = Path(record["save_dir"])
    output.mkdir(parents=True, exist_ok=True)
    launch_dir = Path(mkdtemp(prefix=".wm-launch-", dir=output))
    path = launch_dir / "wm_launch.json"
    path.write_text(
        json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"[wm-train] Launch configuration: {path}", flush=True)
    return str(path)


class ConsoleLog:
    def __init__(self, file, terminal, secret):
        self.file = file
        self.terminal = terminal
        self.secret = secret

    def write(self, text):
        if self.secret:
            text = text.replace(self.secret, "[REDACTED]")
        self.file.write(text)
        self.flush()

        if self.terminal is not None:
            try:
                self.terminal.write(text)
                self.terminal.flush()
            except BrokenPipeError:
                self.terminal = None

    def flush(self):
        self.file.flush()

    def run(self, command, cwd, env):
        with subprocess.Popen(
            command,
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
            start_new_session=True,
        ) as process:
            def forward_signal(signum, _frame=None):
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

            handlers = {
                sig: signal.signal(sig, forward_signal)
                for sig in (signal.SIGINT, signal.SIGTERM)
            }
            try:
                for line in process.stdout:
                    self.write(line)
                status = process.wait()
            except BaseException:
                forward_signal(signal.SIGTERM)
                raise
            finally:
                for sig, handler in handlers.items():
                    signal.signal(sig, handler)
        return status if status >= 0 else 128 - status


def train_with_console(env, swift_args, recipe_data, output):
    console_dir = output / "logs" / "console"
    console_dir.mkdir(parents=True, exist_ok=True)
    node = int(env.get("NODE_RANK") or "0")
    timestamp = strftime("%Y%m%dT%H%M%SZ", gmtime())
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=console_dir,
        delete=False,
        prefix=f"node-{node:02d}-{timestamp}-",
        suffix=".log",
    ) as file:
        env["WM_CONSOLE_RUN"] = Path(file.name).stem
        console = ConsoleLog(file, sys.stdout, env.get("SWANLAB_API_KEY"))
        with redirect_stdout(console), redirect_stderr(console):
            print(f"[wm-train] Console log: {file.name}")
            try:
                swift_dir, backend, command, record = build_launch(
                    env, swift_args, recipe_data, output
                )
                print(
                    f"[wm-train] Node {node}/{env.get('NNODES', '1')}, "
                    f"backend={backend}, recipe={record['recipe']}"
                )
                if node == 0:
                    record["console_dir"] = str(console_dir)
                    record["console_log"] = file.name
                    env["SWIFT_CONFIG_FILE"] = save_launch_record(record)
                if backend == "megatron":
                    check = Path(env.get("CODE_DIR") or env.get("WM_ROOT") or _WM_ROOT) / "scripts/env/check_swift_fp8.py"
                    status = console.run([sys.executable, str(check)], Path.cwd(), env)
                    if status:
                        return status
                with monitor_node(file.name, env):
                    status = console.run(command, swift_dir, env)
                print(f"[wm-train] Training exit status: {status}")
                if status == 0 and env.get("WM_AFTER_TRAIN_HANDOFF"):
                    from wmllm.trainer.eval_benchmarks import run_after_train
                    return run_after_train(env, console)
                return status
            except Exception:  # noqa: BLE001 - report launcher failures in the console log
                traceback.print_exc()
                return 1


def main():
    env = os.environ.copy()
    argv = sys.argv[1:]
    if argv[:1] == ["--recipe-runtime"]:
        read_options(argv[1:], env, show_help=False)
        read_recipe(env, Path(env.get("CODE_DIR") or env.get("WM_ROOT") or _WM_ROOT))
        backend, _ = training_mode(env)
        settings = [
            env.get("WM_SWIFT_PROFILE") or ("fp8" if backend == "megatron" else "bf16"),
            expand(env.get("SWIFT_DIR", ""), env),
        ]
        if any("\n" in value or "\r" in value for value in settings):
            fail("Runtime paths must be on one line.", 2)
        print(*settings, sep="\n")
        return

    dry_run, swift_args = read_options(argv, env)
    recipe_data = read_recipe(env, Path(env.get("CODE_DIR") or env.get("WM_ROOT") or _WM_ROOT))
    output = output_directory(env)
    if dry_run:
        _, _, command, record = build_launch(env, swift_args, recipe_data, output)
        if order := record["parallel"].get("order"):
            print(f"[wm-parallel] order={order}")
        print(shlex.join(command))
        return
    raise SystemExit(train_with_console(env, swift_args, recipe_data, output))


if __name__ == "__main__":
    main()
