"""Configure the FineART task and hand it off to Swift SFT."""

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
from datetime import datetime, timezone
from pathlib import Path
from string import Template
from tempfile import NamedTemporaryFile, mkdtemp


# Override names in Swift SFT and Megatron-SWIFT, in that order.
OVERRIDES = {
    "SAVE_INTERVAL": ("save_steps", "save_steps"),
    "SAVE_TOTAL_LIMIT": ("save_total_limit", "save_total_limit"),
    "EVAL_INTERVAL": ("eval_steps", "eval_steps"),
    "LOGGING_STEPS": ("logging_steps", "logging_steps"),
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
    "GLOBAL_BATCH_SIZE": (None, "global_batch_size"),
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
    "TENSOR_MODEL_PARALLEL_SIZE": (None, "tensor_model_parallel_size"),
    "PIPELINE_MODEL_PARALLEL_SIZE": (None, "pipeline_model_parallel_size"),
    "CONTEXT_PARALLEL_SIZE": (None, "context_parallel_size"),
    "EXPERT_MODEL_PARALLEL_SIZE": (None, "expert_model_parallel_size"),
}
SETTINGS = OVERRIDES.keys() | {
    "MODEL_DIR", "SAVE_DIR", "TRAIN_JSONL", "VAL_JSONL", "TRAIN_DATASETS", "VAL_DATASETS",
    "WM_DATA_ROOT", "FINEART_GROUPS_DIR", "HONEY_DATA_ROOT",
    "FINEART_VAL_GROUP", "FINEART_TRAIN_SAMPLES", "FINEART_VAL_SAMPLES", "FINEART_REQUIRE_PROGRESS",
    "FINEART_POSITION_UNIT", "TRAIN_CONFIG", "TRAIN_BACKEND", "TRAIN_PRECISION", "FP8_FORMAT",
    "FP8_RECIPE", "NUM_LOSS_WEIGHT", "SWIFT_DIR", "WM_SWIFT_OVERLAY", "IMAGE_MAX_TOKEN_NUM", "OMP_NUM_THREADS",
    "TORCHDYNAMO_DISABLE", "SWANLAB_MODE", "MODEL_PARALLEL_ORDER",
}
BACKENDS = {
    "swift": ("swift.cli.main", "swift_sft.yaml"),
    "megatron": ("swift.cli._megatron.main", "megatron_sft.yaml"),
}
NATIVE_INPUTS = {
    "model": "MODEL_DIR", "output_dir": "SAVE_DIR",
    "dataset": "TRAIN_DATASETS", "val_dataset": "VAL_DATASETS",
    "tuner_type": "TUNER_TYPE",
}
CSV_SETTINGS = {"TRAIN_DATASETS", "VAL_DATASETS", "LOG_BACKEND", "INTERLEAVE_PROB"}


def fail(message, code=1):
    print(message, file=sys.stderr)
    raise SystemExit(code)


def read_options(argv, env, *, show_help=True):
    if any(arg.split("=", 1)[0] in {"--SWANLAB_API_KEY", "--swanlab_api_key"} for arg in argv):
        fail("Pass --SWANLAB_API_KEY to scripts/train/run_sft.sh before --, or set the environment variable.", 2)
    dry_run = False
    swift_args = []
    native_only = False
    remaining = deque(argv)
    while remaining:
        argument = remaining.popleft()
        if argument == "--" and not native_only:
            native_only = True
            continue
        if argument in {"--help", "-h"} and not native_only:
            if not show_help:
                continue
            print("Usage: bash scripts/train/run_sft.sh [--TRAIN_CONFIG=recipe.yaml] [--dry-run] [--NAME=value]")
            print("Set TRAIN_PRECISION=fp8 to select Megatron-SWIFT.")
            print("FineART settings (environment or CLI):")
            print(*(f"  {name}" for name in sorted(SETTINGS)), sep="\n")
            raise SystemExit(0)
        if argument == "--dry-run" and not native_only:
            dry_run = True
            continue
        option, equals, value = argument.partition("=")
        name = option.removeprefix("--")
        native_name = NATIVE_INPUTS.get(name.replace("-", "_"))
        if option.startswith("--") and native_name:
            name = native_name
        if name not in SETTINGS or (native_only and not native_name):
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
        env[name] = value
    return dry_run, swift_args


def require_file(path, description="file"):
    if not path.is_file() or path.stat().st_size == 0:
        fail(f"Missing or empty {description}: {path}")
    return path.resolve()


def comma_values(value):
    return [item for part in value.split(",") if (item := part.strip())]


def expand(value, env):
    return Template(value).safe_substitute(env)


def recipe_value(value):
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, dict):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


def read_recipe(env, root):
    recipe_path = env.get("TRAIN_CONFIG")
    if not recipe_path:
        backend, _ = training_mode(env)
        recipe_path = root / "configs/training/sft/defaults" / BACKENDS[backend][1]
    config = require_file(Path(expand(str(recipe_path), env)), "training config")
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

    configured_env = recipe.pop("ENV", {})
    if not isinstance(configured_env, dict) or any(
            not isinstance(key, str) or not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", key)
            for key in configured_env):
        fail(f"Expected an ENV mapping in training config {config}", 2)
    fields = {**{name: recipe.pop(key, None) for key, name in NATIVE_INPUTS.items()}, **configured_env}
    if env.get("TRAIN_JSONL") or env.get("VAL_JSONL"):
        fields.pop("TRAIN_DATASETS", None)
        fields.pop("VAL_DATASETS", None)
    elif env.get("TRAIN_DATASETS") or env.get("VAL_DATASETS"):
        fields.pop("TRAIN_JSONL", None)
        fields.pop("VAL_JSONL", None)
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
    if any(key.lower() == "swanlab_api_key" for key in recipe):
        fail("Set SWANLAB_API_KEY as a secret environment variable.", 2)
    return config, hashlib.sha256(contents).hexdigest(), recipe, configured_env.keys()


def load_yaml(contents, env):
    try:
        import yaml
    except ModuleNotFoundError:
        # Bootstrap Python may be different from the mounted training interpreter.
        runtime = Path(env["WM_RUNTIME"])
        package = next(runtime.glob("envs/swift-py311/lib/python*/site-packages/yaml"), None)
        if package is None:
            fail("PyYAML is unavailable in Python 3 and the mounted Swift environment.", 2)
        sys.path.append(str(package.parent))
        import yaml
    try:
        return yaml.safe_load(contents)
    except yaml.YAMLError as error:
        raise ValueError(str(error)) from error


def native_flags(arguments):
    return {argument[2:].split("=", 1)[0].replace("-", "_")
            for argument in arguments if argument.startswith("--")}


def vqa_token_mix(recipe, env, swift_flags):
    """Convert a supervised-token target to Swift's sample probabilities."""
    mix = recipe.pop("vqa_token_mix", None)
    if mix is None or env.get("INTERLEAVE_PROB") or "interleave_prob" in swift_flags:
        return None
    try:
        fraction = float(mix["fraction"])
        means = {name: float(value) for name, value in mix["mean_label_tokens"].items()}
    except (AttributeError, KeyError, TypeError, ValueError):
        fail("vqa_token_mix requires fraction and mean_label_tokens for FineART and Honey VQA.", 2)
    sources = [source.partition("#")[0] for source in comma_values(env["TRAIN_DATASETS"])]
    if len(sources) != 2 or set(sources) != {"fineart_train", "honey_vqa"}:
        fail("vqa_token_mix is calibrated for fineart_train and honey_vqa. Override INTERLEAVE_PROB for other sources.", 2)
    if not 0 < fraction < 1 or set(means) != set(sources) or any(
            not math.isfinite(n) or n <= 0 for n in means.values()):
        fail("vqa_token_mix needs a fraction between 0 and 1 and positive mean_label_tokens.", 2)
    weights = [(fraction if name == "honey_vqa" else 1 - fraction) / means[name] for name in sources]
    probabilities = [weight / sum(weights) for weight in weights]
    recipe["interleave_prob"] = probabilities
    return {"vqa_label_token_fraction": fraction, "mean_label_tokens": means,
            "sample_probabilities": dict(zip(sources, probabilities, strict=True))}


def external_plugin_override(arguments):
    """Extract Swift's plugin list so it cannot replace required wmLLM plugins."""
    remaining = deque(arguments)
    plugins, passthrough = None, []
    while remaining:
        argument = remaining.popleft()
        flag, equals, value = argument.partition("=")
        if flag.removeprefix("--").replace("-", "_") != "external_plugins" or not flag.startswith("--"):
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
        values = value if isinstance(value, list) else [value]
        if values:
            args.extend([f"--{name}", *map(recipe_value, values)])
    return args


def resolve_dataset_paths(sources, env):
    resolved = []
    for source in sources:
        name, separator, count = source.partition("#")
        name = expand(name, env)
        path = Path(name)
        resolved.append(f"{path.resolve() if path.is_file() else name}{separator}{count}")
    return resolved


def dataset_arguments(env, root):
    train_sources = comma_values(env.get("TRAIN_DATASETS", ""))
    val_sources = comma_values(env.get("VAL_DATASETS", ""))

    if env.get("TRAIN_JSONL") or env.get("VAL_JSONL"):
        if train_sources or val_sources:
            fail("Use TRAIN_DATASETS and VAL_DATASETS in place of TRAIN_JSONL and VAL_JSONL for a dataset mix.", 2)
        for name in ("TRAIN_JSONL", "VAL_JSONL"):
            if not env.get(name):
                fail(f"Set {name} when using prepared Swift JSONL")
        train = require_file(Path(expand(env["TRAIN_JSONL"], env)))
        val = require_file(Path(expand(env["VAL_JSONL"], env)))
        if train.samefile(val):
            fail("TRAIN_JSONL and VAL_JSONL must be separate splits.", 2)
        train_sources, val_sources = [str(train)], [str(val)]

    train_sources = resolve_dataset_paths(train_sources or ["fineart_train"], env)
    val_sources = resolve_dataset_paths(val_sources or ["fineart_val"], env)
    source_names = {source.split("#", 1)[0] for source in train_sources + val_sources}
    data_root = Path(env["WM_DATA_ROOT"])
    plugins = []
    if source_names & {"fineart_train", "fineart_val"}:
        default_groups = data_root / "processed/llm_wm/fineart_file_groups_7"
        groups = Path(expand(env["FINEART_GROUPS_DIR"], env) if env.get("FINEART_GROUPS_DIR") else default_groups).resolve()
        require_file(groups / "groups.json", "FineART group plan")
        env["FINEART_GROUPS_DIR"] = str(groups)
        for name, value in {
            "FINEART_TRAIN_SAMPLES": "0", "FINEART_VAL_SAMPLES": "128",
            "FINEART_REQUIRE_PROGRESS": "false", "FINEART_POSITION_UNIT": "cm",
        }.items():
            env[name] = env.get(name) or value
        plugins.append(str(root / "wmllm/trainer/backends/swift/dataset_fineart.py"))
    if "honey_vqa" in source_names:
        honey_root = env.get("HONEY_DATA_ROOT") or str(data_root / "HoneyDataV2/Honey-Data-V2")
        env["HONEY_DATA_ROOT"] = str(Path(expand(honey_root, env)).resolve())
        plugins.append(str(root / "wmllm/trainer/backends/swift/dataset_honeydata.py"))
    prepared = sorted(name for name in source_names if Path(name).suffix.lower() in {".jsonl", ".parquet"}
                      and Path(name).is_file())
    if prepared:
        env["WM_SWIFT_PREPARED_FILES"] = json.dumps(prepared)
        plugins.append(str(root / "wmllm/trainer/backends/swift/dataset_prepared.py"))
    env["TRAIN_DATASETS"] = ",".join(train_sources)
    env["VAL_DATASETS"] = ",".join(val_sources)
    return ["--dataset", *train_sources, "--val_dataset", *val_sources], plugins


def swift_runtime(env, root, model_type):
    swift_dir = Path(expand(env["SWIFT_DIR"], env)).resolve()
    if model_type == "qwen4_moe":
        code = Path(env["WM_AG_DATA"]) / "code"
        if swift_dir == (code / "ms-swift").resolve():
            swift_dir = (code / "ms-swift-qwen4").resolve()
            env["WM_SWIFT_OVERLAY"] = env.get("WM_SWIFT_OVERLAY") or str(
                Path(env["WM_RUNTIME"]) / "overlays/swift-qwen4")
        # Qwen4's tokenizer uses XGrammar without the optional PyTorch DLPack extension.
        env["TVM_FFI_DISABLE_TORCH_C_DLPACK"] = env.get("TVM_FFI_DISABLE_TORCH_C_DLPACK") or "1"

    if not (swift_dir / "swift").is_dir():
        fail(f"Swift source checkout not found: {swift_dir}")
    python_paths = [str(swift_dir)]
    if env.get("WM_SWIFT_OVERLAY"):
        overlay = Path(expand(env["WM_SWIFT_OVERLAY"], env)).resolve()
        if not overlay.is_dir():
            fail(f"Swift dependency overlay not found: {overlay}")
        env["WM_SWIFT_OVERLAY"] = str(overlay)
        python_paths.append(str(overlay))
    python_paths.append(str(root))
    python_paths.extend(env.get("PYTHONPATH", "").split(os.pathsep))
    env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(path for path in python_paths if path))
    env["SWIFT_DIR"] = str(swift_dir)
    env["OMP_NUM_THREADS"] = env.get("OMP_NUM_THREADS") or "8"
    env["IMAGE_MAX_TOKEN_NUM"] = env.get("IMAGE_MAX_TOKEN_NUM") or "512"
    return swift_dir


def precision_arguments(env, backend, precision):
    if not precision:
        return []
    if precision == "fp8":
        if backend != "megatron":
            fail("FP8 training requires TRAIN_BACKEND=megatron.", 2)
        return ["--fp8_format", env.get("FP8_FORMAT") or "hybrid",
                "--fp8_recipe", env.get("FP8_RECIPE") or "delayed"]
    if precision not in {"bf16", "fp16"}:
        fail("TRAIN_PRECISION must be bf16, fp16, or fp8.", 2)
    bf16 = precision == "bf16"
    args = ["--torch_dtype", "bfloat16" if bf16 else "float16"]
    if backend == "megatron":
        args.extend(["--bf16", "true" if bf16 else "false", "--fp16", "false" if bf16 else "true"])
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
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return Path(expand(save_dir, env) if save_dir else
                Path(env["WM_RUNTIME"]) / "outputs" / f"fineart-{timestamp}").resolve()


def build_launch(env, swift_args, recipe_data=None, output=None):
    root = Path(env["WM_ROOT"]).resolve()
    config, digest, recipe, recipe_env = recipe_data or read_recipe(env, root)
    output = output if output is not None else output_directory(env)
    backend, precision = training_mode(env)
    parallel_order = env.get("MODEL_PARALLEL_ORDER")
    if parallel_order:
        if backend != "megatron":
            fail("MODEL_PARALLEL_ORDER requires TRAIN_BACKEND=megatron.", 2)
        dimensions = parallel_order.lower().replace("-", "_").split("_")
        if len(dimensions) != len(set(dimensions)) or set(dimensions) - {"tp", "cp", "ep", "pp", "dp"}:
            fail("Invalid MODEL_PARALLEL_ORDER. Use distinct dimensions, e.g. tp_cp_ep_pp_dp.", 2)
        env["MODEL_PARALLEL_ORDER"] = "_".join(dimensions)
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
        # PyTorch 2.8 Dynamo fails while tracing TE's version lookup inside GDN RMSNorm.
        env["TORCHDYNAMO_DISABLE"] = env.get("TORCHDYNAMO_DISABLE") or "1"

    precision_args = precision_arguments(env, backend, precision)

    env["WM_DATA_ROOT"] = str(Path(expand(env["WM_DATA_ROOT"], env)).resolve())
    if cache_dir := env.get("HF_DATASETS_CACHE"):
        env["HF_DATASETS_CACHE"] = expand(cache_dir, env)
    data_args, plugins = dataset_arguments(env, root)
    args = ["--model", str(model), *data_args]
    swift_flags = native_flags(swift_args)
    token_mix = vqa_token_mix(recipe, env, swift_flags)
    if (backend == "megatron" and precision == "fp8" and env.get("TUNER_TYPE") == "lora"
            and not env.get("LORA_RANK") and "lora_rank" not in swift_flags and recipe.get("lora_rank") is None):
        # The native default of 8 is too narrow for a Transformer Engine FP8 linear input.
        recipe["lora_rank"] = 16
    if "split_dataset_ratio" not in recipe and "split_dataset_ratio" not in swift_flags:
        args.extend(["--split_dataset_ratio", "0"])
    args.extend(["--output_dir", str(output)])
    log_dir = output / "logs"
    env["WM_LOG_DIR"] = str(log_dir)
    if backend == "megatron":
        if parallel_order:
            plugins.append(str(root / "wmllm/trainer/backends/swift/megatron_parallel.py"))
        plugins.append(str(root / "wmllm/trainer/backends/swift/megatron_logging.py"))
    else:
        tensorboard_dir = log_dir / "tensorboard"
        if env.get("WM_CONSOLE_RUN"):
            tensorboard_dir /= env["WM_CONSOLE_RUN"]
        if "logging_dir" not in swift_flags and "logging_dir" not in recipe:
            args.extend(["--logging_dir", str(tensorboard_dir)])
        env.pop("TENSORBOARD_LOGGING_DIR", None)
        env["SWANLAB_LOGDIR"] = str(log_dir / "swanlab")
    if backend == "megatron" and (env.get("MAX_STEPS") or "train_iters" in swift_flags):
        # An explicit step limit takes precedence over the recipe's default epochs.
        recipe.pop("num_train_epochs", None)

    if loss_weight := env.get("NUM_LOSS_WEIGHT"):
        try:
            weight = float(loss_weight)
        except ValueError:
            fail("NUM_LOSS_WEIGHT must be finite and nonnegative.", 2)
        if not math.isfinite(weight) or weight < 0:
            fail("NUM_LOSS_WEIGHT must be finite and nonnegative.", 2)
        if backend == "megatron":
            # An explicit zero is the matched sample-averaged control arm.
            plugins.append(str(root / "wmllm/loss/num_loss_megatron.py"))
        elif weight:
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
        args.extend(custom_plugins or [])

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
        fp8_flags = (swift_flags | recipe.keys()) & {"fp8", "fp8_format", "fp8_recipe", "fp8_param_gather"}
        if fp8_flags:
            fail(f"{min(fp8_flags)} requires TRAIN_BACKEND=megatron.", 2)
    args.extend(precision_args)
    if env.get("WM_PLATFORM_LAUNCH") == "1":
        args.extend(["--ignore_args_error", "true"])
    launch_settings = (SETTINGS | recipe_env) - OVERRIDES.keys() - {"MODEL_DIR", "SAVE_DIR", "TRAIN_CONFIG"}
    launch_record = {
        "recipe": str(config), "recipe_sha256": digest,
        "trainer": "fineart", "backend": backend, "precision_override": precision or None,
        "swift_source": str(swift_dir), "python": sys.executable,
        "model_dir": str(model), "save_dir": str(output), "log_dir": str(log_dir),
        "environment": {
            name: env[name] for name in sorted(launch_settings | {
                "WM_AG_DATA", "WM_RUNTIME", "WM_SWIFT_PROFILE", "NPROC_PER_NODE", "NNODES",
                "NODE_RANK", "MASTER_ADDR", "MASTER_PORT",
            }) if name in env and not re.search(r"(^|_)(KEY|TOKEN|PASSWORD|SECRET|CREDENTIALS?)$", name.upper())
        },
    }
    if token_mix is not None:
        launch_record["token_mix"] = token_mix
    # Swift passes these through its callback arguments. The SDK also reads these names from the environment.
    env.pop("SWANLAB_PROJECT", None)
    env.pop("SWANLAB_EXP_NAME", None)
    defaults = recipe_arguments(recipe, native_flags(args) | swift_flags)
    command = [sys.executable, "-m", module, "sft", *defaults, *args, *swift_args]
    return swift_dir, backend, command, launch_record


def save_launch_record(record):
    output = Path(record["save_dir"])
    output.mkdir(parents=True, exist_ok=True)
    launch_dir = Path(mkdtemp(prefix=".wm-launch-", dir=output))
    path = launch_dir / "wm_launch.json"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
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
        with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace", start_new_session=True) as process:
            def forward_signal(signum, _frame=None):
                try:
                    os.killpg(process.pid, signum)
                except ProcessLookupError:
                    pass

            handlers = {sig: signal.signal(sig, forward_signal) for sig in (signal.SIGINT, signal.SIGTERM)}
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
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=console_dir, delete=False,
                            prefix=f"node-{node:02d}-{timestamp}-", suffix=".log") as file:
        env["WM_CONSOLE_RUN"] = Path(file.name).stem
        console = ConsoleLog(file, sys.stdout, env.get("SWANLAB_API_KEY"))
        with redirect_stdout(console), redirect_stderr(console):
            print(f"[wm-train] Console log: {file.name}")
            try:
                swift_dir, backend, command, record = build_launch(env, swift_args, recipe_data, output)
                print(f"[wm-train] Node {node}/{env.get('NNODES', '1')}, backend={backend}, recipe={record['recipe']}")
                if node == 0:
                    record["console_dir"] = str(console_dir)
                    record["console_log"] = file.name
                    env["SWIFT_CONFIG_FILE"] = save_launch_record(record)
                if backend == "megatron":
                    check = Path(env["WM_ROOT"]) / "scripts/env/check_swift_fp8.py"
                    status = console.run([sys.executable, str(check)], Path.cwd(), env)
                    if status:
                        return status
                status = console.run(command, swift_dir, env)
                print(f"[wm-train] Training exit status: {status}")
                return status
            except Exception:
                traceback.print_exc()
                return 1


def main():
    env = os.environ.copy()
    argv = sys.argv[1:]
    if argv[:1] == ["--recipe-runtime"]:
        read_options(argv[1:], env, show_help=False)
        read_recipe(env, Path(env["WM_ROOT"]))
        backend, _ = training_mode(env)
        settings = ["fp8" if backend == "megatron" else "bf16",
                    expand(env.get("SWIFT_DIR", ""), env), expand(env.get("WM_DATA_ROOT", ""), env)]
        if any("\n" in value or "\r" in value for value in settings):
            fail("Runtime paths must be on one line.", 2)
        print(*settings, sep="\n")
        return

    dry_run, swift_args = read_options(argv, env)
    recipe_data = read_recipe(env, Path(env["WM_ROOT"]))
    output = output_directory(env)
    if dry_run:
        _, _, command, record = build_launch(env, swift_args, recipe_data, output)
        if order := record["environment"].get("MODEL_PARALLEL_ORDER"):
            print(f"[wm-parallel] order={order}")
        print(shlex.join(command))
        return
    raise SystemExit(train_with_console(env, swift_args, recipe_data, output))


if __name__ == "__main__":
    main()
