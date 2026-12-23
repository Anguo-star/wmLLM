"""Unified RL training CLI for wmLLM (invoked by scripts/train/run_rl.sh).

Dispatches to pluggable external backends (wmllm/trainer/backends/areal default; verl and
swift reserved) while keeping recipes, protocols, verification, and audit records
centralized inside wmllm.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import sys
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

import wmllm.trainer.backends  # noqa: E402,F401 - register built-in backends
from wmllm.trainer.backends.base import (  # noqa: E402
    ConsoleLog,
    LaunchPlan,
    RLJobSpec,
    fail,
    get_rl_backend,
    list_rl_backends,
    load_yaml_recipe,
    parse_cli_settings,
    sanitize_env,
    save_launch_record,
)

SETTINGS: set[str] = {
    "RL_BACKEND",
    "RL_CONFIG",
    "TRAIN_CONFIG",
    "CODE_DIR",
    "DATA_DIR",
    "MODELS_DIR",
    "RUNTIME_DIR",
    "WM_RUNTIME",
    "MODEL_DIR",
    "SAVE_DIR",
    "AREAL_DIR",
    "VERL_DIR",
    "SWIFT_DIR",
    "WM_ENV_BACKEND",
    "WM_VERIFIER",
    "WM_POSITION_UNIT",
    "WM_THINK_MODE",
    "WM_MAX_TURNS",
    "WM_REWARD_MODE",
    "WM_TASK_MANIFEST",
    "WM_VALID_TASK_MANIFEST",
    "WM_ROBOT_PROMPT_FILE",
    "WM_SAVE_ROLLOUT_FRAMES",
    "ROBOTWIN_PY_EXECUTABLE",
    "ROBOTWIN_ROOT",
    "LIBERO_PY_EXECUTABLE",
    "LEARNING_RATE",
    "SEED",
    "SWANLAB_PROJECT",
    "SWANLAB_EXP_NAME",
    "SWANLAB_MODE",
    "AREAL_VLM_ALIGN_SGLANG",
}

DEFAULT_RECIPES: dict[str, str] = {
    "areal": "configs/training/rl/defaults/areal_grpo.yaml",
    "verl": "configs/training/rl/defaults/verl_grpo.yaml",
    "swift": "configs/training/rl/defaults/swift_grpo.yaml",
}


def resolve_recipe_path(env: dict[str, str], wm_root: Path) -> tuple[str, Path]:
    explicit = env.get("RL_CONFIG") or env.get("TRAIN_CONFIG")
    if explicit:
        path = Path(explicit)
        if not path.is_absolute():
            path = (wm_root / path).resolve()
        if not path.is_file():
            fail(f"RL TRAIN_CONFIG not found: {path}", 2)
        recipe, _ = load_yaml_recipe(path)
        backend_name = env.get("RL_BACKEND") or str(recipe.get("rl_backend") or "areal")
        return backend_name, path

    backend_name = env.get("RL_BACKEND") or "areal"
    if backend_name not in DEFAULT_RECIPES:
        fail(
            f"Unknown RL_BACKEND={backend_name!r}. Available: {', '.join(list_rl_backends())}",
            2,
        )
    path = (wm_root / DEFAULT_RECIPES[backend_name]).resolve()
    if not path.is_file():
        fail(f"Default RL recipe not found: {path}", 2)
    return backend_name, path


_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _populate_default_dirs(env: dict[str, str], wm_root: Path) -> dict[str, str]:
    out = dict(env)
    ag_root = Path(out.get("WM_AG_DATA") or wm_root.parent.parent).resolve()
    out.setdefault("WM_ROOT", str(wm_root))
    out.setdefault("CODE_DIR", str(ag_root / "code"))
    out.setdefault("DATA_DIR", str(ag_root / "data"))
    out.setdefault("MODELS_DIR", str(ag_root / "models"))
    rt_default = str(Path(out.get("WM_RUNTIME") or out.get("RUNTIME_DIR") or (ag_root / "wm_runtime")).resolve())
    out.setdefault("WM_RUNTIME", rt_default)
    out.setdefault("RUNTIME_DIR", rt_default)
    return out


def _expand_env_vars(value: Any, env: dict[str, str]) -> Any:
    if isinstance(value, str):
        return _ENV_VAR_RE.sub(lambda m: env.get(m.group(1), m.group(0)), value)
    if isinstance(value, list):
        return [_expand_env_vars(x, env) for x in value]
    if isinstance(value, dict):
        return {k: _expand_env_vars(v, env) for k, v in value.items()}
    return value


def apply_env_overrides_to_recipe(recipe: dict[str, Any], env: dict[str, str]) -> dict[str, Any]:
    """Expand `${DATA_DIR}` / `${MODELS_DIR}` / `${RUNTIME_DIR}` and apply flat CLI/env overrides."""
    merged = _expand_env_vars(json.loads(json.dumps(recipe)), env)
    env_sec = merged.setdefault("env", {})
    proto_sec = merged.setdefault("protocol", {})
    ctx_sec = merged.setdefault("context", {})
    rew_sec = merged.setdefault("reward", {})

    if val := env.get("WM_ENV_BACKEND"):
        env_sec["backend"] = val
    if val := env.get("WM_VERIFIER"):
        env_sec["verifier"] = val
    if val := env.get("WM_TASK_MANIFEST"):
        env_sec["task_manifest"] = val
    if val := env.get("WM_VALID_TASK_MANIFEST"):
        env_sec["valid_task_manifest"] = val
    if val := env.get("WM_SAVE_ROLLOUT_FRAMES"):
        env_sec["save_rollout_frames"] = val.strip().lower() in {"1", "true", "yes"}
    if val := env.get("WM_ROBOT_PROMPT_FILE"):
        proto_sec["robot_prompt_file"] = val
    if val := env.get("WM_POSITION_UNIT"):
        proto_sec["position_unit"] = val
    if val := env.get("WM_THINK_MODE"):
        ctx_sec["think_mode"] = val
    if val := env.get("WM_MAX_TURNS"):
        ctx_sec["max_turns"] = int(val)
    if val := env.get("WM_REWARD_MODE"):
        rew_sec["mode"] = val
    return merged


def check_task_splits(config: dict[str, Any], root: Path) -> None:
    """Check split roles once at startup, without opening images or a simulator."""
    backend = config.get("backend")
    if backend not in {"bimanual_code", "inspatio_mujoco"}:
        return
    from wmllm.env.bimanual_code.env import layout_key

    seeds, positions = set(), set()
    for key, split in (("task_manifest", "train"), ("valid_task_manifest", "validation")):
        if not config.get(key):
            continue
        if config[key] in ("${WM_TASK_MANIFEST}", "${WM_VALID_TASK_MANIFEST}"):
            raise ValueError(f"请指定新批次 {config[key][2:-1]}，不能复用历史 RL 划分")
        path = root / config[key]
        with path.open(encoding="utf-8") as stream:
            count = 0
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                opts, seed = row.get("init_kwargs", {}), row.get("seed")
                labels = opts.get("split"), row.get("metadata", {}).get("split")
                if row.get("env_name", backend) != backend or any(s not in (None, split) for s in labels):
                    raise ValueError(f"Expected {backend} {split} tasks in {path}")
                if type(seed) is not int or opts.get("seed", seed) != seed:
                    raise ValueError(f"Missing or inconsistent seed in {path}")
                scene = opts.get("scenario_name", opts.get("scene_ref"))
                if (scene, seed) in seeds:
                    raise ValueError(f"Repeated RL starting state {scene}, seed {seed} in {path}")
                seeds.add((scene, seed))
                # Legacy manifests can assign different seeds to the same physical layout.
                if backend == "bimanual_code" and "state_0" in opts:
                    layout = layout_key(scene, opts["state_0"])
                    if layout in positions:
                        raise ValueError(f"Repeated RL geometry {scene}, seed {seed} in {path}")
                    positions.add(layout)
                count += 1
            if not count:
                raise ValueError(f"Empty {split} manifest: {path}")


def build_job_spec(
    argv: list[str],
    base_env: dict[str, str],
) -> tuple[RLJobSpec, bool]:
    wm_root = Path(base_env.get("WM_ROOT") or _WM_ROOT).resolve()
    overrides, passthrough, dry_run, show_help = parse_cli_settings(argv, SETTINGS)
    if show_help:
        print(
            "Usage: bash scripts/train/run_rl.sh [--RL_BACKEND=areal] "
            "[--TRAIN_CONFIG=configs/training/rl/robotwin_smoke.yaml] [--dry-run] [--NAME=value]"
        )
        print("Available RL backends:", ", ".join(list_rl_backends()))
        print("RL settings (environment or CLI):")
        print(*(f"  {name}" for name in sorted(SETTINGS)), sep="\n")
        raise SystemExit(0)

    env = _populate_default_dirs({**base_env, **overrides, "WM_ROOT": str(wm_root)}, wm_root)
    backend_name, recipe_path = resolve_recipe_path(env, wm_root)
    raw_recipe, digest = load_yaml_recipe(recipe_path)
    recipe = apply_env_overrides_to_recipe(raw_recipe, env)
    if recipe.get("production_strict"):
        check_task_splits(recipe["env"], wm_root)

    model_str = _expand_env_vars(env.get("MODEL_DIR") or recipe.get("model_dir"), env)
    if not model_str:
        fail("MODEL_DIR is required (pass --MODEL_DIR=... or set model_dir in recipe).", 2)
    save_str = _expand_env_vars(env.get("SAVE_DIR") or recipe.get("save_dir"), env)
    if not save_str:
        runtime_root = Path(env.get("WM_RUNTIME") or (wm_root.parent.parent / "wm_runtime"))
        save_str = str(runtime_root / "outputs" / "rl" / f"{backend_name}_{recipe_path.stem}")

    spec = RLJobSpec(
        backend=backend_name,
        recipe_path=recipe_path,
        recipe_sha256=digest,
        recipe=recipe,
        model_dir=Path(model_str).expanduser().resolve(),
        save_dir=Path(save_str).expanduser().resolve(),
        env=env,
        backend_args=tuple(passthrough),
        dry_run=dry_run,
    )
    return spec, dry_run


def print_recipe_runtime(argv: list[str], base_env: dict[str, str]) -> int:
    """Resolve runtime profile and external repo path before run_rl.sh activates venv."""
    wm_root = Path(base_env.get("WM_ROOT") or _WM_ROOT).resolve()
    overrides, _, _, _ = parse_cli_settings(argv, SETTINGS)
    env = {**base_env, **overrides, "WM_ROOT": str(wm_root)}
    backend_name, recipe_path = resolve_recipe_path(env, wm_root)
    recipe, _ = load_yaml_recipe(recipe_path)
    backend = get_rl_backend(backend_name)
    if backend_name == "swift":
        ext_dir = env.get("SWIFT_DIR") or str(recipe.get("swift_dir") or "")
    else:
        ext_dir = env.get("AREAL_DIR") or str(recipe.get("areal_dir") or "")
    print(backend.runtime_profile)
    print(ext_dir)
    return 0


def build_audit_record(spec: RLJobSpec, plan: LaunchPlan) -> dict[str, Any]:
    return {
        "trainer": "rl",
        "rl_backend": spec.backend,
        "recipe": str(spec.recipe_path),
        "recipe_sha256": spec.recipe_sha256,
        "model_dir": str(spec.model_dir),
        "save_dir": str(spec.save_dir),
        "cwd": str(plan.cwd),
        "command": list(plan.command),
        "python": sys.executable,
        "backend_audit": dict(plan.audit_extra),
        "environment": sanitize_env(
            {**spec.env, **plan.env_overrides},
            SETTINGS
            | {
                "WM_AG_DATA",
                "WM_RUNTIME",
                "WM_RUNTIME_PROFILE",
                "NPROC_PER_NODE",
                "NNODES",
                "NODE_RANK",
                "MASTER_ADDR",
                "MASTER_PORT",
            },
        ),
    }


def main(argv: list[str] | None = None, base_env: dict[str, str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    env = dict(os.environ if base_env is None else base_env)

    if args and args[0] == "--recipe-runtime":
        return print_recipe_runtime(args[1:], env)

    spec, dry_run = build_job_spec(args, env)
    backend = get_rl_backend(spec.backend)
    plan = backend.build_launch(spec)
    audit = build_audit_record(spec, plan)

    if dry_run:
        print(f"[wm-rl] Dry run: backend={spec.backend}, recipe={spec.recipe_path}")
        print(f"[wm-rl] cwd={plan.cwd}")
        print(f"[wm-rl] command={shlex.join(plan.command)}")
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0

    console_dir = spec.save_dir / "logs" / "console"
    console_dir.mkdir(parents=True, exist_ok=True)
    node = int(spec.env.get("NODE_RANK") or "0")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    with NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=console_dir,
        delete=False,
        prefix=f"rl-node-{node:02d}-{timestamp}-",
        suffix=".log",
    ) as log_file:
        launch_env = {**spec.env, **plan.env_overrides}
        console = ConsoleLog(log_file, sys.stdout, launch_env.get("SWANLAB_API_KEY"))
        with redirect_stdout(console), redirect_stderr(console):
            print(f"[wm-rl] Console log: {log_file.name}")
            try:
                if node == 0:
                    audit["console_log"] = log_file.name
                    save_launch_record(audit, spec.save_dir)
                status = console.run(plan.command, plan.cwd, launch_env)
                print(f"[wm-rl] RL exit status: {status}")
                return status
            except SystemExit as exc:
                return exc.code if isinstance(exc.code, int) else 1
            except Exception:
                traceback.print_exc()
                return 1


if __name__ == "__main__":
    raise SystemExit(main())
