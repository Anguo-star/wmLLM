"""Lightweight ms-swift GRPO RL backend adapter (`swift rlhf --rlhf_type grpo`).

Reuses `wmllm.reward` via `orm_plugin.py` and single-source prompt rendering from
`prepare_swift_grpo_dataset`, enabling fast single/multi-GPU GRPO without Ray overhead.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

from ...intervals import translate_intervals
from ..base import BaseRLBackend, LaunchPlan, RLJobSpec, register_rl_backend
from .orm_plugin import prepare_swift_grpo_dataset


def resolve_swift_override_dir(env: dict[str, str], recipe: dict[str, Any]) -> Path | None:
    """Return an explicit ms-swift source directory override only when configured."""
    explicit = env.get("SWIFT_DIR") or recipe.get("swift_dir")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return None


def _installed_swift_version() -> str | None:
    try:
        return importlib.metadata.version("ms-swift")
    except importlib.metadata.PackageNotFoundError:
        return None


def _format_cli_val(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    return str(val)


class SwiftRLBackend(BaseRLBackend):
    """Translates wmLLM RL recipes to `ms-swift` `swift.cli.rlhf --rlhf_type grpo`."""

    name = "swift"
    runtime_profile = "swift"

    def validate(self, spec: RLJobSpec) -> None:
        super().validate(spec)
        swift_dir = resolve_swift_override_dir(spec.env, spec.recipe)
        if not spec.dry_run:
            if swift_dir is not None:
                if not (swift_dir / "swift").is_dir():
                    raise FileNotFoundError(
                        f"Explicit SWIFT_DIR override does not contain package 'swift': {swift_dir}"
                    )
            elif importlib.util.find_spec("swift") is None:
                raise ModuleNotFoundError(
                    "Installed package 'ms-swift' (`swift`) not found in active Python environment. "
                    "Run `bash scripts/env/setup_swift_env.sh` to install the locked version."
                )
        swift_cfg = spec.recipe.get("swift") or {}
        env_cfg = spec.recipe.get("env") or {}
        has_manifest = bool(env_cfg.get("task_manifest"))
        has_dataset = bool(swift_cfg.get("dataset"))
        if not has_manifest and not has_dataset:
            raise ValueError(
                "RL_BACKEND=swift requires either `env.task_manifest` (TaskSpec JSONL) "
                "or `swift.dataset` in the recipe."
            )
        if spec.recipe.get("production_strict"):
            wm_root = Path(spec.env.get("WM_ROOT") or Path(__file__).resolve().parents[4]).resolve()
            if not env_cfg.get("task_manifest") or not env_cfg.get("valid_task_manifest"):
                raise ValueError(
                    "production_strict=true requires explicit `env.task_manifest` and `env.valid_task_manifest`."
                )
            for key_n in ("task_manifest", "valid_task_manifest"):
                p_chk = Path(str(env_cfg[key_n]))
                if not p_chk.is_absolute():
                    p_chk = (wm_root / p_chk).resolve()
                if not p_chk.is_file():
                    raise FileNotFoundError(f"Production RL manifest `{key_n}` not found: {p_chk}")

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan:
        self.validate(spec)
        wm_root = Path(spec.env.get("WM_ROOT") or Path(__file__).resolve().parents[4]).resolve()
        swift_dir = resolve_swift_override_dir(spec.env, spec.recipe)
        plugin_path = (wm_root / "wmllm" / "trainer" / "backends" / "swift" / "orm_plugin.py").resolve()

        env_cfg = spec.recipe.get("env") or {}
        proto_cfg = spec.recipe.get("protocol") or {}
        ctx_cfg = spec.recipe.get("context") or {}
        swift_cfg = dict(spec.recipe.get("swift") or {})
        translate_intervals(swift_cfg)

        pos_unit = str(proto_cfg.get("position_unit", "cm"))
        think_mode = str(ctx_cfg.get("think_mode", "fast"))
        prompt_file = proto_cfg.get("robot_prompt_file")
        resolved_prompt = None
        if prompt_file:
            p = Path(prompt_file)
            resolved_prompt = p if p.is_absolute() else (wm_root / p).resolve()

        generated_files: list[Path] = []
        train_datasets: list[str] = []
        val_datasets: list[str] = []

        if task_manifest := env_cfg.get("task_manifest"):
            m_path = Path(task_manifest)
            if not m_path.is_absolute():
                m_path = (wm_root / m_path).resolve()
            compiled_train = spec.save_dir / "swift_grpo_train.jsonl"
            if not spec.dry_run:
                prepare_swift_grpo_dataset(
                    m_path,
                    compiled_train,
                    position_unit=pos_unit,
                    think_mode=think_mode,
                    robot_prompt_file=resolved_prompt,
                )
                generated_files.append(compiled_train)
            train_datasets.append(str(compiled_train))

        if valid_manifest := env_cfg.get("valid_task_manifest"):
            v_path = Path(valid_manifest)
            if not v_path.is_absolute():
                v_path = (wm_root / v_path).resolve()
            compiled_val = spec.save_dir / "swift_grpo_val.jsonl"
            if not spec.dry_run:
                prepare_swift_grpo_dataset(
                    v_path,
                    compiled_val,
                    position_unit=pos_unit,
                    think_mode=think_mode,
                    robot_prompt_file=resolved_prompt,
                )
                generated_files.append(compiled_val)
            val_datasets.append(str(compiled_val))

        raw_ds = swift_cfg.pop("dataset", None)
        if isinstance(raw_ds, list):
            train_datasets.extend(str(x) for x in raw_ds)
        elif raw_ds:
            train_datasets.append(str(raw_ds))

        raw_val_ds = swift_cfg.pop("val_dataset", None)
        if isinstance(raw_val_ds, list):
            val_datasets.extend(str(x) for x in raw_val_ds)
        elif raw_val_ds:
            val_datasets.append(str(raw_val_ds))

        reward_funcs = swift_cfg.pop("reward_funcs", None) or ["wmllm_fineart"]
        if isinstance(reward_funcs, str):
            reward_funcs = [reward_funcs]

        if "train_type" in swift_cfg and "tuner_type" not in swift_cfg:
            swift_cfg["tuner_type"] = swift_cfg.pop("train_type")
        if lr := spec.env.get("LEARNING_RATE"):
            swift_cfg["learning_rate"] = lr
        if seed := spec.env.get("SEED"):
            swift_cfg["seed"] = int(seed)

        swift_cfg.setdefault("torch_dtype", "bfloat16")
        swift_cfg.setdefault("num_generations", 4)
        swift_cfg.setdefault("max_completion_length", 384)
        swift_cfg.setdefault("use_vllm", False)

        nnodes = int(spec.env.get("NNODES") or spec.env.get("WM_RL_NNODES") or "1")
        nproc = int(
            spec.env.get("NPROC_PER_NODE")
            or spec.env.get("WM_RL_GPUS_PER_NODE")
            or "1"
        )
        node_rank = int(spec.env.get("NODE_RANK") or "0")
        master_addr = spec.env.get("MASTER_ADDR") or "127.0.0.1"
        master_port = spec.env.get("MASTER_PORT") or "29500"

        if nnodes > 1 or nproc > 1:
            cmd: list[str] = [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nnodes={nnodes}",
                f"--nproc_per_node={nproc}",
                f"--node_rank={node_rank}",
                f"--master_addr={master_addr}",
                f"--master_port={master_port}",
                "-m",
                "swift.cli.rlhf",
            ]
        else:
            cmd = [sys.executable, "-m", "swift.cli.rlhf"]

        cmd.extend(
            [
                "--rlhf_type",
                "grpo",
                "--model",
                str(spec.model_dir),
                "--output_dir",
                str(spec.save_dir),
                "--external_plugins",
                str(plugin_path),
                "--reward_funcs",
                *[str(r) for r in reward_funcs],
                "--dataset",
                *train_datasets,
            ]
        )
        if val_datasets:
            cmd.extend(["--val_dataset", *val_datasets])

        for key, val in swift_cfg.items():
            if val is None:
                continue
            flag = f"--{key}"
            if isinstance(val, list | tuple):
                cmd.append(flag)
                cmd.extend(_format_cli_val(v) for v in val)
            else:
                cmd.extend([flag, _format_cli_val(val)])

        cmd.extend(spec.backend_args)

        existing_pp = spec.env.get("PYTHONPATH", "")
        pp_parts = [str(wm_root)]
        if swift_dir is not None:
            pp_parts.append(str(swift_dir))
        if existing_pp:
            pp_parts.append(existing_pp)

        env_overrides = {
            "PYTHONPATH": os.pathsep.join(dict.fromkeys(p for p in pp_parts if p)),
            "WM_POSITION_UNIT": pos_unit,
            "WM_THINK_MODE": think_mode,
        }
        if swift_dir is not None:
            env_overrides["SWIFT_DIR"] = str(swift_dir)
        pkg_ver = _installed_swift_version()
        return LaunchPlan(
            backend=self.name,
            cwd=wm_root,
            command=tuple(cmd),
            env_overrides=env_overrides,
            generated_files=tuple(generated_files),
            audit_extra={
                "swift_source": str(swift_dir) if swift_dir is not None else f"package:ms-swift=={pkg_ver or 'locked'}",
                "swift_version": pkg_ver,
                "orm_plugin": str(plugin_path),
                "reward_funcs": list(reward_funcs),
                "train_datasets": train_datasets,
            },
        )


register_rl_backend(SwiftRLBackend())
