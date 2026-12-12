"""AReaL-v2 RL launcher translating wmLLM recipes to AReaL-v2 CLI invocations."""

from __future__ import annotations

import copy
import importlib.metadata
import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import yaml

from ...intervals import translate_intervals
from ..base import BaseRLBackend, LaunchPlan, RLJobSpec, flatten_overrides, register_rl_backend


def resolve_areal_override_dir(env: dict[str, str], recipe: dict[str, Any]) -> Path | None:
    """Return an explicit AReaL source directory override only when configured."""
    explicit = env.get("AREAL_DIR") or recipe.get("areal_dir")
    if explicit:
        return Path(explicit).expanduser().resolve()
    return None


def _installed_areal_version() -> str | None:
    try:
        return importlib.metadata.version("areal")
    except importlib.metadata.PackageNotFoundError:
        return None


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


class ArealRLBackend(BaseRLBackend):
    """Launches wmLLM RL episodes on the version-locked `areal` package."""

    name = "areal"
    runtime_profile = "areal"

    def validate(self, spec: RLJobSpec) -> None:
        super().validate(spec)
        areal_dir = resolve_areal_override_dir(spec.env, spec.recipe)
        if not spec.dry_run:
            if areal_dir is not None:
                if not (areal_dir / "areal").is_dir():
                    raise FileNotFoundError(
                        f"Explicit AREAL_DIR override does not contain package 'areal': {areal_dir}"
                    )
            elif importlib.util.find_spec("areal") is None:
                raise ModuleNotFoundError(
                    "Installed package 'areal' not found in active Python environment. "
                    "Run `bash scripts/env/setup_areal_env.sh` to install the locked version."
                )
        backend_cfg = spec.recipe.get("areal") or {}
        rollout_backend = str((backend_cfg.get("rollout") or {}).get("backend", "sglang:d1p1t1"))
        engine_kind = rollout_backend.split(":", 1)[0]
        if engine_kind not in {"sglang", "vllm"}:
            raise ValueError(
                f"Unsupported AReaL rollout backend {rollout_backend!r}; expected sglang:* or vllm:*"
            )
        if spec.recipe.get("production_strict"):
            wm_root = Path(spec.env.get("WM_ROOT") or Path(__file__).resolve().parents[4]).resolve()
            env_cfg = spec.recipe.get("env") or {}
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

    def _build_areal_config(self, spec: RLJobSpec, wm_root: Path) -> dict[str, Any]:
        areal_cfg = copy.deepcopy(spec.recipe.get("areal") or {})
        areal_cfg.pop("base_config", None)
        for section, interval in (("saver", "save_interval"), ("evaluator", "eval_interval")):
            translate_intervals(areal_cfg.get(section) or {}, {interval: "freq_steps"})

        env_cfg = spec.recipe.get("env") or {}
        proto_cfg = spec.recipe.get("protocol") or {}
        ctx_cfg = spec.recipe.get("context") or {}
        reward_cfg = spec.recipe.get("reward") or {}

        exp_name = str(areal_cfg.get("experiment_name") or "wmllm-rl")
        trial_name = str(spec.env.get("SWANLAB_EXP_NAME") or areal_cfg.get("trial_name") or "trial1")
        fileroot = str(spec.save_dir)
        model_path = str(spec.model_dir)

        defaults: dict[str, Any] = {
            "experiment_name": exp_name,
            "trial_name": trial_name,
            "tokenizer_path": model_path,
            "cluster": {
                "fileroot": fileroot,
                "name_resolve": {
                    "type": "nfs",
                    "nfs_record_root": str(spec.save_dir / "name_resolve"),
                },
            },
            "actor": {
                "path": model_path,
                "experiment_name": exp_name,
                "trial_name": trial_name,
            },
            "rollout": {
                "experiment_name": exp_name,
                "trial_name": trial_name,
                "fileroot": fileroot,
                "tokenizer_path": model_path,
            },
            "sglang": {
                "model_path": model_path,
            },
            "saver": {
                "experiment_name": exp_name,
                "trial_name": trial_name,
                "fileroot": fileroot,
            },
            "recover": {
                "experiment_name": exp_name,
                "trial_name": trial_name,
                "fileroot": fileroot,
            },
            "evaluator": {
                "experiment_name": exp_name,
                "trial_name": trial_name,
                "fileroot": fileroot,
            },
            "stats_logger": {
                "experiment_name": exp_name,
                "trial_name": trial_name,
                "fileroot": fileroot,
            },
            "perf_tracer": {
                "experiment_name": exp_name,
                "trial_name": trial_name,
                "fileroot": fileroot,
            },
            "wm_env_backend": str(env_cfg.get("backend", "mock")),
            "wm_verifier": str(env_cfg.get("verifier", "terminal_binary")),
            "wm_position_unit": str(proto_cfg.get("position_unit", "cm")),
            "wm_think_mode": str(ctx_cfg.get("think_mode", "fast")),
            "wm_max_turns": int(ctx_cfg.get("max_turns", 6)),
            "wm_max_history_turns": int(ctx_cfg.get("max_history_turns", 2)),
            "wm_keep_images_turns": int(ctx_cfg.get("keep_images_for_last_k_turns", 1)),
            "wm_reward_mode": str(reward_cfg.get("mode", "terminal_binary")),
            "wm_trajectory_sink": str(spec.save_dir / "trajectories" / "rollouts.jsonl"),
            "wm_save_rollout_frames": bool(env_cfg.get("save_rollout_frames", False)),
            "wm_production_strict": bool(spec.recipe.get("production_strict", False)),
        }
        if task_manifest := env_cfg.get("task_manifest"):
            manifest_path = Path(task_manifest)
            if not manifest_path.is_absolute():
                manifest_path = (wm_root / manifest_path).resolve()
            defaults["wm_task_manifest"] = str(manifest_path)
        if valid_manifest := env_cfg.get("valid_task_manifest"):
            valid_path = Path(valid_manifest)
            if not valid_path.is_absolute():
                valid_path = (wm_root / valid_path).resolve()
            defaults["wm_valid_task_manifest"] = str(valid_path)
        if prompt_file := proto_cfg.get("robot_prompt_file"):
            prompt_path = Path(prompt_file)
            if not prompt_path.is_absolute():
                prompt_path = (wm_root / prompt_path).resolve()
            defaults["wm_robot_prompt_file"] = str(prompt_path)
        if max_pixels := ctx_cfg.get("max_pixels"):
            defaults["wm_max_pixels"] = int(max_pixels)

        merged = _deep_merge(defaults, areal_cfg)
        merged["trial_name"] = trial_name
        merged["actor"]["path"] = model_path
        merged["tokenizer_path"] = model_path
        merged["cluster"]["fileroot"] = fileroot
        merged["sglang"]["model_path"] = model_path
        merged["rollout"]["fileroot"] = fileroot
        merged["rollout"]["tokenizer_path"] = model_path
        if "gconfig" in merged and isinstance(merged["gconfig"], dict):
            merged["actor"].setdefault("max_new_tokens", merged["gconfig"].get("max_new_tokens", 512))
            merged["actor"].setdefault("temperature", merged["gconfig"].get("temperature", 1.0))
        if "seed" in merged:
            merged["sglang"].setdefault("random_seed", merged["seed"])
        if lr := spec.env.get("LEARNING_RATE"):
            merged.setdefault("actor", {}).setdefault("optimizer", {})["lr"] = (
                lr if spec.dry_run else float(lr)
            )
        if seed := spec.env.get("SEED"):
            merged["seed"] = int(seed)
            merged["sglang"]["random_seed"] = int(seed)
        if not merged["actor"].get("scheduling_spec"):
            merged["actor"]["scheduling_spec"] = [
                {
                    "task_type": "worker",
                    "port_count": 2,
                    "gpu": 1,
                    "mem": 32,
                    "cmd": "python3 -m areal.infra.rpc.rpc_server",
                }
            ]
        if not merged["rollout"].get("scheduling_spec"):
            merged["rollout"]["scheduling_spec"] = [
                {
                    "task_type": "worker",
                    "port_count": 2,
                    "gpu": 1,
                    "mem": 32,
                    "cmd": "python3 -m areal.infra.rpc.rpc_server",
                }
            ]
        return merged

    def build_launch(self, spec: RLJobSpec) -> LaunchPlan:
        self.validate(spec)
        wm_root = Path(spec.env.get("WM_ROOT") or Path(__file__).resolve().parents[4]).resolve()
        areal_dir = resolve_areal_override_dir(spec.env, spec.recipe)
        areal_cfg = self._build_areal_config(spec, wm_root)

        base_cfg = (spec.recipe.get("areal") or {}).get("base_config")
        generated_files: list[Path] = []
        cli_args: list[str] = [sys.executable, "-m", "wmllm.trainer.backends.areal.entry"]

        if base_cfg:
            base_path = Path(base_cfg)
            if not base_path.is_absolute():
                base_path = (wm_root / base_path).resolve()
            cli_args.extend(["--config", str(base_path)])
            cli_args.extend(flatten_overrides(areal_cfg))
        else:
            config_path = spec.save_dir / "areal_config.yaml"
            cli_args.extend(["--config", str(config_path)])
            if spec.dry_run:
                cli_args.extend(flatten_overrides(areal_cfg))
            else:
                config_path.parent.mkdir(parents=True, exist_ok=True)
                config_path.write_text(
                    yaml.safe_dump(areal_cfg, sort_keys=False, allow_unicode=True),
                    encoding="utf-8",
                )
                generated_files.append(config_path)

        cli_args.extend(spec.backend_args)

        existing_pp = spec.env.get("PYTHONPATH", "")
        pythonpath_parts = [str(wm_root)]
        if areal_dir is not None:
            pythonpath_parts.append(str(areal_dir))
        if existing_pp:
            pythonpath_parts.append(existing_pp)

        env_overrides = {
            "PYTHONPATH": os.pathsep.join(dict.fromkeys(p for p in pythonpath_parts if p)),
            "AREAL_VLM_ALIGN_SGLANG": spec.env.get("AREAL_VLM_ALIGN_SGLANG", "true"),
        }
        if areal_dir is not None:
            env_overrides["AREAL_DIR"] = str(areal_dir)
        pkg_ver = _installed_areal_version()
        return LaunchPlan(
            backend=self.name,
            cwd=wm_root,
            command=tuple(cli_args),
            env_overrides=env_overrides,
            generated_files=tuple(generated_files),
            audit_extra={
                "areal_source": str(areal_dir) if areal_dir is not None else f"package:areal=={pkg_ver or 'locked'}",
                "areal_version": pkg_ver,
                "rollout_backend": (areal_cfg.get("rollout") or {}).get("backend"),
                "actor_backend": (areal_cfg.get("actor") or {}).get("backend"),
                "wm_env_backend": areal_cfg["wm_env_backend"],
                "wm_verifier": areal_cfg["wm_verifier"],
            },
        )


register_rl_backend(ArealRLBackend())
