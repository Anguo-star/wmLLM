"""Training parallelism for SFT. No torch or backend imports during launcher preflight."""

import re
from dataclasses import asdict, dataclass, field, fields


def _native(flag):
    return field(default=None, metadata={"flag": flag})


def _parse(name, raw):
    if name == "order":
        dims = str(raw).lower().replace("-", "_").split("_")
        if len(set(dims)) != len(dims) or set(dims) - {"tp", "cp", "ep", "pp", "dp"}:
            raise ValueError("Invalid parallel.order. Use distinct dimensions, e.g. tp_cp_ep_pp_dp.")
        return "_".join(dims)
    if name == "tp_sp":
        if str(raw).lower() not in ("true", "false"):
            raise ValueError("parallel.tp_sp must be true or false.")
        return str(raw).lower() == "true"
    if not re.fullmatch(r"[1-9][0-9]*", str(raw)):
        raise ValueError(f"parallel.{name} must be a positive integer.")
    return int(raw)


@dataclass(frozen=True)
class ParallelConfig:
    """None leaves the backend default untouched. SP size and TP-local SP have distinct meanings."""

    tp: int | None = _native("tensor_model_parallel_size")
    pp: int | None = _native("pipeline_model_parallel_size")
    vpp: int | None = _native("virtual_pipeline_model_parallel_size")
    cp: int | None = _native("context_parallel_size")
    ep: int | None = _native("expert_model_parallel_size")
    etp: int | None = _native("expert_tensor_parallel_size")
    sp_size: int | None = _native("sequence_parallel_size")
    tp_sp: bool | None = _native("sequence_parallel")
    order: str | None = _native("model_parallel_order")

    def configured(self):
        return {k: v for k, v in asdict(self).items() if v is not None}

    @classmethod
    def resolve(cls, recipe, env, recipe_env=()):
        """Consume flat and nested YAML. The launcher already overlays CLI on the external environment."""
        block = recipe.pop("parallel", {})
        if not isinstance(block, dict):
            raise TypeError("parallel must be a mapping.")
        if unknown := block.keys() - _FLAGS.keys():
            raise ValueError(f"Unknown parallel settings {list(unknown)}. Choose from {', '.join(_FLAGS)}.")

        values = {}
        for key, flag in _FLAGS.items():
            setting = flag.upper()
            if sum((key in block, flag in recipe, setting in recipe_env)) > 1:
                raise ValueError(f"Specify only one of parallel.{key}, {flag} and ENV.{setting}.")
            if key in block or flag in recipe or setting in env:
                default = recipe.pop(flag, block.get(key))
                raw = env.get(setting, default)
                if key == "order" and raw == "":
                    continue
                values[key] = _parse(key, raw)
        return cls(**values)


# The field names are the public interface. Native spellings are compatibility inputs only.
_FLAGS = {f.name: f.metadata["flag"] for f in fields(ParallelConfig)}
PARALLEL_OPTIONS = {
    option: flag.upper() for name, flag in _FLAGS.items() for option in (f"parallel.{name}", flag, flag.upper())
}
PARALLEL_HELP = ", ".join(f"--parallel.{key}" for key in _FLAGS)


def _megatron(config, recipe, env, model, precision, native_flags):
    if config.sp_size is not None:
        raise ValueError("parallel.sp_size requires Swift. Megatron uses parallel.tp_sp (true/false).")
    if "fsdp" in recipe or "fsdp" in native_flags:
        raise ValueError("The Swift fsdp block requires TRAIN_BACKEND=swift.")
    if (config.vpp or 1) > 1:
        if (config.pp or 1) == 1:
            raise ValueError("Megatron parallel.vpp > 1 requires parallel.pp > 1.")
        if "pipeline_model_parallel_layout" in recipe or "pipeline_model_parallel_layout" in native_flags:
            raise ValueError("Set either parallel.vpp or pipeline_model_parallel_layout, not both.")
    if config.tp_sp and (config.tp or 1) == 1:
        raise ValueError("Megatron parallel.tp_sp=true requires parallel.tp > 1.")
    for name, value in config.configured().items():
        if name != "order":
            recipe[_FLAGS[name]] = value
    if config.order:
        env["MODEL_PARALLEL_ORDER"] = config.order
        return "megatron_parallel.py"


def _swift(config, recipe, env, model, precision, native_flags):
    if config.tp_sp is not None:
        raise ValueError("parallel.tp_sp requires Megatron. Swift uses parallel.sp_size (positive integer).")
    if config.order:
        raise ValueError("parallel.order (MODEL_PARALLEL_ORDER) requires TRAIN_BACKEND=megatron.")
    for name in ("tp", "pp", "vpp", "cp", "etp"):
        if (getattr(config, name) or 1) > 1:
            raise ValueError(f"parallel.{name} > 1 requires TRAIN_BACKEND=megatron.")
    if config.sp_size is not None:
        recipe[_FLAGS["sp_size"]] = config.sp_size
    if (config.ep or 1) == 1:
        if recipe.get("experts_impl") == "fsdp2_ep":
            raise ValueError("fsdp2_ep requires parallel.ep > 1. Set experts_impl to the local fallback.")
        # On Torch 2.8 the Qwen4 local kernel must pad empty experts during backward.
        if (
            config.ep == 1
            and model.get("model_type") == "qwen4_moe"
            and "experts_impl" not in recipe
            and "experts_impl" not in native_flags
        ):
            recipe["experts_impl"] = "padded_grouped_mm"
            return "padded_grouped_mm.py"
        return
    return _swift_ep(config, recipe, env, model, precision, native_flags)


def _swift_ep(config, recipe, env, model, precision, native_flags):
    # Each rank reads independent samples. EP only changes the ownership of experts.
    if (config.sp_size or 1) != 1:
        raise ValueError("Swift FSDP2 EP requires parallel.sp_size=1.")
    fsdp = recipe.get("fsdp")
    if (
        model.get("model_type") != "qwen4_moe"
        or precision != "bf16"
        or not isinstance(fsdp, dict)
        or fsdp.get("fsdp_version") != 2
        or fsdp.get("cpu_offload")
        or not fsdp.get("cpu_ram_efficient_loading")
        or env.get("TUNER_TYPE", recipe.get("tuner_type", "full")) != "full"
    ):
        raise ValueError(
            "Swift EP requires Qwen4 MoE full BF16 FSDP2 with CPU RAM efficient loading and no CPU offload."
        )
    world = int(env.get("NNODES", 1)) * int(env.get("NPROC_PER_NODE", 1))
    experts = (model.get("text_config") or {}).get("num_experts")
    ep = config.ep
    if world < 1 or not experts or experts % ep or world % ep:
        raise ValueError(
            f"EP={ep} must divide both world size {world} and {experts} experts. "
            "Use --parallel.ep=8 for one eight-GPU node."
        )
    if recipe.get("experts_impl") not in (None, "fsdp2_ep", "padded_grouped_mm"):
        raise ValueError("parallel.ep > 1 selects fsdp2_ep. Remove the conflicting experts_impl setting.")
    if {"fsdp", "experts_impl", "tuner_type"} & native_flags:
        raise ValueError("Set fsdp, experts_impl and tuner_type in the Swift EP recipe.")
    env["WM_FSDP2_EP_SIZE"] = str(ep)
    recipe["experts_impl"] = "fsdp2_ep"
    print(f"[wm-train] FSDP2 EP={ep} replicas={world // ep} experts/rank={experts // ep}")
    return "fsdp2_expert_parallel.py"


_BACKENDS = {"swift": _swift, "megatron": _megatron}


def configure_parallelism(backend, recipe, env, recipe_env, model, precision, native_flags):
    """Lower one training configuration to native flags and an optional Swift plugin."""
    config = ParallelConfig.resolve(recipe, env, recipe_env)
    env.pop("WM_FSDP2_EP_SIZE", None)
    plugin = _BACKENDS[backend](config, recipe, env, model, precision, native_flags)
    return config, plugin
