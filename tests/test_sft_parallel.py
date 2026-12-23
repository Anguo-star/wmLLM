"""SFT recipe aliases, backend routing and fail-fast parallel settings."""

from itertools import permutations

import pytest

from wmllm.trainer import sft


def resolve(backend, recipe, *args, **overrides):
    env = {"NPROC_PER_NODE": "8", "NNODES": "2", **overrides}
    model = {"model_type": "qwen4_moe", "text_config": {"num_experts": 256}}
    _, native = sft.read_options(list(args), env)
    parallel, plugin = sft.configure_parallelism(
        backend, recipe, env, set(), model, "bf16", sft.native_flags(native)
    )
    return parallel.configured(), env, native, plugin


def test_megatron_routes_all_dimensions_and_keeps_unrelated_arguments():
    recipe = {"parallel": {"tp": 2, "pp": 2, "ep": 4, "etp": 1, "cp": 1, "tp_sp": True, "order": "tp-cp-ep-pp-dp"}}
    settings, env, args, plugin = resolve("megatron", recipe, "--parallel.cp=2", "--seed", "3")
    assert settings == {"tp": 2, "pp": 2, "ep": 4, "etp": 1, "cp": 2, "tp_sp": True, "order": "tp_cp_ep_pp_dp"}
    assert env["MODEL_PARALLEL_ORDER"] == "tp_cp_ep_pp_dp"
    assert "WM_FSDP2_EP_SIZE" not in env
    assert args == ["--seed", "3"] and plugin == "megatron_parallel.py"
    assert recipe == {
        "tensor_model_parallel_size": 2,
        "pipeline_model_parallel_size": 2,
        "expert_model_parallel_size": 4,
        "expert_tensor_parallel_size": 1,
        "context_parallel_size": 2,
        "sequence_parallel": True,
    }


@pytest.mark.parametrize(
    "flag",
    [
        "--parallel.ep",
        "--expert-model-parallel-size",
        "--expert_model_parallel_size",
        "--EXPERT_MODEL_PARALLEL_SIZE",
    ],
)
def test_swift_ep_cli_overrides_env_and_legacy_yaml(flag):
    recipe = {"expert_model_parallel_size": 16, "fsdp": {"fsdp_version": 2, "cpu_ram_efficient_loading": True}}
    settings, env, args, plugin = resolve("swift", recipe, flag, "8", EXPERT_MODEL_PARALLEL_SIZE="4")
    assert settings == {"ep": 8}
    assert env["WM_FSDP2_EP_SIZE"] == "8"
    assert args == [] and plugin == "fsdp2_expert_parallel.py"
    assert recipe == {"experts_impl": "fsdp2_ep", "fsdp": {"fsdp_version": 2, "cpu_ram_efficient_loading": True}}


def test_disabled_ep_keeps_native_fallback():
    recipe = {"parallel": {"ep": 16}, "experts_impl": "padded_grouped_mm"}
    settings, env, args, plugin = resolve("swift", recipe, EXPERT_MODEL_PARALLEL_SIZE="1", WM_FSDP2_EP_SIZE="16")
    assert settings == {"ep": 1}
    assert "WM_FSDP2_EP_SIZE" not in env
    assert args == [] and plugin is None and recipe == {"experts_impl": "padded_grouped_mm"}


@pytest.mark.parametrize("dimension", ["tp", "pp", "vpp", "cp", "etp"])
def test_swift_rejects_unimplemented_sharding(dimension):
    with pytest.raises(ValueError, match=f"parallel.{dimension}"):
        resolve("swift", {"parallel": {dimension: 2}})


@pytest.mark.parametrize(
    "backend,recipe,cli",
    [
        ("swift", {"parallel": ["ep"]}, []),
        ("swift", {"parallel": {"typo": 1}}, []),
        ("swift", {"parallel": {"tp_sp": True}}, []),
        ("swift", {"parallel": {"sp_size": True}}, []),
        ("swift", {"parallel": {"ep": 8, "sp_size": 2}}, []),
        ("swift", {}, ["--SEQUENCE_PARALLEL=true"]),
        ("megatron", {"parallel": {"sp_size": 1}}, []),
        ("megatron", {"parallel": {"tp_sp": 1}}, []),
        ("megatron", {"parallel": {"tp_sp": True, "tp": 1}}, []),
        ("swift", {"parallel": {"ep": 8}, "expert_model_parallel_size": 8}, []),
        ("swift", {"parallel": {"ep": True}}, []),
        ("swift", {"parallel": {"ep": 8}}, []),
        ("swift", {"parallel": {"order": "tp_cp_ep_pp_dp"}}, []),
        ("megatron", {"parallel": {"order": "tp_pp_tp"}}, []),
        ("megatron", {"parallel": {"etp": 0}}, []),
        ("megatron", {"parallel": {"pp": 1, "vpp": 2}}, []),
        ("megatron", {"parallel": {"pp": 2, "vpp": 2}, "pipeline_model_parallel_layout": "custom"}, []),
    ],
)
def test_invalid_parallel_settings_fail_before_launch(backend, recipe, cli):
    with pytest.raises((TypeError, ValueError)):
        resolve(backend, recipe, *cli)


@pytest.mark.parametrize(
    "first, second",
    list(
        permutations(
            [
                "--parallel.ep=8",
                "--EXPERT_MODEL_PARALLEL_SIZE=16",
                "EXPERT_MODEL_PARALLEL_SIZE=4",
                "--expert-model-parallel-size=4",
            ],
            2,
        )
    )
    + [("--parallel.ep=8", "--parallel.ep=8"), ("--parallel.tp=2", "--tensor_model_parallel_size=1")],
)
def test_cli_alias_conflict_is_order_independent(first, second, capsys):
    with pytest.raises(SystemExit) as exc:
        sft.read_options([first, "--", second], {})
    assert exc.value.code == 2
    error = capsys.readouterr().err
    assert "Conflicting parallel options" in error
    assert all(flag.split("=")[0] in error for flag in (first, second))


def test_unknown_flag_and_duplicate_yaml_key():
    with pytest.raises(SystemExit):
        sft.read_options(["--parallel.typo=1"], {})
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        sft.load_yaml("parallel:\n  ep: 16\n  ep: 8\n", {})


@pytest.mark.parametrize("declaration", [{"parallel": {"ep": 8}}, {"expert_model_parallel_size": 8}])
def test_yaml_env_cannot_shadow_other_recipe_keys(declaration):
    setting = "EXPERT_MODEL_PARALLEL_SIZE"
    with pytest.raises(ValueError, match="Specify only one"):
        sft.configure_parallelism("swift", declaration, {setting: "16"}, {setting}, {}, "bf16", set())


def test_swift_sp_size_changes_sample_parallelism():
    recipe = {"parallel": {"sp_size": 2}, "max_global_batch_size": 192}
    settings, env, args, plugin = resolve("swift", recipe)
    assert settings == {"sp_size": 2} and plugin is None and not args
    arguments = sft.swift_batch_arguments(sft.recipe_arguments(recipe, set()), env)
    assert arguments[arguments.index("--gradient_accumulation_steps") + 1] == "24"
    assert arguments[arguments.index("--sequence_parallel_size") + 1] == "2"


def test_legacy_boolean_option_does_not_consume_bare_assignment():
    settings, _, args, _ = resolve("megatron", {}, "--sequence_parallel", "TENSOR_MODEL_PARALLEL_SIZE=2")
    assert settings == {"tp": 2, "tp_sp": True}
    assert not args


def test_help_uses_only_the_public_parallel_names(capsys):
    with pytest.raises(SystemExit) as exc:
        sft.read_options(["--help"], {})
    assert exc.value.code == 0
    text = capsys.readouterr().out
    assert text.count("--parallel.ep") == 1
    assert "EXPERT_MODEL_PARALLEL_SIZE" not in text


def test_ep_selects_only_one_expert_kernel():
    for ep, kernel in [(1, "padded_grouped_mm"), (8, "fsdp2_ep")]:
        recipe = {"parallel": {"ep": ep}, "fsdp": {"fsdp_version": 2, "cpu_ram_efficient_loading": True}}
        _, _, _, plugin = resolve("swift", recipe)
        assert recipe["experts_impl"] == kernel
        assert plugin == ("padded_grouped_mm.py" if ep == 1 else "fsdp2_expert_parallel.py")


def test_megatron_virtual_pipeline():
    recipe = {"parallel": {"pp": 2, "vpp": 1}}
    settings, _, args, _ = resolve("megatron", recipe, "--parallel.vpp=2")
    assert settings == {"pp": 2, "vpp": 2}
    assert not args and recipe["virtual_pipeline_model_parallel_size"] == 2
