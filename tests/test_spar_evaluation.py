"""The same checkpoint must receive the same model inputs via both YAML entry points."""

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.eval.benchmarks import (
    availability,
    distributed,
    model_protocol,
    recipe,
    service,
)
from wmllm.eval.benchmarks.delta_policy import DELTA_CHAT_KWARGS, DeltaPolicy
from wmllm.eval.benchmarks.primitive_policy import PrimitivePolicy
from wmllm.eval.benchmarks.types import BenchmarkError, ExecutionOptions, RunRequest
from wmllm.trainer import eval_benchmarks

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "configs/training/sft/spar"
EVAL = ROOT / "configs/eval/sft/spar"
DELTA = "eef_delta_cm_rad_v1"
CONFIGS = {
    "qwen3_5_9b": ("qwen3_5", 4096, 32),
    "qwen3_8_27b": ("qwen3_5", 5120, 64),
    "qwen4_35b_a3b": ("qwen4_moe", 2048, 40),
}


def _weights(root, family, datasets, step=600):
    checkpoint = root / f"checkpoint-{step}"
    payload = checkpoint / ".hf-1234"
    payload.mkdir(parents=True)
    kind, size, layers = CONFIGS[family]
    metadata = {
        "model_type": kind,
        "text_config": {"hidden_size": size, "num_hidden_layers": layers},
    }
    (payload / "config.json").write_text(json.dumps(metadata))
    (root / "wm_launch.json").write_text(json.dumps({"datasets": datasets}))
    hf = checkpoint / "hf"
    hf.symlink_to(payload.name)
    return str(hf)


def _plan(evaluation):
    env = {
        "EVALUATION_BEFORE_TRAIN": "true",
        "EVALUATION_INTERVAL": "100",
        "EVALUATION_AFTER_TRAIN": "true",
    }
    return eval_benchmarks.build_plan(evaluation, env, {}, ROOT)


@pytest.mark.parametrize(
    "training", sorted(TRAIN.glob("v[1234]_*.yaml")), ids=lambda path: path.stem
)
def test_paired_recipes(training, tmp_path):
    version, family = training.stem.split("_fsdp2")[0].split("_", 1)
    expected = {
        "v1": "spar_steps_v1",
        "v2": "spar_steps_v1",
        "v3": "spar_actions_v3",
        "v4": DELTA,
    }[version]
    standalone = EVAL / f"{'v2' if version == 'v1' else version}_{family}.yaml"
    source = recipe.load_recipe_data(training)
    hf = _weights(tmp_path, family, source["datasets"])
    env = {"MODEL_DIR": hf, "NNODES": "6", "NODE_RANK": "0"}
    direct = recipe.load_recipe(standalone, environ=env)
    plan = _plan(source["evaluation"])
    model_protocol.check_plan(source["datasets"], plan)
    after = recipe.resolve_recipe_data(
        dict(plan["after_train"], model=hf, model_name=direct.environment["MODEL"]),
        environ={},
    )
    assert len(direct.items) == len(after.items) == len(plan["periodic"]) == 8
    assert direct.items == after.items
    assert direct.server_args == after.server_args
    for key in (
        "TP",
        "SERVE_MODE",
        "WM_BENCHMARK_ENABLE_THINKING",
        "WM_SGLANG_START_TIMEOUT",
    ):
        assert direct.environment[key] == after.environment[key]
    for (request, _), entry in zip(direct.items, plan["periodic"], strict=True):
        assert request == dict(entry["request"], model=direct.environment["MODEL"])
        if request["benchmark"] in ("robotwin", "libero"):
            assert request["model_protocol"] == expected
        else:
            assert "model_protocol" not in request
    for other in EVAL.glob("v*.yaml"):
        if other != standalone:
            with pytest.raises(BenchmarkError, match="model_protocol|model_family"):
                recipe.load_recipe(other, environ=env)
    with pytest.raises(BenchmarkError, match="model_protocol"):
        plan["after_train"]["tasks"][2].pop("model_protocol")
        model_protocol.check_plan(source["datasets"], plan)


def test_ckpt_selection_symlink_and_separate_config(tmp_path):
    yaml = EVAL / "v4_qwen3_5_9b.yaml"
    data = {"train": [{"type": "spar_v4"}]}
    plan = _plan({"after_train_options": {"config": str(yaml)}})
    assert plan["after_train"]["model_family"] == "qwen3_5_9b"
    model_protocol.check_plan(data, plan)
    first = _weights(tmp_path, "qwen3_5_9b", data, 400)
    second = _weights(tmp_path, "qwen3_5_9b", data, 800)
    link = tmp_path / "latest"
    link.symlink_to(first)
    env = {"MODEL_DIR": str(link)}
    start = recipe.load_recipe(yaml, environ=env).execution.run_key
    assert (
        start
        == recipe.load_recipe(yaml, environ={"MODEL_DIR": first}).execution.run_key
    )
    link.unlink()
    link.symlink_to(second)
    assert start != recipe.load_recipe(yaml, environ=env).execution.run_key
    assert (
        recipe.load_recipe(yaml, environ=dict(env, RUN_KEY="manual")).execution.run_key
        == "manual"
    )
    with pytest.raises(BenchmarkError, match="model_protocol"):
        recipe.resolve_recipe_data(
            {"tasks": [{"task": "robotwin", "protocol": "nanoastra", "all": True}]},
            environ=env,
        )
    (tmp_path / "wm_launch.json").unlink()
    with pytest.raises(BenchmarkError, match="wm_launch.json"):
        recipe.load_recipe(yaml, environ=env)


def test_protocol_identity_and_invalid_combinations():
    request = RunRequest("robotwin", "nanoastra", config="paused")
    opts = ExecutionOptions(run_key="compare")
    versions = [
        replace(request, model_protocol=p)
        for p in ("native", *model_protocol.SPAR_PROTOCOLS)
    ]
    assert len({availability.config_fingerprint(r) for r in versions}) == 4
    assert (
        len(
            {
                distributed.resolve_run_id(SimpleNamespace(request=r), opts)
                for r in versions
            }
        )
        == 4
    )
    assert len({model_protocol.policy_fingerprint(r) for r in versions[1:]}) == 3
    assert (
        len(
            {
                model_protocol.policy_fingerprint(replace(r, benchmark="libero"))
                for r in versions[1:]
            }
        )
        == 3
    )
    for params in (
        {"purpose": "official"},
        {"config": "streaming"},
        {"execution_mode": "rua-sim"},
    ):
        with pytest.raises(BenchmarkError):
            service.validate(replace(versions[-1], **params))
    with pytest.raises(BenchmarkError):
        service.validate(RunRequest("erqa", "official", model_protocol=DELTA))


def _profile():
    return {
        "task": "Lift.",
        "embodiment": "Franka",
        "arms": ("arm",),
        "frame": "+z up",
        "reference_point": "EEF",
        "width_cm": 8,
        "cameras": {"ext1": "overview", "wrist": "wrist"},
    }


def _state():
    return {
        "arm": {"x": 1, "y": 2.3, "z": 4, "roll": 0, "pitch": 0, "yaw": 1.57},
        "gripper": {"width": 4},
    }


def _images():
    return {
        k: {"type": "image_url", "image_url": {"url": k}} for k in ("wrist", "ext1")
    }


def test_control_history_wire_and_strict_reply():
    policy = DeltaPolicy(**_profile())
    assert policy.system.startswith("[ROBOT_CONTROL]") and policy.system.endswith(
        "## TASK\nLift."
    )
    assert (
        DELTA_CHAT_KWARGS["enable_thinking"]
        and DELTA_CHAT_KWARGS["reasoning_effort"] == "medium"
    )
    for i in range(6):
        messages = policy.messages(_state(), _images())
        assert len(messages) == 2 + 2 * min(i, 3)
        parts = messages[-1]["content"]
        assert parts[0]["text"] == (
            json.dumps(_state()) + "\n\nThe current camera frames follow. "
            "End your response with one json block containing the next action.[ext1]"
        )
        assert [part["image_url"]["url"] for part in parts[1::2]] == ["ext1", "wrist"]
        parsed = policy.parse('go\n</think>\n\n```json\n{"arm":{"z":0.1}}\n```')
        assert parsed["arm"]["z"] == 0.1 and parsed["gripper"]["width"] == 0
        assert policy.history[-1][1]["content"].startswith(
            "<think>\ngo\n</think>\n\n```json"
        )
    before = list(policy.history)
    for bad in (
        '{"steps":[]}',
        '{"arm":{"z":1,"z":0}}',
        "<think>bad",
        "x</think>y</think>{}",
        "[]",
    ):
        policy.messages(_state(), _images())
        with pytest.raises(ValueError):
            policy.parse(bad)
    assert list(policy.history) == before
    with pytest.raises(ValueError):
        policy.messages(_state(), {"wrist": {}})
    with pytest.raises(ValueError):
        policy.messages(dict(_state(), gripper={"width": 9}), _images())
    assert policy.parse("{}")["arm"]["y"] == 0


def test_old_models_keep_distinct_training_targets():
    one = PrimitivePolicy("spar_steps_v1", **_profile())
    stage = PrimitivePolicy("spar_actions_v3", **_profile())
    delta = DeltaPolicy(**_profile())
    replies = [
        '{"progress":"lift","steps":[{"arm":["move z +5"]}]}',
        '{"subtask":"lift","actions":[{"arm":["gripper close"]},{"arm":["move z +5"]}]}',
        '{"arm":{"z":5}}',
    ]
    for i, policy in enumerate((one, stage, delta)):
        for j, answer in enumerate(replies):
            messages = policy.messages(_state(), _images())
            if i < 2:
                assert "TASK: Lift." in messages[-1]["content"][-1]["text"]
                assert '"measured_opening":0.5' in messages[-1]["content"][-1]["text"]
            if i == j:
                assert policy.parse(answer)
            else:
                with pytest.raises(ValueError):
                    policy.parse(answer)


@pytest.mark.parametrize("family", CONFIGS)
def test_primitive_history_prefix(tmp_path, monkeypatch, family):
    model = _weights(tmp_path, family, {"train": [{"type": "spar"}]})
    monkeypatch.setenv("MODEL_DIR", model)
    policy = PrimitivePolicy("spar_steps_v1", **_profile())
    text = '{"progress":"lift","steps":[{"arm":["move z +5"]}]}'
    policy.messages(_state(), _images())
    policy.parse(text)
    assistant = policy.messages(_state(), _images())[2]
    if family == "qwen3_5_9b":
        assert assistant["content"] == "<think>\n\n</think>\n\n" + text
        assert assistant["reasoning_content"] == ""
    else:
        assert assistant == {"role": "assistant", "content": text}


def test_periodic_serves_active_template_only(monkeypatch, tmp_path):
    data = {"train": [{"type": "spar"}]}
    model = _weights(tmp_path, "qwen3_5_9b", data)
    request = {
        "task": "robotwin",
        "protocol": "nanoastra",
        "model_protocol": "spar_steps_v1",
        "all": True,
    }
    plan = _plan({"tasks": [request]})
    monkeypatch.setenv("MODEL_DIR", "/wrong")
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    captured = {}

    def inspect(command, clean, timeout):
        captured.update(recipe.load_recipe(command[-1], environ=clean).environment)

    monkeypatch.setattr(eval_benchmarks, "_supervise", inspect)
    eval_benchmarks._run_node(
        plan,
        plan["periodic"],
        eval_benchmarks.Endpoint(
            "http://127.0.0.1:8000/v1", eval_benchmarks.MODEL, "EMPTY"
        ),
        "0",
        tmp_path,
        "periodic",
        "test",
        1e12,
        model_dir=model,
    )
    assert captured["MODEL_DIR"] == model
    assert captured["SERVE_MODE"] == "none"


def test_export_sharded_weights_without_a_training_process(tmp_path):
    torch = pytest.importorskip("torch")
    from torch.distributed.checkpoint import save

    from wmllm.trainer.export_hf import _restore_model

    directory = tmp_path / "pytorch_model_fsdp_0"
    reference = torch.nn.Linear(3, 2, dtype=torch.float32)
    save({"model": reference.state_dict()}, checkpoint_id=directory)
    with torch.device("meta"):
        restored = torch.nn.Linear(3, 2, dtype=torch.bfloat16)
        wrong_shape = torch.nn.Linear(3, 4)
        wrong_keys = torch.nn.Linear(3, 2, bias=False)
    _restore_model(restored, directory)
    for a, b in zip(restored.parameters(), reference.parameters(), strict=True):
        assert a.device.type == "cpu" and a.dtype == b.dtype and torch.equal(a, b)
    with pytest.raises(ValueError, match="shape"):
        _restore_model(wrong_shape, directory)
    with pytest.raises(ValueError, match="base model"):
        _restore_model(wrong_keys, directory)


def test_detached_export_does_not_publish_partial_or_overwrite_existing(tmp_path, monkeypatch):
    from wmllm.trainer import export_hf

    checkpoint = tmp_path / "checkpoint-400"
    model = tmp_path / "Qwen3.5-9B"
    model.mkdir()
    (model / "config.json").write_text("{}")
    (tmp_path / "wm_launch.json").write_text(
        json.dumps({"backend": "swift", "model_dir": "/cloud/Qwen3.5-9B"})
    )
    shards = checkpoint / "pytorch_model_fsdp_0"
    shards.mkdir(parents=True)
    (checkpoint / "trainer_state.json").write_text('{"global_step": 400}')
    with pytest.raises(ValueError, match="metadata"):
        export_hf.export_checkpoint(checkpoint, model)
    (shards / ".metadata").touch()
    (shards / "rank.distcp").write_bytes(b"original")
    with pytest.raises(ValueError, match="model-dir"):
        export_hf.export_checkpoint(checkpoint, tmp_path)

    def incomplete(base, directory, output):
        assert base == model and directory == shards
        (output / "model.safetensors").touch()

    monkeypatch.setattr(export_hf, "_export", incomplete)
    with pytest.raises(ValueError, match="Incomplete"):
        export_hf.export_checkpoint(checkpoint, model)
    assert not (checkpoint / "hf").exists()
    assert not list(checkpoint.glob(".hf-*"))

    def complete(base, directory, output):
        incomplete(base, directory, output)
        for name in ("config", "generation_config", "processor_config", "tokenizer"):
            (output / f"{name}.json").write_text("{}")

    monkeypatch.setattr(export_hf, "_export", complete)
    target = export_hf.export_checkpoint(checkpoint, model)
    assert target == checkpoint / "hf" and not target.readlink().is_absolute()
    monkeypatch.setattr(export_hf, "_export", incomplete)
    assert export_hf.export_checkpoint(checkpoint) == target
    assert (shards / "rank.distcp").read_bytes() == b"original"
    (target / "model.safetensors").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        export_hf.export_checkpoint(checkpoint, model)


@pytest.mark.parametrize("variant", ["spar_only", "spar_honey_vqa"])
@pytest.mark.parametrize("step", [400, 800])
def test_shared_v4_recipe_follows_training_experiment(tmp_path, variant, step):
    experiment = f"v4_qwen3_5_9b_fsdp2_bf16_{variant}"
    version = tmp_path / "alias/v0-20261225-173340"
    datasets = {"train": [{"type": "spar_v4"}]}
    hf = _weights(version, "qwen3_5_9b", datasets, step)
    (version / "wm_launch.json").write_text(json.dumps({
        "datasets": datasets, "save_dir": str(tmp_path / experiment), "recipe": "/train/common.yaml",
    }))
    alias = tmp_path / "latest"
    alias.symlink_to(hf)
    keys = set()
    for path in (hf, str(alias)):
        config = recipe.load_recipe(EVAL / "v4_qwen3_5_9b.yaml", environ={"MODEL_DIR": path})
        options = config.execution
        assert (options.layout, options.name, options.iter) == ("named", experiment, f"iter-{step}")
        assert options.checkpoint == path
        assert options.checkpoint_identity == str(Path(hf).resolve())
        assert config.environment["WM_BENCHMARK_CHECKPOINT_IDENTITY"] == options.checkpoint_identity
        keys.add(options.run_key)
    assert len(keys) == 1
