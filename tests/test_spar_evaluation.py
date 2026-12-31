"""The same checkpoint must receive the same model inputs via both YAML entry points."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from wmllm.eval.benchmarks import (
    availability,
    distributed,
    model_protocol,
    recipe,
    registry,
    service,
)
from wmllm.eval.benchmarks.delta_policy import DELTA_CHAT_KWARGS, DeltaPolicy
from wmllm.eval.benchmarks.primitive_policy import PrimitivePolicy
from wmllm.eval.benchmarks.types import BenchmarkError, ExecutionOptions, RunRequest
from wmllm.trainer import eval_benchmarks, sft

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "configs/training/sft/spar"
EVAL = ROOT / "configs/eval/sft/spar"
V4_BATCH = EVAL / "v4_qwen3_5_9b_fsdp2_bf16_spar_only.yaml"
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
    "training", sorted(TRAIN.glob("v[1234567]_*.yaml")), ids=lambda path: path.stem
)
def test_paired_recipes(training, tmp_path):
    version, family = training.stem.split("_fsdp2")[0].split("_", 1)
    expected = {
        "v1": "spar_steps_v1",
        "v2": "spar_steps_v1",
        "v3": "spar_actions_v3",
        "v4": DELTA,
        "v5": "eef_delta_cm_rad_v2",
        "v6": "eef_delta_cm_rad_v3",
        "v7": "eef_delta_cm_rad_v4",
    }[version]
    standalone = EVAL / training.name
    source = recipe.load_recipe_data(training)
    hf = _weights(tmp_path, family, source["datasets"])
    env = {"MODEL_DIR": hf, "NNODES": "6", "NODE_RANK": "0", "WM_DOWNLOAD_DIR": str(tmp_path)}
    plan = _plan(source["evaluation"])
    model_protocol.check_plan(source["datasets"], plan)
    after = recipe.resolve_recipe_data(
        dict(plan["after_train"], model=hf, model_name=recipe.model_name(hf)),
        environ={},
    )
    assert len(after.items) == len(plan["periodic"]) == 8
    assert after.environment["TP"] == ("1" if family == "qwen3_5_9b" else "4")
    assert after.environment["SERVE_MODE"] == "tp_pool"
    assert after.environment["WM_BENCHMARK_ENABLE_THINKING"] == "false"
    assert after.environment["WM_SGLANG_START_TIMEOUT"] == str(source["ENV"]["WM_SGLANG_START_TIMEOUT"])
    if version in ("v4", "v5", "v6", "v7"):
        direct = recipe.load_recipe(standalone, environ=env)
        assert direct.execution.iter == "iter-600"
        assert direct.items == after.items
        assert direct.server_args == after.server_args
        for key in ("TP", "SERVE_MODE", "WM_BENCHMARK_ENABLE_THINKING", "WM_SGLANG_START_TIMEOUT"):
            assert direct.environment[key] == after.environment[key]
    for (request, _), entry in zip(after.items, plan["periodic"], strict=True):
        assert request == dict(entry["request"], model=after.environment["MODEL"])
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
    yaml = EVAL / "v4_qwen3_8_27b_fsdp2_bf16_spar_only.yaml"
    data = {"train": [{"type": "spar_v4"}]}
    plan = _plan({"after_train_options": {"config": str(yaml)}})
    assert plan["after_train"]["model_family"] == "qwen3_8_27b"
    model_protocol.check_plan(data, plan)
    first = _weights(tmp_path, "qwen3_8_27b", data, 400)
    second = _weights(tmp_path, "qwen3_8_27b", data, 800)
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
    assert len({availability.config_fingerprint(r) for r in versions}) == 7
    assert (
        len(
            {
                distributed.resolve_run_id(SimpleNamespace(request=r), opts)
                for r in versions
            }
        )
        == 7
    )
    assert len({model_protocol.policy_fingerprint(r) for r in versions[1:]}) == 6
    assert (
        len(
            {
                model_protocol.policy_fingerprint(replace(r, benchmark="libero"))
                for r in versions[1:]
            }
        )
        == 6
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


@pytest.mark.parametrize("version", ["v4", "v5-9b", "v5-27b", "fast", "rollout"])
def test_only_training_instruction_follows_measurement(version):
    from wmllm.eval.benchmarks.fast_delta_policy import FastDeltaPolicy
    from wmllm.eval.benchmarks.rollout_delta_policy import RolloutDeltaPolicy

    action = {"arm": {"x": 2}}
    reply = json.dumps({"subtask": "Lift", "action": action})
    if version == "v4":
        policy = DeltaPolicy(**_profile())
        reply = "Lift.</think>\n\n" + json.dumps(action)
    elif version.startswith("v5"):
        family = "qwen3_5_9b" if version == "v5-9b" else "qwen3_8_27b"
        policy = FastDeltaPolicy(**_profile(), model_family=family)
    else:
        policy = RolloutDeltaPolicy(**_profile(), mode=version)
        if version == "rollout":
            steps = [{"action": action, "outcome": {}}, {"action": {}, "outcome": {}}]
            reply = json.dumps({"subtask": "Lift", "rollout": steps})

    from wmllm.protocols.eef_delta.fast import CONTROL_SUBTASK_REPLY
    from wmllm.protocols.eef_delta.rollout import ROLLOUT_SUBTASK_REPLY

    instruction = {
        "v4": "End your response with one json block containing the next action.",
        "rollout": ROLLOUT_SUBTASK_REPLY,
    }.get(version, CONTROL_SUBTASK_REPLY)
    expected = json.dumps(_state()) + "\n\nThe current camera frames follow. " + instruction + "[ext1]"
    for turn in range(6):
        messages = policy.messages(_state(), _images())
        parts = messages[-1]["content"]
        assert parts[0]["text"] == expected
        assert parts[2]["text"] == "[wrist]"
        assert [p["image_url"]["url"] for p in parts[1::2]] == ["ext1", "wrist"]
        assert policy.parse(reply)["arm"]["x"] == 2
        assert len(policy.history) == min(turn + 1, 3)
        assert "barely changed" not in json.dumps(list(policy.history))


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


@pytest.mark.parametrize("version", ["v4", "v5"])
@pytest.mark.parametrize("step", [400, 800])
def test_pure_recipe_follows_training_experiment(tmp_path, version, step):
    experiment = f"{version}_qwen3_5_9b_fsdp2_bf16_spar_only"
    run_dir = tmp_path / "alias/v0-20261225-173340"
    datasets = {"train": [{"type": f"spar_{version}"}]}
    hf = _weights(run_dir, "qwen3_5_9b", datasets, step)
    (run_dir / "wm_launch.json").write_text(json.dumps({
        "datasets": datasets, "save_dir": str(tmp_path / experiment), "recipe": "/train/common.yaml",
    }))
    alias = tmp_path / "latest"
    alias.symlink_to(hf)
    keys = set()
    for path in (hf, str(alias)):
        config = recipe.load_recipe(EVAL / f"{experiment}.yaml", environ={"MODEL_DIR": path})
        options = config.execution
        assert (options.layout, options.name, options.iter) == ("named", experiment, f"iter-{step}")
        assert options.checkpoint == path
        assert options.checkpoint_identity == str(Path(hf).resolve())
        assert config.environment["WM_BENCHMARK_CHECKPOINT_IDENTITY"] == options.checkpoint_identity
        keys.add(options.run_key)
    assert len(keys) == 1


@pytest.mark.parametrize("family", CONFIGS)
@pytest.mark.parametrize("include_subtask", [True, False])
def test_v5_strict_control_and_history(family, include_subtask):
    from wmllm.eval.benchmarks.fast_delta_policy import (
        FAST_DELTA_CHAT_KWARGS,
        FastDeltaPolicy,
    )

    options = {} if include_subtask else {"include_subtask": False}
    policy = FastDeltaPolicy(**_profile(), model_family=family, **options)
    assert policy.include_subtask is include_subtask
    assert FAST_DELTA_CHAT_KWARGS == {"enable_thinking": False}
    assert "with no thinking block or markdown fences" in policy.system
    staged = '{"subtask":"Reach the cup","action":{"arm":{"x":2}}}'
    direct = '{"action":{"arm":{"x":2}}}'
    body, other = (staged, direct) if include_subtask else (direct, staged)
    keys = '"subtask" and "action"' if include_subtask else '"action" only'
    for i in range(5):
        messages = policy.messages(_state(), _images())
        assert len(messages) == 2 + 2 * min(i, 3)
        assert messages[-1]["content"][0]["text"].endswith(
            f'Reply with compact JSON only, containing {keys}.[ext1]')
        if i:
            previous = {"role": "assistant", "content": body}
            if family == "qwen3_5_9b":
                previous.update(content="<think>\n\n</think>\n\n" + body, reasoning_content="")
            assert messages[-2] == previous
        assert policy.parse("<think> \n</think>\n" + body)["arm"]["x"] == 2
        assert policy.history[-1][1] == {"role": "assistant", "content": body}
    before = list(policy.history)
    for bad in ("<think>move</think>" + body, "<think>" + body, f"```json\n{body}\n```", "ok " + body, "[]",
                "{}", other, '{"subtask":"Reach"}', '{"arm":{"x":2}}', '{"subtask":"a","subtask":"b","action":{}}',
                body.replace('"x":2', '"x":1,"x":2'), body.replace('"x":2', '"x":NaN'),
                body.replace('"x":2', '"a":0'), body[:-1] + ',"extra":0}'):
        policy.messages(_state(), _images())
        with pytest.raises(ValueError):
            policy.parse(bad)
    assert list(policy.history) == before


@pytest.mark.parametrize("invalid", [0, 1, "false", None])
def test_v5_rejects_non_boolean_mode(invalid):
    from wmllm.eval.benchmarks.fast_delta_policy import FastDeltaPolicy

    with pytest.raises(ValueError, match="include_subtask"):
        FastDeltaPolicy(**_profile(), include_subtask=invalid)


@pytest.mark.parametrize("benchmark", ["robotwin", "libero"])
def test_delta_fingerprint_isolation(benchmark, monkeypatch):
    request = SimpleNamespace(benchmark=benchmark, model_protocol=DELTA)
    fast = SimpleNamespace(benchmark=benchmark, model_protocol="eef_delta_cm_rad_v2")
    fingerprint = model_protocol.policy_fingerprint
    rollout = SimpleNamespace(benchmark=benchmark, model_protocol="eef_delta_cm_rad_v3")
    original, v5, v6 = (fingerprint(r) for r in (request, fast, rollout))
    assert (original, v5, v6) == {
        "robotwin": (
            "069589b1976aee0878ce3ed4d89e3371568d03e9ce9e74b9a6e939eedf694c3e",
            "33c8274ee113aa7591e5749f9046db7838ebfc8100bdca47cce411993822433c",
            "0b573d72808bd813b66d21e351e505ce142c991b6c895a872bcdda35570ae946",
        ),
        "libero": (
            "7a006b16eac77c8873b9f8a0f9ca53c0ca1953e6b76e4b168f1052010ebc1b71",
            "079f9447e0a3dbbe4c47b180a04915531c05810cf2cebc4a03df13bef4d0c6a8",
            "135c37c4cd3f846815ae478f742fc06d12d41978ed031fbd16fb794f48e8cdbf",
        ),
    }[benchmark]
    assert len({original, v5, v6}) == 3
    historical = {
        "robotwin": (
            "9fd8b7cdb233a071873722c5da3dda8feec9b38bda86fee141c7c09f1abf242a",
            "12ab38f239f50138a5213478525becd2a831dfa0f7e1fab863616ebc4b91fad6",
            "b4e304505c8c78370058b65b85bf28f37551570ae47f7e42637ec0819c5b4dec",
            # 148a1f2
            "6bcf1ce27a9d74a854b51c0f9b93e9d43351a4f9095b6475c681a3651264c039",
            "7a101ea68029968a35b67aded16d3c4cf43ba33c79011b615554ed57975f7e7c",
            "eaf1b4851c6476ac04f6b34d9d00568f829bdc867988bb72cfac3f7dc704361f",
        ),
        "libero": (
            "76051c9d34fe8e189b564183a2c0ea0cd23a3d74ad5df340d70f6c0ccb419e96",
            "97cb0b818909ed7abdba71dc627ed7654784816a762e8487727bcaa246eed93b",
            "50f3b0828c97cad88644806350913e382e82e129e5f268ddf140397a9b5fd430",
            # 148a1f2
            "5e488b61279f997cb3195c9c7cec59e12ea4d5742dd4a8f2313629880a4a3d48",
            "a2835ea2a2ee8a362c18981c67401869703110b759adc274adfa9a0ecdefd12a",
            "59bcc5f08b531cb8f621c1b5ec83036b866a0446f244be707035462ae87ad135",
            # Grip-site position and uncalibrated full opening.
            "7f8b4967b223f6d32d685012964f3607f3c2c6d96c254dd646f2f1a360baf9a9",
            "0f7547c33406b9175ed4cee8c8f016231d656f5b7996fe88e6cacb3d56b62f18",
            "dba5f37a3e6d02a2d958e20186ef15881ffe3b239c3aaf27e5813aca09d84b7b",
        ),
    }
    assert all(set(old).isdisjoint((original, v5, v6)) for old in historical.values())
    read = Path.read_bytes
    for changed, target, other, expected in [
        ("eef_delta_cm_rad_v3/prompt.yaml", rollout, fast, v5),
        ("rollout_delta_policy.py", rollout, fast, v5),
        ("eef_delta/rollout.py", rollout, request, original),
        ("eef_delta_cm_rad_v2/prompt.yaml", fast, request, original),
        ("fast_delta_policy.py", fast, request, original),
        ("eef_delta/fast.py", fast, request, original),
        ("eef_delta_cm_rad_v1/prompt.yaml", request, fast, v5),
    ]:
        monkeypatch.setattr(Path, "read_bytes", lambda p, suffix=changed: read(p) + (b"!" if str(p).endswith(suffix) else b""))
        assert fingerprint(target) not in (original, v5, v6)
        assert fingerprint(other) == expected

    worker = f"{benchmark}_delta.py"
    shared = {
        "robotwin": (b"TIP_OFFSET_CM", b"_overview_rgb"),
        "libero": (b"base.rotation", b"rgb[::-1]", b"_FLANGE_TO_SITE_CM", b"_OPEN_FINGER_M"),
    }[benchmark]
    for file, token, affected in [
        *((worker, token, (True, True, True)) for token in shared),
        ("delta_policy.py", b"def _state", (True, True, True)),
        (worker, b"eef_delta_cm_rad_v2", (False, True, True)),
        (worker, b"eef_delta_cm_rad_v3", (False, False, True)),
    ]:
        def mutate(path, token=token, file=file):
            data = read(path)
            return data.replace(token, token + b"!") if path.name == file else data

        monkeypatch.setattr(Path, "read_bytes", mutate)
        actual = (fingerprint(request), fingerprint(fast), fingerprint(rollout))
        assert tuple(a != b for a, b in zip(actual, (original, v5, v6), strict=True)) == affected


def test_delta_worker_changes_isolate_native_and_vqa_digests(tmp_path, monkeypatch):
    from wmllm.eval.benchmarks.adapters import erqa, libero, nanoastra, vqa_common

    # Use fixed local assets. Only the two SPAR workers change between plans.
    dataset = tmp_path / "test.parquet"
    dataset.write_bytes(b"fixed")
    monkeypatch.setattr(erqa, "dataset", lambda: dataset)
    monkeypatch.setattr(vqa_common.ParquetAdapter, "paths", lambda self: (dataset,))
    monkeypatch.setattr(nanoastra, "fingerprint", lambda *args: "fixed")
    locations = SimpleNamespace(info={"revision": "rev"}, lib=tmp_path, config=tmp_path, base=tmp_path)
    monkeypatch.setattr(libero, "paths", lambda protocol: locations)
    monkeypatch.setattr(libero, "digest", lambda path: path.name)
    robots = [RunRequest("robotwin", "nanoastra", config="paused"),
              RunRequest("libero", "libero_spatial", budget_profile="openvla-oft")]
    unchanged = [*robots, RunRequest("erqa", "official"), RunRequest("cv-bench", "test"),
                 RunRequest("mmmu", "validation")]
    changed = [replace(req, model_protocol=p) for req in robots
               for p in model_protocol.SPAR_PROTOCOLS if p.startswith("eef_delta_")]

    def identity(req):
        fp = registry.adapter(req.benchmark).fingerprint(req)
        spec = registry.protocol(req.benchmark, req.protocol)
        plan = SimpleNamespace(request=req, fingerprint=fp, version=spec.version,
                               evaluator=spec.evaluator, selection=("sample",), manifest_digest="")
        return fp, distributed.execution_digest(plan, ExecutionOptions())

    before = {req: identity(req) for req in unchanged + changed}
    read = Path.read_bytes
    workers = {"robotwin_delta.py", "libero_delta.py"}
    monkeypatch.setattr(Path, "read_bytes", lambda p: read(p) + (b"!" if p.name in workers else b""))
    for req in unchanged:
        assert identity(req) == before[req]
    for req in changed:
        fp, digest = identity(req)
        assert fp != before[req][0] and digest != before[req][1]


@pytest.mark.parametrize("family,tp", [("qwen3_5_9b", 1), ("qwen3_8_27b", 4)])
@pytest.mark.parametrize("dataset,protocol,description", [
    ("spar_v5", "eef_delta_cm_rad_v2", "V5 robot control uses unified non-thinking compact JSON"),
    ("spar_v6", "eef_delta_cm_rad_v3", "V6 robot control uses Fast single-step compact JSON"),
    ("wm_fast_v1", "eef_delta_cm_rad_v4", "V7 robot control uses adaptive 1–4 step cm/rad actions"),
])
def test_compact_standalone_dry_run(tmp_path, family, tp, dataset, protocol, description):
    from wmllm.eval.benchmarks import recipe_summary

    hf = _weights(tmp_path / "run", family, {"train": [{"type": dataset}]}, step=400)
    directory, version = dataset.rsplit("_", 1)
    suffix = "multisource" if dataset == "wm_fast_v1" else "spar_only"
    path = EVAL.parent / directory / f"{version}_{family}_fsdp2_bf16_{suffix}.yaml"
    env = dict(PATH=os.environ["PATH"], HOME=os.environ["HOME"], MODEL_DIR=hf, NPROC_PER_NODE="8",
               WM_DOWNLOAD_DIR=str(tmp_path), WM_RUNTIME=str(tmp_path), CUDA_VISIBLE_DEVICES="")
    config = recipe.load_recipe(path, environ=env)
    summary = recipe_summary.RecipeSummary(tmp_path, config.items, config.execution)
    assert f"({description})" in recipe_summary.markdown(dict(summary.snapshot, updated_at="now"))
    result = subprocess.run(["bash", "scripts/eval/run_eval.sh", "--dry-run", f"--EVAL_CONFIG={path}"],
                            cwd=ROOT, env=env, text=True, capture_output=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    assert "enable_thinking=false" in result.stdout
    assert result.stdout.count(f"model_protocol={protocol}") == 5
    assert result.stdout.count(f"--TP={tp} ") == 8 // tp
    assert "iter-400" in result.stdout


SPAR_TRAIN = sorted(TRAIN.glob("v[456]_*.yaml"))
FAST_TRAIN = sorted((TRAIN.parent / "wm_fast").glob("v1_*.yaml"))


@pytest.mark.parametrize("training", SPAR_TRAIN + FAST_TRAIN, ids=lambda path: path.stem)
@pytest.mark.parametrize("args,when", [
    ([], "none"),
    (["--evaluation_before_train=true"], "before"),
    (["--evaluation_interval=400"], "interval"),
    (["--evaluation_after_train=true"], "after"),
    (["--evaluation_interval=400", "--evaluation_after_train=true"], "interval"),
    (["--evaluation_before_train=true", "--evaluation_interval=400", "--evaluation_after_train=true",
      "--evaluation_enabled=false"], "none"),
], ids=["default", "before", "interval", "after", "interval-and-after", "disabled"])
def test_pure_spar_evaluation_switches(training, args, when, tmp_path, monkeypatch):
    source = recipe.load_recipe_data(training)
    last = source["max_steps"]
    assert last == (3200 if training in FAST_TRAIN else 2000)
    expected = {"none": [], "before": [0], "after": [last], "interval": list(range(400, last + 1, 400))}[when]
    version, family = training.stem.split("_fsdp2")[0].split("_", 1)
    assert source["datasets"]["train"][0]["type"] == f"{training.parent.name}_{version}"
    env = dict(TRAIN_CONFIG=str(training), MODEL_DIR=_weights(tmp_path, family, source["datasets"]),
               NNODES="6", NPROC_PER_NODE="8", RESUME="false")
    # Only skip opening the training corpus. Exercise the real CLI, recipe and launch plan.
    monkeypatch.setattr(sft, "create_dataset_source", Mock())
    _, native = sft.read_options(args, env)
    _, _, command, _ = sft.build_launch(env, native, output=tmp_path)
    assert any(arg.endswith("transformers_eval_callback.py") for arg in command) == bool(expected)
    assert ("WM_AFTER_TRAIN_HANDOFF" in env) == (last in expected)
    if not expected:
        assert "WM_TRAIN_BENCHMARKS" not in env
        return

    plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
    assert plan["after_train_enabled"] == ("--evaluation_after_train=true" in args)
    schedule = eval_benchmarks.planned_steps(plan, last)
    assert schedule["steps"] == expected
    assert [task["steps"] for task in schedule["tasks"]] == [expected] * 8
    assert len(eval_benchmarks.due_tasks(plan, 0, last, baseline=True)) == (8 if 0 in expected else 0)
    assert not eval_benchmarks.due_tasks(plan, last, last)
    final = eval_benchmarks.final_tasks(plan, last)
    tasks = source["evaluation"]["tasks"] if last in expected else []
    assert [(t["task"], t["protocol"]) for t in final] == [(t["task"], t["protocol"]) for t in tasks]


def test_spar_eval_mirrors_current_training_recipes():
    assert len(SPAR_TRAIN) == 6 and len(FAST_TRAIN) == 2
    for directory, paths in ((EVAL, SPAR_TRAIN), (EVAL.parent / "wm_fast", FAST_TRAIN)):
        assert {p.name for p in directory.iterdir() if not p.name.startswith(".")} == {p.name for p in paths}
    for training in SPAR_TRAIN + FAST_TRAIN:
        path = EVAL.parent / training.parent.name / training.name
        source, data = map(recipe.load_recipe_data, (training, path))
        evaluation = source["evaluation"]
        assert evaluation["before_train"] is evaluation["after_train"] is False
        assert "enabled" not in evaluation and evaluation["interval"] == 0
        assert f"独立评测用 {path.relative_to(ROOT)}。" in training.read_text()
        assert data["name"] is None and len(data["tasks"]) == 8
        for key in ("tasks", "recording", "purpose", "on_unavailable"):
            assert data[key] == evaluation[key]
        assert data["distributed"] == dict(evaluation["distributed"], resume=True)
        assert {k: data[k] for k in ("ENV", "serving")} == evaluation["after_train_options"]
        if path == V4_BATCH or path.name.startswith(("v5_", "v6_")) or training in FAST_TRAIN:
            assert data["download_dir"] == "/opt/huawei/dataset/ag_data"
            prefix = "wm_fast_" if training in FAST_TRAIN else ""
            assert data["model"] == source["output_dir"] == "${RUNTIME_DIR}/outputs/" + prefix + path.stem
            steps = [400, 800, 2000] if path == V4_BATCH else list(range(400, source["max_steps"] + 1, 400))
            assert data["iters"] == steps and "iter" not in data
        else:
            assert data["model"] is None and data["iter"] == "auto" and "iters" not in data
    with pytest.raises(BenchmarkError, match="iters"):
        _plan({"after_train_options": {"config": str(V4_BATCH)}})


@pytest.fixture
def fsdp_recipe(tmp_path, monkeypatch):
    for key in ("WM_RUNTIME", "RUNTIME_DIR", "MODEL_DIR", "MODELS_DIR", "ITERS", "WM_EVAL_OUTPUT",
                "WM_EXPORT_HF_PYTHON", "NODE_RANK", "VC_TASK_INDEX"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WM_DOWNLOAD_DIR", str(tmp_path))
    path = EVAL / "v5_qwen3_5_9b_fsdp2_bf16_spar_only.yaml"
    base = tmp_path / "models/Qwen/Qwen3.5-9B"
    base.mkdir(parents=True)
    (base / "config.json").write_text(json.dumps({
        "model_type": "qwen3_5", "text_config": {"hidden_size": 4096, "num_hidden_layers": 32},
    }))
    version = tmp_path / "wm_runtime/outputs" / path.stem / "v0-20261227-202602"
    for step in (400, 800):
        folder = version / f"checkpoint-{step}"
        (folder / "pytorch_model_fsdp_0").mkdir(parents=True)
        (folder / "pytorch_model_fsdp_0/.metadata").touch()
        (folder / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    (version / "wm_launch.json").write_text(json.dumps({
        "datasets": {"train": [{"type": "spar_v5"}]}, "backend": "swift",
        "model_dir": "/other/mount/models/Qwen/Qwen3.5-9B", "save_dir": str(version.parent),
    }))
    return path, version, base


@pytest.mark.parametrize("mode", ["preview", "startup", "standalone"])
def test_eval_launcher_filters_foreign_python_paths(fsdp_recipe, tmp_path, mode):
    path, _, base = fsdp_recipe
    venv = tmp_path / "wm_runtime/envs/vqa-eval-py312"
    python = venv / "bin/python"
    python.parent.mkdir(parents=True)
    python.write_text("""#!/bin/bash
set -eu
[[ ! -v PYTHONHOME && ! -v SETUPTOOLS_USE_DISTUTILS && $PYTHONNOUSERSITE == 1 ]]
[[ $LD_LIBRARY_PATH == "/usr/local/nvidia/lib64:$ACTIVE/torch/lib:/usr/local/cuda/lib64" ]]
[[ $PYTHONPATH == "$WM_ROOT:$ACTIVE:/local/code" ]]
echo "checked Python environment" >&2
exec "$REAL_PYTHON" "$@"
""")
    python.chmod(0o755)
    foreign = "/usr/local/lib/python3.10/dist-packages"
    active = venv / "lib/python3.12/site-packages"
    env = {
        "PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "WM_DOWNLOAD_DIR": str(tmp_path),
        "PYTHONHOME": "/bad/python", "SETUPTOOLS_USE_DISTUTILS": "stdlib", "REAL_PYTHON": sys.executable,
        "ACTIVE": str(active), "PYTHONDONTWRITEBYTECODE": "1",
        "LD_LIBRARY_PATH": f"{foreign}/torch/lib:/usr/local/nvidia/lib64::{active}/torch/lib:"
                           f"/usr/local/cuda/lib64:/usr/local/nvidia/lib64:{foreign}",
        "PYTHONPATH": f"{foreign}::{active}:/local/code:{ROOT}:/local/code:/foreign/site-packages/pkg",
    }
    args = {
        "preview": [f"--EVAL_CONFIG={path}", "--ITERS=400", "--dry-run"],
        "startup": ["--startup-check", f"--WM_VENV={venv}/"],
        "standalone": ["--MANIFEST=val.jsonl", f"--MODEL_DIR={base}", "--dry-run"],
    }
    result = subprocess.run(["bash", "scripts/eval/run_eval.sh", *args[mode]], cwd=ROOT, env=env,
                            capture_output=True, text=True, timeout=30, check=False)
    assert result.returncode == 0, result.stderr
    assert "checked Python environment" in result.stderr


def test_fsdp_iters_preview_and_validation(fsdp_recipe, monkeypatch, tmp_path):
    path, version, base = fsdp_recipe
    monkeypatch.setenv("ITERS", "iter-800,400")
    with pytest.raises(BenchmarkError, match="未导出"):
        recipe.load_recipes(path)
    plans = recipe.load_recipes(path, dry_run=True)
    assert [p.execution.iter for p in plans] == ["iter-800", "iter-400"]
    assert all(p.export_base == base for p in plans)
    assert recipe.load_recipe(path, iters="400", dry_run=True) == plans[1]
    data = recipe.load_recipe_data(path)
    data.pop("iters")
    data.update(iter="auto", model=str(version))
    assert recipe.resolve_recipe_list(data, dry_run=True) == plans
    with pytest.raises(BenchmarkError, match="ENV 不能设置 ITERS"):
        recipe.resolve_recipe_list(dict(data, ENV={"ITERS": "400"}), dry_run=True)
    for value in ("400,,800", "400,iter-400", "0", "-1"):
        with pytest.raises(BenchmarkError, match="iters"):
            recipe.load_recipes(path, iters=value, dry_run=True)
    cmd = ["bash", "scripts/eval/run_eval.sh", f"--EVAL_CONFIG={path}", "--dry-run"]
    preview = subprocess.run(cmd, cwd=ROOT, text=True, capture_output=True, check=True)
    assert preview.stdout.index("/iter-800") < preview.stdout.index("/iter-400")
    assert preview.stdout.count("FSDP2 auto-export") == 2
    assert not (tmp_path / "wm_runtime/outputs/eval").exists() and not list(version.glob("*/hf"))
    monkeypatch.delenv("ITERS")
    monkeypatch.setenv("MODEL_DIR", str(version / "checkpoint-400"))
    assert recipe.load_recipe(path, dry_run=True) == plans[1]
    with pytest.raises(BenchmarkError, match="未导出"):
        recipe.load_recipe(path)
    with pytest.raises(BenchmarkError, match="model_family"):
        recipe.resolve_recipe_data(dict(data, model_family="qwen3_8_27b"), dry_run=True)
    (version / "checkpoint-400/trainer_state.json").unlink()
    with pytest.raises(BenchmarkError, match="未导出"):
        recipe.load_recipe(path, dry_run=True)


def test_fsdp_python_cli_and_direct_launcher_preview(fsdp_recipe, tmp_path):
    path, version, base = fsdp_recipe
    env = dict(os.environ, WM_BENCHMARK_PYTHON=sys.executable)
    args = [str(path), "--iters=400,iter-800", "--dry-run"]
    command = [sys.executable, "-m", "wmllm.eval"]
    result = subprocess.run([*command, "benchmark", "recipe", *args, "--json"],
                            cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    assert [row["iter"] for row in json.loads(result.stdout)] == ["iter-400", "iter-800"]
    assert result.stderr.count("@summary=FSDP2 auto-export") == 2
    result = subprocess.run([sys.executable, "-m", "wmllm.eval.benchmarks.recipe", *args],
                            cwd=ROOT, env=env, text=True, capture_output=True, check=True)
    assert result.stdout.count("@summary=FSDP2 auto-export") == 2
    folder = version / "checkpoint-800"
    result = subprocess.run(
        ["bash", str(ROOT / "scripts/eval/run_eval.sh"), f"--MODEL_DIR={folder}", "--dry-run", "--", "run", "erqa", "--all"],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=True,
    )
    assert str(base) in result.stdout and f"--MODEL_DIR={folder}/hf" in result.stdout
    assert not list(version.glob("*/hf")) and not (tmp_path / "wm_runtime/outputs/eval").exists()


def _publish_hf(folder, base):
    from wmllm.trainer.checkpoints import publish_hf

    with publish_hf(folder / "hf") as output:
        (output / "config.json").write_bytes((base / "config.json").read_bytes())
        for f in ("generation_config.json", "processor_config.json", "tokenizer.json", "model.safetensors"):
            (output / f).write_text("{}")


def test_fsdp_export_only_selected_checkpoints_on_leader(fsdp_recipe, tmp_path, monkeypatch):
    path, version, base = fsdp_recipe
    python = tmp_path / "wm_runtime/envs/swift-fp8-py312/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    folder = version / "checkpoint-800"

    def export(command, *, env, stdin, check):
        assert command == [str(python), "-m", "wmllm.trainer.export_hf", str(folder), "--model-dir", str(base)]
        assert stdin == subprocess.DEVNULL and check
        assert env["CUDA_VISIBLE_DEVICES"] == "" and env["PYTHONNOUSERSITE"] == "1"
        assert env["LD_LIBRARY_PATH"] == f"/usr/local/nvidia/lib64:{native}"
        assert env["PYTHONPATH"] == str(ROOT)
        assert not {"PYTHONHOME", "VIRTUAL_ENV", "WM_VENV", "WM_SWIFT_OVERLAY", "SETUPTOOLS_USE_DISTUTILS"} & env.keys()
        _publish_hf(folder, base)

    native = python.parent.parent / "lib/python3.12/site-packages/torch/lib"
    foreign = "/usr/local/lib/python3.10/dist-packages/torch/lib"
    monkeypatch.setenv("LD_LIBRARY_PATH", f"{foreign}::/usr/local/nvidia/lib64:{native}:/other/site-packages")
    monkeypatch.setenv("PYTHONPATH", "/usr/local/lib/python3.10/dist-packages")
    for key in ("PYTHONHOME", "WM_VENV", "VIRTUAL_ENV", "WM_SWIFT_OVERLAY"):
        monkeypatch.setenv(key, "/other")
    monkeypatch.setenv("SETUPTOOLS_USE_DISTUTILS", "stdlib")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    exporter = Mock(side_effect=export)
    monkeypatch.setattr(recipe.subprocess, "run", exporter)
    monkeypatch.setattr(sys, "argv", ["recipe", str(path), "--iter=800", "--export-missing-hf"])
    assert recipe.main() == recipe.main() == 0
    exporter.assert_called_once()
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1" and not (version / "checkpoint-400/hf").exists()
    assert recipe.load_recipe(path, iter=800).execution.checkpoint_identity == str((folder / "hf").resolve())
    (folder / "hf").unlink()
    monkeypatch.setenv("NNODES", "2")
    monkeypatch.setenv("NODE_RANK", "1")
    sleep = Mock(side_effect=lambda seconds: _publish_hf(folder, base))
    monkeypatch.setattr(recipe, "time", SimpleNamespace(monotonic=lambda: 0, sleep=sleep))
    assert recipe.main() == 0
    sleep.assert_called_once()
    exporter.assert_called_once()
    (folder / "hf").unlink()
    monkeypatch.delenv("NODE_RANK")
    monkeypatch.setenv("VC_TASK_INDEX", "1")
    recipe._prepare_exports(folder, {}, False)
    assert sleep.call_count == 2
    exporter.assert_called_once()


def test_export_interpreter_override_and_vqa_fallback(tmp_path, monkeypatch):
    python = tmp_path / "envs/swift-fp8-py312/bin/python"
    python.parent.mkdir(parents=True)
    python.symlink_to(sys.executable)
    monkeypatch.setenv("WM_EXPORT_HF_PYTHON", sys.executable)
    with recipe._export_interpreter(tmp_path) as (selected, _):
        assert selected == sys.executable
    monkeypatch.delenv("WM_EXPORT_HF_PYTHON")
    python.unlink()
    monkeypatch.setenv("WM_BENCHMARK_PYTHON", str(tmp_path / "envs/vqa-eval-py312/bin/python"))
    with (pytest.raises(BenchmarkError, match="WM_EXPORT_HF_PYTHON.*vqa-eval-py312"),
          recipe._export_interpreter(tmp_path)):
        pytest.fail("VQA scorer selected for export")


def test_export_relocates_mounted_swift_env(fsdp_recipe, tmp_path, monkeypatch):
    _, version, model = fsdp_recipe
    folder = version / "checkpoint-400"
    runtime = tmp_path / "wm_runtime"
    shared = runtime / "envs/swift-fp8-py312"
    py = f"python{sys.version_info.major}.{sys.version_info.minor}"
    relative = f"python/c{py}/bin/{py}"
    base = runtime / relative
    base.parent.mkdir(parents=True)
    base.write_text('#!/bin/sh\nexec "$TEST_PYTHON" "$@"\n')
    base.chmod(0o755)
    (shared / "bin").mkdir(parents=True)
    (shared / "bin/python").symlink_to(f"/old/python/mount/wm_runtime/{relative}")
    packages = shared / "lib" / py / "site-packages"
    packages.mkdir(parents=True)
    (packages / "export_probe.py").touch()
    for name in ("compat", "cuda-link"):
        (shared / "lib" / name).mkdir()
    monkeypatch.setenv("TEST_PYTHON", sys.executable)
    monkeypatch.setenv("PYTHONHOME", "/bad/python")
    monkeypatch.setenv("LD_LIBRARY_PATH", ":/foreign/site-packages/torch/lib:")
    run = subprocess.run
    roots = []

    def export(command, *, env, stdin, check):
        assert stdin == subprocess.DEVNULL and check
        assert "PYTHONHOME" not in env and "LD_LIBRARY_PATH" not in env
        assert env["PYTHONNOUSERSITE"] == "1"
        if command[2] == "venv":
            assert command[:4] == [str(base), "-m", "venv", "--without-pip"]
            return run(command, env=env, stdin=stdin, check=True)
        assert command[1:] == ["-m", "wmllm.trainer.export_hf", str(folder), "--model-dir", str(model)]
        root = Path(command[0]).parent.parent
        roots.append(root)
        assert root.name.startswith("wm-export-venv-")
        for component in (f"{py}/site-packages", "compat", "cuda-link"):
            assert (root / "lib" / component).readlink() == shared / "lib" / component
        run([command[0], "-c", "import export_probe"], env=env, stdin=stdin, check=True)
        _publish_hf(folder, model)

    monkeypatch.setattr(recipe.subprocess, "run", export)
    recipe._prepare_exports(folder, {}, False)
    assert len(roots) == 1 and not roots[0].exists()
    assert not (shared / "bin/python").exists() and packages.is_dir()


@pytest.mark.parametrize("fault", ["escape", "version", "multiple"])
def test_export_skips_invalid_relocation(tmp_path, monkeypatch, fault):
    monkeypatch.delenv("WM_EXPORT_HF_PYTHON", raising=False)
    venv = tmp_path / "envs/swift-fp8-py312"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin/python").symlink_to("/old/mount/wm_runtime/python/cpython-3.12/bin/python3.12")
    base = tmp_path / "python/cpython-3.12/bin/python3.12"
    base.parent.mkdir(parents=True)
    if fault == "escape":
        base.symlink_to(sys.executable)
    else:
        base.touch(mode=0o755)
    if fault != "version":
        (venv / "lib/python3.12/site-packages").mkdir(parents=True)
    if fault != "escape":
        (venv / "lib/python3.11/site-packages").mkdir(parents=True)
    for name in ("vllm-py312", "areal-py312"):
        python = tmp_path / "envs" / name / "bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(sys.executable)
    with recipe._export_interpreter(tmp_path) as (selected, _):
        assert selected == str(tmp_path / "envs/vllm-py312/bin/python")


def test_v4_batch_resolves_versions_and_checks_locked_step(tmp_path, monkeypatch):
    monkeypatch.delenv("WM_RUNTIME", raising=False)
    monkeypatch.delenv("RUNTIME_DIR", raising=False)
    root = tmp_path / "wm_runtime/outputs" / V4_BATCH.stem
    first, last = root / "v0-20261225-173340", root / "v1-20261226-155851"
    datasets = {"train": [{"type": "spar_v4"}]}
    for step, version in ((400, first), (800, first), (2000, last)):
        hf = Path(_weights(version, "qwen3_5_9b", datasets, step))
        for filename in ("tokenizer.json", "processor_config.json", "generation_config.json"):
            (hf / filename).write_text("{}")
        (hf / "model.safetensors").write_bytes(b"mock")
        (version / "wm_launch.json").write_text(json.dumps({
            "datasets": datasets, "backend": "swift", "model_dir": "/models/Qwen3.5-9B",
            "save_dir": str(root),
            "resume_checkpoint": str(first / "checkpoint-800") if version == last else None,
        }))
    env = {"WM_DOWNLOAD_DIR": str(tmp_path)}
    plans = recipe.load_recipes(V4_BATCH, environ=env)
    assert [p.execution.iter for p in plans] == ["iter-400", "iter-800", "iter-2000"]
    assert [Path(p.execution.checkpoint).parents[1] for p in plans] == [first, first, last]
    assert recipe.load_recipes(V4_BATCH, environ=dict(env, MODEL_DIR=str(root))) == plans
    assert recipe.load_recipes(V4_BATCH, model="served", environ=env)[0].environment["MODEL"] == "served"
    selected = plans[1]
    override = dict(env, MODEL_DIR=selected.execution.checkpoint)
    assert recipe.load_recipes(V4_BATCH, environ=override) == [selected]
    snapshot = {"recipe": recipe._snapshot(selected)}
    assert recipe.load_recipe(V4_BATCH, environ=override, iter=800, batch_snapshot=snapshot) == selected
    with pytest.raises(BenchmarkError, match="不一致"):
        recipe.load_recipe(V4_BATCH, environ=override, iter=400, batch_snapshot=snapshot)
    with pytest.raises(BenchmarkError) as error:
        recipe.load_recipe(V4_BATCH, environ=dict(env, MODEL_DIR=plans[0].execution.checkpoint),
                           batch_snapshot=snapshot)
    assert error.value.code == "PLAN_CHANGED"


@pytest.mark.parametrize("labeled", [True, False])
def test_v4_explicit_hf_overrides_default_iters(tmp_path, labeled):
    directory = tmp_path / "experiment"
    hf = Path(_weights(directory, "qwen3_5_9b", {"train": [{"type": "spar_v4"}]}))
    if not labeled:
        hf = hf.resolve().rename(directory / "export")
    env = {"WM_DOWNLOAD_DIR": str(tmp_path), "MODEL_DIR": str(hf)}
    expected = "iter-600" if labeled else "base"
    single = recipe.load_recipe(V4_BATCH, environ=env)
    assert single.execution.iter == expected and single.execution.checkpoint == str(hf)
    assert single.execution.checkpoint_identity == str(hf.resolve())
    for model in (hf, str(hf)):
        assert recipe.load_recipes(V4_BATCH, model=model, environ={"WM_DOWNLOAD_DIR": str(tmp_path)}) == [single]
    with pytest.raises(BenchmarkError, match="不在 iters"):
        recipe.load_recipe(V4_BATCH, environ=env, iter=600)
    result = subprocess.run(
        ["bash", "scripts/eval/run_eval.sh", f"--EVAL_CONFIG={V4_BATCH}",
         f"--MODEL_DIR={hf}", f"--DOWNLOAD_DIR={tmp_path}", "--dry-run"],
        env={"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], "CUDA_VISIBLE_DEVICES": ""},
        cwd=ROOT, text=True, capture_output=True, timeout=30, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.count("[benchmark] directory=") == 1 and f"/{expected}\n" in result.stdout
    assert result.stdout.count("model_protocol=eef_delta_cm_rad_v1") == 5
    assert not (tmp_path / "wm_runtime/outputs/eval").exists()
