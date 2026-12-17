import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from wmllm.eval import vqa_benchmarks as vqa
from wmllm.trainer.sft import read_options, read_recipe

ROOT = Path(__file__).resolve().parents[1]


def test_eval_launcher_ignores_changes_after_main_starts(tmp_path):
    import os
    import subprocess

    # While main is busy printing help, simulate another writer extending the script.
    script = tmp_path / "run_eval.sh"
    script.write_bytes((ROOT / "scripts/eval/run_eval.sh").read_bytes())
    hook = tmp_path / "hook.sh"
    hook.write_text("""cat() { printf '"' >> "$0"; command cat; }\n""")
    result = subprocess.run(["bash", str(script), "--help"], env={**os.environ, "BASH_ENV": str(hook)},
                            capture_output=True, text=True)
    assert script.read_bytes().endswith(b'"')
    assert result.returncode == 0, result.stderr


def test_benchmark_recipe_preserves_loss_and_cli_override(tmp_path):
    path = tmp_path / "recipe.json"
    loss = [{"name": "fineart_fast", "samples": 960}]
    path.write_text(json.dumps({
        "benchmark_interval": 100, "val_before_train": True,
        "datasets": {"validation": {"loss": loss, "benchmarks": ["erqa"]}},
    }))
    env = {"TRAIN_CONFIG": str(path)}
    _, extra = read_options(["--benchmark_interval=250"], env)
    _, _, swift, _, sources = read_recipe(env, ROOT)
    assert extra == [] and sources["validation"] == loss
    assert "benchmark_interval" not in swift and "val_before_train" not in swift
    assert env["BENCHMARK_INTERVAL"] == "250"
    assert env["VAL_BEFORE_TRAIN"] == "true"
    assert json.loads(env["WM_VQA_TASKS"]) == ["erqa"]


def test_optional_evaluation_block_and_schedule_override(tmp_path):
    recipe = tmp_path / "sft.json"
    recipe.write_text(json.dumps({
        "datasets": {"validation": [{"name": "fineart_fast"}]},
        "evaluation": {"enabled": False, "before_train": True, "interval": 200,
                       "tasks": ["erqa"], "concurrency": 4},
    }))
    env = {"TRAIN_CONFIG": str(recipe)}
    _, _, swift, _, datasets = read_recipe(env, ROOT)
    assert "evaluation" not in swift
    assert datasets["validation"][0]["name"] == "fineart_fast"
    assert env["BENCHMARK_ENABLED"] == "false"
    assert env["VAL_BEFORE_TRAIN"] == "true"
    assert env["BENCHMARK_INTERVAL"] == "200"
    assert env["WM_VQA_CONCURRENCY"] == "4"
    assert json.loads(env["WM_VQA_TASKS"]) == ["erqa"]

    override = {"TRAIN_CONFIG": str(recipe)}
    _, extra = read_options(["--benchmark_interval=37"], override)
    read_recipe(override, ROOT)
    assert not extra
    assert override["BENCHMARK_ENABLED"] == "true" and override["BENCHMARK_INTERVAL"] == "37"


@pytest.mark.parametrize(("cli", "expected"), [
    ([], "100"), (["--EVAL_INTERVAL=25"], "25"), (["--eval_steps", "50"], "50"),
    (["--eval_interval=25", "--benchmark_interval=0"], "0"),
])
def test_benchmark_interval_inherits_resolved_validation_interval(tmp_path, cli, expected):
    recipe = tmp_path / "interval.json"
    recipe.write_text(json.dumps({"eval_interval": 100, "evaluation": {"interval": "${eval_interval}"}}))
    env = {"TRAIN_CONFIG": str(recipe)}
    read_options(cli, env)
    read_recipe(env, ROOT)
    assert env["BENCHMARK_INTERVAL"] == expected


@pytest.mark.parametrize(("backend", "flags", "dp"), [
    ("sglang", [], 8), ("vllm", [], 8),
    ("sglang", ["--tp-size=2", "--pp-size", "2"], 2),
    ("vllm", ["-tp", "2", "--pipeline-parallel-size=2"], 2),
    ("vllm", ["-tp", "2", "-pcp", "2"], 2),
    ("sglang", ["--tp-size", "2", "--dp-size", "2"], 2),
    ("sglang", ["--tp-size", "8", "--enable-dp-attention"], 8),
])
def test_eval_parallelism_from_allocation(backend, flags, dp):
    from wmllm.eval.serving import configure_eval_parallelism
    env = {"EVAL_BACKEND": backend, "NNODES": "6", "NPROC_PER_NODE": "8",
           "WM_EVAL_BACKEND_ARGS": json.dumps({backend: flags})}
    configure_eval_parallelism(env)
    resolved = json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend]
    assert resolved == (flags if "--dp-size" in flags else [*flags, "--data-parallel-size", str(dp)])
    assert int(env["WM_VQA_CONCURRENCY"]) == 2 * 6 * dp
    env["WM_VQA_CONCURRENCY"] = "12"
    configure_eval_parallelism(env)
    assert json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend] == resolved
    assert env["WM_VQA_CONCURRENCY"] == "12"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_qwen4_recipes_use_all_gpus_for_benchmarks(backend):
    from wmllm.eval.serving import configure_eval_parallelism

    for trainer in ("fsdp2", "megatron"):
        name = f"v8_qwen4_35b_a3b_{trainer}_bf16_action_events_honey_vqa_num_loss.yaml"
        env = {"TRAIN_CONFIG": f"configs/training/sft/fast_action/{name}", "EVAL_BACKEND": backend,
               "NPROC_PER_NODE": "8", "NNODES": "6"}
        read_recipe(env, ROOT)
        configure_eval_parallelism(env)
        flags = json.loads(env["WM_EVAL_BACKEND_ARGS"])[backend]
        assert env["BENCHMARK_ENABLED"] == env["WM_EVAL_REUSE_SERVICE"] == "true"
        assert env["BENCHMARK_INTERVAL"] == "500"
        assert flags[flags.index("--data-parallel-size") + 1] == "2"
        assert json.loads(flags[flags.index("--default-chat-template-kwargs") + 1]) == {"reasoning_effort": "off"}


def test_eval_parallelism_rejects_partial_replica():
    from wmllm.eval.serving import configure_eval_parallelism
    with pytest.raises(ValueError, match="Cannot divide"):
        configure_eval_parallelism({"NPROC_PER_NODE": "8", "WM_EVAL_BACKEND_ARGS": '{"sglang":["--tp-size","3"]}'})


def test_cv_bench_weights_sources_and_rejects_failed_requests(tmp_path, monkeypatch):
    monkeypatch.setattr(vqa, "version", lambda _: "test")
    rows = []
    for source, correct in [("COCO", True), ("COCO", True), ("ADE20K", False), ("Omni3D", True)]:
        rows.append(dict(doc_id=len(rows), filtered_resps=["A"], target="A",
                         cv_bench_acc={"source": source, "is_correct": correct}))
    result = {"samples": {"cv_bench": rows}, "n-samples": {"cv_bench": {"effective": 4}}}
    vqa.save_results(result, ["cv_bench"], tmp_path, "model")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["accuracy"] == {"cv_bench_2d": 0.5, "cv_bench_3d": 1.0}
    assert summary["counts"] == {"cv_bench_2d": 3, "cv_bench_3d": 1}
    rows[0]["filtered_resps"] = ["[LMMS_EVAL_REQUEST_FAILED] HTTP 400: input too long"]
    vqa.save_results(result, ["cv_bench"], tmp_path / "overflow", "model")
    summary = json.loads((tmp_path / "overflow/summary.json").read_text())
    assert summary["counts"] == {"cv_bench_2d": 3, "cv_bench_3d": 1}
    assert summary["accuracy"] == {"cv_bench_2d": 0.25, "cv_bench_3d": 1.0}
    assert summary["context_overflows"] == {"cv_bench": 1}

    rows[0]["filtered_resps"] = ["[LMMS_EVAL_REQUEST_FAILED after 5 retries] HTTP 400: invalid image"]
    with pytest.raises(RuntimeError, match="Failed inference for cv_bench sample 0: .*HTTP 400: invalid image"):
        vqa.save_results(result, ["cv_bench"], tmp_path / "failed", "model")
    assert not (tmp_path / "failed/summary.json").exists()


def test_callback_scores_baseline_interval_and_final_step(tmp_path, monkeypatch):
    pytest.importorskip("swift.megatron")
    from wmllm.trainer.backends.swift import sft_eval_callback as benchmarks

    state = SimpleNamespace(iteration=0, should_save=False)
    trainer = SimpleNamespace(state=state, args=SimpleNamespace(train_iters=5, output_dir=tmp_path),
                              call_event=Mock())
    scores = {"eval_vqa_erqa": 0.5}
    evaluate = Mock(return_value=scores)
    monkeypatch.setattr(benchmarks, "evaluate_checkpoint", evaluate)
    callback = benchmarks.BenchmarkCallback(trainer, ["erqa"], 3, None, scores)
    callback.on_train_begin()
    trainer.call_event.assert_called_once_with("on_log", logs=scores)
    for step in range(1, 6):
        state.iteration, state.should_save = step, False
        callback.on_step_end()
        assert state.should_save == (step in {3, 5})
        callback.on_save(f"checkpoint-{step}")  # Regular saves may fall between evaluation steps.
    assert [call.args[0] for call in evaluate.call_args_list] == ["checkpoint-3", "checkpoint-5"]
    assert trainer.call_event.call_count == 3


def test_fsdp2_export_publishes_only_complete_weights(tmp_path, monkeypatch):
    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift.transformers_eval_callback import _export_hf

    target = tmp_path / "hf"

    def write_shard(directory, state_dict):
        (Path(directory) / "weights").write_text(state_dict)
        if state_dict == "partial":
            assert not target.exists()
            raise OSError("interrupted export")

    trainer = SimpleNamespace(_save=write_shard)
    monkeypatch.setattr(Path, "rename", Mock(side_effect=PermissionError("directory rename denied")))
    with pytest.raises(OSError, match="interrupted export"):
        _export_hf(trainer, "partial", target)
    assert list(tmp_path.iterdir()) == []

    _export_hf(trainer, "complete", target)
    assert not target.readlink().is_absolute()
    _export_hf(trainer, "concurrent export", target)
    assert (target / "weights").read_text() == "complete"
    assert set(tmp_path.iterdir()) == {target, target.resolve()}


def test_transformers_benchmark_schedule(tmp_path, monkeypatch):
    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift import transformers_eval_callback as benchmarks

    monkeypatch.setenv("WM_VQA_TASKS", '["erqa"]')
    monkeypatch.setenv("BENCHMARK_INTERVAL", "2")
    monkeypatch.setenv("VAL_BEFORE_TRAIN", "true")
    args = SimpleNamespace(output_dir=tmp_path, save_steps=5, resume_from_checkpoint=None)
    pipeline = SimpleNamespace(model_dir=tmp_path / "base", max_length=8192, tuner_type="full")
    callback = benchmarks.TransformersEvalCallback(SimpleNamespace(args=args), pipeline)
    callback.evaluate = Mock()
    state = SimpleNamespace(global_step=0, max_steps=5)
    control = SimpleNamespace(should_save=False)
    callback.on_train_begin(args, state, control)
    for step in range(1, 6):
        state.global_step, control.should_save = step, False
        callback.on_step_end(args, state, control)
        assert control.should_save == (step in {2, 4, 5})
        callback.on_save(args, state, control)
    assert [call.args[2].name for call in callback.evaluate.call_args_list] == [
        "base", "checkpoint-2", "checkpoint-4", "checkpoint-5",
    ]
    args.resume_from_checkpoint = str(tmp_path / "checkpoint-4")
    callback.on_train_begin(args, state, control)
    assert callback.evaluate.call_args.args[2] == tmp_path / "checkpoint-4"


def test_lora_evaluation_keeps_adapter_and_cleans_temporary_hf(tmp_path, monkeypatch):
    from contextlib import nullcontext

    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift import transformers_eval_callback as benchmarks

    monkeypatch.setenv("WM_VQA_TASKS", '["erqa"]')
    monkeypatch.setenv("NNODES", "2")
    monkeypatch.setattr(benchmarks, "pause_training", lambda trainer: nullcontext())
    monkeypatch.setattr(benchmarks.torch.random, "fork_rng", lambda **kwargs: nullcontext())
    args = SimpleNamespace(save_steps=2, device="cpu", output_dir=tmp_path)
    trainer = SimpleNamespace(args=args, is_world_process_zero=lambda: True)
    pipeline = SimpleNamespace(model_dir=tmp_path / "base", max_length=8192, tuner_type="lora")
    callback = benchmarks.TransformersEvalCallback(trainer, pipeline)
    checkpoint = tmp_path / "checkpoint-2"
    checkpoint.mkdir()
    (checkpoint / "adapter_config.json").write_text("{}")
    adapter = checkpoint / "adapter_model.safetensors"
    adapter.write_bytes(b"trained")
    merge = Mock()
    monkeypatch.setattr(benchmarks, "_merge_lora", merge)

    def fail_scoring(target, *args, training_pause, **kwargs):
        assert kwargs["source_checkpoint"] == checkpoint
        with training_pause:
            assert target.parent == checkpoint and target.is_dir()
            merge.assert_called_once_with(trainer, callback.base, checkpoint, target)
            raise RuntimeError("scoring failed")

    monkeypatch.setattr(benchmarks, "evaluate_training_checkpoint", fail_scoring)
    with pytest.raises(RuntimeError, match="scoring"):
        callback.evaluate(args, SimpleNamespace(global_step=2), checkpoint)
    assert not merge.call_args.args[-1].exists() and adapter.read_bytes() == b"trained"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_native_backend_parameters_reach_serving_launcher(backend, tmp_path, monkeypatch):
    from wmllm.eval.serving import _launch

    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"evaluation": {"backend": "sglang", "backend_args": {
        "sglang": {"context_length": 3072, "future_option": "value with spaces", "disable_cuda_graph": True},
        "vllm": ["--max-model-len=4096", "--some-future-option", '{"key": 2}'],
    }}}))
    env = {"TRAIN_CONFIG": str(recipe)}
    read_options([f"--eval_backend={backend}"], env)
    read_recipe(env, ROOT)
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setenv("TORCHELASTIC_USE_AGENT_STORE", "True")
    monkeypatch.setenv("TORCHDYNAMO_DISABLE", "1")
    args, child = _launch("checkpoint", tmp_path, "0,1")
    assert f"--BACKEND={backend}" in args
    tokens = [arg.removeprefix("--SERVER_ARG=") for arg in args if arg.startswith("--SERVER_ARG=")]
    expected = (["--context-length", "3072", "--future-option", "value with spaces", "--disable-cuda-graph=true"]
                if backend == "sglang" else ["--max-model-len=4096", "--some-future-option", '{"key": 2}'])
    assert tokens == expected
    assert "TORCHELASTIC_USE_AGENT_STORE" not in child and "TORCHDYNAMO_DISABLE" not in child


@pytest.mark.parametrize("backend,option", [("sglang", "--context-length"), ("vllm", "--max-model-len")])
def test_context_length_inherits_effective_training_value(backend, option):
    from wmllm.eval.serving import _server_options

    assert _server_options(backend, [], 4096) == [option, "4096"]
    assert _server_options(backend, [option, "${max_length}"], 4096) == [option, "4096"]
    assert _server_options(backend, [option + "=2048"], 4096) == [option + "=2048"]
    assert _server_options(backend, [], None) == []


def _rank_switch(rank, init_file):
    from contextlib import contextmanager
    from torch import distributed as dist
    from wmllm.trainer.train_eval_switch import run_evaluation

    dist.init_process_group("gloo", init_method=init_file, rank=rank, world_size=2)
    events = []

    @contextmanager
    def pause():
        events.append("offload")
        try:
            yield
        finally:
            events.append("restore")

    @contextmanager
    def service():
        events.append("start")
        try:
            yield f"node-{rank}"
        finally:
            events.append("stop")

    def evaluate(*, replicas):
        assert rank == 0 and replicas == ["node-0", "node-1"]
        return {"erqa": 0.5}

    def fail_scoring(*, replicas):
        raise ValueError("scoring interrupted")

    try:
        assert run_evaluation(evaluate, training_pause=pause(), group=dist.group.WORLD,
                              replica=service()) == {"erqa": 0.5}
        with pytest.raises(RuntimeError, match="scoring interrupted"):
            run_evaluation(fail_scoring, training_pause=pause(), group=dist.group.WORLD, replica=service())
        assert events == ["offload", "start", "stop", "restore"] * 2
    finally:
        dist.destroy_process_group()


def test_distributed_switch_restores_every_rank(tmp_path):
    torch = pytest.importorskip("torch")
    torch.multiprocessing.spawn(_rank_switch, args=((tmp_path / "rendezvous").as_uri(),), nprocs=2)

def test_native_bool_forms_preserve_false_and_typed_values():
    import argparse
    from wmllm.eval.serving import _native_booleans

    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--eager", action="store_true")
    parser.add_argument("--literal")
    argv = _native_booleans(parser, ["--cache=false", "--eager=false", "--literal=false"])
    assert vars(parser.parse_args(argv)) == {"cache": False, "eager": False, "literal": "false"}
    assert _native_booleans(parser, ["--eager=true", "--unknown"]) == ["--eager", "--unknown"]


@pytest.mark.parametrize("client_key", [None, "configured-client"])
def test_sglang_accepts_dash_prefixed_control_token(monkeypatch, client_key):
    import argparse
    import runpy
    import sys

    server_args = pytest.importorskip("sglang.srt.server_args").ServerArgs
    from wmllm.eval.serving import _serve

    def check_server_args(module, run_name):
        parser = argparse.ArgumentParser()
        server_args.add_cli_args(parser)
        args = parser.parse_args(sys.argv[1:])
        assert args.api_key == (client_key or "-regression")
        assert args.admin_api_key == "-regression"

    monkeypatch.setattr(runpy, "run_module", check_server_args)
    monkeypatch.setattr(sys, "argv", ["wmllm.eval.serving"])
    monkeypatch.setenv("WM_EVAL_CONTROL_TOKEN", "-regression")
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "0")
    flags = ["--model-path", "stub"]
    if client_key:
        flags.extend(["--api-key", client_key])
    _serve("sglang.launch_server", flags)


@pytest.mark.parametrize("key", ["PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"])
def test_expandable_segments_disabled_only_for_resident_workers(tmp_path, monkeypatch, key):
    import os
    from wmllm.eval import serving

    def launch(args, *, env, cwd):
        Path(args[-1].removeprefix("--READY_FILE=")).write_text("http://localhost/v1\nmodel\n")
        return Mock(poll=lambda: 0)

    start = Mock(side_effect=launch)
    monkeypatch.setattr(serving.subprocess, "Popen", start)
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv(key, "max_split_size_mb:128,expandable_segments:True")
    for token, enabled in [(None, True), ("test", False)]:
        with serving.node_replica("model", tmp_path, "0", control_token=token):
            assert start.call_args.kwargs["env"][key] == f"max_split_size_mb:128,expandable_segments:{enabled}"
    assert os.environ[key] == "max_split_size_mb:128,expandable_segments:True"


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
@pytest.mark.parametrize("seconds", [None, 1800])
def test_resident_weight_load_timeout(monkeypatch, backend, seconds):
    from io import BytesIO
    from wmllm.eval import resident_inference as inference

    monkeypatch.setenv("EVAL_BACKEND", backend)
    monkeypatch.delenv("WM_SGLANG_START_TIMEOUT", raising=False)
    if seconds:
        monkeypatch.setenv("WM_SGLANG_START_TIMEOUT", str(seconds))
    opener = Mock()
    monkeypatch.setattr(inference, "build_opener", lambda *_: opener)
    service = inference.ResidentInference(None)
    service.url = "http://localhost:30000/v1"
    replies = [BytesIO()] if backend == "sglang" else []
    opener.open.side_effect = [*replies, TimeoutError()]
    endpoint = "/update_weights_from_disk" if backend == "sglang" else "/wm-eval/reload"
    with pytest.raises(TimeoutError, match=f"{endpoint} timed out after {seconds or 600}s"):
        service.reload("/checkpoint-500")
    assert opener.open.call_args.kwargs["timeout"] == (seconds or 600)


def test_resident_service_scores_only_after_current_weights_load(tmp_path, monkeypatch):
    from contextlib import contextmanager
    from wmllm.eval import resident_inference as inference

    events = []

    @contextmanager
    def replica(checkpoint, *args, **kwargs):
        events.append(("start", Path(checkpoint).name))
        try:
            yield "http://localhost:30000/v1", "model"
        finally:
            events.append(("exit", None))

    def request(self, path, body=None, *, timeout=600):
        if path == "/update_weights_from_disk":
            step = Path(body["model_path"]).name
            assert body["flush_cache"]
            events.append(("load", step))
            return {"success": step != "bad", "message": "Incomplete checkpoint"}
        if path == "/v1/models":
            return {"data": [{"id": "updated"}]}
        events.append((path, None))

    monkeypatch.setenv("EVAL_BACKEND", "sglang")
    monkeypatch.setenv("WM_EVAL_REUSE_SERVICE", "true")
    monkeypatch.setattr(inference, "node_replica", replica)
    monkeypatch.setattr(inference.ResidentInference, "request", request)
    with inference.training_inference_service() as service:
        for name in ("base", "checkpoint-2"):
            with service.active(tmp_path / name, tmp_path, "0", max_length=512) as endpoint:
                events.append(("score", endpoint.model))
        with pytest.raises(RuntimeError, match="Incomplete checkpoint"):
            with service.active(tmp_path / "bad", tmp_path, "0", max_length=512):
                pytest.fail("Scored after a failed weight update")
    assert events == [
        ("start", "base"), ("score", "model"), ("/release_memory_occupation", None),
        ("/resume_memory_occupation", None), ("load", "checkpoint-2"), ("score", "updated"),
        ("/release_memory_occupation", None), ("/resume_memory_occupation", None), ("load", "bad"), ("exit", None),
    ]


def test_vllm_reloads_weights_before_waking_kv_cache(monkeypatch):
    import asyncio
    from unittest.mock import AsyncMock, call
    pytest.importorskip("starlette")
    from wmllm.eval.resident_inference import vllm_control

    monkeypatch.setenv("WM_EVAL_CONTROL_TOKEN", "test")
    engine = AsyncMock()
    request = SimpleNamespace(method="POST", url=SimpleNamespace(path="/wm-eval/reload"),
                              headers={"authorization": "Bearer test"},
                              app=SimpleNamespace(state=SimpleNamespace(engine_client=engine)),
                              json=AsyncMock(return_value={"checkpoint": "/checkpoint-8"}))
    assert asyncio.run(vllm_control(request, None)).status_code == 204
    assert engine.mock_calls == [
        call.wake_up(tags=["weights"]),
        call.collective_rpc("reload_weights", kwargs={"weights_path": "/checkpoint-8"}),
        call.wake_up(tags=["kv_cache"]),
    ]
