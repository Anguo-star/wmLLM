"""Offline recipe, launcher and cross-node preflight contracts."""

import io
import json
import os
import shlex
import signal
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from wmllm.eval.benchmarks import (
    assets,
    cli,
    models,
    recipe_layout,
    recipe_summary,
    results,
)
from wmllm.eval.benchmarks.recipe import (
    load_recipe,
    load_recipe_data,
    load_recipes,
    resolve_recipe_data,
    resolve_recipe_list,
    task_entry,
    task_summary,
)
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import (
    RECORDING,
    BenchmarkError,
    ExecutionOptions,
    RunRequest,
)
from wmllm.eval.serving import normalize_backend_args

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs/eval"
ERQA = {"task": "erqa"}
QUESTION = {"benchmark": "erqa", "protocol": "official", "all": True}


@pytest.fixture
def config(tmp_path, monkeypatch):
    for name in (
        *("WM_BENCHMARK_" + key.upper() for key in RECORDING),
        "RUN_ID",
        "MODEL",
        "MODEL_DIR",
        "GPU",
        "TP",
        "RUN_KEY",
        "BASE_URL",
        "WM_BENCHMARK_BASE_URL",
        "WM_BENCHMARK_MODELS",
        "WM_DOWNLOAD_DIR",
        "WM_AG_DATA",
        "WM_EVAL_OUTPUT",
        "MODELS_DIR",
        "DATA_DIR",
        "WM_RUNTIME",
        "RUNTIME_DIR",
        "WM_BENCHMARK_ENABLE_THINKING",
        "ENABLE_THINKING",
        "NNODES",
        "MA_NUM_HOSTS",
        "VC_TASK_INDEX",
        "NODE_RANK",
        "NPROC_PER_NODE",
        "WORKERS_PER_NODE",
        "BACKEND",
        "SERVE_MODE",
    ):
        monkeypatch.delenv(name, raising=False)

    def write(**settings):
        data = {"model": "${MODELS_DIR}/local", "run_key": "demo", "tasks": [ERQA]}
        path = tmp_path / "recipe.yaml"
        path.write_text(yaml.safe_dump({**data, **settings}))
        return path

    return write


def test_resolved_paths_and_overrides(config, tmp_path, monkeypatch):
    directory = tmp_path / "path with spaces"
    model = directory / "wm_runtime/qwen3_8_27b/v0-20261222-182054/checkpoint-3000/hf"
    model.parent.mkdir(parents=True)
    model.symlink_to(tmp_path / ".hf-abc")
    path = config(
        download_dir=str(directory),
        output_dir="${WM_RUNTIME}/scores",
        model="${RUNTIME_DIR}/qwen3_8_27b/v0-20261222-182054/checkpoint-3000/hf",
        ENV={
            "CACHE": "${DATA_DIR}/x",
            "SOURCE": "${CODE_DIR}",
            "STORE": "${WM_AG_DATA}",
            "SWITCH": False,
            "LIMIT": 12,
        },
        serving={"tp": 2, "enable_thinking": False},
        distributed={"resume": False, "workers_per_node": 3, "node_timeout": 60},
    )
    recipe = load_recipe(path)
    env = recipe.environment
    assert env["MODEL_DIR"] == str(model)
    assert env["MODEL"] == "qwen3_8_27b-v0-20261222-182054-step3000"
    assert env["WM_EVAL_OUTPUT"] == str(directory / "wm_runtime/scores")
    assert env["SOURCE"] == str(ROOT) and env["STORE"] == str(directory)
    assert env["CACHE"] == str(directory / "data/x") and env["SWITCH"] == "false"
    assert env["WM_BENCHMARK_ENABLE_THINKING"] == "false"
    assert not recipe.execution.resume
    for key, value in {
        "WM_DOWNLOAD_DIR": tmp_path,
        "LIMIT": 20,
        "TP": 3,
        "WORKERS_PER_NODE": 2,
        "MODEL": "from-env",
        "WM_BENCHMARK_ENABLE_THINKING": "true",
    }.items():
        monkeypatch.setenv(key, str(value))
    recipe = load_recipe(path, model="cli", workers_per_node=9)
    assert recipe.environment["STORE"] == str(tmp_path)
    assert recipe.environment["LIMIT"] == "20" and recipe.environment["TP"] == "3"
    assert recipe.environment["WM_BENCHMARK_ENABLE_THINKING"] == "true"
    assert recipe.items[0][0]["model"] == "cli" and recipe.execution.workers_per_node == 9


def test_direct_recipe_cloud_rank(config, monkeypatch):
    path = config()
    monkeypatch.setenv("MA_NUM_HOSTS", "6")
    with pytest.raises(BenchmarkError, match="NODE_RANK"):
        load_recipe(path)
    monkeypatch.setenv("VC_TASK_INDEX", "5")
    options = load_recipe(path).execution
    assert (options.nnodes, options.node_rank) == (6, 5)


def test_collection_and_exclusions(config):
    recipe = load_recipe(
        config(
            tasks=[
                {
                    "collection": "open-lite",
                    "exclude": ["full500", "libero/libero_plus"],
                    "overrides": {"timeout": 42},
                    "on_unavailable": "skip",
                },
                {"task": "robotwin", "manifest": "sampled50"},
            ]
        )
    )
    assert len(recipe.items) == 8
    for req, policy in recipe.items[:-1]:
        assert policy == "skip" and "manifest" not in req and req["timeout"] == 42
    assert recipe.items[-1][1] == "fail" and recipe.items[-1][0]["manifest"] == "sampled50"


@pytest.mark.parametrize(
    "task, protocol, scope, expected",
    [
        ("robotwin", "nanoastra", {"manifest": "full500"}, "500 局"),
        ("libero", "libero_spatial", {"all": True, "episodes": 50}, "500 局"),
        ("erqa", "official", {"all": True}, "400 题"),
        ("cv-bench", "test", {"all": True}, "2638 题"),
        ("mmmu", "validation", {"all": True}, "900 题"),
        ("inspatio", "public-mujoco", {"all": True}, "4 布局"),
        ("track-b", "next_state", {"all": True}, "400 对"),
        ("simpler", "visual_matching", {"all": True}, None),
        ("libero-max", "lite", {"all": True}, "800 对"),
        ("mail-bench", "protocol-core", {"all": True}, "900 场景"),
        ("roboquiz", "vqa3", {"all": True}, "? 题"),
    ],
)
def test_task_defaults(config, task, protocol, scope, expected):
    [(req, policy)] = load_recipe(config(tasks=[{"task": task}])).items
    assert policy == "fail"
    assert req == {
        "benchmark": task,
        "protocol": protocol,
        "purpose": "experiment",
        "model": "local",
        **scope,
        **RECORDING,
    }
    line = task_summary(req)
    assert line.startswith(f"{task}/{protocol} ")
    if expected:
        assert f"count={expected}" in line


@pytest.mark.parametrize(
    "entry, expected",
    [
        ({"task": "robotwin", "episodes": 2}, "all=true config=paused episodes=2 count=100 局"),
        ({"task": "robotwin", "config": "paused"}, "episodes=10 count=500 局"),
        ({"task": "robotwin", "config": "blocking"}, "episodes=5 count=250 局"),
        ({"task": "robotwin", "subtask": "click_bell"}, "count=10 局"),
        ({"task": "robotwin", "manifest": "sampled50"}, "manifest=sampled50 count=50 局"),
        ({"task": "robotwin", "episodes": 20}, "all=true config=paused episodes=20 count=1000 局"),
        ({"task": "robotwin", "protocol": "official"}, "all=true episodes=100 count=5000 局"),
        ({"task": "robotwin", "protocol": "official", "all": True}, "episodes=100 count=5000 局"),
        ({"task": "robotwin", "protocol": "official", "episodes": 3}, "episodes=3 count=150 局"),
        ({"task": "robotwin", "protocol": "official", "subtask": "click_bell"}, "episodes=1 count=1 局"),
        ({"task": "robotwin", "all": False}, "count=10 局"),
        ({"task": "libero", "protocol": "libero_plus"}, "manifest=sampled56 count=56 局"),
        ({"task": "libero", "protocol": "libero_plus", "seed": 1}, "count=10030 局"),
        ({"task": "libero", "protocol": "libero_plus", "episodes": 1}, "count=10030 局"),
        ({"task": "libero", "protocol": "libero_object"}, "all=true episodes=50 count=500 局"),
        ({"task": "libero", "protocol": "libero_goal"}, "all=true episodes=50 count=500 局"),
        ({"task": "libero", "protocol": "libero_10", "episodes": 2}, "count=20 局"),
        ({"task": "libero", "all": True}, "all=true episodes=50 count=500 局"),
        ({"task": "libero", "all": True, "episodes": 2}, "episodes=2 count=20 局"),
        ({"task": "erqa", "all": False}, "all=false count=1 题"),
        ({"task": "erqa", "question_id": "abc"}, "question_id=abc count=1 题"),
        ({"task": "cv-bench", "question_type": "2D"}, "question_type=2D"),
        ({"task": "inspatio", "case": "abc"}, "case=abc count=1 布局"),
        ({"task": "libero-max", "pairs": 7}, "pairs=7 count=7 对"),
        ({"task": "libero-max", "event": "camera_shift"}, "event=camera_shift count=100 对"),
    ],
)
def test_task_overrides_and_roundtrip(config, entry, expected):
    [(req, policy)] = load_recipe(config(tasks=[entry])).items
    if "subtask" in entry:
        assert req["task"] == "click_bell" and "subtask" not in req
        assert "subtask=click_bell" in task_summary(req)
    if entry.keys() & {"subtask", "manifest", "case", "question_id", "question_type", "event", "pairs"}:
        assert "all" not in req
    if entry.get("config") == "blocking":
        assert req["all"] and req["episodes"] == 5 and "manifest" not in req
    assert expected in task_summary(req)
    public = task_entry(req, policy)
    assert not public.keys() & {"benchmark", "model", *RECORDING}
    assert load_recipe(config(tasks=[public])).items == [(req, policy)]


def test_libero_subtask_keeps_single_episode(config):
    [(req, _)] = load_recipe(config(tasks=[{"task": "libero", "subtask": "libero_spatial:0"}])).items
    assert "all" not in req and "episodes" not in req
    assert "episodes=1 count=1 局" in task_summary(req)


def test_task_errors_explain_migration(config):
    with pytest.raises(BenchmarkError, match="请使用 tasks 替代 benchmarks.*subtask"):
        load_recipe(config(benchmarks=[QUESTION]))
    with pytest.raises(BenchmarkError, match="请使用 task 指定评测集名称.*subtask"):
        load_recipe(config(tasks=[QUESTION]))


def test_counts_use_installed_indices_or_service_plan(config, monkeypatch, tmp_path):
    from wmllm.eval.benchmarks.adapters import cv_bench, simpler

    grid = tmp_path / "visual_matching.json"
    grid.write_text(json.dumps({k: [{"resets": [1, 2]}] for k in simpler.PROTOCOLS["visual_matching"]}))
    monkeypatch.setattr(simpler, "manifest", lambda protocol: grid)
    monkeypatch.setattr(
        cv_bench.ADAPTER,
        "metadata",
        lambda: [{"group": "2D", "question_id": "q1"}, {"group": "3D", "question_id": "q2"}],
    )
    tasks = [{"task": "simpler"}, {"task": "cv-bench", "question_type": "2D"}]
    [(sim, _), (vqa, _)] = load_recipe(config(tasks=tasks)).items
    assert "count=10 局" in task_summary(sim)
    assert "count=1 题" in task_summary(vqa)
    assert "count=20 题" in task_summary(vqa, SimpleNamespace(expected=20))
    grid.unlink()
    assert "count=? 局" in task_summary(sim)


@pytest.mark.parametrize(
    "entry",
    [
        "erqa",
        {},
        {"task": "robotwin", "protocol": "official", "manifest": "sampled50"},
        {"task": "robotwin", "manifest": "full500", "subtask": "click_bell"},
        {"task": "robotwin", "manifest": ["sampled50"]},
        {"task": "robotwin", "config": "garbage"},
        {"task": "robotwin", "config": None},
        {"task": "robotwin", "episodes": None},
        {"task": "robotwin", "episodes": 21},
        {"task": "robotwin", "manifest": "full500", "episodes": 10},
        {"task": "robotwin", "seed": 123},
        {"task": "inspatio", "protocol": "official-isaac", "case": "other"},
        {"task": "mmmu", "subtask": "other"},
        {"task": "mmmu", "question_id": None},
        {"task": "libero", "protocol": "libero_plus", "episodes": 2},
        {"task": "libero", "subtask": "abc", "all": True},
        {"task": "erqa", "protocol": None},
        {"task": "erqa", "interval": 100},
    ],
)
def test_task_validation(config, entry):
    with pytest.raises(BenchmarkError):
        load_recipe(config(tasks=[entry]))


def test_in_memory_preflight_and_collection_sources(config, monkeypatch):
    path = config(tasks=[{"collection": "open-lite"}, {"task": "track-b", "protocol": "postgrasp"}])
    data = load_recipe_data(path)
    expected = load_recipe(path)
    for key in ("RESUME", "MODEL", "NNODES", "WM_BENCHMARK_SAVE_LOGS", "WM_EVAL_OUTPUT"):
        monkeypatch.setenv(key, "training-only")
    indices = []
    recipe = resolve_recipe_data(data, environ={}, indices=indices, recipe_path=path)
    assert recipe == expected
    assert indices == [0] * 9 + [1]
    assert recipe.items[-1][0]["config"] == "offline1"
    assert data == load_recipe_data(path)
    assert os.environ["RESUME"] == "training-only"
    identity = "/model/checkpoint-500#step-500"
    recipe = resolve_recipe_data(dict(data, layout="legacy"), environ={"WM_BENCHMARK_CHECKPOINT_IDENTITY": identity})
    assert recipe.execution.checkpoint_identity == identity


@pytest.mark.parametrize(
    "settings",
    [
        {"unknown": 1},
        {"serving": {"host": "foo"}},
        {"distributed": {"node_rank": 1}},
        {"serving": {"tp": 0}},
        {"serving": {"enable_thinking": "false"}},
        {"serving": {"mem_fraction": 1.2}},
        {"distributed": {"resume": "yes"}},
        {"distributed": {"stagger_seconds": -1}},
        {"model": None},
        {"model": "${MISSING}/hf"},
        {"ENV": {"TP": 2}},
        {"ENV": {"OPENAI_API_KEY": "not-allowed"}},
        {"ENV": {"WM_BENCHMARK_CHECKPOINT_IDENTITY": "not-allowed"}},
        {"ENV": {"WM_BENCHMARK_MODELS": "bad"}},
        {"ENV": {"NODE_RANK": 1}},
        {"ENV": {"TEST": []}},
        {"ENV": {"bad-name": 1}},
        {"on_unavailable": "ignore"},
        {"purpose": "other"},
        {"tasks": []},
        {"tasks": [ERQA, {"task": "erqa", "all": True}]},
        {"tasks": [{"collection": "open-lite"}, ERQA]},
        {"tasks": [{"collection": "open-lite", "exclude": ["full500", "typo"]}]},
        {"tasks": [{"collection": "open-lite", "overrides": {"model": "override"}}]},
        {"tasks": [{"collection": "open-lite", **ERQA}]},
        {"tasks": [{**ERQA, "unexpected": True}]},
        {"tasks": [{**ERQA, "episodes": 10}]},
        {"tasks": [{**ERQA, "on_unavailable": "ignore"}]},
    ],
)
def test_invalid_settings(config, settings):
    with pytest.raises(ValueError):
        load_recipe(config(**settings))


@pytest.mark.parametrize("key", [
    "LD_LIBRARY_PATH", "PYTHONHOME", "PYTHONNOUSERSITE", "VIRTUAL_ENV",
    "SETUPTOOLS_USE_DISTUTILS", "WM_EXPORT_HF_PYTHON", "WM_EVAL_SERVER_PYTHON",
])
def test_recipe_cannot_override_launcher_python_environment(config, key):
    with pytest.raises(BenchmarkError, match=f"ENV 不能设置 {key}"):
        load_recipe(config(ENV={key: "/foreign"}))


def test_duplicate_keys_and_no_implicit_download(config):
    path = config()
    with path.open("a") as file:
        file.write("serving: {tp: 1, tp: 4}\n")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_recipe(path)
    with pytest.raises(BenchmarkError, match="--group or --asset"):
        assets.select_assets()


@pytest.mark.parametrize(
    "args",
    [
        ["--host", "name"],
        {"api_key": "not-allowed"},
        ["--api-key=not-allowed"],
        ["--port=8000"],
        {"served_model_name": "name"},
        {"tp_size": 2},
        ["--tensor_parallel_size", "2"],
        ["-tp", "2"],
        ["--mem-fraction-static", "0.5"],
        {"mem_fraction_static": 0.5},
    ],
)
def test_managed_and_duplicate_flags(config, args):
    with pytest.raises(ValueError):
        load_recipe(config(serving={"mem_fraction": 0.6, "backend_args": {"sglang": args}}))


def test_native_args_and_memory(config):
    from wmllm.trainer.sft import read_evaluation

    raw = {
        "vllm": ["--gpu-memory-utilization=0.7", "--dtype", "auto"],
        "sglang": {
            "mem_fraction_static": 0.6,
            "disable_cuda_graph": True,
            "extra": [1, 2],
            "flag": None,
            "nested": {"language": "中文"},
        },
    }
    tokens = normalize_backend_args(raw)
    settings = {}
    read_evaluation({"evaluation": {"backend_args": raw}}, {}, settings)
    assert json.loads(settings["WM_EVAL_BACKEND_ARGS"]) == tokens
    assert tokens["sglang"] == [
        "--mem-fraction-static",
        "0.6",
        "--disable-cuda-graph=true",
        "--extra",
        "1",
        "2",
        "--flag",
        "--nested",
        '{"language": "中文"}',
    ]
    recipe = load_recipe(config(serving={"backend_args": raw}))
    assert (
        recipe.server_args == tokens["sglang"][2:] and recipe.environment["MEM_FRACTION"] == "0.6"
    )
    recipe = load_recipe(config(serving={"backend": "vllm", "backend_args": raw}))
    assert recipe.server_args == ["--dtype", "auto"] and recipe.environment["MEM_FRACTION"] == "0.7"


@pytest.mark.parametrize("setting", ["", "true", "false"])
def test_chat_template(monkeypatch, setting):
    monkeypatch.setenv("WM_BENCHMARK_ENABLE_THINKING", setting)

    def response(request, timeout):
        body = json.loads(request.data)
        if setting:
            assert body["chat_template_kwargs"] == {"enable_thinking": setting == "true"}
        else:
            assert "chat_template_kwargs" not in body
        return io.BytesIO(b'{"choices":[{"message":{"content":"A"}}]}')

    monkeypatch.setattr(models, "urlopen", response)
    assert models.complete("example", []) == "A"


@pytest.mark.parametrize("reason", ["stop", "length"])
def test_empty_generation_keeps_raw_response_and_scores_no_answer(monkeypatch, reason):
    from wmllm.eval.benchmarks.adapters import erqa

    message = {"role": "assistant", "content": None}
    reply = {"choices": [{"message": message, "finish_reason": reason}]}
    monkeypatch.setattr(models, "urlopen", lambda *a, **kw: io.BytesIO(json.dumps(reply).encode()))
    records = []
    answer = models.complete("example", [], record=records.append)
    assert answer == "" and not erqa.score(answer, "A", "official")
    assert records == [reply] and records[0]["choices"][0]["message"]["content"] is None
    for invalid in (
        {"message": message, "finish_reason": "error"},
        {"message": dict(message, tool_calls=[{}]), "finish_reason": reason},
        {"message": dict(message, content=[]), "finish_reason": reason},
        {"message": {"role": "assistant"}, "finish_reason": reason},
    ):
        reply["choices"] = [invalid]
        with pytest.raises(BenchmarkError, match="模型响应格式无效"):
            models.complete("example", [])


def test_complete_retries_transient_transport_errors_only(monkeypatch):
    import http.client
    from urllib.error import HTTPError

    monkeypatch.setattr(models.time, "sleep", lambda _: None)
    calls = []

    def flaky(request, timeout):
        calls.append(timeout)
        if len(calls) == 1:
            raise http.client.RemoteDisconnected("Remote end closed connection")
        if len(calls) == 2:
            raise TimeoutError("timed out")
        return io.BytesIO(b'{"choices":[{"message":{"content":"B"}}]}')

    monkeypatch.setattr(models, "urlopen", flaky)
    assert models.complete("example", []) == "B"
    assert len(calls) == 3

    calls.clear()

    def bad_request(request, timeout):
        calls.append(timeout)
        raise HTTPError(request.full_url, 400, "Bad Request", {}, io.BytesIO(b"bad"))

    monkeypatch.setattr(models, "urlopen", bad_request)
    with pytest.raises(BenchmarkError) as exc:
        models.complete("example", [])
    assert exc.value.code == "MODEL_UNAVAILABLE" and len(calls) == 1


def test_cli_recipe_uses_environment_and_restores_signal(config, monkeypatch, capsys):
    monkeypatch.setenv("MODEL_DIR", "")  # The launcher exports this for external endpoints.
    path = config(
        model=None,
        model_name="external",
        serving={"base_url": "http://test/v1"},
        distributed={"resume": False},
    )
    previous = signal.getsignal(signal.SIGTERM)

    def ready(self, request, action):
        assert models.api_base() == "http://test/v1" and request["model"] == "external"
        assert signal.getsignal(signal.SIGTERM) == signal.default_int_handler
        raise BenchmarkError("missing", "BENCHMARK_UNAVAILABLE", 503)

    monkeypatch.setattr(BenchmarkService, "_ready", ready)
    assert cli.main(["recipe", str(path), "--dry-run", "--json", "--run-key", "cli"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["run_key"] == "cli" and data["name"] == "external" and data["iter"] == "base"
    assert data["items"][0]["run_key"].endswith("/0-erqa-official-")
    assert signal.getsignal(signal.SIGTERM) == previous
    assert "WM_BENCHMARK_BASE_URL" not in os.environ


def test_node_consensus_and_retry(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    calls = []

    def node(rank, ready):
        options = ExecutionOptions(
            nnodes=2, node_rank=rank, run_key="shared", poll_interval=0.01, node_timeout=3
        )
        service = BenchmarkService()

        def check(req, action):
            if not ready:
                raise BenchmarkError("missing", "BENCHMARK_UNAVAILABLE", 503)
            return SimpleNamespace(expected=2, request=RunRequest("erqa", "official")), "check"

        def execute(req, *, execution, prepared, dry_run, on_progress=None):
            calls.append((rank, execution.run_key))
            assert prepared[0].expected == 2 and prepared[1] == "check"
            return {"status": "completed"}

        service._ready = check
        service.run = execute
        return service.run_recipe([(QUESTION, "skip")], execution=options)

    with ThreadPoolExecutor(2) as pool:
        mismatch = [pool.submit(node, rank, bool(rank)) for rank in (1, 0)]
        assert all(f.exception().code == "PLAN_CHANGED" for f in mismatch)
        skipped = [pool.submit(node, rank, False) for rank in (1, 0)]
        assert all(f.result()["items"][0]["status"] == "skipped" for f in skipped)
        assert not calls
        good = [pool.submit(node, rank, True) for rank in (1, 0)]
        assert all(f.result()["items"][0]["status"] == "completed" for f in good)
        assert sorted(calls) == [(rank, "shared/0-erqa-official-") for rank in (0, 1)]


@pytest.mark.parametrize("code", ["MODEL_UNAVAILABLE", "INVALID_REQUEST", "BENCHMARK_UNAVAILABLE"])
def test_skip_policy_is_limited_to_preflight(monkeypatch, tmp_path, code):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    service = BenchmarkService()

    def check(req, action):
        raise BenchmarkError("bad", code)

    service._ready = check
    policy = "fail" if code == "BENCHMARK_UNAVAILABLE" else "skip"
    with pytest.raises(BenchmarkError) as exc:
        service.run_recipe([(QUESTION, policy)])
    assert exc.value.code == code


def launch(*args, **environment):
    return subprocess.run(
        ["bash", "scripts/eval/run_eval.sh", "--dry-run", *args],
        cwd=ROOT,
        env=dict(PATH=os.environ["PATH"], HOME=os.environ["HOME"], **environment),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )


def test_offline_tp_preview_respects_explicit_allocation():
    config = f"--EVAL_CONFIG={CONFIGS / 'base/qwen3_8_27b.yaml'}"
    preview = launch(config)
    assert preview.returncode == 0 and "--GPU=0,1,2,3 --TP=4" in preview.stdout
    assert preview.stdout.count("-m wmllm.serving") == 1
    for env in ({"MA_NUM_GPUS": "1"}, {"NPROC_PER_NODE": "2"}, {"CUDA_VISIBLE_DEVICES": "3,5"}):
        result = launch(config, **env)
        assert result.returncode and "TP exceeds selected GPUs" in result.stderr


@pytest.mark.parametrize("version", ["base", "sft3000"])
def test_cloud_recipe(version, tmp_path):
    path = CONFIGS / (
        "base/qwen3_8_27b.yaml"
        if version == "base"
        else "sft/fast_action/v9_qwen3_8_27b_sft3000.yaml"
    )
    result = launch(
        "--EVAL_CONFIG",
        str(path),
        "--work_dir",
        str(ROOT),
        "--run_shell_script=scripts/eval/run_eval.sh",
        "--MA_NUM_HOSTS=6",
        "--MA_NUM_GPUS",
        "8",
        "--np=48",
        "--ag_data",
        "/data",
        "--wm_share=/share",
        "--OUTPUT_DIR=/unused",
        "--LOG_DIR",
        "/logs",
        "--ag_models_nlp=/models",
        "--END_POINT",
        "test",
        VC_TASK_INDEX="5",
        VC_WORKER_HOSTS="a,b,c,d,e,f",
        WM_DOWNLOAD_DIR=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "WM_PLATFORM_LAUNCH=1 NPROC_PER_NODE=8 NNODES=6 NODE_RANK=5" in out
    assert f"model_name=Qwen3.8-27B-{version}" in out
    prefix = "" if version == "base" else "v9-"
    assert f"run_key={prefix}qwen3.8-27b-{version} enable_thinking=false" in out
    assert "save_trajectories=true save_videos=false save_logs=true" in out
    assert "robotwin/nanoastra all=true config=paused episodes=10 count=500 局" in out
    assert out.count("--READY_FILE=") == 2
    assert out.count("count=500 ") == 5
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        assert f"libero/{suite}" in out
    for count in (400, 2638, 900):
        assert f"count={count} " in out
    for group in ("0,1,2,3", "4,5,6,7"):
        assert f"--GPU={group} --TP=4" in out
    args = shlex.split(out.splitlines()[-1])
    assert args[args.index("--gpus") + 1] == "0,4,1,5,2,6,3,7"
    urls = args[args.index("--endpoints") + 1].split(",")
    assert json.loads(args[args.index("--gpu-endpoints") + 1]) == {
        str(i): urls[i // 4] for i in range(8)
    }
    assert not list(tmp_path.iterdir())


def test_dry_run_subtask_and_episodes(config, tmp_path):
    path = config(tasks=[{"task": "robotwin", "subtask": "click_bell", "episodes": 2}])
    result = launch(f"--EVAL_CONFIG={path}", WM_DOWNLOAD_DIR=str(tmp_path))
    assert result.returncode == 0, result.stderr
    assert "robotwin/nanoastra subtask=click_bell" in result.stdout
    assert "episodes=2 count=2 局 [unavailable" in result.stdout


def test_cli_over_env_over_yaml(config, tmp_path):
    path = config(serving={"tp": 1, "serve_mode": "single", "enable_thinking": True})
    result = launch(
        "--TP=2",
        "--GPU",
        "1,3,5,7",
        "--MODEL=served",
        "--MODEL_DIR=/other",
        "--MEM_FRACTION=0.5",
        "--WORKERS_PER_NODE=3",
        "--RUN_KEY=cli",
        "--SERVE_MODE=tp_pool",
        "--BACKEND=vllm",
        "--ENABLE_THINKING=false",
        "--MIN_FREE_GPU_MB=20",
        "--STAGGER_SECONDS=2",
        EVAL_CONFIG=str(path),
        TP="4",
        MODEL="env",
        WM_DOWNLOAD_DIR=str(tmp_path),
    )
    assert result.returncode == 0, result.stderr
    for text in (
        "--GPU=1,3 --TP=2",
        "--GPU=5,7 --TP=2",
        "model=/other model_name=served",
        "--MEM_FRACTION=0.5",
        "--workers-per-node 3",
        "--run-key cli",
        "--BACKEND=vllm",
        "--stagger-seconds 2",
        "--min-free-gpu-mb 20",
        "enable_thinking=false",
    ):
        assert text in result.stdout


@pytest.mark.parametrize(
    "flags",
    [
        ["--MA_NUM_HOSTS=2", "--MASTER_ADDR=test"],
        ["--MA_NUM_GPU=8"],
        ["--COLLECTION=lite"],
        ["--", "run", "erqa"],
        ["--", "suite", "lite"],
        ["--GPU=0,1,2", "--TP=2", "--SERVE_MODE=tp_pool"],
    ],
)
def test_launcher_rejects_conflicts_and_typos(config, flags):
    result = launch(f"--EVAL_CONFIG={config()}", *flags)
    assert result.returncode and "[benchmark]" in result.stderr


@pytest.mark.parametrize("combination", product((True, False), repeat=3))
def test_recording_switches(config, combination):
    toggles = dict(zip(RECORDING, combination, strict=True))
    recipe = load_recipe(config(recording=toggles))
    assert RunRequest(**recipe.items[0][0]).recording == toggles
    for key, value in toggles.items():
        assert recipe.environment["WM_BENCHMARK_" + key.upper()] == str(value).lower()


@pytest.mark.parametrize("name", RECORDING)
def test_recording_precedence_and_types(config, name, monkeypatch, capsys):
    assert RunRequest("erqa").recording == RECORDING
    path = config(recording={name: False}, on_unavailable="skip")
    variable = "WM_BENCHMARK_" + name.upper()
    monkeypatch.setenv(variable, "true")
    assert load_recipe(path).items[0][0][name]
    assert getattr(RunRequest("erqa"), name)
    assert not load_recipe(path, **{name: False}).items[0][0][name]
    flag = "--" + name.replace("_", "-")
    assert cli.main(["recipe", str(path), "--dry-run", "--json", flag + "=false"]) == 0
    assert json.loads(capsys.readouterr().out)["items"][0]["request"][name] is False
    proc = launch(f"--EVAL_CONFIG={path}", "--" + name.upper() + "=false", **{variable: "true"})
    assert proc.returncode == 0 and f"{name}=false" in proc.stdout
    monkeypatch.setenv(variable, "1")
    with pytest.raises(BenchmarkError):
        load_recipe(path)
    monkeypatch.delenv(variable)
    for value in [0, None, "true", 1.0]:
        with pytest.raises(BenchmarkError):
            load_recipe(config(recording={name: value}))
        with pytest.raises(BenchmarkError):
            RunRequest("erqa", **{name: value})
    for key in (variable, name.upper(), "RECORDING"):
        with pytest.raises(BenchmarkError, match="ENV"):
            load_recipe(config(ENV={key: True}))


def test_recording_schema_and_layout(config):
    for settings in ({"unknown": False}, None, True):
        with pytest.raises(BenchmarkError):
            load_recipe(config(recording=settings))
    path = config()
    with path.open("a") as out:
        out.write("recording: {save_videos: yes}\n")
    with pytest.raises(BenchmarkError):
        load_recipe(path)
    assert load_recipe(CONFIGS / "template.yaml").items[0][0]["save_logs"]
    base, tuned = [
        yaml.safe_load((CONFIGS / name).read_text())
        for name in ("base/qwen3_8_27b.yaml", "sft/fast_action/v9_qwen3_8_27b_sft3000.yaml")
    ]
    for key in ("recording", "serving", "distributed", "tasks"):
        assert base[key] == tuned[key]
    assert base["recording"] == RECORDING
    assert "workers_per_node" not in base["distributed"]
    assert all((CONFIGS / name / ".gitkeep").is_file() for name in ("cpt", "rl"))


def test_recipe_publication_and_read_only_checks(config, tmp_path, monkeypatch, capsys):
    output = tmp_path / "scores"
    path = config(output_dir=str(output), on_unavailable="skip", serving={"enable_thinking": False})
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(output))
    folder = output / "recipe/base"

    def unavailable(self, request, action):
        if folder.exists():
            assert results.read(folder / "summary.json")["items"][0]["status"] == "pending"
            assert "Pending" in (folder / "summary.md").read_text()
        raise BenchmarkError("missing", "BENCHMARK_UNAVAILABLE", 503)

    monkeypatch.setattr(BenchmarkService, "_ready", unavailable)
    args = ["recipe", str(path), "--json"]
    assert cli.main([*args, "--dry-run"]) == 0
    capsys.readouterr()
    for mode in ("--startup-check", "--dry-run"):
        result = subprocess.run(
            ["bash", "scripts/eval/run_eval.sh", mode, f"--EVAL_CONFIG={path}"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        assert result.returncode == 0, result.stderr
    assert not output.exists()
    assert cli.main(args) == 0
    snapshot = results.read(folder / "summary.json")
    assert snapshot["items"][0]["status"] == "skipped" and snapshot["status"] == "completed"
    assert snapshot["enable_thinking"] is False and snapshot["recording"] == RECORDING
    assert snapshot["model_name"] == "local" and snapshot["checkpoint"].endswith("/local")
    assert (folder / "summary.md").read_text() == recipe_summary.markdown(snapshot)


@pytest.mark.parametrize("logs,exit_code", [(False, 7), (True, 0), (True, 23)])
def test_launcher_node_log_and_automatic_key(config, tmp_path, logs, exit_code):
    output = tmp_path / "with spaces"
    path = config(
        run_key=None,
        output_dir=str(output),
        model=None,
        model_name="fake",
        serving={"base_url": "http://unused/v1"},
    )
    wrapper = tmp_path / "python"
    wrapper.write_text("""#!/usr/bin/env bash
if [[ $1 == -m && $2 == wmllm.eval ]]; then
    echo "stdout-$RUN_KEY"
    echo "stderr-$RUN_KEY" >&2
    echo "$RUN_KEY" > "$KEY_FILE"
    exit "$RC"
fi
exec python3 "$@"
""")
    wrapper.chmod(0o755)
    key_file = tmp_path / "key"
    process = subprocess.run(
        [
            "bash",
            "scripts/eval/run_eval.sh",
            f"--EVAL_CONFIG={path}",
            f"--SAVE_LOGS={str(logs).lower()}",
        ],
        env=dict(
            os.environ, WM_BENCHMARK_PYTHON=str(wrapper), KEY_FILE=str(key_file), RC=str(exit_code)
        ),
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    assert process.returncode == exit_code, process.stderr
    key = key_file.read_text().strip()
    assert len(key) == 32
    for source in ("stdout", "stderr"):
        assert f"{source}-{key}" in process.stdout + process.stderr
    if logs:
        folder = output / "fake/base"
        (log,) = (folder / "logs").glob("node-00-*-*.log")
        assert f"stdout-{key}" in log.read_text() and f"stderr-{key}" in log.read_text()
    else:
        assert not output.exists()


def test_http_command_keeps_effective_recording_flags(config, monkeypatch):
    from apps.console.benchmark_api import BenchmarkAPI
    from wmllm.eval.benchmarks.service import validate
    from wmllm.eval.benchmarks.types import BenchmarkRunPlan

    service = BenchmarkService()
    monkeypatch.setenv("WM_BENCHMARK_SAVE_LOGS", "false")
    data = dict(QUESTION, save_trajectories=False, save_videos=True)

    def plan(request):
        return BenchmarkRunPlan(
            validate(request), "vqa", "1", ("q",), 1, False, (), "mock", "fixture"
        )

    monkeypatch.setattr(service, "plan", plan)
    result, status = BenchmarkAPI(service).post("/benchmark/plan", data)
    assert status == 200
    args = vars(cli.parser().parse_args(shlex.split(result["command"])[4:]))
    assert {k: args[k] for k in RECORDING} == {
        "save_trajectories": False,
        "save_videos": True,
        "save_logs": False,
    }
    with pytest.raises(BenchmarkError):
        service.plan(dict(QUESTION, save_logs=1))


def test_layout_priority_and_fallbacks(config, tmp_path):
    run = tmp_path / "experiment/v8-20261225-123456"
    model = run / "checkpoint-400/hf"
    model.mkdir(parents=True)
    path = config(model=str(model), model_name="served", name="auto", iter=None)
    record = run / "wm_launch.json"
    for metadata, expected in (
        ({"run_name": "recorded", "save_dir": "/a/run", "recipe": "/b/train.yaml"}, "recorded"),
        ({"save_dir": "/a/run", "recipe": "/b/train.yaml"}, "run"),
        ({"recipe": "/b/train.yaml"}, "train"),
        ({}, "experiment"),
    ):
        record.write_text(json.dumps(metadata))
        options = load_recipe(path).execution
        assert (options.name, options.iter) == (expected, "iter-400")
    path = config(model=str(model.parent), name="yaml", iter="sft3000")
    options = load_recipe(path).execution
    assert (options.name, options.iter) == ("yaml", "sft3000")
    options = load_recipe(path, name="override", iter="auto").execution
    assert (options.name, options.iter) == ("override", "iter-400")
    for value in (400, "400", "iter-400"):
        assert load_recipe(config(model=str(model), iter=value)).execution.iter == "iter-400"
    path = config(model="/models/weights", model_name="served")
    assert load_recipe(path).execution.name == "served"
    assert load_recipe(path, model="cli").execution.name == "cli"
    path = config(model="/models/weights")
    assert load_recipe(path).execution.name == path.stem
    assert resolve_recipe_data(load_recipe_data(path)).execution.name == "weights"
    for path in (CONFIGS / "base").glob("*.yaml"):
        options = load_recipe(path).execution
        assert (options.name, options.iter) == (path.stem, "base")
    assert load_recipe(config(layout="legacy", name="reserved", iter=5)).execution.layout == "legacy"
    with pytest.raises(BenchmarkError, match="layout"):
        load_recipe(config(layout="other"))


@pytest.mark.parametrize("field", ["name", "iter"])
@pytest.mark.parametrize("value", [
    "", "  ", "a/b", "a\\b", "..", ".secret", "a..b", "x" * 129,
    [], {}, False, True, 1.5, "benchmarks", "runs", "verification", "_comparisons",
])
def test_unsafe_recipe_directory(config, field, value):
    with pytest.raises(BenchmarkError, match=field):
        load_recipe(config(**{field: value}))


def test_named_launcher_overrides_and_prelog_guard(config, tmp_path):
    output = tmp_path / "output"
    model = tmp_path / "experiment/checkpoint-800/hf"
    model.parent.mkdir(parents=True)
    for target in ("weights1", "weights2"):
        (model.parent / target).mkdir()
    model.symlink_to("weights1")
    path = config(
        model=str(model), name="yaml", iter="fixed", run_key=None, output_dir=str(output),
        serving={"serve_mode": "none"}, tasks=[{"task": "roboquiz"}], on_unavailable="skip",
    )

    def run(*args):
        return subprocess.run(
            ["bash", "scripts/eval/run_eval.sh", f"--EVAL_CONFIG={path}", *args],
            env=dict(os.environ, NAME=" polluted", ITER="42", WM_DOWNLOAD_DIR=str(tmp_path)),
            cwd=ROOT, capture_output=True, text=True, timeout=30, check=False,
        )

    overrides = ["--NAME", "chosen", "--ITER=auto"]
    folder = output / "chosen/iter-800"
    for mode in ("--dry-run", "--startup-check"):
        for flags, destination in (([], output / "yaml/fixed"), (overrides, folder)):
            result = run(mode, *flags)
            assert result.returncode == 0, result.stderr
            assert f"directory={destination}" in result.stdout
            if flags and mode == "--dry-run":
                assert "--name=chosen --iter=auto" in result.stdout
    for value in ("400", "iter-400"):
        mismatch = run(f"--ITER={value}")
        assert mismatch.returncode and "checkpoint-800" in mismatch.stderr
    assert not output.exists()
    result = run(*overrides)
    assert result.returncode == 0, result.stderr + result.stdout
    assert len(list((folder / "logs").glob("node-00-*.log"))) == 1
    binding = results.read(folder / ".identity.json")
    summary = results.read(folder / "summary.json")
    assert binding == {
        "schema": 1, "name": "chosen", "iter": "iter-800", "checkpoint": str(model),
        "checkpoint_identity": str(model.resolve()), "run_key": summary["run_key"],
    }
    assert summary["checkpoint"] == str(model) and summary["status"] == "completed"
    before = {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
    model.unlink()
    model.symlink_to("weights2")
    result = run(*overrides)
    assert result.returncode and "CHECKPOINT_MISMATCH" in result.stderr
    assert "weights1" in result.stderr and "--ITER" in result.stderr and "--NAME" in result.stderr
    assert before == {p: p.stat().st_mtime_ns for p in folder.rglob("*")}
    unknown = output / "unknown/base"
    unknown.mkdir(parents=True)
    (unknown / "summary.md").write_text("old")
    result = run("--NAME=unknown", "--ITER=base")
    assert result.returncode and ".identity.json" in result.stderr
    assert [p.name for p in unknown.iterdir()] == ["summary.md"]


def test_concurrent_first_writers_and_unowned_directory(tmp_path, monkeypatch):
    from wmllm.eval.benchmarks import recipe_layout

    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    folder = tmp_path / "shared/base"

    def claim(checkpoint):
        options = ExecutionOptions(
            layout="named", name="shared", iter="base", run_key="same",
            checkpoint_identity=checkpoint,
        )
        recipe_layout.check_identity(folder, options, create=True)
        return checkpoint

    with ThreadPoolExecutor(8) as pool:
        claims = [pool.submit(claim, checkpoint) for checkpoint in ["/first", "/second"] * 4]
    owner = results.read(folder / ".identity.json")["checkpoint_identity"]
    assert [c.result() for c in claims if not c.exception()] == [owner] * 4
    assert [c.exception().code for c in claims if c.exception()] == ["CHECKPOINT_MISMATCH"] * 4
    (folder / ".identity.json").unlink()
    (folder / "keep").touch()
    with pytest.raises(BenchmarkError, match="拒绝覆盖"):
        claim(owner)
    assert [p.name for p in folder.iterdir()] == ["keep"]
    alias = tmp_path / "alias"
    alias.symlink_to(folder.parent)
    options = ExecutionOptions(layout="named", name="alias", iter="other", checkpoint_identity=owner)
    with pytest.raises(BenchmarkError, match="符号链接"):
        recipe_layout.check_identity(alias / "other", options, create=True)
    assert not (folder.parent / "other").exists()


@pytest.fixture
def batch(config, tmp_path):
    experiment = tmp_path / "trial"
    versions = [experiment / "v0-20261225-123456", experiment / "v1-20261226-123456"]
    for step, version in zip((400, 800, 2000), (versions[0], versions[0], versions[1]), strict=True):
        directory = version / f"checkpoint-{step}"
        export = directory / ".hf-test"
        export.mkdir(parents=True)
        for filename in ("config.json", "generation_config.json", "processor_config.json", "tokenizer.json"):
            (export / filename).write_text("{}")
        (export / "model.safetensors.index.json").write_text('{"weight_map":{"a":"shard.safetensors"}}')
        (export / "shard.safetensors").write_bytes(b"data")
        (directory / "hf").symlink_to(export.name)
    for i, version in enumerate(versions):
        root = ("/local/mount", "/cloud")[i]
        save = f"{root}/wm_runtime/outputs/trial"
        record = {
            "save_dir": save, "backend": "swift", "model_dir": root + "/models/qwen",
            "datasets": {"train": [{"name": "same", "path": root + "/data/train"}]},
            "resume_checkpoint": f"{save}/{versions[0].name}/checkpoint-800" if i else None,
        }
        (version / "wm_launch.json").write_text(json.dumps(record))
    return config(
        model=str(experiment), run_key=None, iters=[400, "iter-800", "2000"],
        serving={"serve_mode": "tp_pool", "tp": 1},
        distributed={"node_timeout": 8, "poll_interval": 0.02},
        output_dir=str(tmp_path / "out with spaces"),
    )


@pytest.mark.parametrize("value", [
    None, 400, "400", [], [True], [0], [-2], [0.5], ["auto"], ["iter-0"], [" 1"],
    ["iter-1", "01"], [400, "400"], [None], [{}],
])
def test_invalid_iters(config, value):
    with pytest.raises(BenchmarkError, match="iters"):
        load_recipes(config(iters=value))


@pytest.mark.parametrize("settings,env", [
    ({"iter": 400}, {}), ({"layout": "legacy"}, {}), ({"run_key": "one"}, {}),
    ({"distributed": {"attempt_id": "fixed"}}, {}), ({"serving": {"serve_mode": "none"}}, {}),
    ({"serving": {"base_url": "http://test"}}, {}), ({}, {"RUN_KEY": "fixed"}),
    ({}, {"RUN_ID": "a" * 32}), ({}, {"ATTEMPT_ID": "same"}), ({}, {"SERVE_MODE": "none"}),
    ({}, {"BASE_URL": "http://test"}), ({}, {"WM_BENCHMARK_BASE_URL": "http://test"}),
])
def test_batch_rejects_global_settings(batch, settings, env):
    with pytest.raises(BenchmarkError, match="iters"):
        resolve_recipe_list({**load_recipe_data(batch), **settings}, environ=env)


def test_batch_order_and_single_step_equivalence(batch):
    data = load_recipe_data(batch)
    data["iters"].reverse()
    recipes = resolve_recipe_list(data)
    assert [r.execution.iter for r in recipes] == ["iter-2000", "iter-800", "iter-400"]
    assert len({r.execution.run_key for r in recipes}) == 3
    with pytest.raises(BenchmarkError, match="load_recipes"):
        load_recipe(batch)
    for bad in ("auto", 1200):
        with pytest.raises(BenchmarkError, match="iters"):
            load_recipe(batch, iter=bad)
    for r in recipes:
        opts = r.execution
        assert opts.auto_run_key and opts.checkpoint.endswith("/hf")
        assert opts.checkpoint_identity.endswith("/.hf-test")
        assert r.environment["MODEL"].endswith("step" + opts.iter[5:])
        assert load_recipe(batch, iter=opts.iter) == r
        single = {k: v for k, v in data.items() if k != "iters"}
        assert resolve_recipe_data(single, iter=opts.iter) == r
        single["model"] = opts.checkpoint
        assert resolve_recipe_data(single) == r
        assert load_recipe(batch, iter=opts.iter, environ=r.environment).execution == opts
    assert not Path(data["output_dir"]).exists()


@pytest.mark.parametrize("fault", [
    "missing", "duplicate", "dangling", "shard", "tokenizer", "unexported", "metadata",
    "datasets", "backend", "run_name", "model_dir", "resume_checkpoint", "fork",
])
def test_batch_preflight_rejects_ambiguous_or_incomplete_checkpoints(batch, fault):
    root = Path(load_recipe_data(batch)["model"])
    first, second = sorted(root.glob("v*"))
    folder = second / "checkpoint-2000"
    record = second / "wm_launch.json"
    if fault == "missing":
        folder.rename(second / "other")
    elif fault == "duplicate":
        (first / folder.name).mkdir()
    elif fault == "dangling":
        (folder / ".hf-test").rename(folder / ".hf-other")
    elif fault in ("shard", "tokenizer"):
        (folder / "hf" / ("tokenizer.json" if fault == "tokenizer" else "shard.safetensors")).unlink()
    elif fault == "unexported":
        (folder / "hf").unlink()
        (folder / "pytorch_model_fsdp_0").mkdir()
    elif fault == "metadata":
        record.unlink()
    else:
        launch = json.loads(record.read_text())
        if fault == "fork":
            launch["resume_checkpoint"] = launch["resume_checkpoint"].replace("-800", "-400")
        else:
            launch[fault] = {"train": []} if fault == "datasets" else "other"
        record.write_text(json.dumps(launch))
    with pytest.raises(BenchmarkError) as error:
        load_recipes(batch)
    if fault in ("dangling", "unexported", "shard", "tokenizer"):
        assert "python -m wmllm.trainer.export_hf" in str(error.value)
    assert load_recipe(batch, iter=400).execution.name == "trial"


def test_batch_explicit_version_and_native_hf(batch):
    data = load_recipe_data(batch)
    version = next(Path(data["model"]).glob("v0-*"))
    folder = version / "checkpoint-400"
    (folder / "hf").unlink()
    for filename in ("config.json", "tokenizer.json", "model.safetensors"):
        (folder / filename).write_text("{}")
    opts = resolve_recipe_list(dict(data, model=str(version), iters=[800, 400]))[1].execution
    assert opts.checkpoint == str(folder)
    assert opts.iter == "iter-400" and opts.name == "trial"


def test_batch_identity_preflight_is_read_only_and_checks_last_directory(batch, tmp_path):
    folder = tmp_path / "out with spaces/trial/iter-2000"
    folder.mkdir(parents=True)
    opts = load_recipes(batch)[-1].execution
    assert not list(folder.iterdir())
    assert not (folder.parent / "iter-400").exists()
    for name in (".identity.json", ".lock", "logs"):
        link = folder / name
        link.symlink_to("missing")
        with pytest.raises(BenchmarkError, match="符号链接"):
            load_recipes(batch)
        link.unlink()
    marker = folder / ".identity.json"
    marker.write_text("bad json")
    with pytest.raises(BenchmarkError) as error:
        load_recipes(batch)
    assert error.value.code == "CHECKPOINT_MISMATCH"
    marker.unlink()
    recipe_layout.check_identity(folder, opts, create=True)
    marker.write_text(json.dumps({**json.loads(marker.read_text()), "checkpoint_identity": "other"}))
    with pytest.raises(BenchmarkError) as error:
        load_recipes(batch)
    assert error.value.code == "CHECKPOINT_MISMATCH"
    assert not (folder.parent / "iter-400").exists()


def test_batch_cli_preview_and_filter(batch, capsys, monkeypatch):
    def preview(self, items, *, execution, dry_run):
        assert dry_run and os.environ["MODEL_DIR"] == execution.checkpoint
        return [execution.iter, execution.batch_index]

    monkeypatch.setattr(BenchmarkService, "run_recipe", preview)
    args = ["recipe", str(batch), "--json"]
    assert cli.main([*args, "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == [[f"iter-{i}", None] for i in (400, 800, 2000)]
    assert "MODEL_DIR" not in os.environ
    assert cli.main(args) == 1
    assert "scripts/eval/run_eval.sh" in capsys.readouterr().out
    assert cli.main([*args, "--iter", "800", "--batch-index", "1", "--dry-run"]) == 0
    assert json.loads(capsys.readouterr().out) == ["iter-800", 1]


@pytest.fixture
def batch_launcher(batch, tmp_path):
    """Replace only the service and client. Exercise real planning, CLI parsing and traps."""
    wrapper = tmp_path / "python"
    wrapper.write_text("""#!/bin/bash
if [[ ${DROP_FINISH:-} == 1 && ${4:-} == --finish-batch ]]; then exit 42; fi
case "$1 ${2:-}" in
    '-m wmllm.serving'|'-m wmllm.eval') exec python3 "$DOUBLE" "$@" ;;
    '-m wmllm.eval.benchmarks.recipe'|'-c '*) exec python3 "$@" ;;
    *) exit 90 ;;
esac
""")
    wrapper.chmod(0o755)
    double = tmp_path / "double.py"
    double.write_text(r"""
import json, os, signal, sys
from pathlib import Path
env = os.environ
rank = env.get("NODE_RANK", env["VC_TASK_INDEX"])
model = env["MODEL"]
step = model.split("-step")[-1]
def event(action):
    with open(env["TRACE"] + rank, "a") as stream:
        print(action, step, os.getpid(), file=stream)
if sys.argv[2] == "wmllm.serving":
    assert "WM_BENCHMARK_BASE_URL" not in env
    assert env["CUDA_VISIBLE_DEVICES"] == "3,5"
    args = dict(s.split("=", 1) for s in sys.argv[3:] if s != "--STREAM_STARTUP")
    index = ["3", "5"].index(args["--GPU"])
    assert args["--LOG_PREFIX"] == f"node-{int(rank):02d}-sglang-{index:02d}_"
    assert Path(args["--LOG_DIR"]) == Path(env["TMPDIR"]) / "out with spaces/trial" / f"iter-{step}" / "logs"
    assert sys.argv.count("--STREAM_STARTUP") == (index == 0)
    assert args["--MODEL_DIR"].endswith("/checkpoint-" + step + "/hf")
    ready = Path(args["--READY_FILE"])
    def stop(*_):
        event("stop")
        sys.exit(0)
    signal.signal(signal.SIGTERM, stop)
    event("start")
    if step == env.get("SERVER_FAIL"):
        sys.exit(31)
    tmp = ready.with_suffix(".tmp")
    tmp.write_text(f"http://127.0.0.1:{args['--PORT']}/v1\n{model}\n")
    tmp.replace(ready)
    signal.pause()
else:
    from wmllm.eval.benchmarks import cli
    class Client:
        def run_recipe(self, items, *, execution, dry_run):
            assert not dry_run and execution.auto_run_key
            assert env["RUN_KEY"] == execution.run_key
            assert execution.gpus == ("3", "5") and env["CUDA_VISIBLE_DEVICES"] == "3"
            assert len(execution.endpoints) == 2
            assert env["WM_BENCHMARK_BASE_URL"] == execution.endpoints[0]
            assert execution.iter == "iter-" + step
            assert execution.batch_index == ["400", "800", "2000"].index(step)
            assert items[0][0]["model"] == model
            if execution.nnodes > 1:
                assert execution.attempt_id
            print("mock-" + step, flush=True)
            event("client")
            if step == env.get("PAUSE"):
                signal.pause()
            if step == env.get("FAIL") and rank == "0":
                sys.exit(27)
            if step == env.get("REPOINT"):
                folder = Path(env["MODEL_DIR"]).parents[1] / "checkpoint-800"
                (folder / ".hf-test").rename(folder / ".changed")
                (folder / "hf").unlink()
                (folder / "hf").symlink_to(".changed")
    args = vars(cli.parser().parse_args(sys.argv[4:]))
    args.pop("json")
    cli.dispatch(Client(), args.pop("operation"), args)
""")

    def launch(rank=0, nodes=1, **settings):
        env = dict(
            os.environ, CUDA_VISIBLE_DEVICES="3,5", WM_VENV="", WM_BENCHMARK_PYTHON=str(wrapper),
            TRACE=str(tmp_path / "trace"), DOUBLE=str(double), TMPDIR=str(tmp_path),
            VC_TASK_INDEX=str(rank), MASTER_ADDR="example", **settings,
        )
        return subprocess.Popen(
            ["bash", "scripts/eval/run_eval.sh", f"--EVAL_CONFIG={batch}", f"--MA_NUM_HOSTS={nodes}"],
            env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    return launch


@pytest.mark.parametrize("settings,code,steps", [
    ({}, 0, [400, 800, 2000]), ({"FAIL": "800"}, 27, [400, 800]),
    ({"REPOINT": "400"}, 1, [400]),
])
def test_batch_launcher_lifecycle(batch_launcher, tmp_path, settings, code, steps):
    proc = batch_launcher(**settings)
    output, _ = proc.communicate(timeout=40)
    assert proc.returncode == code, output
    if "REPOINT" in settings:
        assert "PLAN_CHANGED" in output
    trace = (tmp_path / "trace0").read_text().splitlines()
    assert [line.split()[:2] for line in trace] == [
        [action, str(step)] for step in steps for action in ("start", "start", "client", "stop", "stop")
    ]
    directory = tmp_path / "out with spaces/trial"
    assert {p.name for p in directory.iterdir()} == {f"iter-{i}" for i in steps}
    for step in steps:
        log, = (directory / f"iter-{step}/logs").glob("node-00-*.log")
        assert f"mock-{step}" in log.read_text()
    assert not list(tmp_path.glob("wm-benchmark.*"))


@pytest.mark.parametrize("sig", [signal.SIGINT, signal.SIGTERM, signal.SIGHUP])
def test_batch_launcher_forwards_signals(batch_launcher, tmp_path, sig):
    proc = batch_launcher(PAUSE="400")
    trace = tmp_path / "trace0"
    try:
        deadline = time.monotonic() + 20
        while proc.poll() is None and (not trace.exists() or "client" not in trace.read_text()):
            assert time.monotonic() < deadline
            time.sleep(0.05)
        proc.send_signal(sig)
        output, _ = proc.communicate(timeout=12)
        assert proc.returncode == 128 + sig, output
        assert trace.read_text().count("stop 400") == 2 and "start 800" not in trace.read_text()
        assert not list(tmp_path.glob("wm-benchmark.*"))
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=10)


def test_batch_multinode_launcher_propagates_final_failure(batch_launcher, tmp_path):
    processes = [batch_launcher(rank, 2, FAIL="2000") for rank in range(2)]
    outputs = [p.communicate(timeout=45)[0] for p in processes]
    assert [p.returncode for p in processes] == [27, 27], outputs
    for rank in range(2):
        trace = (tmp_path / f"trace{rank}").read_text()
        assert trace.count("client ") == 3 and trace.count("stop ") == 6, outputs
    assert not list(tmp_path.glob("wm-benchmark.*"))


def test_batch_launcher_preserves_local_failure_on_finish_timeout(batch_launcher, tmp_path):
    leader = batch_launcher(0, 2, FAIL="400", NODE_TIMEOUT="0.5")
    follower = batch_launcher(1, 2, DROP_FINISH="1", NODE_TIMEOUT="0.5")
    output, _ = leader.communicate(timeout=20)
    peer_output, _ = follower.communicate(timeout=20)
    assert follower.returncode == 42, peer_output
    assert "NODE_TIMEOUT" in output and "mock-400" in output, output
    assert leader.returncode == 27, output
    assert not (tmp_path / "out with spaces/trial/iter-800").exists()


def test_batch_launcher_preflights_every_step_before_starting(batch_launcher, tmp_path):
    last = tmp_path / "out with spaces/trial/iter-2000"
    last.mkdir(parents=True)
    (last / "summary.json").write_text("{}")
    process = batch_launcher()
    output, _ = process.communicate(timeout=20)
    assert process.returncode != 0 and "CHECKPOINT_MISMATCH" in output
    assert not (tmp_path / "trace0").exists()
    assert not (last.parent / "iter-400").exists()


def test_batch_launcher_startup_failure_stops_before_next_step(batch_launcher, tmp_path):
    process = batch_launcher(SERVER_FAIL="400")
    output, _ = process.communicate(timeout=20)
    assert process.returncode == 31, output
    trace = (tmp_path / "trace0").read_text()
    assert "start 400" in trace and "client" not in trace and "start 800" not in trace
    assert not list(tmp_path.glob("wm-benchmark.*"))


def test_batch_rejects_shared_export_and_mixed_families(batch, tmp_path):
    first = next((tmp_path / "trial").glob("v0-*"))
    link = first / "checkpoint-400/hf"
    (link / "config.json").write_text('{"model_type":"other"}')
    with pytest.raises(BenchmarkError, match="模型类型"):
        load_recipes(batch)
    # An external export without a checkpoint label can be aliased across steps.
    common = tmp_path / "common"
    (link.parent / ".hf-test").rename(common)
    for step in (400, 800):
        link = first / f"checkpoint-{step}/hf"
        link.unlink()
        link.symlink_to(common)
    with pytest.raises(BenchmarkError, match="同一权重"):
        load_recipes(batch)


def test_batch_launcher_mismatched_plan_never_starts_servers(batch_launcher, tmp_path):
    processes = [batch_launcher(0, 2), batch_launcher(1, 2, WM_BENCHMARK_SAVE_LOGS="false")]
    for proc in processes:
        output, _ = proc.communicate(timeout=20)
        assert proc.returncode and "PLAN_CHANGED" in output, output
    assert not list(tmp_path.glob("trace*"))
    assert not (tmp_path / "out with spaces/trial").exists()


def test_batch_filter_keeps_single_step_options_and_directory(batch, tmp_path):
    opts = load_recipe(batch, iter="iter-800", environ={
        "RUN_KEY": "specific", "ATTEMPT_ID": "unique", "BASE_URL": "http://unused/v1",
    })
    assert opts.execution.run_key == "specific" and opts.execution.attempt_id == "unique"
    assert opts.execution.batch_index is None and opts.environment["SERVE_MODE"] == "none"
    result = launch(
        f"--EVAL_CONFIG={batch}", "--ITER=800", "--RUN_KEY=specific", "--BASE_URL=http://unused/v1",
        WM_BENCHMARK_PYTHON="python3", ATTEMPT_ID="unique",
    )
    assert result.returncode == 0, result.stderr
    assert "iter-800" in result.stdout and "iter-400" not in result.stdout
    assert "--batch-index" not in result.stdout and "[benchmark] server " not in result.stdout
    assert "run_key=specific" in result.stdout and not (tmp_path / "out with spaces").exists()
