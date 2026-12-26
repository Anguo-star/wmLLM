"""Offline recipe, launcher and cross-node preflight contracts."""

import io
import json
import os
import shlex
import signal
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from wmllm.eval.benchmarks import assets, cli, models, recipe_summary, results
from wmllm.eval.benchmarks.recipe import (
    load_recipe,
    load_recipe_data,
    resolve_recipe_data,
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
