"""Cross the real recipe, launch, rank coordination and final-weight boundaries without GPUs."""

import json
import os
import runpy
import signal
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml

from wmllm.eval.benchmarks import recipe, results
from wmllm.trainer import eval_benchmarks as bench
from wmllm.trainer import sft

ROOT = Path(__file__).resolve().parents[1]


def launch(tmp_path, evaluation, *args, **settings):
    (tmp_path / "config.json").write_text("{}")
    data = dict(
        dataset="local",
        model=str(tmp_path),
        save_interval=250,
        eval_interval=50,
        evaluation=evaluation,
        **settings,
    )
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(data))
    env = {"TRAIN_CONFIG": str(path), "RESUME": "false", "NPROC_PER_NODE": "8"}
    _, native = sft.read_options(list(args), env)
    _, _, command, _ = sft.build_launch(env, native, output=tmp_path)
    assert command[command.index("--eval_steps") + 1] == "50"
    assert "WM_VQA_TASKS" not in env
    plan = json.loads(env["WM_TRAIN_BENCHMARKS"]) if "WM_TRAIN_BENCHMARKS" in env else None
    assert any(x.endswith("transformers_eval_callback.py") for x in command) == bool(plan)
    return env, plan


def names(tasks):
    return [item["request"]["benchmark"] for item in tasks]


def test_shared_plan(tmp_path, capsys):
    evaluation = {
        "interval": "${save_interval}",
        "after_train": False,
        "tasks": [{"task": name} for name in ("robotwin", "libero", "mmmu", "erqa", "cv-bench")],
        "recording": {"save_logs": False},
        "on_unavailable": "skip",
        "distributed": {"workers_per_node": 3},
        "backend_args": {"sglang": {"mem_fraction_static": 0.75}},
    }
    env, plan = launch(tmp_path, evaluation, "--dry-run", "--SAVE_INTERVAL=500")
    resolved = recipe.resolve_recipe_data(
        dict(plan["recipe"], model="checkpoint", model_name=bench.MODEL, tasks=evaluation["tasks"]),
        environ={},
    )
    assert [(t["request"], t["policy"]) for t in plan["periodic"]] == resolved.items
    assert not plan["before_train"] and plan["after_train"] is None
    assert plan["round_timeout"] == 7200 and "WM_AFTER_TRAIN_HANDOFF" in env
    assert plan["final_recipe"]["serving"]["mem_fraction"] == 0.75
    assert env["WM_BENCHMARK_SAVE_LOGS"] == "false"
    assert env["EVALUATION_INTERVAL"] == "500"
    assert all(t["interval"] == 500 for t in plan["periodic"])
    lines = capsys.readouterr().out
    assert "建议" in lines and "0.60" in lines
    for text in (
        "robotwin/nanoastra manifest=full500 count=500",
        "libero/libero_spatial all=true episodes=50 count=500",
        "mmmu/validation all=true count=900",
        "cv-bench/test all=true count=2638",
        "erqa/official all=true count=400",
        "interval=500",
    ):
        assert "[wm-eval]" in lines and text in lines


@pytest.mark.parametrize(
    "interval, args, baseline, regular, at_1000",
    [
        (500, [], [], ["erqa"], ["erqa", "libero"]),
        (500, ["--BENCHMARK_INTERVAL=0"], [], [], ["libero"]),
        (0, ["--evaluation_before_train=true"], ["erqa", "libero"], [], ["libero"]),
        ("after_train", ["--VAL_BEFORE_TRAIN=true"], ["erqa", "libero"], [], ["libero"]),
        (500, ["--BENCHMARK_INTERVAL=after_train"], [], [], ["libero"]),
    ],
)
def test_schedule(tmp_path, interval, args, baseline, regular, at_1000):
    tasks = [
        {"task": "erqa"},
        {"task": "libero", "interval": 1000},
        {"task": "robotwin", "when": "after_train"},
    ]
    env, plan = launch(tmp_path, {"interval": interval, "tasks": tasks}, *args)
    assert names(bench.due_tasks(plan, 0, 1250, baseline=True)) == baseline
    assert not bench.due_tasks(plan, 0, 1250)
    assert names(bench.due_tasks(plan, 500, 1250)) == regular
    assert names(bench.due_tasks(plan, 1000, 1250)) == at_1000
    assert not bench.due_tasks(plan, 1250, 1250)
    assert bench.final_tasks(plan, 1250) == plan["after_train"]["tasks"]
    assert [t["task"] for t in plan["after_train"]["tasks"]] == ["erqa", "libero", "robotwin"]
    assert "WM_AFTER_TRAIN_HANDOFF" in env


@pytest.mark.parametrize("before", [False, True])
@pytest.mark.parametrize("interval", [0, 500])
@pytest.mark.parametrize("after", [False, True])
def test_independent_schedule(tmp_path, before, interval, after):
    settings = {"tasks": [{"task": "erqa"}]}
    args = [
        f"--evaluation_before_train={str(before).lower()}",
        "--evaluation_interval", str(interval),
        f"--evaluation_after_train={str(after).lower()}",
    ]
    env, plan = launch(tmp_path, settings, *args)
    assert ("WM_AFTER_TRAIN_HANDOFF" in env) == bool(after or interval)
    if not (before or interval or after):
        assert plan is None
        return
    assert bool(bench.due_tasks(plan, 0, 1000, baseline=True)) == before
    assert bool(bench.due_tasks(plan, 500, 1000)) == bool(interval)
    assert not bench.due_tasks(plan, 1000, 1000)
    assert not bench.due_tasks(plan, 1001, 1001)
    assert bool(bench.final_tasks(plan, 1000)) == bool(after or interval)
    assert bool(bench.final_tasks(plan, 1001)) == after
    assert bool(plan["after_train"]) == after


@pytest.mark.parametrize("after", [False, True])
def test_exact_multiple_once(tmp_path, capsys, after):
    settings = {"interval": 400, "after_train": after, "tasks": [{"task": "erqa"}]}
    env, plan = launch(tmp_path, settings, max_steps=2000)
    expected = [400, 800, 1200, 1600, 2000]
    assert "WM_AFTER_TRAIN_HANDOFF" in env
    assert [s for s in range(2001) if bench.due_tasks(plan, s, 2000)] == expected[:-1]
    assert [t["task"] for t in bench.final_tasks(plan, 2000)] == ["erqa"]
    schedule = bench.planned_steps(plan, 2000)
    assert schedule["steps"] == schedule["tasks"][0]["steps"] == expected
    assert f"[wm-eval] steps={expected}" in capsys.readouterr().out


@pytest.mark.parametrize("after", [False, True])
def test_mixed_final_recipe_and_parent(tmp_path, monkeypatch, after):
    pytest.importorskip("torch")
    settings = {
        "before_train": True, "after_train": after,
        "tasks": [{"task": "erqa", "interval": 400}, {"task": "libero", "interval": 600},
                  {"task": "robotwin", "when": "after_train"}],
        "after_train_options": {"serving": {"serve_mode": "tp_pool", "tp": 2}, "ENV": {"TEST_FLAG": 1}},
    }
    env, plan = launch(tmp_path, settings, "--MAX_STEPS=2000")
    schedule = bench.planned_steps(plan, 2000)
    assert schedule["steps"] == [0, 400, 600, 800, 1200, 1600, 1800, 2000]
    assert [row["steps"] for row in schedule["tasks"]] == [
        [0, 400, 800, 1200, 1600, 2000], [0, 600, 1200, 1800] + ([2000] if after else []), [2000] if after else [],
    ]
    expected = ["erqa", "libero", "robotwin"] if after else ["erqa"]
    model = tmp_path / "checkpoint-2000/hf"
    _callback_weights(model)
    monkeypatch.setenv("WM_AFTER_TRAIN_HANDOFF", env["WM_AFTER_TRAIN_HANDOFF"])
    monkeypatch.setenv("LOCAL_RANK", "0")
    bench.write_handoff(plan, tmp_path, 2000, model, model.parent, None)
    final = results.read(Path(env["WM_AFTER_TRAIN_HANDOFF"]))
    assert [t["task"] for t in final["tasks"]] == expected
    console = Mock()
    console.run.return_value = 0
    assert bench.run_after_train(env, console) == 0
    console.run.assert_called_once()
    command, _, clean = console.run.call_args.args
    resolved = recipe.load_recipe(Path(command[-1].split("=", 1)[1]), environ=clean)
    assert [req["benchmark"] for req, _ in resolved.items] == expected
    assert resolved.environment["SERVE_MODE"] == "tp_pool" and resolved.environment["TP"] == "2"
    assert resolved.environment["TEST_FLAG"] == "1"


def test_final_template_topology_and_external_suite(tmp_path):
    external = tmp_path / "external.yaml"
    external.write_text("tasks: [{task: libero}]\n")
    options = {"config": str(external)}
    settings = {"tasks": [{"task": "erqa", "interval": 400}], "after_train_options": options}
    _, plan = launch(tmp_path, settings)
    assert [t["task"] for t in bench.final_tasks(plan, 800)] == ["libero"]
    assert [t["steps"] for t in bench.planned_steps(plan, 800)["tasks"]] == [[400], [800]]
    external.unlink()
    settings["after_train"] = False
    _, plan = launch(tmp_path, settings)
    assert [t["task"] for t in bench.final_tasks(plan, 800)] == ["erqa"]
    options["serving"] = {"serve_mode": "tp_pool", "tp": 3}
    with pytest.raises(SystemExit):
        launch(tmp_path, settings)


def test_legacy_interval_at_last_step(monkeypatch):
    monkeypatch.setenv("EVALUATION_AFTER_TRAIN", "false")
    assert bench.legacy_due(2000, 2000, 400)
    assert not bench.legacy_due(2000, 2000, 600)
    assert not bench.legacy_due(0, 0, 400)


def test_inactive_plan_preserves_caller_api_key(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text("evaluation: {before_train: false, interval: 0, after_train: false, tasks: [{task: erqa}]}\n")
    env = {"TRAIN_CONFIG": str(path), "OPENAI_API_KEY": "caller"}
    sft.read_recipe(env, ROOT)
    assert env["OPENAI_API_KEY"] == "caller" and "WM_TRAIN_BENCHMARKS" not in env
    env.update(EVALUATION_ENABLED="true", EVALUATION_INTERVAL="400")
    sft.read_recipe(env, ROOT)
    assert "WM_TRAIN_BENCHMARKS" in env and "OPENAI_API_KEY" not in env


def test_evaluation_defaults_and_overrides(tmp_path):
    settings = {"tasks": [{"task": "erqa"}]}
    env, plan = launch(tmp_path, settings)
    assert env["EVALUATION_INTERVAL"] == "0"
    assert not plan["before_train"] and not plan["periodic"]
    assert plan["after_train"]["tasks"][0]["task"] == "erqa"
    env, plan = launch(tmp_path, settings, "--evaluation_enabled=false", "--evaluation_before_train=true")
    assert not plan and "WM_AFTER_TRAIN_HANDOFF" not in env
    _, plan = launch(tmp_path, dict(settings, enabled=False), "--evaluation_before_train=true")
    assert plan is None
    old = dict(settings, interval="after_train", after_train={"serving": {"tp": 2}})
    _, plan = launch(tmp_path, old, "--VAL_BEFORE_TRAIN=true")
    assert names(bench.due_tasks(plan, 0, 10, baseline=True)) == ["erqa"]
    assert plan["after_train"]["serving"]["tp"] == 2
    _, plan = launch(tmp_path, old, "--evaluation_after_train=false")
    assert plan is None


def test_lowercase_cloud_overrides_use_only_supplied_values(tmp_path):
    path = tmp_path / "cloud.yaml"
    path.write_text("""evaluation:
  before_train: true
  interval: 100
  after_train: false
  tasks: [{task: erqa}]
""")
    env = {"TRAIN_CONFIG": str(path), "evaluation_before_train": "", "evaluation_interval": "0",
           "evaluation_after_train": "true"}
    sft.read_recipe(env, ROOT)
    plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
    assert plan["before_train"] and plan["after_train"] and plan["periodic"][0]["interval"] == 0
    env = {"TRAIN_CONFIG": str(path), "evaluation_before_train": "false", "evaluation_interval": "200"}
    _, extra = sft.read_options(["--evaluation_interval=300"], env)
    sft.read_recipe(env, ROOT)
    plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
    assert not extra and not plan["before_train"] and not plan["after_train"]
    assert plan["periodic"][0]["interval"] == 300


def test_schedule_conflicts_and_legacy_environment(tmp_path):
    env = {"VAL_BEFORE_TRAIN": "true"}
    _, extra = sft.read_options(["--evaluation_before_train=false"], env)
    assert not extra and env == {"EVALUATION_BEFORE_TRAIN": "false"}
    for new, old in [("before_train", "VAL_BEFORE_TRAIN"), ("interval", "BENCHMARK_INTERVAL")]:
        flags = [f"--evaluation_{new}=1", f"--{old}=0"]
        for order in (flags, flags[::-1]):
            with pytest.raises(SystemExit):
                sft.read_options(order, {})
    for arg in ("--evaluation_after_train=yes", "--evaluation_before_train=1", "--evaluation_intervl=23"):
        with pytest.raises(SystemExit):
            launch(tmp_path, {"tasks": [{"task": "erqa"}]}, arg)


def test_legacy_strings_migrate_only_on_opt_in(tmp_path):
    _, plan = launch(tmp_path, {"tasks": ["cv_bench", "erqa"]}, "--BENCHMARK_INTERVAL=after_train")
    assert [t["task"] for t in plan["after_train"]["tasks"]] == ["cv-bench", "erqa"]
    assert not plan["periodic"]


def test_collection_inherits_schedule_and_overrides(tmp_path):
    tasks = [
        {
            "collection": "open-lite",
            "exclude": ["full500"],
            "interval": 1000,
            "overrides": {"timeout": 100},
            "on_unavailable": "skip",
        },
        {"collection": "track-b", "when": "after_train"},
    ]
    data = {
        "interval": 0,
        "tasks": tasks,
        "before_train": True,
        "enable_thinking": True,
        "after_train": {"enable_thinking": False, "recording": {"save_videos": True}},
    }
    env, plan = launch(tmp_path, data, "--VAL_BEFORE_TRAIN=false")
    assert not bench.due_tasks(plan, 0, 1500, baseline=True)
    assert len(bench.due_tasks(plan, 1000, 1500)) == 8
    assert all(t["policy"] == "skip" and t["request"]["timeout"] == 100 for t in plan["periodic"])
    assert plan["recipe"]["serving"]["enable_thinking"] is True
    assert len(plan["after_train"]["tasks"]) == 14
    assert plan["after_train"]["serving"]["enable_thinking"] is False
    assert plan["after_train"]["recording"] == {"save_videos": True}
    assert "--data-parallel-size" in env["WM_EVAL_BACKEND_ARGS"]
    env, plan = launch(tmp_path, data, "--BENCHMARK_ENABLED=false")
    assert plan is None and "WM_AFTER_TRAIN_HANDOFF" not in env


@pytest.mark.parametrize(
    "case, message",
    [
        ({"tasks": ["robotwin"]}, "- task: robotwin"),
        ({"tasks": ["erqa", {"task": "libero"}]}, "对象列表"),
        ({"tasks": [{"task": "erqa", "interval": 0}]}, "interval"),
        ({"tasks": [{"task": "erqa", "interval": 100, "when": "after_train"}]}, "互斥"),
        ({"tasks": [{"task": "erqa", "when": "final"}]}, "when"),
        ({"tasks": [{"task": "erqa", "when": "after_train"}], "after_train": {"config": "a"}}, "互斥"),
        ({"tasks": [{"task": "erqa"}, {"task": "erqa"}]}, "重复评测"),
        ({"tasks": [{"task": "libero"}, {"task": "libero", "episodes": 2}]}, "SwanLab"),
        ({"after_train": "false"}, "after_train"),
        ({"after_train": {}, "after_train_options": {}}, "only once"),
        ({"interval": None}, "interval"),
        ({"interval": False}, "interval"),
        ({"interval": -1}, "interval"),
        ({"enabled": "false"}, "enabled"),
        ({"before_train": "true"}, "before_train"),
        ({"enable_thinking": 0}, "enable_thinking"),
        ({"reuse_service": 1}, "reuse_service"),
        ({"round_timeout": True}, "round_timeout"),
        ({"on_unavailable": "continue"}, "on_unavailable"),
        ({"purpose": "debug"}, "purpose"),
        ({"recording": {"save_videos": 1}}, "save_videos"),
        ({"distributed": {"workers_per_node": True}}, "workers_per_node"),
        ({"distributed": {"resume": False}}, "未知"),
        ({"after_train": {"wrong": 1}}, "未知"),
        ({"after_train": {"serving": {"typo": 1}}, "interval": "after_train"}, "未知"),
        ({"after_train": {"ENV": {"OPENAI_API_KEY": "secret"}}, "interval": "after_train"}, "ENV"),
        ({"backend_args": {"vllm": {"api_key": "secret"}}}, "api-key"),
        ({"backend_args": {"sglang": ["--host=0.0.0.0"]}}, "host"),
        ({"invalid": 1}, "Unknown"),
    ],
)
def test_invalid_plan(tmp_path, capsys, case, message):
    with pytest.raises(SystemExit):
        launch(tmp_path, {"tasks": [{"task": "erqa"}], "interval": 100, **case})
    assert message in capsys.readouterr().err


def test_yaml_rejects_aliases_duplicates_and_legacy_dataset(tmp_path, capsys):
    path = tmp_path / "train.yaml"
    for extra, match in (
        ("  recording: {save_logs: yes}", "true"),
        ("  tasks: [{task: robotwin}]", "Duplicate"),
        ("datasets: {validation: {benchmarks: [erqa]}}", "validation.benchmarks"),
    ):
        path.write_text("evaluation:\n  tasks: [{task: erqa}]\n  interval: 100\n" + extra)
        with pytest.raises(SystemExit):
            sft.read_recipe({"TRAIN_CONFIG": str(path)}, ROOT)
        assert match in capsys.readouterr().err


def test_external_recipe_preflight_and_no_training_server(tmp_path, monkeypatch, capsys):
    external = tmp_path / "post.yaml"
    settings = {
        "after_train": {"config": str(external), "distributed": {"workers_per_node": 2}},
        "backend_args": {"sglang": {"tp_size": 512}},
    }
    external.write_text("tasks: [{task: robotiwn}]")
    with pytest.raises(SystemExit):
        launch(tmp_path, settings)
    external.write_text("tasks: [{task: robotwin, subtask: click_bell, episodes: 1}]")
    configure = Mock(side_effect=AssertionError("No periodic service"))
    monkeypatch.setattr(bench, "configure_eval_parallelism", configure)
    _, plan = launch(tmp_path, settings)
    assert plan["periodic"] == []
    assert plan["after_train"]["distributed"]["workers_per_node"] == 2
    output = capsys.readouterr().out
    assert "subtask=click_bell" in output and "count=1" in output and "when=after_train" in output
    configure.assert_not_called()


def test_metric_names_and_valid_finished_scores_only(tmp_path):
    _, plan = launch(
        tmp_path,
        {
            "interval": 50,
            "tasks": [
                {"task": "cv-bench"},
                {"task": "robotwin", "manifest": "sampled50"},
                {"task": "libero"},
                {"task": "libero", "subtask": "a"},
                {"task": "libero", "execution_mode": "rua-sim", "tool_profile": "no-simulate"},
                {"task": "libero", "budget_profile": "fastwam-long"},
                {"collection": "track-b"},
            ],
        },
    )
    tasks = plan["periodic"]
    labels = [name for task in tasks for name in task["metrics"].values()]
    assert len(labels) == len(set(labels))
    assert "eval_bench_track_b_postgrasp_offline3_action_match_rate_3" in labels
    assert "eval_bench_libero_libero_spatial_a_success_rate" in labels
    path = bench._summary_path(tmp_path, "trial")
    path.parent.mkdir(parents=True)
    rows = [
        {
            "status": "completed",
            "summary": {
                "metric": "cv_bench_weighted",
                "score": 0.72,
                "breakdown": {"cv_bench_2d": 0.4, "cv_bench_3d": 0.9},
            },
        },
        {"status": "completed", "summary": {"metric": "success_rate", "score": 0}},
        {"status": "skipped"},
        {"status": "failed", "summary": {"metric": "success_rate", "score": 1}},
        {"status": "completed", "summary": {"metric": "success_rate", "score": None}},
    ]
    results.atomic(path, {"run_key": "trial", "items": rows})
    assert bench._scores(tasks, tmp_path, 50, "trial") == {
        "eval_bench_cv_bench_2d": 0.4,
        "eval_bench_cv_bench_3d": 0.9,
        "eval_bench_cv_bench_weighted": 0.72,
        "eval_bench_robotwin_nanoastra_sampled50_success_rate": 0,
    }
    assert (tmp_path / "benchmarks/step-50/periodic").resolve() == path.parent
    _, plan = launch(
        tmp_path,
        {
            "interval": 1,
            "tasks": [{"task": "cv-bench", "question_type": "2D"}, {"task": "cv-bench", "question_type": "3D"}],
        },
    )
    first, second = [t["metrics"] for t in plan["periodic"]]
    assert set(first.values()).isdisjoint(second.values())


@pytest.mark.parametrize("failure", [None, "start", "supervisor", "restore", "collective"])
def test_48_rank_round(tmp_path, monkeypatch, failure, capsys):
    pytest.importorskip("torch")
    from wmllm.trainer import train_eval_switch as switch

    env, plan = launch(tmp_path, {"tasks": [{"task": "erqa"}, {"task": "libero"}], "interval": 10})
    env.update(
        NNODES="6",
        WORLD_SIZE="48",
        LOCAL_WORLD_SIZE="8",
        MODEL="old",
        RESUME="auto",
        MASTER_ADDR="training-host",
        MASTER_PORT="1234",
        TORCHELASTIC_RUN_ID="old",
        WM_SWIFT_OVERLAY="/old",
        WM_VENV="/old",
        WM_VQA_TASKS="[]",
        OPENAI_API_KEY="old",
    )
    state = threading.local()
    group = object()
    barrier = threading.Barrier(48, timeout=15)
    reports = [None] * 48
    starts, stops, clients, restores, broadcasts, keys = [], [], [], [], [], []
    version = tmp_path / "v4-20261221"
    checkpoint = version / "checkpoint-10"

    def gather(out, report, **kwargs):
        assert kwargs["group"] is group
        reports[state.rank] = report
        barrier.wait()
        out[:] = reports
        broadcasts.append(repr(report))
        barrier.wait()
        if failure == "collective" and state.iteration == 2:
            raise RuntimeError("gloo failed")
        state.iteration += 1

    dist = SimpleNamespace(get_rank=lambda: state.rank, get_world_size=lambda g: 48, all_gather_object=gather)
    monkeypatch.setattr(switch, "dist", dist)

    class LocalEnv:
        @property
        def environ(self):
            return state.env

        def getenv(self, key, default=None):
            return state.env.get(key, default)

    monkeypatch.setattr(bench, "os", LocalEnv())

    @contextmanager
    def pause():
        try:
            yield
        finally:
            restores.append(state.rank)
            if failure == "restore" and state.rank == 18:
                raise RuntimeError("restore failed")

    @contextmanager
    def serve(model, out, gpu, **kwargs):
        rank = state.rank
        starts.append((rank, gpu, kwargs["loopback"], kwargs["model_name"]))
        if failure == "start" and rank == 16:
            raise RuntimeError("private-key-16")
        try:
            yield bench.Endpoint(f"http://127.0.0.1:{8000 + rank}/v1", bench.MODEL, f"private-key-{rank}")
        finally:
            stops.append(rank)

    def supervise(command, clean, timeout):
        rank = state.rank
        path = Path(command[-1])
        keys.append(clean["RUN_KEY"])
        clients.append((rank, command, clean, path.read_text(), timeout))
        if rank == 0:
            summary = bench._summary_path(version, clean["RUN_KEY"])
            summary.parent.mkdir(parents=True, exist_ok=True)
            results.atomic(
                summary,
                {
                    "run_key": clean["RUN_KEY"],
                    "items": [
                        {"status": "completed", "summary": {"metric": "accuracy", "score": 0.8}},
                        {
                            "status": "failed" if failure else "completed",
                            "summary": {"metric": "success_rate", "score": 1},
                        },
                    ],
                },
            )
        if failure == "supervisor" and rank == 8:
            raise RuntimeError("private-key-8")

    monkeypatch.setattr(bench, "_supervise", supervise)
    publish = Mock(wraps=bench._publish)
    monkeypatch.setattr(bench, "_publish", publish)

    def run(rank):
        state.rank = rank
        state.iteration = 0
        state.env = dict(env, RANK=str(rank), LOCAL_RANK=str(rank % 8), NODE_RANK=str(rank // 8))
        try:
            return bench.evaluate(
                plan.copy(),
                plan["periodic"],
                step=10,
                model_dir=checkpoint / ".hf-temp",
                version_dir=version,
                source_checkpoint=checkpoint,
                group=group,
                training_pause=pause(),
                max_length=128,
                service=SimpleNamespace(active=serve),
            )
        except RuntimeError as exc:
            return str(exc)

    with ThreadPoolExecutor(max_workers=48) as pool:
        scores = list(pool.map(run, range(48)))
    assert sorted(restores) == list(range(48))
    assert sorted(starts) == [(rank, "0,1,2,3,4,5,6,7", True, "wm-training") for rank in range(0, 48, 8)]
    assert sorted(stops) == [rank for rank in range(0, 48, 8) if failure != "start" or rank != 16]
    log = capsys.readouterr().out
    assert "private-key-" not in log + str(broadcasts)
    assert "127.0.0.1" not in str(broadcasts)
    if failure in {"restore", "collective"}:
        message = "restore failed" if failure == "restore" else "gloo failed"
        assert all(message in score for score in scores)
        return
    if failure == "start":
        assert not clients and not publish.called and scores == [{}] * 48
        assert "start inference" in log
        return
    assert len(clients) == 6 and len(set(keys)) == 1
    for rank, command, clean, contents, timeout in clients:
        assert command[1:5] == ["-m", "wmllm.eval", "benchmark", "recipe"]
        assert not Path(command[-1]).exists() and 0 < timeout <= 7200
        assert "private-key-" not in contents and "OPENAI_API_KEY" not in contents
        assert len(yaml.safe_load(contents)["tasks"]) == 2
        assert yaml.safe_load(contents)["layout"] == "legacy"
        assert clean["OPENAI_API_KEY"] == f"private-key-{rank}"
        assert clean["BASE_URL"] == f"http://127.0.0.1:{8000 + rank}/v1"
        assert clean["MODEL"] == bench.MODEL and clean["SERVE_MODE"] == "none"
        assert clean["NNODES"] == "6" and clean["NODE_RANK"] == str(rank // 8)
        assert clean["WM_EVAL_OUTPUT"] == str(version)
        assert clean["WM_BENCHMARK_CHECKPOINT_IDENTITY"] == f"{checkpoint}#step-10"
        assert (
            not {
                "RANK",
                "WORLD_SIZE",
                "LOCAL_RANK",
                "LOCAL_WORLD_SIZE",
                "MASTER_ADDR",
                "MASTER_PORT",
                "TORCHELASTIC_RUN_ID",
                "WM_SWIFT_OVERLAY",
                "WM_VENV",
                "RESUME",
                "WM_TRAIN_BENCHMARKS",
                "WM_VQA_TASKS",
                "MODEL_DIR",
            }
            & clean.keys()
        )
    publish.assert_called_once()
    expected = {"eval_bench_erqa_official_accuracy": 0.8}
    if failure is None:
        expected["eval_bench_libero_libero_spatial_success_rate"] = 1
    else:
        assert "继续训练" in log
    assert scores == [expected] * 48
    assert not (version / "benchmarks/step-10/periodic").readlink().is_absolute()


def test_round_timeout_kills_whole_process_group(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _, plan = launch(tmp_path, {"tasks": [{"task": "erqa"}], "interval": 1, "round_timeout": 1})
    events = []
    child = tmp_path / "pid"
    real_popen, real_killpg = subprocess.Popen, os.killpg

    def popen(command, **kw):
        assert kw["start_new_session"]
        script = (
            "import signal, time, pathlib, os; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
            f"pathlib.Path({str(child)!r}).write_text(str(os.getpid())); time.sleep(25)"
        )
        return real_popen([sys.executable, "-c", script], **kw)

    def killpg(pid, sig):
        events.append(sig)
        real_killpg(pid, sig)

    @contextmanager
    def resource(name, result=None):
        try:
            yield result
        finally:
            events.append(name)

    monkeypatch.setattr(subprocess, "Popen", popen)
    monkeypatch.setattr(os, "killpg", killpg)
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setattr(bench, "node_replica", lambda *a, **k: resource("stop", ("local", bench.MODEL)))
    assert (
        bench.evaluate(
            plan,
            plan["periodic"],
            step=1,
            model_dir=tmp_path,
            source_checkpoint=tmp_path,
            version_dir=tmp_path,
            group=None,
            training_pause=resource("restore"),
            max_length=128,
            service=None,
        )
        == {}
    )
    assert child.is_file() and events == [signal.SIGTERM, signal.SIGKILL, "stop", "restore"]
    with pytest.raises(ProcessLookupError):
        os.kill(int(child.read_text()), 0)


def test_real_supervisor_skips_missing_data(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    _, plan = launch(
        tmp_path,
        {
            "tasks": [{"task": "erqa"}],
            "interval": 1,
            "on_unavailable": "skip",
            "download_dir": str(tmp_path / "empty"),
        },
    )
    for key in ("NNODES", "NODE_RANK", "LOCAL_RANK", "WM_BENCHMARK_PYTHON", "WM_VQA_DATA_DIR"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv("RESUME", "/training/resume/path")
    monkeypatch.setattr(
        bench,
        "node_replica",
        lambda *a, **kw: nullcontext(("http://127.0.0.1:1/v1", bench.MODEL, "private-key")),
    )
    scores = bench.evaluate(
        plan,
        plan["periodic"],
        step=8,
        version_dir=tmp_path,
        model_dir=tmp_path,
        source_checkpoint=tmp_path,
        group=None,
        training_pause=nullcontext(),
        max_length=128,
        service=None,
    )
    assert scores == {}
    path = tmp_path / "benchmarks/step-8/periodic/summary.json"
    report = results.read(path)
    assert report["status"] == "completed" and report["items"][0]["status"] == "skipped"
    assert report["checkpoint"].endswith("#step-8") and "private-key" not in path.read_text()


@pytest.mark.parametrize("external", [True, False])
def test_bound_after_train_retry_and_idempotency(tmp_path, monkeypatch, external, capsys):
    pytest.importorskip("torch")
    path = tmp_path / "external.yaml"
    path.write_text(
        "layout: named\nname: other\niter: 400\n"
        "model: OLD\nmodel_name: OLD\nrun_key: OLD\ntasks: [{task: erqa}]\n"
    )
    post = {
        "serving": {"tp": 2},
        "recording": {"save_logs": False},
        "distributed": {"workers_per_node": 3},
        "ENV": {"MY_FLAG": True},
    }
    evaluation = {"after_train": post}
    if external:
        post["config"] = str(path)
    else:
        evaluation["tasks"] = [{"task": "erqa", "when": "after_train"}]
    env, plan = launch(tmp_path, evaluation)
    env.update(
        RUN_ID="training",
        RESUME="/old",
        WM_VENV="/old",
        WM_SWIFT_OVERLAY="/old",
        MASTER_PORT="1111",
        OPENAI_API_KEY="do-not-save",
    )
    monkeypatch.setenv("WM_AFTER_TRAIN_HANDOFF", env["WM_AFTER_TRAIN_HANDOFF"])
    monkeypatch.setenv("LOCAL_RANK", "0")
    version = tmp_path / "v1-123"
    model = version / "checkpoint-25/hf"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    with pytest.raises(ValueError, match="权重不完整"):
        bench.write_handoff(plan, version, 25, model, model.parent, None)
    (model / "model.safetensors").write_bytes(b"weights")
    bench.write_handoff(plan, version, 25, model, model.parent, None)
    final = results.read(Path(env["WM_AFTER_TRAIN_HANDOFF"]))
    key = final["run_key"]
    summary = bench._summary_path(version, key)
    console = Mock()
    console.run.return_value = 13
    status = bench.run_after_train(env, console)
    assert status == 13 and not (version / "benchmarks/step-25/after_train").is_symlink()
    command, cwd, clean = console.run.call_args.args
    assert cwd == ROOT and command[:2] == ["bash", str(ROOT / "scripts/eval/run_eval.sh")]
    assert clean["WM_BENCHMARK_PYTHON"] == sys.executable
    assert (
        not {
            "RESUME",
            "RUN_ID",
            "WM_VENV",
            "WM_SWIFT_OVERLAY",
            "MODEL_DIR",
            "MASTER_PORT",
            "WM_TRAIN_BENCHMARKS",
            "OPENAI_API_KEY",
        }
        & clean.keys()
    )
    resolved = Path(command[-1].removeprefix("--EVAL_CONFIG="))
    assert "do-not-save" not in resolved.read_text()
    config = recipe.load_recipe(resolved, environ=clean)
    assert config.execution.layout == "legacy"
    assert {"name", "iter"}.isdisjoint(recipe.load_recipe_data(resolved))
    assert config.environment["MODEL_DIR"] == str(model)
    assert config.environment["WM_EVAL_OUTPUT"] == str(version)
    assert config.environment["MODEL"] != "OLD" and config.environment["RUN_KEY"] == key
    assert config.environment["TP"] == "2" and config.environment["MY_FLAG"] == "true"
    assert config.execution.workers_per_node == 3 and config.items[0][0]["save_logs"] is False
    out = capsys.readouterr().out
    assert "训练已成功" in out and str(model) in out and f"--EVAL_CONFIG={resolved}" in out

    def complete(*args):
        results.atomic(summary, {"status": "completed", "run_key": key})
        return 0

    results.atomic(summary, {"status": "completed", "run_key": "stale"})
    console.run.side_effect = complete
    assert bench.run_after_train(env, console) == 0
    assert bench.run_after_train(env, console) == 0 and console.run.call_count == 2
    link = version / "benchmarks/step-25/after_train"
    assert not link.readlink().is_absolute() and link.resolve() == summary.parent


@pytest.mark.parametrize("status", [0, 7])
def test_parent_waits_for_successful_swift_exit(tmp_path, monkeypatch, status):
    env, _ = launch(tmp_path, {"interval": "after_train", "tasks": [{"task": "libero"}]})
    data = sft.read_recipe(env, ROOT)
    events = []

    @contextmanager
    def monitor(*args):
        events.append("monitor")
        yield
        events.append("released")

    def run(*args):
        events.append("swift")
        return status

    def after(*args):
        events.append("after_train")
        return 9

    monkeypatch.setattr(sft, "monitor_node", monitor)
    monkeypatch.setattr(sft.ConsoleLog, "run", run)
    monkeypatch.setattr(bench, "run_after_train", after)
    assert sft.train_with_console(env, [], data, tmp_path) == (status or 9)
    assert events == ["monitor", "swift", "released"] + ([] if status else ["after_train"])


def test_training_resident_switch_and_fixed_loopback_name(monkeypatch, tmp_path):
    from wmllm.eval import resident_inference as resident
    from wmllm.eval import serving

    monkeypatch.setenv("WM_EVAL_REUSE_SERVICE", "true")
    monkeypatch.setenv("EVALUATION_INTERVAL", "0")
    monkeypatch.setenv("WORLD_SIZE", "48")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("CODE_DIR", str(tmp_path))
    monkeypatch.setenv("EVAL_BACKEND", "sglang")
    monkeypatch.setenv("WM_EVAL_BACKEND_ARGS", "{}")
    sock = Mock(getsockname=lambda: ("", 4567))
    monkeypatch.setattr(serving.socket, "socket", lambda: nullcontext(sock))

    def launch(args, **kwargs):
        assert "--LISTEN_HOST=127.0.0.1" in args and "--MODEL=wm-training" in args
        ready = Path(args[-1].removeprefix("--READY_FILE="))
        ready.write_text("http://127.0.0.1:4567/v1\nwm-training\n")
        return Mock(poll=lambda: 0)

    monkeypatch.setattr(serving.subprocess, "Popen", launch)
    monkeypatch.setattr(resident.ResidentInference, "request", Mock())
    with resident.training_inference_service() as service:
        assert service is None
    with resident.training_inference_service(active=True) as service:
        monkeypatch.setattr(service, "reload", lambda checkpoint: checkpoint)
        for name in (".hf-a", ".hf-b"):
            with service.active(
                tmp_path / name, tmp_path, "0", max_length=512, loopback=True, model_name="wm-training"
            ) as endpoint:
                assert endpoint.model == "wm-training" and endpoint.api_key == service.token
    monkeypatch.setenv("EVALUATION_INTERVAL", "100")
    with resident.training_inference_service(active=False) as service:
        assert service is None


def test_training_sglang_credentials_hidden_from_server_args(monkeypatch):
    import runpy
    import sys

    from wmllm.eval import serving

    class ServerArgs:
        @staticmethod
        def add_cli_args(parser):
            parser.add_argument("--api-key")
            parser.add_argument("--admin-api-key")

        def __repr__(self):
            return "ServerArgs(api_key='local-secret', admin_api_key='local-secret')"

    def run(module, run_name):
        assert "--api-key=local-secret" in sys.argv and "--admin-api-key=local-secret" in sys.argv
        assert "local-secret" not in repr(ServerArgs())

    monkeypatch.setenv("WM_EVAL_CONTROL_TOKEN", "local-secret")
    monkeypatch.setenv("WM_TRAIN_BENCHMARKS", "{}")
    monkeypatch.setenv("SGLANG_VLM_CACHE_SIZE_MB", "0")
    monkeypatch.setitem(sys.modules, "sglang.srt.server_args", SimpleNamespace(ServerArgs=ServerArgs))
    monkeypatch.setattr(runpy, "run_module", run)
    monkeypatch.setattr(sys, "argv", ["wmllm.eval.serving"])
    serving._serve("sglang.launch_server", [])
    assert "local-secret" in repr(ServerArgs())


def _callback_weights(path, state_dict=None):
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text("{}")
    (path / "model.safetensors").write_bytes(state_dict or b"full")


def _offline_megatron_callback(monkeypatch):
    # Exercise the real callback even on CPU hosts where importing MCore requires CUDA.
    class CallbackBase:
        def __init__(self, trainer):
            self.trainer, self.args, self.state = trainer, trainer.args, trainer.state

    with monkeypatch.context() as patch:
        patch.delenv("WM_TRAIN_BENCHMARKS", raising=False)
        patch.delenv("WM_VQA_TASKS", raising=False)
        patch.setitem(sys.modules, "swift.megatron.callbacks.base", SimpleNamespace(MegatronCallback=CallbackBase))
        patch.setitem(sys.modules, "swift.megatron.pipelines.train.sft", SimpleNamespace(MegatronSft=None))
        patch.setitem(sys.modules, "swift.megatron.trainers.utils", Mock())
        return runpy.run_path(str(ROOT / "wmllm/trainer/backends/swift/sft_eval_callback.py"))["BenchmarkCallback"]


@pytest.mark.parametrize("backend", ["transformers", "megatron"])
@pytest.mark.parametrize("step, last, after, stop, expected", [
    (2000, 2000, False, "normal", ["erqa"]),
    (2000, 2000, True, "normal", ["erqa", "libero", "robotwin"]),
    (1000, 1000, False, "normal", []),
    (800, 2000, False, "early", ["erqa"]),
    (800, 2000, True, "early", ["erqa", "libero", "robotwin"]),
    (800, 2000, False, "late", []),
    (800, 2000, True, "late", ["libero", "robotwin"]),
    (1200, 2000, False, "partial", ["libero"]),
    (1000, 2000, False, "early", []),
    (1000, 2000, True, "early", ["erqa", "libero", "robotwin"]),
    (800, 2000, False, "end_only", ["erqa"]),
])
def test_callback_final_union(tmp_path, monkeypatch, backend, step, last, after, stop, expected):
    pytest.importorskip("torch")
    settings = {
        "after_train": after, "tasks": [{"task": "erqa", "interval": 400}, {"task": "libero", "interval": 600},
                                         {"task": "robotwin", "when": "after_train"}],
    }
    env, plan = launch(tmp_path, settings)
    handoff = Path(env["WM_AFTER_TRAIN_HANDOFF"])
    monkeypatch.setenv("WM_AFTER_TRAIN_HANDOFF", str(handoff))
    monkeypatch.setenv("LOCAL_RANK", "0")
    checkpoint = tmp_path / f"checkpoint-{step}"
    scored = stop in ("late", "partial")
    args = SimpleNamespace(output_dir=tmp_path, train_iters=last, save_total_limit=1, save_strategy="no", max_length=32)
    state = SimpleNamespace(global_step=step, iteration=step, max_steps=last, should_save=False,
                            should_training_stop=stop == "early")
    trainer = SimpleNamespace(
        args=args, state=state, is_fsdp_enabled=False, call_event=Mock(), log=Mock(),
        _save=Mock(side_effect=_callback_weights), save_checkpoint=Mock(side_effect=lambda: _callback_weights(checkpoint)),
    )
    periodic = Mock(return_value={"eval_bench_erqa_official_accuracy": 0.0})
    monkeypatch.setattr(bench, "evaluate", periodic)
    write = Mock(wraps=bench.write_handoff)
    monkeypatch.setattr(bench, "write_handoff", write)
    if backend == "transformers":
        pytest.importorskip("swift.pipelines.train.sft")
        from wmllm.trainer.backends.swift.transformers_eval_callback import (
            TransformersEvalCallback,
        )

        monkeypatch.setenv("WM_TRAIN_BENCHMARKS", env["WM_TRAIN_BENCHMARKS"])
        callback = TransformersEvalCallback(trainer, SimpleNamespace(model_dir=tmp_path / "base", max_length=32))
        event = save = (args, state, state)
    else:
        callback = _offline_megatron_callback(monkeypatch)(trainer, [], 0, None, None, plan=plan)
        event, save = (), (str(checkpoint),)
    if stop != "end_only":
        callback.on_step_end(*event)
        assert state.should_save is (scored or bool(expected))
        if state.should_save:
            _callback_weights(checkpoint)
            callback.on_save(*save)
            callback.on_save(*save)
    if scored:
        assert not handoff.exists()
        state.should_training_stop = True
        assert names(periodic.call_args.args[1]) == (["erqa", "libero"] if stop == "partial" else ["erqa"])
    callback.on_train_end(*event)
    callback.on_train_end(*event)
    assert periodic.call_count == int(scored)
    assert trainer.log.call_count + trainer.call_event.call_count == int(scored)
    assert trainer._save.call_count + trainer.save_checkpoint.call_count == int(stop == "end_only")
    write.assert_called_once()
    final = results.read(handoff)
    if expected:
        assert [task["task"] for task in final["tasks"]] == expected
        assert final["final_step"] == step and Path(final["model_dir"]) == checkpoint
    else:
        assert final == {"skip": True, "final_step": step}
        assert checkpoint.exists() == scored
        console = Mock()
        assert bench.run_after_train(env, console) == 0
        console.run.assert_not_called()
        handoff.unlink()
        with pytest.raises(FileNotFoundError):
            bench.run_after_train(env, console)


@pytest.mark.parametrize(
    ("kind", "fallback", "periodic"),
    [
        ("fsdp2", False, True),
        ("fsdp2", True, False),
        ("lora", False, False),
        ("lora", False, True),
        ("native", False, False),
        ("native", True, False),
    ],
)
def test_transformers_final_handoff(monkeypatch, tmp_path, kind, fallback, periodic):
    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift import transformers_eval_callback as cb

    handoff = tmp_path / "handoff.json"
    tasks = [{"interval": 5, "index": 0}] if periodic else []
    plan = {"before_train": False, "periodic": tasks, "after_train": {"tasks": [{"task": "erqa"}]}}
    monkeypatch.setenv("WM_TRAIN_BENCHMARKS", json.dumps(plan))
    monkeypatch.setenv("WM_AFTER_TRAIN_HANDOFF", str(handoff))
    monkeypatch.setenv("LOCAL_RANK", "0")
    checkpoint = tmp_path / "checkpoint-5"
    if not fallback:
        checkpoint.mkdir()
        if kind == "native":
            _callback_weights(checkpoint)
        if kind == "lora":
            (checkpoint / "adapter_config.json").write_text("{}")
            (checkpoint / "adapter_model.bin").write_bytes(b"adapter")
    args = SimpleNamespace(output_dir=tmp_path, device="cpu", save_total_limit=1, save_strategy="best")
    state = SimpleNamespace(
        global_step=5, max_steps=8 if fallback else 5, best_model_checkpoint=str(tmp_path / "checkpoint-2")
    )
    trainer = SimpleNamespace(
        args=args,
        is_fsdp_enabled=kind == "fsdp2",
        is_world_process_zero=lambda: True,
        _save=Mock(side_effect=_callback_weights),
        model_wrapped=object(),
        log=Mock(),
    )
    pipeline = SimpleNamespace(model_dir=tmp_path / "base", max_length=512)
    control = SimpleNamespace(should_save=False)
    gather = Mock(return_value=b"fsdp2")
    merge = Mock(side_effect=lambda *args: _callback_weights(args[-1], b"merged"))
    pause = Mock(side_effect=lambda trainer: nullcontext())
    monkeypatch.setattr(cb, "get_model_state_dict", gather)
    monkeypatch.setattr(cb, "_merge_lora", merge)
    monkeypatch.setattr(cb, "pause_training", pause)
    monkeypatch.setattr(cb.torch.random, "fork_rng", lambda **kwargs: nullcontext())

    run = Mock(side_effect=AssertionError("The final save is reserved for handoff"))
    monkeypatch.setattr(cb.bench, "evaluate", run)
    callback = cb.TransformersEvalCallback(trainer, pipeline)
    callback.on_train_begin(args, state, control)
    callback.on_step_end(args, state, control)
    assert control.should_save is (not fallback)
    if not fallback:
        callback.on_evaluate(args, state, control)
        assert args.save_strategy != "best" and control.should_save
        callback.on_save(args, state, control)
        assert args.save_strategy == "best"
        callback.on_save(args, state, control)  # A second, epoch-level save must not rerun the tasks.
        assert args.save_total_limit == 2 and handoff.is_file()
        args.save_strategy = "epoch"
        callback.on_epoch_end(args, state, control)
        assert not control.should_save
    callback.on_train_end(args, state, control)
    assert args.save_total_limit == 1
    result = json.loads(handoff.read_text())
    assert result["final_step"] == 5 and result["source_checkpoint"] == str(checkpoint)
    model_dir = Path(result["model_dir"])
    assert model_dir == (checkpoint if kind == "native" else checkpoint / "hf")
    expected = {"fsdp2": b"fsdp2", "lora": b"merged", "native": b"full"}[kind]
    assert (model_dir / "model.safetensors").read_bytes() == expected
    if kind != "native":
        assert model_dir.is_symlink() and not model_dir.readlink().is_absolute()
    assert merge.call_count == int(kind == "lora")
    assert gather.call_count == int(kind == "fsdp2")
    assert pause.call_count == int(kind == "lora")
    assert trainer.log.call_count == run.call_count == 0


@pytest.mark.parametrize("fallback", [False, True])
def test_megatron_final_handoff(tmp_path, monkeypatch, fallback):
    pytest.importorskip("swift.megatron")
    from wmllm.trainer.backends.swift import sft_eval_callback as cb

    handoff = tmp_path / "handoff.json"
    monkeypatch.setenv("WM_AFTER_TRAIN_HANDOFF", str(handoff))
    monkeypatch.setenv("LOCAL_RANK", "0")
    plan = {"before_train": False, "periodic": [], "after_train": {"tasks": [{"task": "erqa"}]}}
    state = SimpleNamespace(iteration=5, should_save=False, best_model_checkpoint="checkpoint-2")
    checkpoint = tmp_path / "checkpoint-5"
    args = SimpleNamespace(train_iters=8 if fallback else 5, output_dir=tmp_path, save_total_limit=1)

    def save():
        assert args.save_total_limit == 2
        _callback_weights(checkpoint)

    trainer = SimpleNamespace(state=state, args=args, save_checkpoint=Mock(side_effect=save))
    callback = cb.BenchmarkCallback(trainer, [], 0, None, None, plan=plan)
    callback.on_step_end()
    assert state.should_save is (not fallback)
    if not fallback:
        trainer.save_checkpoint()
        callback.on_save(str(checkpoint))
    callback.on_train_end()
    assert args.save_total_limit == 1
    trainer.save_checkpoint.assert_called_once()
    result = json.loads(handoff.read_text())
    assert result["model_dir"] == result["source_checkpoint"] == str(checkpoint)
    assert result["final_step"] == 5


def test_post_pool_validates_own_topology(tmp_path, capsys):
    for tp in (3, 9):
        with pytest.raises(SystemExit):
            launch(
                tmp_path,
                {
                    "interval": "after_train",
                    "tasks": [{"task": "robotwin"}],
                    "after_train": {"serving": {"tp": tp}},
                },
            )
        assert "tp" in capsys.readouterr().err


def test_post_single_service_uses_launcher_topology(tmp_path, capsys):
    serving = {"tp": 3}
    evaluation = {"interval": "after_train", "tasks": [{"task": "erqa"}], "after_train": {"serving": serving}}
    with pytest.raises(SystemExit):
        launch(tmp_path, evaluation)
    assert "Cannot divide 8" in capsys.readouterr().err
    serving["backend_args"] = {"sglang": {"dp_size": 2}}
    env, plan = launch(tmp_path, evaluation)
    assert not plan["periodic"] and "WM_VQA_CONCURRENCY" not in env


def test_clean_env_keeps_user_dataset_and_policy_bindings():
    env = {
        "WM_BENCHMARK_ERQA_DIR": "/qa",
        "WM_BENCHMARK_XPOLICY_MODEL": "other-policy",
        "WM_BENCHMARK_VQA_SHARD_SIZE": "2",
        "WM_BENCHMARK_MODELS": "old",
        "HTTP_PROXY": "proxy",
    }
    clean = bench._clean_env(env, {})
    assert clean["WM_BENCHMARK_ERQA_DIR"] == "/qa"
    assert clean["WM_BENCHMARK_XPOLICY_MODEL"] == "other-policy"
    assert clean["WM_BENCHMARK_VQA_SHARD_SIZE"] == "2"
    assert "WM_BENCHMARK_MODELS" not in clean
    assert "127.0.0.1" in clean["no_proxy"] == clean["NO_PROXY"]


def test_horizons_require_same_checkpoint_when_alias_reused(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    key = "WM_BENCHMARK_CHECKPOINT_IDENTITY"
    cuts = {"0": True, "1": False}
    from wmllm.eval.benchmarks.types import BenchmarkRunPlan, RunRequest

    def plan(config):
        request = RunRequest("track-b", "postgrasp", config=config, model=bench.MODEL)
        return BenchmarkRunPlan(
            request, "simulation", "v1", tuple(map(str, range(5))), 5, False, ("dev",), "judge", "pinned"
        )

    one, three = plan("offline1"), plan("offline3")

    def complete(run_id, spec, step):
        directory = results.root() / "track-b" / (run_id * 32)
        files = results.RunFiles(directory)
        identity = f"/training/model#step-{step}"
        monkeypatch.setenv(key, identity)
        files.start({}, spec, {"version": "test"})
        assert results.read(directory / "environment.json") == {
            "version": "test",
            "checkpoint_identity": identity,
        }
        monkeypatch.delenv(key)  # finish() must still find the stored identity.
        files.raw("track_b", {"shared_cuts": cuts})
        for i in range(5):
            files.sample({"id": str(i), "eligible": True, "valid": True, "correct": i == 0})
        return files.finish(spec, "completed")

    complete("a", one, 500)
    monkeypatch.setenv(key, "/training/model#step-1000")
    assert results.paired_horizons(three, cuts) is None
    assert "paired_horizons" not in complete("b", three, 1000)["breakdown"]
    complete("c", one, 1000)
    matched = complete("d", three, 500)["breakdown"]["paired_horizons"]
    assert matched["paired_run_id"] == "a" * 32
    (results.root() / "track-b" / ("a" * 32) / "environment.json").unlink()
    monkeypatch.setenv(key, "/training/model#step-500")
    assert results.paired_horizons(three, cuts) is None


def test_explicit_disable_baseline_only(tmp_path):
    env, plan = launch(
        tmp_path, {"before_train": True, "after_train": False, "tasks": [{"task": "erqa"}]}, "--VAL_BEFORE_TRAIN=false"
    )
    assert plan is None and "WM_AFTER_TRAIN_HANDOFF" not in env


def test_periodic_simulation_pool_and_forced_reuse(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from wmllm.eval.benchmarks import cli
    from wmllm.eval.resident_inference import (
        ResidentInference,
        training_inference_service,
    )

    env, plan = launch(tmp_path, {
        "interval": 10, "tasks": [{"task": "erqa"}, {"task": "libero"}], "after_train": False,
    })
    assert not bench.should_reuse_service(plan, env)
    assert bench.should_reuse_service(dict(plan, periodic=plan["periodic"][:1]), env)
    monkeypatch.setenv("WM_EVAL_REUSE_SERVICE", "FORCE")
    with training_inference_service(active=bench.should_reuse_service(plan)) as service:
        assert isinstance(service, ResidentInference)
    monkeypatch.setenv("WM_EVAL_REUSE_SERVICE", "true")
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3,4,5")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    urls = ("http://127.0.0.1:1234/v1", "http://127.0.0.1:5678/v1")
    pool = bench.PoolEndpoints(urls[0], bench.MODEL, "EMPTY", urls, ("2", "4", "3", "5"),
                               {"2": urls[0], "3": urls[0], "4": urls[1], "5": urls[1]})
    start = Mock(return_value=nullcontext(pool))
    monkeypatch.setattr(bench, "node_tp_pool", start)
    clients = []

    def supervise(command, clean, timeout):
        args = cli.parser().parse_args(command[4:])
        clients.append((args, clean, recipe.load_recipe_data(args.path)))

    monkeypatch.setattr(bench, "_supervise", supervise)
    monkeypatch.setattr(bench, "_scores", lambda *_: {})
    bench.evaluate(plan, plan["periodic"], step=10, model_dir=tmp_path, version_dir=tmp_path,
                   source_checkpoint=tmp_path, group=None, training_pause=nullcontext(), max_length=512, service=None)
    assert start.call_args.args[2] == "2,3,4,5"
    [(args, clean, data)] = clients
    assert args.continue_on_error and data["distributed"]["resume"] is True
    assert args.gpus == pool.client_gpus and args.endpoints == urls and args.gpu_endpoints == pool.gpu_endpoints
    assert clean["GPU"] == "2,4,3,5" and clean["WORKERS_PER_NODE"] == "4"
    assert "resume" not in plan["recipe"].get("distributed", {})


@pytest.mark.parametrize(
    ("gpu", "configured", "expected", "normalized"),
    [
        ("0", {}, 1, ("0",)),
        ("0, 1", {}, 2, ("0", "1")),
        ("0,1,2,3", {}, 4, ("0", "1", "2", "3")),
        ("0,1,2,3,4,5,6,7", {}, 8, tuple(map(str, range(8)))),
        ("0,1,2,3,4,5,6,7", {"workers_per_node": 3}, 3, tuple(map(str, range(8)))),
    ],
)
def test_periodic_workers_scale_with_gpus_unless_capped(
    tmp_path, monkeypatch, gpu, configured, expected, normalized
):
    evaluation = {"before_train": True, "after_train": False, "tasks": [{"task": "erqa"}]}
    if configured:
        evaluation["distributed"] = configured
    _, plan = launch(tmp_path, evaluation)
    captured = {}

    def supervise(command, clean, timeout):
        captured["resolved"] = recipe.load_recipe(command[-1], environ=clean)
        captured["env"] = clean

    monkeypatch.setattr(bench, "_supervise", supervise)
    monkeypatch.setenv("CODE_DIR", str(ROOT))
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        monkeypatch.setenv(key, "expandable_segments:True,max_split_size_mb:64")
    bench._run_node(
        plan,
        plan["periodic"],
        bench.Endpoint("http://127.0.0.1:8000/v1", bench.MODEL, "EMPTY"),
        gpu,
        tmp_path,
        "auto-workers",
        "ckpt#step-0",
        1e12,
    )
    assert captured["resolved"].execution.workers_per_node == expected
    assert captured["resolved"].execution.gpus == normalized
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        assert captured["env"][key] == "expandable_segments:False,max_split_size_mb:64"
        assert os.environ[key] == "expandable_segments:True,max_split_size_mb:64"


@pytest.mark.parametrize("bad_gpu", ["", "auto", "-1", "0,,1", "0,0", "MIG-GPU-123/1/0"])
def test_periodic_rejects_malformed_gpu_masks(tmp_path, bad_gpu):
    _, plan = launch(tmp_path, {"before_train": True, "after_train": False, "tasks": [{"task": "erqa"}]})
    with pytest.raises(ValueError, match="无效的评测显卡列表"):
        bench._run_node(
            plan,
            plan["periodic"],
            bench.Endpoint("http://127.0.0.1:8000/v1", bench.MODEL, "EMPTY"),
            bad_gpu,
            tmp_path,
            "bad-gpu",
            "ckpt#step-0",
            1e12,
        )


def test_after_train_env_overrides_training_recipe_but_keeps_explicit_outer_env(tmp_path, monkeypatch):
    (tmp_path / "config.json").write_text("{}")
    recipe_path = tmp_path / "train.yaml"
    recipe_path.write_text(
        yaml.safe_dump(
            {
                "ENV": {
                    "WM_SGLANG_START_TIMEOUT": 1200,
                    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True,max_split_size_mb:128",
                    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
                    "LOGGING_STEPS": 4,
                    "KEEP_FROM_TRAIN": "yes",
                },
                "tuner_type": "full",
                "dataset": "local",
                "model": str(tmp_path),
                "evaluation": {
                    "tasks": [{"task": "erqa"}],
                    "after_train_options": {
                        "ENV": {
                            "WM_SGLANG_START_TIMEOUT": 1800,
                            "PYTORCH_ALLOC_CONF": "backend:cudaMallocAsync",
                            "TUNER_TYPE": "post",
                            "LOGGING_INTERVAL": 20,
                        }
                    },
                },
            }
        )
    )
    version = tmp_path / "v-run"
    model = version / "checkpoint-10/hf"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")
    (model / "model.safetensors").write_bytes(b"weights")

    def resolve_via_run_after_train(base_env):
        env = dict(base_env, TRAIN_CONFIG=str(recipe_path), RESUME="false", NPROC_PER_NODE="8")
        _, native = sft.read_options([], env)
        sft.build_launch(env, native, output=tmp_path)
        plan = json.loads(env["WM_TRAIN_BENCHMARKS"])
        monkeypatch.setenv("WM_AFTER_TRAIN_HANDOFF", env["WM_AFTER_TRAIN_HANDOFF"])
        monkeypatch.setenv("LOCAL_RANK", "0")
        bench.write_handoff(plan, version, 10, model, model.parent, None)
        captured = {}
        console = Mock()

        def fake_run(command, cwd, clean):
            cfg = Path(command[-1].removeprefix("--EVAL_CONFIG="))
            captured["env"] = recipe.load_recipe(cfg, environ=clean).environment
            captured["clean"] = clean
            return 1

        console.run.side_effect = fake_run
        assert bench.run_after_train(env, console) == 1
        return captured["env"], captured["clean"]

    # Without outer overrides: after_train_options.ENV overrides training ENV, NATIVE_INPUTS & derived aliases.
    from_recipe, clean_recipe = resolve_via_run_after_train({})
    assert from_recipe["WM_SGLANG_START_TIMEOUT"] == "1800"
    assert from_recipe["PYTORCH_CUDA_ALLOC_CONF"] == "expandable_segments:False,max_split_size_mb:128"
    assert from_recipe["PYTORCH_ALLOC_CONF"] == "backend:cudaMallocAsync"
    assert from_recipe["TUNER_TYPE"] == "post"
    assert from_recipe["LOGGING_INTERVAL"] == "20"
    assert clean_recipe["KEEP_FROM_TRAIN"] == "yes"

    # Explicit outer env matching training value (1200) or overriding it (2400) both stay preserved.
    for outer in ("1200", "2400"):
        from_outer, _ = resolve_via_run_after_train(
            {"WM_SGLANG_START_TIMEOUT": outer, "PYTORCH_ALLOC_CONF": "max_split_size_mb:32"}
        )
        assert from_outer["WM_SGLANG_START_TIMEOUT"] == outer
        assert from_outer["PYTORCH_ALLOC_CONF"] == "max_split_size_mb:32"


def test_inline_after_train_and_periodic_inherit_backend_args_and_safe_memory(tmp_path):
    evaluation = {
        "before_train": True,
        "interval": 500,
        "after_train": True,
        "tasks": [{"task": "erqa"}],
        "distributed": {"min_free_gpu_mb": 8192},
        "backend_args": {
            "sglang": {
                "dtype": "bfloat16",
                "context_length": "${max_length}",
                "tp_size": 4,
                "max_running_requests": 8,
            },
            "vllm": {
                "gpu_memory_utilization": 0.75,
                "tensor_parallel_size": 4,
                "max_model_len": "${max_length}",
            },
        },
    }
    env, plan = launch(tmp_path, evaluation, max_length=16384)
    flags = json.loads(env["WM_EVAL_BACKEND_ARGS"])["sglang"]
    assert flags[flags.index("--mem-fraction-static") + 1] == "0.75"
    post_serving = plan["after_train"]["serving"]
    assert post_serving["tp"] == 4
    assert post_serving["mem_fraction"] == 0.75
    resolved_post = recipe.resolve_recipe_data(plan["after_train"], environ={})
    assert resolved_post.environment["TP"] == "4"
    assert resolved_post.environment["MEM_FRACTION"] == "0.75"
    assert "--context-length" in resolved_post.server_args
    assert resolved_post.server_args[resolved_post.server_args.index("--context-length") + 1] == "16384"
