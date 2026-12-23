"""Exercise the public transports without exposing an HTTP mock model or starting physics."""

import base64
import json
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from test_track_b_replay import captures, png, step, transition
from test_track_b_replay import cli as prepare
from test_track_b_takeover import Env, write_b2

from apps.console.benchmark_api import BenchmarkAPI
from wmllm.agent.backends.openai_api import OpenAICompatiblePolicyClient
from wmllm.eval.benchmarks import (
    cli,
    comparison,
    distributed,
    execution,
    registry,
    results,
)
from wmllm.eval.benchmarks.adapters import inspatio, robotwin, track_b
from wmllm.eval.benchmarks.execution import Job
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.track_b import idm
from wmllm.eval.benchmarks.track_b.prompting import IdmPromptInput, render_prompt
from wmllm.eval.benchmarks.types import (
    BenchmarkError,
    CheckItem,
    ExecutionOptions,
    WorkUnit,
)

B = "track-b"


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("track-b")
    source = root / "sources/v1"
    captures(source)
    write_b2(source)
    prepare(root, "b2")
    prepare(root, "freeze")
    return root / "v1"


@pytest.fixture
def service(monkeypatch, tmp_path, bundle):
    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(bundle))
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_MODELS", "local:CPU")
    for module in (inspatio, robotwin):
        monkeypatch.setattr(module, "environment_checks", lambda key: [CheckItem(key, True, "cpu")])
    return BenchmarkService()


def test_directory_and_shared_assets(service, monkeypatch):
    directory = service.collections()
    assert len(directory["environments"]) == 13
    assert [g["id"] for g in directory["collections"]] == ["open-lite", "open-full", "own-suite"]
    assert len(registry.SPECS) == 11 and sum(len(b.protocols) for b in registry.SPECS) == 26
    group = next(g for g in directory["collections"] if g["id"] == "own-suite")["children"][-1]
    assert group["id"] == B and len(group["children"]) == 9
    assert [c["kind"] for c in group["children"]] == ["protocol"] * 6 + ["planned"] * 3
    calls = Counter()

    def probe(key):
        calls[key] += 1
        time.sleep(0.01)
        return [CheckItem(key, True, str(calls[key]))]

    for module in (inspatio, robotwin):
        monkeypatch.setattr(module, "environment_checks", probe)
    protocols = ["language_idm", "next_state", "counterfactual", "postgrasp"] * 2
    with ThreadPoolExecutor(max_workers=8) as executor:
        checks = list(executor.map(lambda p: service.check(B, p), protocols))
    assert calls == {"inspatio-mujoco": 1, "robotwin-2": 1}
    assert {c.env_id for c in checks[0].environment_checks} == calls.keys()
    assert len(checks[3].environment_checks) == 1
    assert service.info(B)["protocols"][0]["env_ids"] == (
        "inspatio-mujoco",
        "robotwin-2",
    )
    for name, key in (("inspatio", "inspatio-mujoco"), ("robotwin", "robotwin-2")):
        first = service.check(B, "language_idm")
        service.cache.put(replace(first, level="smoke", status="ready"), quick=first)
        assert service.cache.latest(first).status == "ready"
        service.check(name, refresh=True)
        changed = service.check(B, "language_idm")
        assert changed != first and service.cache.latest(first) == first and calls[key] == 2


def test_quick_missing_invalid_offline(service, monkeypatch, tmp_path, bundle):
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("spawn during quick"))
    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(tmp_path))
    assert service.check(B).checks[0].code == "MISSING_TRACK_B_MANIFEST"
    (tmp_path / "manifest.json").write_text("{}")
    assert service.check(B, refresh=True).checks[0].code == "INVALID_TRACK_B_MANIFEST"
    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(bundle))
    monkeypatch.setattr(
        robotwin,
        "environment_checks",
        lambda _: [CheckItem("GPU", False, "absent", "MISSING_DEVICE")],
    )
    original = Path.read_bytes

    def metadata(path):
        assert path.suffix != ".png"
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", metadata)
    for p, c in [
        ("next_state", None),
        ("counterfactual", None),
        ("postgrasp", "offline1"),
        ("postgrasp", "offline3"),
    ]:
        check = service.check(B, p, config=c, refresh=True)
        assert "run" in check.capabilities and "preview" not in check.capabilities
    for p, c in [("language_idm", None), ("postgrasp", "closed_loop")]:
        assert service.check(B, p, config=c).status == "unavailable"
        with pytest.raises(BenchmarkError, match="物理"):
            service.plan({"benchmark": B, "protocol": p, "config": c})
    api = BenchmarkAPI(service)
    for bad in (
        {"model": "mock"},
        {"model": "other"},
        {"predict": "x"},
        {"config": "invalid"},
        {"policy": "empty"},
        {"task": "x"},
    ):
        with pytest.raises(BenchmarkError):
            api.post("/benchmark/plan", {"benchmark": B, "protocol": "postgrasp", **bad})


def test_client_payload(monkeypatch):
    case = transition()
    prompt = render_prompt(IdmPromptInput(case.before, case.after_images))
    monkeypatch.setenv("WM_BENCHMARK_BASE_URL", "http://127.0.0.1:9000/v1")
    seen = []

    def send(self, payload, **kw):
        assert self._endpoint == "http://127.0.0.1:9000/v1/chat/completions"
        assert self.max_image_edge is None and not payload["stream"] and payload["temperature"] == 0
        assert not payload["chat_template_kwargs"]["enable_thinking"] and payload["model"] == "CPU"
        seen.append(payload["messages"])
        return "ok", 0, None, 0, 0, None

    monkeypatch.setattr(OpenAICompatiblePolicyClient, "_send_once", send)
    predict = track_b.predictor("local:CPU")
    assert predict(prompt) == "ok"
    assert [m["role"] for m in seen[0]] == ["system", "user"]
    urls = [c["image_url"]["url"] for c in seen[0][1]["content"] if c["type"] == "image_url"]
    assert [base64.b64decode(url.split(",")[1]) for url in urls] == [png(0)] * 3 + [png(40)] * 3
    predict(replace(prompt, history=((prompt, "my own action"),)))
    assert [m["role"] for m in seen[1]] == ["system", "user", "assistant", "user"]
    assert seen[1][2]["content"] == "my own action"


@pytest.mark.parametrize(
    ("protocol", "config", "metric", "n"),
    [
        ("next_state", None, "pos_l2_mm", 400),
        ("counterfactual", None, "pair_accuracy", 100),
        ("language_idm", None, "reach_rate", 400),
        ("postgrasp", "offline1", "action_match_rate_1", 88),
        ("postgrasp", "offline3", "action_match_rate_3", 88),
        ("postgrasp", "closed_loop", "takeover_success_rate", 88),
    ],
)
def test_api_cli_runs(service, monkeypatch, capsys, protocol, config, metric, n):
    api = BenchmarkAPI(service)
    data = {"benchmark": B, "protocol": protocol, "purpose": "official"}
    if config:
        data["config"] = config
    check, status = api.post("/benchmark/check", {k: v for k, v in data.items() if k != "purpose"})
    assert status == 200 and "run" in check.capabilities
    result, status = api.post("/benchmark/plan", data)
    plan = result["plan"]
    assert plan.expected == len(set(plan.selection)) == n and not plan.eligible_for_official_score
    assert plan.request.config == config and plan.request.model == "local:CPU"
    if config:
        assert plan.request.budget_profile == "standard45"
        assert track_b._max_turns(plan.request) == 45
        full = service.plan(dict(data, budget_profile="full_budget"))
        assert (
            full.request.budget_profile == "full_budget"
            and track_b._max_turns(full.request) is None
        )
    assert service.children(B, protocol).nodes[0].count == n
    envs = []

    def backend(profile):
        envs.append(Env())
        return envs[-1]

    def predict(prompt):
        if protocol == "next_state":
            return json.dumps(transition().reference["state"])
        if protocol == "counterfactual":
            return json.dumps({k: {"physical_facts": {"stage_goal_met": k == "A"}} for k in "AB"})
        return json.dumps({"steps": [step()] * (3 if config == "offline3" else 1)})

    def replay(env, case, **kw):
        return SimpleNamespace(
            case=case,
            restore=lambda: None,
            run=lambda _: (case.reference["state"], None),
        )

    monkeypatch.setattr(idm, "restore_verified", replay)

    def worker(job, level=None):
        assert not level
        track_b.run(job.req, job.plan.selection, job.files, predict=predict, make_env=backend)

    monkeypatch.setattr(Job, "worker", worker)
    args = shlex.split(result["command"])[4:]
    assert cli.main([*args, "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert (
        summary["metric"] == metric and summary["completed"] == n and summary["score"] is not None
    )
    assert not summary["eligible_for_official_score"] and summary["config"] == config
    filters = {"benchmark": [B], "protocol": [protocol]}
    if config:
        filters["config"] = [config]
    assert api.get("/benchmark/results", filters) == [summary]
    assert (
        cli.main(
            [
                "results",
                "--benchmark",
                B,
                "--protocol",
                protocol,
                "--json",
                *(["--config", config] if config else []),
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out) == [summary]
    detail = service.result(summary["run_id"])
    assert {r["id"] for r in detail["samples"]} == set(plan.selection)
    assert all(
        {
            "id",
            "source_group",
            "seed",
            "eligible",
            "valid",
            "correct",
            "value",
            "reason",
            "metrics",
        }
        <= r.keys()
        for r in detail["samples"]
    )
    assert all(e.closed for e in envs) and bool(envs) == track_b.physical(protocol, config)
    if config:
        assert summary["breakdown"]["snapshot_coverage"] == 85 / 88
        assert not service.results(
            B, "postgrasp", config="offline1" if config != "offline1" else "offline3"
        )


@pytest.mark.parametrize("action", ["cancel", "timeout", "error"])
def test_rpc_cleanup(service, monkeypatch, tmp_path, action):
    # Exercise real job/process group shutdown. This private interpreter runs a pipe-based CPU double.
    wrapper = tmp_path / "worker"
    pidfile = tmp_path / "pid"
    closed = tmp_path / "closed"
    wrapper.write_text(f"""#!{sys.executable}
import sys,time
from pathlib import Path
from wmllm.env.rpc.client import SubprocessRpcEnvBackend
from wmllm.eval.benchmarks import worker
from wmllm.eval.benchmarks.adapters import track_b
from wmllm.eval.benchmarks.track_b import takeover
class Fake(SubprocessRpcEnvBackend):
    def close(self):
        active = self._proc is not None
        super().close()
        if active:
            Path({str(closed)!r}).touch()
def backend(profile):
    env=Fake([sys.executable, '-c', 'import sys; sys.stdin.readline()'])
    env.start_new_session=False
    return env
def score(cases,predict,env_for,config,max_turns):
    assert max_turns == 45
    proc=env_for(next(iter(cases)))._ensure_started()
    Path({str(pidfile)!r}).write_text(str(proc.pid))
    if {action!r}=='error':
        raise RuntimeError('injected failure')
    time.sleep(30)
track_b.backend=backend
takeover.postgrasp=score
worker.main(Path(sys.argv[-1]))
""")
    wrapper.chmod(0o700)
    monkeypatch.setattr(track_b, "interpreter", lambda: wrapper)
    api = BenchmarkAPI(service)
    job, status = api.post(
        "/benchmark/run",
        {
            "benchmark": B,
            "protocol": "postgrasp",
            "config": "closed_loop",
            "timeout": 5 if action == "timeout" else 25,
        },
    )
    assert status == 202
    key = job["job_id"]
    for _ in range(200):
        if pidfile.exists() or service.status(key)["status"] == "failed":
            break
        time.sleep(0.05)
    assert pidfile.exists(), service.status(key)
    if action == "cancel":
        api.post("/benchmark/cancel", {"job": key})
    assert service.jobs.jobs[key].done.wait(10)
    state = service.status(key)
    assert (
        state["failure"]["code"]
        == {"cancel": "CANCELLED", "timeout": "TIMEOUT", "error": "WORKER_ERROR"}[action]
    )
    assert closed.exists() and service.result(key)["summary"]["score"] is None
    with pytest.raises(ProcessLookupError):
        os.kill(int(pidfile.read_text()), 0)


def test_cold_quick_probe_no_process_or_network(service):
    """Run before any numerical library has had a chance to initialize in this interpreter."""
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
def forbid(event, args):
    if event in ("subprocess.Popen", "socket.connect"):
        raise AssertionError(event)
sys.addaudithook(forbid)
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.track_b.replay import _steps
_steps([{"left":["rotate roll +30"],"right":["wait"]}], metadata_only=True)
info = BenchmarkService().info("track-b")
assert all(a.checks[0].ok for a in info["availability"])
assert not {"scipy", "torch", "mujoco", "sapien"} & sys.modules.keys()
""",
        ],
        check=True,
    )


def test_shard_sizes_and_selection(service, monkeypatch):
    variable = "WM_BENCHMARK_TRACK_B_SHARD_SIZE"
    monkeypatch.delenv(variable, raising=False)
    for protocol, config, size, count in (
        ("next_state", None, 16, 25),
        ("counterfactual", None, 8, 13),
        ("language_idm", None, 4, 100),
        ("postgrasp", "offline1", 8, 11),
        ("postgrasp", "offline3", 8, 11),
        ("postgrasp", "closed_loop", 1, 88),
    ):
        plan = service.plan({"benchmark": B, "protocol": protocol, "config": config})
        units = distributed.expand_units(plan)
        assert len(units) == count and all(u.expected == size for u in units[:-1])
        assert tuple(key for unit in units for key in unit.selection) == plan.selection
        assert [i for unit in units for i in unit.indices] == list(range(plan.expected))
    monkeypatch.setenv(variable, "9")
    assert [u.expected for u in distributed.expand_units(plan)] == [9] * 9 + [7]
    for invalid in ("0", "-1", "abc", "2.5", ""):
        monkeypatch.setenv(variable, invalid)
        with pytest.raises(BenchmarkError, match=variable):
            distributed.expand_units(plan)


@pytest.mark.parametrize("protocol", ["next_state", "counterfactual", "postgrasp"])
def test_unit_only_reads_selected_evidence(service, monkeypatch, tmp_path, bundle, protocol):
    plan = service.plan({"benchmark": B, "protocol": protocol})
    unit = distributed.expand_units(plan)[0]
    paths = set()
    original = Path.read_bytes

    def read(path):
        if path.parent.parent == bundle:
            paths.add(path.relative_to(bundle).as_posix())
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    sink = results.RunFiles(tmp_path / "shard")
    sink.upstream.mkdir(parents=True)
    track_b.run_unit(plan.request, unit.selection, sink, unit, predict=lambda _: "{}")
    assert [row["id"] for row in sink.samples] == list(unit.selection)
    ids = unit.selection
    if protocol == "counterfactual":
        ids = [f"s{4 * i}" for i in unit.indices]
    images = {"images/0.png"} if protocol == "postgrasp" else {"images/0.png", "images/40.png"}
    assert paths == images | {f"snapshots/{key}.json" for key in ids}
    bad = replace(unit, selection=("missing",))
    with pytest.raises(BenchmarkError, match="冻结包"):
        track_b.run_unit(plan.request, bad.selection, sink, bad, predict=lambda _: "{}")


@pytest.mark.parametrize(
    "protocol,configs",
    [
        ("next_state", (None,)),
        ("counterfactual", (None,)),
        ("language_idm", (None,)),
        ("postgrasp", ("offline1", "offline3", "closed_loop")),
    ],
)
def test_serial_and_distributed_identical(service, monkeypatch, tmp_path, protocol, configs):
    # Model, replay RPC and machine-local locks are doubles. Use the real planner,
    # assignment, shard storage, merge, history pairing and comparison logic.
    local = threading.local()
    lock = execution.resource_lock
    monkeypatch.setattr(
        execution, "resource_lock", lambda key: lock(f"{tmp_path.name}-{local.rank}-{key}")
    )
    monkeypatch.delenv("WM_BENCHMARK_TRACK_B_SHARD_SIZE", raising=False)
    state = json.dumps(transition(37).reference["state"])
    envs = []

    def make_env(profile):
        env = Env()
        envs.append(env)
        return env

    def replay(env, case, **kw):
        return SimpleNamespace(
            case=case, restore=lambda: None, run=lambda _: (case.reference["state"], None)
        )

    def predict(prompt):
        if protocol == "next_state":
            return state
        if protocol == "counterfactual":
            return json.dumps(
                {
                    label: {
                        "physical_facts": {"stage_goal_met": bool(prompt.images) and label == "A"},
                        "probability": 0.73 if label == "A" else 0.15,
                    }
                    for label in "AB"
                }
            )
        return json.dumps({"steps": [step()] * (3 if "Predict 3 steps" in prompt.user else 1)})

    def launch(req, data, files, monitor, overrides=None):
        (files.upstream / "worker.log").write_text("fixture")
        if "unit" in data:
            unit = WorkUnit(**data["unit"])
            track_b.run_unit(req, unit.selection, files, unit, predict=predict, make_env=make_env)
        else:
            track_b.run(req, data["selection"], files, predict=predict, make_env=make_env)

    monkeypatch.setattr(idm, "restore_verified", replay)
    monkeypatch.setattr(execution, "launch_worker", launch)

    def run(rank):
        local.rank = rank
        options = (
            None
            if not nodes
            else ExecutionOptions(
                nnodes=nodes,
                workers_per_node=2,
                node_rank=rank,
                run_id=serial[config]["summary"]["run_id"],
                poll_interval=0.02,
                node_timeout=30,
            )
        )
        return BenchmarkService().run(request, execution=options)

    serial, files = {}, {}
    for nodes in (0, 1, 2):
        monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path / f"output-{nodes}"))
        for config in configs:
            request = {"benchmark": B, "protocol": protocol, "config": config}
            with ThreadPoolExecutor(max_workers=nodes or 1) as pool:
                values = list(pool.map(run, reversed(range(nodes or 1))))
            summary = values[0]
            assert all(value == summary for value in values)
            assert summary["score"] is not None
            run_id = summary["run_id"]
            detail = service.result(run_id)
            output = results.lookup(run_id)
            assert [p.name for p in output.upstream.iterdir()] == ["track_b.json"]
            artifacts = {
                name: (output.path / name).read_bytes()
                for name in ("summary.json", "samples.jsonl", "upstream/track_b.json")
            }
            if config == "offline3":
                paired = summary["breakdown"]["paired_horizons"]
                assert paired["paired_run_id"] == serial["offline1"]["summary"]["run_id"]
                assert paired["count"] == 85
            if protocol == "counterfactual":
                assert summary["breakdown"]["brier_coverage"] == 1
                assert summary["breakdown"]["physical"]["count"] == 200
            if not nodes:
                serial[config], files[config] = detail, artifacts
                continue
            assert artifacts == files[config]
            pairs, stats = comparison.paired([serial[config], detail])
            assert len(pairs) == summary["eligible"] and stats["ci95"] == [0, 0]
    assert all(env.closed for env in envs)
    if protocol == "language_idm":
        assert len(envs) == 2 + 2 * 100


def test_reordered_track_b_shard_rejected(service, monkeypatch):
    def out_of_order(req, data, files, monitor, overrides=None):
        for key in reversed(data["selection"]):
            files.sample({"id": key})

    monkeypatch.setattr(execution, "launch_worker", out_of_order)
    with pytest.raises(BenchmarkError, match="分片题目或顺序错误"):
        service.run(
            {"benchmark": B, "protocol": "next_state"}, execution=ExecutionOptions(run_key="bad")
        )


def test_asset_setup_frozen_bundle(monkeypatch, tmp_path, bundle):
    from wmllm.eval.benchmarks.assets import check_assets, plan_assets

    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(tmp_path / "missing"))
    selection = {"assets": ["track-b-v1"]}
    assert plan_assets(**selection)[0]["status"] == "pending_publish"
    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(bundle))
    before = set(bundle.iterdir())
    assert check_assets(**selection)[0]["status"] == "verified"
    assert plan_assets(**selection)[0]["status"] == "verified"
    assert set(bundle.iterdir()) == before
    link = tmp_path / "alias"
    link.symlink_to(bundle)
    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(link))
    assert track_b.root() == link
    assert check_assets(**selection)[0]["status"] == "invalid"
