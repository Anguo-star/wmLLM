"""CPU-only DP contracts, isolated worker smoke tests and cloud launcher checks."""

import errno
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.eval import serving
from wmllm.eval.benchmarks import (
    cli,
    execution,
    recipe_summary,
    recording,
    registry,
    results,
)
from wmllm.eval.benchmarks import distributed as dp
from wmllm.eval.benchmarks.adapters import erqa, libero, nanoastra, vqa_common
from wmllm.eval.benchmarks.collections import collection_requests
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import (
    BenchmarkError,
    BenchmarkRunPlan,
    ExecutionOptions,
    RunRequest,
    WorkUnit,
)

ROOT = Path(__file__).resolve().parents[1]
LAUNCH = ROOT / "scripts/eval/run_eval.sh"
STANDARD = {
    "request.json",
    "plan.json",
    "environment.json",
    "events.jsonl",
    "samples.jsonl",
    "status.json",
    "summary.json",
    "upstream",
}


def plan_for(name="cv-bench", protocol="test", *, episodes=None, manifest=None, n=7):
    req = RunRequest(name, protocol, model="mock", episodes=episodes, manifest=manifest)
    selection = tuple(f"q{i}" for i in range(n))
    return BenchmarkRunPlan(
        req,
        registry.protocol(name, protocol).kind,
        "v1",
        selection,
        n * (episodes or 1),
        False,
        (),
        "upstream",
        "frozen",
        manifest=manifest,
    )


@pytest.mark.parametrize(
    ("name", "protocol", "episodes", "manifest", "count"),
    [
        ("robotwin", "official", 4, None, 7),
        ("robotwin", "nanoastra", None, "sampled100", 7),
        ("robotwin", "nanoastra", 3, None, 21),
        *(("libero", suite, 50, None, 350) for suite in registry.SUITES),
        ("libero", "libero_plus", None, "sampled56", 7),
        ("libero", "libero_plus", 1, None, 7),
        ("simpler", "variant_aggregation", None, None, 7),
        ("simpler", "visual_matching", None, None, 7),
        ("inspatio", "public-mujoco", None, None, 7),
        ("erqa", "official", None, None, 3),
        ("erqa", "lmms_eval_0_7_4", None, None, 3),
        ("cv-bench", "test", None, None, 3),
        ("mmmu", "validation", None, None, 3),
        ("track-b", "next_state", None, None, 25),
    ],
)
def test_plan_and_assignment(name, protocol, episodes, manifest, count, monkeypatch):
    monkeypatch.setenv("WM_BENCHMARK_VQA_SHARD_SIZE", "3")
    monkeypatch.delenv("WM_BENCHMARK_TRACK_B_SHARD_SIZE", raising=False)
    n = registry.protocol(name, protocol).count if name == "track-b" else 7
    plan = plan_for(name, protocol, episodes=episodes, manifest=manifest, n=n)
    units = dp.expand_units(plan)
    assert len(units) == count and sum(u.expected for u in units) == plan.expected
    assert [u.ordinal for u in units] == list(range(count))
    assert len({u.unit_id for u in units}) == count
    if manifest:
        assert all(u.selection == plan.selection and u.indices == (u.ordinal,) for u in units)
    elif name == "robotwin" and protocol == "official":
        assert all(u.expected == 4 and u.selection == (plan.selection[u.ordinal],) for u in units)
    elif name == "track-b":
        assert all(u.expected == 16 for u in units)
        assert tuple(key for u in units for key in u.selection) == plan.selection
    elif plan.kind == "vqa":
        assert [u.expected for u in units] == [3, 3, 1]
        assert [i for u in units for i in u.indices] == list(range(7))
    elif episodes and episodes > 1:
        assert [(u.selection[0], u.episodes[0]) for u in units] == [
            (task, ep) for task in plan.selection for ep in range(episodes)
        ]
    else:
        assert [u.selection[0] for u in units] == list(plan.selection)
    assigned = dp.assign_nodes(units, 3)
    assert dp.assign_nodes(reversed(units), 3) == assigned
    assert sorted(u.ordinal for group in assigned.values() for u in group) == list(range(count))
    loads = [sum(u.weight for u in group) for group in assigned.values()]
    assert max(loads) - min(loads) <= max(u.weight for u in units)


def test_lpt_and_validation():
    units = [WorkUnit(str(i), i, ("task",), weight=w) for i, w in enumerate((1, 4, 1, 2, 2))]
    assert dp.assign_nodes(units, 2) == {0: [units[1], units[0]], 1: [units[3], units[4], units[2]]}
    for invalid in (
        {"nnodes": 2},
        {"nnodes": 0},
        {"node_rank": 1},
        {"workers_per_node": 0},
        {"run_id": "../"},
        {"stagger_seconds": float("nan")},
        {"min_free_gpu_mb": -1},
        {"attempt_id": ".."},
        {"node_timeout": 0},
        {"poll_interval": -1},
        {"run_key": " "},
    ):
        with pytest.raises(BenchmarkError):
            dp.validate_execution(ExecutionOptions(**invalid))
    plan = plan_for()
    assert dp.resolve_run_id(plan, ExecutionOptions()) != dp.resolve_run_id(
        plan, ExecutionOptions()
    )
    assert dp.resolve_run_id(plan, ExecutionOptions(run_id="a" * 32, run_key="abc")) == "a" * 32


@pytest.fixture
def cluster(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_VQA_SHARD_SIZE", "2")
    # Physical nodes have independent /tmp resource locks. Simulate that boundary.
    local = threading.local()
    resource_lock = execution.resource_lock
    locks = []

    def lock(resource):
        locks.append((local.rank, resource))
        return resource_lock(f"{tmp_path.name}-{local.rank}-{resource}")

    monkeypatch.setattr(execution, "resource_lock", lock)
    plan = plan_for()
    monkeypatch.setattr(BenchmarkService, "_ready", lambda *args: (plan, {}))
    calls = []
    adapter = registry.adapter("cv-bench")
    monkeypatch.setattr(adapter, "fingerprint", lambda req: plan.fingerprint)

    def rows(selection, scoring):
        for key in selection:
            i = int(key[1:])
            source = ["COCO", "COCO", "COCO", "ADE20K", "Omni3D", "Omni3D", "Omni3D"][i]
            yield {
                "question_id": key,
                "group": "3D" if i >= 4 else "2D",
                "source": source,
                "answer": "A" if i in (0, 4, 5, 6) else "B",
                "choices": ["yes", "no"],
            }

    monkeypatch.setattr(adapter, "rows_for", rows)
    monkeypatch.setattr(vqa_common, "prompt", lambda row: row["question_id"])

    def complete(model, prompt, budget, record):
        if record:
            record({"id": prompt})
        return "A"

    monkeypatch.setattr(vqa_common, "complete", complete)

    def launch(req, data, files, monitor, overrides=None):
        unit = WorkUnit(**data["unit"]) if "unit" in data else None
        calls.append((unit, overrides))
        if unit:
            time.sleep(0.003 * (4 - unit.ordinal))
            adapter.run_unit(req, unit.selection, files, unit)
        else:
            adapter.run(req, data["selection"], files)
        rua = files.upstream / "rua"
        rua.mkdir()
        for key in data["selection"]:
            files.raw(key + "-skipped", [1])
            files.raw(key + "-trials", [key])
            for i in range(2):
                results.append(rua / "audit.jsonl", [key, i])

    monkeypatch.setattr(execution, "launch_worker", launch)

    def run(options, rank=0, callback=None):
        local.rank = rank
        if options:
            options = replace(options, node_rank=rank)
        return BenchmarkService().run(plan.request, execution=options, on_submit=callback)

    def together(options, callback=None):
        with ThreadPoolExecutor(max_workers=options.nnodes) as pool:
            jobs = [
                pool.submit(run, options, rank, callback)
                for rank in reversed(range(options.nnodes))
            ]
            return [j.exception() or j.result() for j in jobs]

    options = ExecutionOptions(run_key="cpu", poll_interval=0.01, node_timeout=2)
    key = dp.resolve_run_id(plan, options)
    return SimpleNamespace(
        plan=plan,
        local=local,
        calls=calls,
        locks=locks,
        launch=launch,
        run=run,
        together=together,
        options=options,
        base=results.root() / ".distributed" / key,
        output=results.root() / plan.request.benchmark / key,
    )


@pytest.mark.parametrize("link_error", [None, errno.EXDEV, errno.EPERM, errno.EMLINK, errno.ENOSYS])
def test_archive_links_immutable_files_and_copies_on_link_error(tmp_path, monkeypatch, link_error):
    shard = tmp_path / "shard/upstream"
    (shard / "videos").mkdir(parents=True)
    source = shard / "videos/episode.mp4"
    source.write_bytes(b"recording")
    (shard / "worker.log").write_bytes(b"worker log")
    archive = results.RunFiles(tmp_path / "archive")
    archive.upstream.mkdir(parents=True)
    if link_error is not None:
        def unavailable(path, target):
            raise OSError(link_error, os.strerror(link_error))

        monkeypatch.setattr(os, "link", unavailable)
    archive._merge_upstream(shard, save_logs=True)
    target = archive.upstream / "videos/episode.mp4"
    assert target.samefile(source) is (link_error is None)
    assert target.read_bytes() == b"recording"
    assert not (archive.upstream / "worker.log").samefile(shard / "worker.log")
    with pytest.raises(BenchmarkError, match="分片文件重名"):
        archive._merge_upstream(shard, save_logs=True)
    source.unlink()
    assert target.read_bytes() == b"recording"
    source.symlink_to(target)
    with pytest.raises(BenchmarkError, match="禁止符号链接"):
        archive._merge_upstream(shard, save_logs=True)


def test_invariance_and_canonical_publish(cluster):
    serial = cluster.run(None)
    assert serial["metric"] == "cv_bench_weighted"
    assert serial["score"] == pytest.approx(7 / 12)
    assert serial["breakdown"] == {"cv_bench_2d": 1 / 6, "cv_bench_3d": 1}
    base = results.lookup(serial["run_id"])
    for nodes, workers in ((1, 1), (1, 3), (2, 2), (3, 1)):
        cluster.locks.clear()
        options = replace(cluster.options, nnodes=nodes, workers_per_node=workers, resume=False)
        values = cluster.together(options)
        assert all(isinstance(v, dict) for v in values), values
        assert values == [dict(serial, run_id=cluster.output.name)] * nodes
        assert sorted(cluster.locks) == [(i, "cv-bench") for i in range(nodes)]
        output = results.lookup(values[0]["run_id"])
        assert {p.name for p in output.path.iterdir()} == STANDARD
        assert output.samples == base.samples
        assert [r["id"] for r in output.samples] == list(cluster.plan.selection)
        assert results.read(output.path / "summary.json") == values[0]
        assert BenchmarkService().status(output.path.name)["status"] == "completed"
        assert values[0]["skipped_seeds"] == 7
        for file in base.upstream.rglob("*"):
            if file.is_file():
                assert (
                    output.upstream / file.relative_to(base.upstream)
                ).read_bytes() == file.read_bytes()
        for index in range(7):
            assert results.read(output.upstream / f"response-{index:04d}.json") == {
                "id": f"q{index}"
            }
        attempt = (
            cluster.base / "attempts" / results.read(cluster.base / "execution.json")["attempt_id"]
        )
        assert results.read(attempt / "completion.json")["summary"] == values[0]
        for rank in range(nodes):
            state = results.read(attempt / "nodes" / f"rank_{rank}.json")
            assert state["status"] == "done" and state["completed_units"] == state["total_units"]


def test_partial_resume_and_identity(cluster, monkeypatch):
    def failing(req, data, *args):
        if data["unit"]["ordinal"] == 2:
            raise BenchmarkError("stop", "TEST", 409)
        cluster.launch(req, data, *args)

    monkeypatch.setattr(execution, "launch_worker", failing)
    with pytest.raises(BenchmarkError, match="stop"):
        cluster.run(cluster.options)
    assert len(cluster.calls) == 2
    monkeypatch.setattr(execution, "launch_worker", cluster.launch)
    options = replace(cluster.options, nnodes=2, workers_per_node=2)
    values = cluster.together(options)
    assert values[0] == values[1] and values[0]["completed"] == 7
    assert sorted(u.ordinal for u, _ in cluster.calls) == list(range(4))
    assert cluster.run(cluster.options) == values[0]
    assert len(cluster.calls) == 4
    shard = cluster.base / "shards" / "unit_000000"
    (shard / "samples.jsonl").write_text("bad")
    assert cluster.run(cluster.options) == values[0] and len(cluster.calls) == 5
    (shard / "upstream" / "response-0000.json").unlink()
    assert cluster.run(cluster.options) == values[0] and len(cluster.calls) == 6
    first = replace(cluster.options, checkpoint_identity="ckpt2")
    second = replace(first, serving_signature="new")
    for i, config in enumerate((first, second, replace(second, resume=False)), 1):
        assert cluster.run(config)["fingerprint"] == "frozen"
        assert len(cluster.calls) == 6 + i * 4
    plan = cluster.plan
    assert dp.execution_digest(plan, options) == dp.execution_digest(
        replace(plan, request=replace(plan.request, timeout=100)), cluster.options
    )


@pytest.mark.parametrize("cause", ["peer", "cancel", "canonical_cancel", "missing", "stale"])
def test_fail_fast(cluster, monkeypatch, cause):
    options = replace(cluster.options, nnodes=2, node_timeout=0.4)

    def launch(req, data, *args):
        if data["unit"]["ordinal"] == 1 and cause == "peer":
            raise BenchmarkError("peer failure", "PEER", 422, reason="test")
        cluster.launch(req, data, *args)

    def submit(key):
        if cause.endswith("cancel"):
            path = cluster.output if cause == "canonical_cancel" else cluster.base
            (path / "cancel").touch()
        if cause == "stale":
            attempt = results.read(cluster.base / "execution.json")["attempt_id"]
            directory = cluster.base / "attempts" / attempt / "nodes"
            results.atomic(directory / "rank_1.json", {"status": "running", "updated_at": 0})

    monkeypatch.setattr(execution, "launch_worker", launch)
    if cause in ("missing", "stale"):
        with pytest.raises(BenchmarkError) as exc:
            cluster.run(options, callback=submit)
        assert exc.value.code == "NODE_TIMEOUT"
    else:
        values = cluster.together(options, submit)
        assert all(isinstance(v, BenchmarkError) for v in values), values
        assert values[0].response() == values[1].response()
        if cause == "peer":
            assert values[0].details == {"reason": "test"} and values[0].status == 422
        else:
            assert all(v.code == "CANCELLED" for v in values)
    assert not (cluster.output / "summary.json").exists()
    attempt = results.read(cluster.base / "execution.json")["attempt_id"]
    assert results.read(cluster.base / "attempts" / attempt / "completion.json")["exit_code"] == 1


def test_slot_pinning_and_memory(cluster, monkeypatch):
    options = replace(
        cluster.options,
        workers_per_node=2,
        gpus=("4", "7"),
        endpoints=("a", "b"),
        gpu_endpoints={"4": "override"},
        min_free_gpu_mb=8,
    )
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kw: "20")
    cluster.run(options)
    assert {
        (env["CUDA_VISIBLE_DEVICES"], env["WM_BENCHMARK_BASE_URL"]) for _, env in cluster.calls
    } == {("4", "override"), ("7", "b")}
    with pytest.raises(BenchmarkError, match="GPU"):
        cluster.run(replace(options, resume=False, min_free_gpu_mb=30))


def test_real_isolated_cpu_workers(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_ERQA_DIR", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_VQA_SHARD_SIZE", "2")
    rows = [
        {
            "question_id": f"id{i}",
            "question": "?",
            "question_type": "test",
            "images": [],
            "visual_indices": [],
            "answer": "A" if i else "B",
        }
        for i in range(5)
    ]
    pq.write_table(pa.Table.from_pylist(rows), erqa.dataset())
    service = BenchmarkService()
    req = {"benchmark": "erqa", "all": True, "model": "mock"}
    baseline = service.run(req)
    summary = service.run(req, execution=ExecutionOptions(workers_per_node=2, poll_interval=0.02))
    assert summary == dict(baseline, run_id=summary["run_id"])
    assert summary["score"] == 0.8
    assert (
        service.result(summary["run_id"])["samples"]
        == service.result(baseline["run_id"])["samples"]
    )

    # Two actual supervisors, separate node-local lock directories, one shared output.
    processes = []
    for rank in (1, 0):
        local = tmp_path / f"node-{rank}"
        local.mkdir()
        args = [
            sys.executable,
            "-m",
            "wmllm.eval",
            "benchmark",
            "run",
            "erqa",
            "--all",
            "--model",
            "mock",
            "--nnodes",
            "2",
            "--node-rank",
            str(rank),
            "--run-key",
            "cpu-ranks",
            "--node-timeout",
            "10",
            "--poll-interval",
            "0.05",
            "--json",
        ]
        processes.append(
            subprocess.Popen(
                args,
                cwd=ROOT,
                env=dict(os.environ, TMPDIR=str(local)),
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        )
    try:
        values = []
        for proc in processes:
            stdout, stderr = proc.communicate(timeout=25)
            assert proc.returncode == 0, stderr
            values.append(json.loads(stdout))
        assert values[0] == values[1] == dict(baseline, run_id=values[0]["run_id"])
        assert (
            service.result(values[0]["run_id"])["samples"]
            == service.result(baseline["run_id"])["samples"]
        )
    finally:
        for proc in processes:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)


def test_manifest_validation_and_episode_start(tmp_path, monkeypatch):
    plan = plan_for("libero", "libero_plus", manifest="sampled56")
    req = replace(plan.request, budget_profile="openvla-oft")
    unit = dp.expand_units(plan)[3]
    sink = results.RunFiles(tmp_path)
    sink.start(req, plan, {})
    monkeypatch.setattr(libero, "catalog", lambda protocol: {})
    monkeypatch.setattr(libero, "manifest_selection", lambda *args: plan.selection)
    monkeypatch.setattr(libero, "fingerprint", lambda req: "frozen")
    monkeypatch.setattr(libero, "rollout", lambda req, task, ep, sink: {"id": f"{task}:{ep}"})
    libero.run_unit(req, unit.selection, sink, unit)
    assert sink.samples == [{"id": "q3:0", "manifest": "sampled56"}]
    with pytest.raises(BenchmarkError):
        libero.run_unit(req, unit.selection[::-1], sink, unit)
    rows = [
        {"task": "a", "round": "s1", "seed": 45, "episode": 2},
        {"task": "b", "round": "s1", "seed": 8, "episode": 3},
    ]
    req = RunRequest("robotwin", "nanoastra", config="paused", manifest="sampled50")
    selection = nanoastra.selection_ids(rows)
    monkeypatch.setattr(nanoastra, "manifest_rows", lambda key, files: rows)
    unit = WorkUnit("one", 1, selection, (1,))
    assert list(nanoastra.batches(req, selection, {}, tmp_path, unit)) == [
        ("b", tmp_path / "sampled50/s1/b", [8], rows[1])
    ]
    with pytest.raises(BenchmarkError):
        list(nanoastra.batches(req, selection[::-1], {}, tmp_path, unit))
    req = replace(req, manifest=None, episodes=4, model="test")
    monkeypatch.setattr(nanoastra, "seed_files", lambda: {"a": None})
    monkeypatch.setattr(nanoastra, "seeds", lambda path: [10, 11, 12, 13])
    monkeypatch.setattr(nanoastra, "seed_fingerprint", lambda files: "fixed")

    def calibrated(cmd, **kwargs):
        assert cmd[cmd.index("--episodes") + 1] == "1"
        assert cmd[cmd.index("--start_episode") + 1] == "2"
        output = Path(cmd[cmd.index("--output") + 1]) / "episode_002"
        output.mkdir(parents=True)
        results.atomic(
            output / "result.json",
            {"task": "a", "mode": "paused", "seed": 12, "episode": 2, "success": True},
        )
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(nanoastra.subprocess, "run", calibrated)
    nanoastra.run_unit(req, ("a",), sink, WorkUnit("one", 2, ("a",), (2,), (2,)))
    assert sink.samples[-1]["id"] == "a-12"


def test_nanoastra_failure_exposes_soname_only(tmp_path):
    from wmllm.eval.benchmarks.adapters import nanoastra

    log = tmp_path / "worker.log"
    assert "worker.log" in nanoastra._failure_hint(log)
    log.write_text("private endpoint\nImportError: libX11.so.6: cannot open shared object file\n")
    assert nanoastra._failure_hint(log) == "缺少动态库 libX11.so.6"
    log.write_text("OSError: /private/dir/libX11.so: cannot open shared object file")
    assert "private" not in nanoastra._failure_hint(log)
    log.write_text(
        "FileNotFoundError: [Errno 2] No such file or directory: '/private/collision_aloha_left.yml'\n"
        "FileNotFoundError: [Errno 2] No such file or directory: '/private/results.json'\n"
    )
    assert nanoastra._failure_hint(log) == "缺少 RoboTwin 资源 collision_aloha_left.yml"


def test_suite_cli_and_ordered_execution(tmp_path, monkeypatch, capsys):
    groups = BenchmarkService().collections()["collections"]
    assert [g["id"] for g in groups] == ["open-lite", "open-full", "own-suite"]
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setenv("WM_VQA_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("NANOASTRA_ROOT", str(tmp_path))
    monkeypatch.setenv("WM_LIBERO_PLUS_DIR", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_ERQA_DIR", str(tmp_path))
    monkeypatch.setenv("WM_TRACK_B_BUNDLE", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_MODELS", "first,second")
    assert cli.main(["suite", "lite", "--dry-run", "--json", "--run-key", "trial"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert [i["request"] for i in dry["items"]] == [
        dict(r, model="first") for r in collection_requests("lite")
    ]
    with pytest.raises(BenchmarkError) as unavailable:
        BenchmarkService().suite("lite")
    assert (
        unavailable.value.details["item"] == 0
        and unavailable.value.details["request"]["manifest"] == "full500"
    )
    assert all(i["status"] == "unavailable" and i["failure"]["error"] for i in dry["items"])
    assert not list(tmp_path.iterdir())
    calls = []

    def run(self, request, *, dry_run, execution):
        assert not dry_run
        calls.append((request, execution))
        return {"status": "completed", "score": 0.5}

    monkeypatch.setattr(BenchmarkService, "run", run)
    args = [
        "suite",
        "lite",
        "--model",
        "example",
        "--purpose",
        "experiment",
        "--timeout",
        "50",
        "--nnodes",
        "3",
        "--node-rank",
        "2",
        "--workers-per-node",
        "4",
        "--run-key",
        "trial",
        "--gpus",
        "0,1",
        "--endpoints",
        "a,b",
        "--no-resume",
        "--stagger-seconds",
        "1.5",
        "--min-free-gpu-mb",
        "512",
        "--checkpoint-identity",
        "model-v1",
        "--serving-signature",
        "tp2",
    ]
    assert cli.main(args) == 0
    value = json.loads(capsys.readouterr().out)
    assert value["status"] == "completed" and len(calls) == 15
    assert [r.get("config") for r, _ in calls[-3:]] == ["offline1", "offline3", "closed_loop"]
    for i, (req, options) in enumerate(calls):
        assert req == dict(
            collection_requests("lite")[i], model="example", purpose="experiment", timeout=50
        )
        assert options.run_key.startswith(f"trial/{i}-")
        assert options == ExecutionOptions(
            nnodes=3,
            node_rank=2,
            workers_per_node=4,
            run_key=dry["items"][i]["run_key"],
            resume=False,
            gpus=("0", "1"),
            endpoints=("a", "b"),
            stagger_seconds=1.5,
            min_free_gpu_mb=512,
            checkpoint_identity="model-v1",
            serving_signature="tp2",
        )


def test_peer_digest_rejected(cluster):
    options = replace(cluster.options, nnodes=2)
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = [
            pool.submit(cluster.run, replace(options, serving_signature=str(rank)), rank)
            for rank in range(2)
        ]
        assert [j.exception().code for j in jobs] == ["PLAN_CHANGED", "PLAN_CHANGED"]
    assert not (cluster.output / "summary.json").exists()


def test_duplicate_ids_and_reducer_errors(cluster, monkeypatch):
    def duplicate(req, data, files, *args):
        for _ in data["selection"]:
            files.sample({"id": "repeated", "correct": True})

    monkeypatch.setattr(execution, "launch_worker", duplicate)
    with pytest.raises(BenchmarkError) as exc:
        cluster.run(cluster.options)
    assert exc.value.code == "INCOMPLETE"
    assert not list((cluster.base / "shards").iterdir())
    monkeypatch.setattr(execution, "launch_worker", cluster.launch)

    def reduce_shards(plan, paths, files):
        assert [results.read(p / "done.json")["ordinal"] for p in paths] == [0, 1, 2, 3]
        assert len(files.samples) == plan.expected
        raise BenchmarkError("reduce failed", "BAD_EVIDENCE", 422, path="x")

    monkeypatch.setattr(registry.adapter("cv-bench"), "reduce_shards", reduce_shards, raising=False)
    errors = cluster.together(replace(cluster.options, nnodes=3))
    assert all(
        e.code == "BAD_EVIDENCE" and e.status == 422 and e.details == {"path": "x"} for e in errors
    )
    assert not (cluster.output / "summary.json").exists()


def test_loopback_replica(tmp_path, monkeypatch):
    monkeypatch.setenv("WORLD_SIZE", "32")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("CODE_DIR", str(ROOT))

    def launch(args, **kwargs):
        assert args[:3] == [sys.executable, "-m", "wmllm.serving"]
        assert "--LISTEN_HOST=127.0.0.1" in args
        Path(args[-1].split("=", 1)[1]).write_text("http://127.0.0.1:42/v1\nmodel\n")
        return SimpleNamespace(poll=lambda: 0, wait=lambda: 0)

    monkeypatch.setattr(serving.subprocess, "Popen", launch)
    with serving.node_replica("model", tmp_path, "0", loopback=True) as endpoint:
        assert endpoint == ("http://127.0.0.1:42/v1", "model")


def launch_script(*args, **kwargs):
    env = {"PATH": os.environ["PATH"], "HOME": os.environ["HOME"], **kwargs}
    return subprocess.run(
        ["bash", str(LAUNCH), *args],
        env=env,
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )


@pytest.mark.parametrize("policy", ["reference", "empty"])
@pytest.mark.parametrize("joined", [False, True])
def test_launcher_non_model_policy(policy, joined):
    flags = [f"--policy={policy}"] if joined else ["--policy", policy]
    proc = launch_script("--dry-run", "--", "run", "inspatio", *flags, "--all")
    assert proc.returncode == 0, proc.stderr
    assert "--model" not in proc.stdout and "SERVE_MODE=none" in proc.stdout


@pytest.mark.parametrize("protocol,mode", [("vqa3", "single"), ("t1", "tp_pool")])
@pytest.mark.parametrize("joined", [False, True])
def test_launcher_forwarded_model_protocol(protocol, mode, joined):
    flags = ["--model", "explicit", "--protocol", protocol]
    if joined:
        flags = ["--model=explicit", f"--protocol={protocol}"]
    proc = launch_script("--dry-run", "--MODEL_DIR=/demo", "--", "run", "roboquiz", *flags)
    assert proc.returncode == 0, proc.stderr
    assert f"SERVE_MODE={mode}" in proc.stdout and proc.stdout.count("--model") == 1
    if mode == "tp_pool":
        assert proc.stdout.strip().endswith("--serving-signature sglang/1//")
    else:
        assert "sglang/1//--data-parallel-size 1" in proc.stdout


@pytest.mark.parametrize("benchmark,protocol", [("erqa", "official"), ("cv-bench", "test")])
def test_raw_response_ordinal_by_question(monkeypatch, tmp_path, benchmark, protocol):
    adapter = registry.adapter(benchmark)
    module = erqa if benchmark == "erqa" else vqa_common
    unit = WorkUnit("reverse", 2, ("a", "b"), (41, 42), expected=2)
    sink = results.RunFiles(tmp_path)
    sink.upstream.mkdir()
    results.atomic(tmp_path / "environment.json", {})

    def rows(selection, scoring):
        for key in reversed(selection):
            yield {
                "question_id": key,
                "answer": "A",
                "choices": ["yes", "no"],
                "group": "2D",
                "question_type": "test",
            }

    def complete(model, prompt, budget, record):
        if record:
            record({"id": prompt})
        return "A"

    monkeypatch.setattr(adapter, "fingerprint", lambda req: "test")
    monkeypatch.setattr(adapter, "rows_for", rows)
    monkeypatch.setattr(module, "prompt", lambda row, *args: row["question_id"])
    monkeypatch.setattr(module, "complete", complete)
    adapter.run_unit(RunRequest(benchmark, protocol), unit.selection, sink, unit)
    for key, idx in zip(unit.selection, unit.indices, strict=True):
        assert results.read(sink.upstream / f"response-{idx:04d}.json") == {"id": key}


def test_platform_and_pool(tmp_path):
    platform = {
        "run_shell_script": "scripts/eval/run_eval.sh",
        "work_dir": str(ROOT),
        "MA_NUM_HOSTS": "6",
        "MA_NUM_GPUS": "8",
        "VC_TASK_INDEX": "3",
        "VC_WORKER_HOSTS": "node0, node1,node2,node3,node4,node5",
        "VC_MASTER_PORT": "2345",
    }
    proc = launch_script(
        "--dry-run",
        "--MODEL_DIR=/demo",
        "--RUN_KEY=test",
        "--TP=2",
        "--COLLECTION=lite",
        "--MEM_FRACTION=0.64",
        "--SERVER_ARG=--disable-cuda-graph=true",
        "--STAGGER_SECONDS=3",
        "--MIN_FREE_GPU_MB=1024",
        "--",
        "--purpose",
        "experiment",
        **platform,
    )
    assert proc.returncode == 0, proc.stderr
    output = proc.stdout
    assert "WM_PLATFORM_LAUNCH=1 NPROC_PER_NODE=8 NNODES=6 NODE_RANK=3 master=node0:2345" in output
    assert "SERVE_MODE=tp_pool WORKERS_PER_NODE=8" in output
    assert output.count("-m wmllm.serving") == 4
    assert "--SUITE=" not in output and "--OUT_DIR=" not in output
    assert output.count("--LISTEN_HOST=127.0.0.1") == output.count("--READY_FILE=") == 4
    for pair in ("0,1", "2,3", "4,5", "6,7"):
        assert f"--GPU={pair} --TP=2" in output
    assert "benchmark suite lite --purpose experiment" in output
    assert "--run-key test" in output and "--min-free-gpu-mb 1024" in output
    assert (
        output.count("--MEM_FRACTION=0.64") == 4
        and "--SERVER_ARG=--disable-cuda-graph=true" in output
    )
    # Capture the real environment seen by the startup interpreter.
    venv = tmp_path / "env"
    (venv / "bin").mkdir(parents=True)
    py = venv / "bin/python"
    py.write_text(f'#!/bin/bash\nenv > "{tmp_path}/env.txt"\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    proc = launch_script(
        "--startup-check",
        "--WM_VENV",
        str(venv),
        "--RUNTIME_DIR=/runtime",
        "--DATA_DIR=/data",
        "--MODELS_DIR=/models",
        "--CODE_DIR",
        str(ROOT),
        NCCL_DEBUG="polluted",
        NCCL_IB_HCA="polluted",
        GLOO_SOCKET_IFNAME="polluted",
        **platform,
    )
    assert proc.returncode == 0 and "startup-check OK" in proc.stdout, proc.stderr
    captured = (tmp_path / "env.txt").read_text()
    assert "polluted" not in captured
    assert all(
        s in captured
        for s in (
            "WM_PLATFORM_LAUNCH=1",
            "WM_RUNTIME=/runtime",
            "DATA_DIR=/data",
            "MODELS_DIR=/models",
        )
    )


@pytest.mark.parametrize("backend", ["sglang", "vllm"])
def test_single_and_explicit_topology(backend):
    proc = launch_script(
        "--dry-run",
        "--MODEL_DIR=/demo",
        "--TP=2",
        "--SERVE_MODE=single",
        f"--BACKEND={backend}",
        "--WORKERS_PER_NODE=3",
        "--RUN_ID=" + "f" * 32,
        "--",
        "run",
        "erqa",
        "--all",
        NNODES="2",
        NODE_RANK="1",
        NPROC_PER_NODE="8",
        MASTER_ADDR="explicit",
        MASTER_PORT="1234",
        MA_NUM_HOSTS="6",
        MA_NUM_GPUS="4",
        VC_TASK_INDEX="3",
        VC_WORKER_HOSTS="a,b",
        VC_MASTER_PORT="4321",
    )
    assert proc.returncode == 0, proc.stderr
    assert "NPROC_PER_NODE=8 NNODES=2 NODE_RANK=1 master=explicit:1234" in proc.stdout
    assert "WM_VQA_CONCURRENCY=8" in proc.stdout and "--workers-per-node 3" in proc.stdout
    assert "--SERVER_ARG=--data-parallel-size --SERVER_ARG=4" in proc.stdout
    assert proc.stdout.count("--READY_FILE=") == 1 and "--run-id " + "f" * 32 in proc.stdout


def test_external_endpoint_and_no_serve():
    for arg in ("--BASE_URL=http://example/v1", "--SERVE_MODE=none"):
        proc = launch_script(
            "--dry-run",
            "--MODEL_DIR=/demo",
            "--MODEL=custom",
            "--GPU=3,5",
            arg,
            "--",
            "suite",
            "track-b",
        )
        assert proc.returncode == 0, proc.stderr
        assert "--READY_FILE" not in proc.stdout and "WM_BENCHMARK_MODELS=custom" in proc.stdout
        assert "--gpus 3,5" in proc.stdout and "--model custom" in proc.stdout
        if "BASE_URL" in arg:
            assert "--endpoints http://example/v1" in proc.stdout


@pytest.mark.parametrize(
    "env",
    [
        {"NNODES": "0"},
        {"NODE_RANK": "2"},
        {"NPROC_PER_NODE": "-2"},
        {"MASTER_PORT": "65536"},
        {"NNODES": "2", "VC_WORKER_HOSTS": "a,,b"},
        {"NNODES": "2", "VC_WORKER_HOSTS": "a"},
        {"NNODES": "2"},
        {"WORKERS_PER_NODE": "0"},
        {"GPU": "0,0"},
    ],
)
def test_bad_topology(env):
    proc = launch_script("--dry-run", "--COLLECTION=lite", **env)
    assert proc.returncode != 0 and "[benchmark]" in proc.stderr


def test_pool_lifecycle_with_server_doubles(tmp_path):
    # The doubles exchange real ready files and signals but open no sockets.
    package = tmp_path / "wmllm"
    package.mkdir()
    (package / "__init__.py").touch()
    (package / "serving.py").write_text(r"""
import os, signal, sys
from pathlib import Path
args = dict(token.split("=", 1) for token in sys.argv[1:])
ready = Path(args["--READY_FILE"])
gpu = args["--GPU"]
def stop(*_):
    Path("stopped-" + gpu).touch()
    sys.exit()
signal.signal(signal.SIGTERM, stop)
Path("started-" + gpu).write_text(str(os.getpid()))
tmp = ready.with_suffix(".tmp")
tmp.write_text(f"http://127.0.0.1:{args['--PORT']}/v1\nmodel\n")
tmp.replace(ready)
signal.pause()
""")
    py = tmp_path / "bin/python"
    py.parent.mkdir()
    py.write_text(f"""#!/bin/bash
if [[ $1 == -c && $2 == 'import socket,'* ]]; then
    printf '30200\\n30201\\n'
else
    exec "{sys.executable}" "$@"
fi
""")
    py.chmod(0o755)
    (package / "eval.py").write_text("""
import json, os, sys
from pathlib import Path
for gpu in ("0,1", "2,3"):
    os.kill(int(Path("started-" + gpu).read_text()), 0)
    assert not Path("stopped-" + gpu).exists()
assert sys.argv[1:4] == ["benchmark", "suite", "lite"]
urls = sys.argv[sys.argv.index("--endpoints") + 1].split(",")
assert urls == ["http://127.0.0.1:30200/v1", "http://127.0.0.1:30201/v1"]
assert os.environ["WM_BENCHMARK_BASE_URL"] == urls[0]
assert json.loads(sys.argv[sys.argv.index("--gpu-endpoints") + 1]) == {str(i): urls[i//2] for i in range(4)}
sys.exit(17)
""")
    proc = launch_script(
        f"--CODE_DIR={tmp_path}",
        f"--WM_VENV={tmp_path}",
        "--MODEL_DIR=/model",
        "--SERVE_MODE=tp_pool",
        "--TP=2",
        "--COLLECTION=lite",
        NPROC_PER_NODE="4",
        TMPDIR=str(tmp_path),
    )
    assert proc.returncode == 17, (proc.stdout, proc.stderr)
    assert (tmp_path / "stopped-0,1").is_file() and (tmp_path / "stopped-2,3").is_file()
    assert not list(tmp_path.glob("wm-benchmark.*"))


def test_launcher_auto_selects_prepared_uv_venv(tmp_path):
    venv = tmp_path / "runtime/envs/vqa-eval-py312"
    (venv / "bin").mkdir(parents=True)
    marker = tmp_path / "used.txt"
    py = venv / "bin/python"
    py.write_text(f'#!/bin/bash\necho "$WM_BENCHMARK_PYTHON" > "{marker}"\nexec "{sys.executable}" "$@"\n')
    py.chmod(0o755)
    proc = launch_script(
        "--startup-check",
        f"--RUNTIME_DIR={tmp_path / 'runtime'}",
        f"--CODE_DIR={ROOT}",
        WM_BENCHMARK_PYTHON="",
        WM_VENV="",
    )
    assert proc.returncode == 0 and "startup-check OK" in proc.stdout, proc.stderr
    assert marker.read_text().strip() == str(py)


def test_thinking_settings_have_distinct_shard_digests(monkeypatch):
    values = []
    for setting in ("", "true", "false"):
        monkeypatch.setenv("WM_BENCHMARK_ENABLE_THINKING", setting)
        values.append(dp.execution_digest(plan_for(), ExecutionOptions()))
    assert len(set(values)) == 3


@pytest.mark.parametrize(
    "benchmark,protocol,recordable",
    [
        ("cv-bench", "test", False),
        ("erqa", "official", False),
        ("mmmu", "validation", False),
        ("robotwin", "official", False),
        ("robotwin", "nanoastra", True),
        ("libero", "libero_plus", True),
        ("inspatio", "public-mujoco", True),
    ],
)
def test_recording_identity(benchmark, protocol, recordable):
    plan = plan_for(benchmark, protocol)
    options = ExecutionOptions(run_key="one")
    for key, value in plan.request.recording.items():
        other = replace(plan, request=replace(plan.request, **{key: not value}))
        assert dp.resolve_run_id(plan, options) == dp.resolve_run_id(other, options)
        changed = dp.execution_digest(plan, options) != dp.execution_digest(other, options)
        assert changed == (recordable and key != "save_logs")


@pytest.mark.parametrize("key", ["save_logs", "save_videos", "save_trajectories"])
def test_recording_consensus(cluster, key):
    def run(rank):
        options = replace(cluster.options, nnodes=2, node_rank=rank)
        request = {"benchmark": "cv-bench", "protocol": "test", key: bool(rank)}
        return BenchmarkService().run_recipe([(request, "fail")], execution=options)

    with ThreadPoolExecutor(2) as pool:
        jobs = [pool.submit(run, rank) for rank in (0, 1)]
        assert all(job.exception().code == "PLAN_CHANGED" for job in jobs)
    assert not cluster.calls
    assert results.read(recipe_summary.recipe_dir("cpu") / "summary.json")["status"] == "failed"


def test_cached_logs_filtered_on_resume(cluster, monkeypatch):
    def launch(req, data, files, *args):
        (files.upstream / "worker.log").write_text("original")
        cluster.launch(req, data, files, *args)

    monkeypatch.setattr(execution, "launch_worker", launch)
    first = cluster.run(cluster.options)
    plan = replace(cluster.plan, request=replace(cluster.plan.request, save_logs=False))
    monkeypatch.setattr(BenchmarkService, "_ready", lambda *args: (plan, {}))
    assert cluster.run(cluster.options) == first
    assert len(cluster.calls) == 4
    output = cluster.output / "upstream"
    assert not list(output.glob("response-*.json")) and not (output / "worker.log").exists()
    assert (output / "rua/audit.jsonl").stat().st_size


@pytest.mark.parametrize("cause", ["exception", "bad_samples", "missing_trajectory", "empty_video"])
def test_failed_shard_log_survives_validation(tmp_path, monkeypatch, cause):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    options = ExecutionOptions(run_key="failure", poll_interval=0.01)
    plan = plan_for("libero", "libero_goal", n=1)
    plan = replace(
        plan, request=replace(plan.request, save_logs=False, save_videos=cause == "empty_video")
    )
    monkeypatch.setattr(BenchmarkService, "_ready", lambda *args: (plan, {}))

    def launch(req, data, files, *args):
        (files.upstream / "worker.log").write_text("must survive")
        if cause == "exception":
            raise BenchmarkError("crash")
        files.sample({"id": "a"})
        if cause == "bad_samples":
            files.sample({"id": "a"})
        if cause == "empty_video":
            (files.upstream / "trajectories").mkdir()
            (files.upstream / "videos").mkdir()
            name = recording.safe_name("a")
            (files.upstream / f"trajectories/{name}.jsonl").write_text("{}\n")
            (files.upstream / f"videos/{name}.mp4").touch()

    monkeypatch.setattr(execution, "launch_worker", launch)
    with pytest.raises(BenchmarkError):
        BenchmarkService().run(plan.request, execution=options)
    base = results.root() / ".distributed" / dp.resolve_run_id(plan, options)
    (log,) = base.glob("attempts/*/errors/unit_000000/worker.log")
    assert log.read_text() == "must survive"
    assert not list(base.glob("shards/*/done.json"))


def test_safe_recipe_directories(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    keys = ["../a/b", "a:b", "A-B", "a-b", "CON", "a|b", ".", "中文", "x" * 300, "x" * 301]
    names = [recipe_summary.recipe_dir(k) for k in keys]
    assert len({p.name.casefold() for p in names}) == len(keys)
    assert all(p.parent == tmp_path / "benchmarks/recipes" and len(p.name) < 128 for p in names)
    assert names == [recipe_summary.recipe_dir(k) for k in keys]


@pytest.mark.parametrize("terminal", [False, True])
def test_recipe_progress_logs_only_on_change_and_keeps_json_stdout(cluster, capsys, monkeypatch, terminal):
    from wmllm.eval.benchmarks.types import wire

    now = [0]
    monkeypatch.setattr(recipe_summary, "time", type("Clock", (), {"monotonic": lambda: now[0]}))
    monkeypatch.setattr(sys.stderr, "isatty", lambda: terminal)
    options = cluster.options
    requests = [(wire(cluster.plan.request), "fail")]
    with recipe_summary.publication(requests, replace(options, node_rank=1), False) as follower:
        assert follower is None
    with pytest.raises(BenchmarkError), recipe_summary.publication(requests, options, False) as report:
        report.start(0, 10, "test")
        now[0] = 59.9
        report.progress(0)
        report.progress(2)
        report.progress(2)
        report.progress(1)
        now[0] = 60
        report.progress(5)
        now[0] = 240
        report.progress(5)
        raise BenchmarkError("missing library", "WORKER_EXIT")
    out, err = capsys.readouterr()
    assert not out
    if terminal:
        assert err.count("\n") == 1 and err.endswith("\n")
        assert err.startswith("\r\033[K")
        lines = err.rstrip("\n").split("\r\033[K")[1:]
    else:
        assert "\r" not in err and "\033" not in err
        lines = err.splitlines()
    assert len(lines) == 4
    assert "0/10" in lines[0] and "ETA" not in lines[0] and "2/10" in lines[1]
    assert "5/10" in lines[2] and "5.0 samples/min" in lines[2] and "ETA 1.0 min" in lines[2]
    assert "failed" in lines[3] and "5/10" in lines[3] and "WORKER_EXIT" in lines[3]


@pytest.mark.parametrize("code,status", [("TEST", "failed"), ("CANCELLED", "cancelled")])
def test_recipe_sample_progress_and_partial_results(cluster, monkeypatch, code, status):
    from wmllm.eval.benchmarks.types import wire

    cluster.local.rank = 0
    folder = recipe_summary.recipe_dir(cluster.options.run_key)
    published = []
    publish = recipe_summary.RecipeSummary.publish

    def capture(report):
        publish(report)
        snapshot = results.read(folder / "summary.json")
        assert (folder / "summary.md").read_text() == recipe_summary.markdown(snapshot)
        published.append(snapshot)
        if snapshot["items"][0]["status"] == "running" and snapshot["items"][0]["completed"] == 0:
            report.last_write -= 3  # allow one progress update without sleeping

    monkeypatch.setattr(recipe_summary.RecipeSummary, "publish", capture)
    plan = cluster.plan
    service = BenchmarkService()
    second = plan_for("erqa", "official")
    service._ready = lambda req, action: (plan if req["benchmark"] == "cv-bench" else second, {})

    def launch(req, data, files, *args):
        if req.benchmark == "erqa":
            raise BenchmarkError("failure | reason\nnext line", code)
        cluster.launch(req, data, files, *args)

    monkeypatch.setattr(execution, "launch_worker", launch)
    requests = [(wire(p.request), "fail") for p in (plan, second, plan)]
    options = replace(cluster.options, poll_interval=0.002)
    with pytest.raises(BenchmarkError, match="failure"):
        service.run_recipe(requests, execution=options)
    assert [row["status"] for row in published[0]["items"]] == ["pending"] * 3
    running = [
        s["items"][0]["completed"] for s in published if s["items"][0]["status"] == "running"
    ]
    assert running[0] == 0 and len(running) == 2 and running[1] in (2, 4, 6, 7)
    final = published[-1]
    assert final["status"] == status
    a, b, c = final["items"]
    assert [a["status"], b["status"], c["status"]] == ["completed", status, "pending"]
    assert a["completed"] == a["expected"] == 7
    assert a["summary"] == results.read(folder / a["artifacts"] / "summary.json")
    md = (folder / "summary.md").read_text()
    assert "58.33%" in md and "2D 16.67%" in md and "3D 100.00%" in md
    assert "failure &#124; reason next line" in md and status.title() in md


@pytest.mark.parametrize("code", ["MODEL_UNAVAILABLE", "CANCELLED"])
def test_recipe_continues_after_item_failures_and_publishes_first_error(cluster, code):
    from wmllm.eval.benchmarks.types import wire

    service = BenchmarkService()
    errors = [BenchmarkError("first failure", code), BenchmarkError("later", "WORKER_EXIT")]
    calls = []

    def run(request, *, on_progress, **kwargs):
        calls.append(request)
        on_progress(1)
        if len(calls) <= 2:
            raise errors[len(calls) - 1]
        return {"status": "completed", "score": 0.75, "metric": "accuracy", "completed": 7}

    service.run = run
    items = [(wire(cluster.plan.request), "fail") for _ in range(3)]
    with pytest.raises(BenchmarkError) as failed:
        service.run_recipe(items, execution=cluster.options, continue_on_error=True)
    assert len(calls) == 3 and failed.value is errors[0] and failed.value.details["item"] == 0
    folder = recipe_summary.recipe_dir(cluster.options.run_key)
    snapshot = results.read(folder / "summary.json")
    assert snapshot["status"] == "failed" and snapshot["failure"] == {"code": code, "error": "first failure"}
    first, second, last = snapshot["items"]
    assert [r["status"] for r in snapshot["items"]] == ["failed", "failed", "completed"]
    assert first["completed"] == 1 and second["failure"]["code"] == "WORKER_EXIT"
    assert last["summary"]["score"] == 0.75 and last["completed"] == last["expected"] == 7
    markdown = (folder / "summary.md").read_text()
    assert markdown == recipe_summary.markdown(snapshot)
    assert "first failure" in markdown and "75.00%" in markdown


def test_summary_units_highlights_and_rank_lock(tmp_path, monkeypatch):
    from wmllm.eval.benchmarks.types import wire

    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("WM_BENCHMARK_ENABLE_THINKING", "true")
    monkeypatch.setenv("BACKEND", "sglang")
    monkeypatch.setenv("SERVE_MODE", "tp_pool")
    monkeypatch.setenv("TP", "4")
    monkeypatch.setenv("MEM_FRACTION", "0.6")
    requests = [
        (wire(RunRequest(bench, proto, model="test")), "fail")
        for bench, proto in (("robotwin", "nanoastra"), ("track-b", "next_state"))
    ]
    follower = ExecutionOptions(
        nnodes=2, node_rank=1, run_key="../test", checkpoint_identity="/checkpoint"
    )
    folder = recipe_summary.recipe_dir(follower.run_key)
    with recipe_summary.publication(requests, follower, False) as report:
        assert report is None and not folder.exists()
    leader = replace(follower, node_rank=0)
    with recipe_summary.publication(requests, leader, False) as report:
        with (
            pytest.raises(BenchmarkError, match="资源"),
            recipe_summary.publication(requests, leader, False),
        ):
            pytest.fail("recipe lock accepted two writers")
        for index, (request, _) in enumerate(requests):
            key = str(index) * 32
            report.start(index, 2, key)
            if index == 0:
                path = results.root() / "robotwin" / key
                path.mkdir(parents=True)
                results.atomic(
                    path / "samples.jsonl",
                    [
                        {"source_group": "pick", "correct": True},
                        {"source_group": "drop", "correct": False},
                    ],
                    lines=True,
                )
            summary = {
                "benchmark": request["benchmark"],
                "run_id": key,
                "completed": 2,
                "expected": 2,
                "unit": "mm" if index else "fraction",
                "score": 9.25 if index else 0.5,
                "metric": "pos_l2_mm" if index else "success_rate",
            }
            report.finish_item(index, {"status": "completed", "summary": summary})
    snapshot = results.read(folder / "summary.json")
    assert snapshot["status"] == "completed" and "score" not in snapshot
    assert snapshot["serving"] == {
        "backend": "sglang",
        "serve_mode": "tp_pool",
        "tp": 4,
        "mem_fraction": 0.6,
    }
    md = (folder / "summary.md").read_text()
    assert all(
        text in md
        for text in (
            "9.25 mm",
            "50.00%",
            "Top pick 100.00%",
            "Bottom drop 0.00%",
            "nanoAstra always off",
            "/checkpoint",
        )
    )


def test_cloud_nfs_no_nonempty_dir_rename_and_rollbacks(cluster, tmp_path, monkeypatch):
    """Cloud SFS Turbo rejects non-empty directory rename/replace with EPERM."""
    orig_path_rename, orig_path_replace = Path.rename, Path.replace
    orig_os_rename, orig_os_replace = os.rename, os.replace
    violations = []

    def check_dir_rename(src, dst):
        path = Path(src)
        if path.is_dir() and not path.is_symlink() and any(path.iterdir()):
            violations.append((str(src), str(dst)))
            raise PermissionError(1, "Operation not permitted", str(src), str(dst))

    def guard_path(fn):
        def wrapped(self, target):
            check_dir_rename(self, target)
            return fn(self, target)

        return wrapped

    def guard_os(fn):
        def wrapped(src, dst, *args, **kwargs):
            check_dir_rename(src, dst)
            return fn(src, dst, *args, **kwargs)

        return wrapped

    monkeypatch.setattr(Path, "rename", guard_path(orig_path_rename))
    monkeypatch.setattr(Path, "replace", guard_path(orig_path_replace))
    monkeypatch.setattr(os, "rename", guard_os(orig_os_rename))
    monkeypatch.setattr(os, "replace", guard_os(orig_os_replace))

    # 1. First publish and overwrite rerun across 2 nodes x 2 workers trigger zero dir renames.
    options = replace(cluster.options, nnodes=2, workers_per_node=2, resume=False)
    first = cluster.together(options)
    assert all(isinstance(v, dict) and v["completed"] == 7 for v in first), first
    assert {p.name for p in cluster.output.iterdir()} == STANDARD
    second = cluster.together(replace(options, resume=False))
    assert second == first and {p.name for p in cluster.output.iterdir()} == STANDARD
    assert violations == []

    # 2. Cancel serialized with commit: never coexists with summary.json.
    real_commit_lock = execution.commit_lock
    cancel_state = {}
    raced = False

    from contextlib import contextmanager

    @contextmanager
    def cancel_racing_commit(key):
        nonlocal raced
        if raced:
            with real_commit_lock(key):
                yield
            return
        raced = True
        with real_commit_lock(key):
            # Cancel thread blocks on commit_lock until commit completes, then sees terminal status.
            done = threading.Event()

            def try_cancel():
                cancel_state["result"] = BenchmarkService().cancel(key)
                done.set()

            thread = threading.Thread(target=try_cancel)
            thread.start()
            time.sleep(0.05)
            assert not done.is_set()
            yield
        thread.join(timeout=5)
        assert done.is_set()

    monkeypatch.setattr(execution, "commit_lock", cancel_racing_commit)
    committed = cluster.run(replace(cluster.options, resume=True))
    assert committed["status"] == "completed"
    assert (cluster.output / "summary.json").is_file()
    assert not (cluster.output / "cancel").exists()
    assert not cancel_state["result"].get("cancellation_requested")
    monkeypatch.setattr(execution, "commit_lock", real_commit_lock)

    # Cancel arriving before commit lock aborts cleanly without summary.json.
    real_publish = dp._publish_tree

    def cancel_before_commit(src, dst, **kwargs):
        out = real_publish(src, dst, **kwargs)
        if dst == cluster.output:
            state = BenchmarkService().cancel(cluster.output.name)
            assert state.get("cancellation_requested") is True
        return out

    monkeypatch.setattr(dp, "_publish_tree", cancel_before_commit)
    cancelled = cluster.together(replace(options, resume=True))
    assert all(isinstance(v, BenchmarkError) and v.code == "CANCELLED" for v in cancelled)
    assert not (cluster.output / "summary.json").exists()
    assert results.read(cluster.output / "status.json")["status"] == "cancelled"
    monkeypatch.setattr(dp, "_publish_tree", real_publish)

    # 3. Persistent completion commit + ENOSPC rollback failure: pre-staged rollback_status
    # still resets status.json BEFORE releasing commit_lock so cancel() never sees "completed".
    real_atomic = results.atomic
    unlocked_states = []
    commit_entered = False

    @contextmanager
    def observe_unlock(key):
        nonlocal commit_entered
        commit_entered = True
        with real_commit_lock(key):
            try:
                yield
            finally:
                status_file = cluster.output / "status.json"
                if status_file.is_file():
                    unlocked_states.append(results.read(status_file)["status"])

    def fail_completion_replace(self, target):
        check_dir_rename(self, target)
        if commit_entered and Path(target).name == "completion.json":
            raise OSError(28, "No space left on device")
        return orig_path_replace(self, target)

    def fail_atomic_under_enospc(path, value, **kwargs):
        if commit_entered and path.name in ("completion.json", "status.json"):
            raise OSError(28, "No space left on device")
        return real_atomic(path, value, **kwargs)

    monkeypatch.setattr(execution, "commit_lock", observe_unlock)
    monkeypatch.setattr(Path, "replace", fail_completion_replace)
    monkeypatch.setattr(results, "atomic", fail_atomic_under_enospc)
    with pytest.raises(BenchmarkError) as exc:
        cluster.run(replace(cluster.options, resume=True, attempt_id="step-3-enospc"))
    assert exc.value.code == "EXECUTION_FAILED"
    assert "completed" not in unlocked_states
    assert not (cluster.output / "summary.json").exists()
    assert results.read(cluster.output / "status.json")["status"] == "failed"
    assert not (cluster.output / "samples.jsonl").exists()
    assert not (cluster.output / "upstream").exists()
    assert not [row for row in results.history("cv-bench") if row["run_id"] == cluster.output.name]
    monkeypatch.setattr(execution, "commit_lock", real_commit_lock)
    monkeypatch.setattr(Path, "replace", guard_path(orig_path_replace))
    monkeypatch.setattr(results, "atomic", real_atomic)

    # 3b. status.json replace failure before completion.json must NOT publish completed completion.json.
    def fail_final_status_replace(self, target):
        check_dir_rename(self, target)
        if Path(self).name == "status.json" and Path(target) == cluster.output / "status.json":
            raise OSError("simulated status.json replace failure")
        return orig_path_replace(self, target)

    monkeypatch.setattr(Path, "replace", fail_final_status_replace)
    results_2node = cluster.together(replace(options, resume=True, attempt_id="step-3b"))
    assert all(isinstance(v, BenchmarkError) and v.code == "EXECUTION_FAILED" for v in results_2node), results_2node
    assert not (cluster.output / "summary.json").exists()
    attempt = results.read(cluster.base / "execution.json")["attempt_id"]
    assert results.read(cluster.base / "attempts" / attempt / "completion.json")["status"] == "failed"
    monkeypatch.setattr(Path, "replace", guard_path(orig_path_replace))

    # 4. Real mid-publish file replace failure rescues worker.log and cleans partial shard,
    # even when secondary log rescue fails or save_logs is toggled.
    for save_logs, break_rescue in ((True, False), (False, False), (True, True)):
        plan = replace(cluster.plan, request=replace(cluster.plan.request, save_logs=save_logs))
        monkeypatch.setattr(BenchmarkService, "_ready", lambda *a, p=plan: (p, {}))

        def launch_with_log(req, data, files, *args):
            (files.upstream / "worker.log").write_text("shard log")
            cluster.launch(req, data, files, *args)

        def fail_mid_replace(self, target, fail_rescue=break_rescue):
            check_dir_rename(self, target)
            if Path(target).name == "done.json" and Path(target).parent.name == "unit_000000":
                raise OSError("simulated mid-publish replace failure")
            if fail_rescue and Path(target).name == "worker.log" and "errors" in Path(target).parts:
                raise OSError("simulated log rescue failure")
            return orig_path_replace(self, target)

        monkeypatch.setattr(execution, "launch_worker", launch_with_log)
        monkeypatch.setattr(Path, "replace", fail_mid_replace)
        with pytest.raises(BenchmarkError) as exc:
            cluster.run(replace(cluster.options, resume=False))
        assert "simulated mid-publish replace failure" in str(exc.value)
        shard = cluster.base / "shards" / "unit_000000"
        assert not shard.exists()
        attempt = results.read(cluster.base / "execution.json")["attempt_id"]
        err_log = cluster.base / "attempts" / attempt / "errors" / "unit_000000" / "worker.log"
        if break_rescue:
            assert not err_log.exists()
        else:
            assert err_log.read_text() == "shard log"
        monkeypatch.setattr(Path, "replace", guard_path(orig_path_replace))
    monkeypatch.setattr(BenchmarkService, "_ready", lambda *a: (cluster.plan, {}))
    monkeypatch.setattr(execution, "launch_worker", cluster.launch)

    # 5. Symlink target OR symlink parent dir (`shards`) pointing outside must NEVER lose external files.
    outside = tmp_path / "outside_dir"
    outside.mkdir()
    (outside / "done.json").write_text("keep")
    (outside / "secret.txt").write_text("keep")
    shard = cluster.base / "shards" / "unit_000000"
    shard.symlink_to(outside, target_is_directory=True)
    with pytest.raises(BenchmarkError, match="符号链接"):
        cluster.run(replace(cluster.options, resume=False))
    assert (outside / "done.json").read_text() == "keep"
    assert (outside / "secret.txt").read_text() == "keep"
    shard.unlink()

    outside_shards = tmp_path / "outside_shards"
    (outside_shards / "unit_000000").mkdir(parents=True)
    (outside_shards / "unit_000000" / "secret.txt").write_text("keep")
    shards_dir = cluster.base / "shards"
    import shutil as _shutil

    _shutil.rmtree(shards_dir)
    shards_dir.symlink_to(outside_shards, target_is_directory=True)
    with pytest.raises(BenchmarkError, match="符号链接"):
        cluster.run(replace(cluster.options, resume=False))
    assert (outside_shards / "unit_000000" / "secret.txt").read_text() == "keep"
    shards_dir.unlink()
    shards_dir.mkdir()

    # 5b. Symlinked source shard OR upstream dir must NOT have external worker.log moved during rescue.
    outside_log_dir = tmp_path / "outside_logs"
    (outside_log_dir / "upstream").mkdir(parents=True)
    (outside_log_dir / "upstream" / "worker.log").write_text("external shard log")
    (outside_log_dir / "worker.log").write_text("external upstream log")

    for target_kind in ("upstream", "shard"):

        def symlink_source(req, data, files, *args, kind=target_kind):
            if kind == "upstream":
                _shutil.rmtree(files.upstream)
                files.upstream.symlink_to(outside_log_dir, target_is_directory=True)
            else:
                _shutil.rmtree(files.path)
                files.path.symlink_to(outside_log_dir, target_is_directory=True)
            raise BenchmarkError("boom", "TEST", 500)

        monkeypatch.setattr(execution, "launch_worker", symlink_source)
        with pytest.raises(BenchmarkError, match="boom"):
            cluster.run(replace(cluster.options, resume=False))
    assert (outside_log_dir / "worker.log").read_text() == "external upstream log"
    assert (outside_log_dir / "upstream" / "worker.log").read_text() == "external shard log"
    monkeypatch.setattr(execution, "launch_worker", cluster.launch)

    # 6. Source validation failure (os.walk error / missing commit file) never deletes prior valid shard.
    cluster.run(replace(cluster.options, resume=False))
    assert (shard / "done.json").is_file()
    with pytest.raises(BenchmarkError, match="缺少必需提交文件"):
        empty_src = tmp_path / "empty_src"
        empty_src.mkdir()
        dp._publish_tree(empty_src, shard, commit_last=("done.json",))
    assert (shard / "done.json").is_file()
    real_walk = os.walk

    def walk_error(top, **kwargs):
        kwargs["onerror"](PermissionError("unreadable subdir"))
        return real_walk(top, **kwargs)

    monkeypatch.setattr(os, "walk", walk_error)
    with pytest.raises(PermissionError, match="unreadable subdir"):
        dp._publish_tree(tmp_path / "empty_src", shard, commit_last=())
    assert (shard / "done.json").is_file()
    assert violations == []


def test_endpoint_recovery_probes_worker_url_and_aborts(monkeypatch):
    from urllib.error import HTTPError

    calls = []
    env = {"WM_BENCHMARK_BASE_URL": "http://worker/v1/"}
    monkeypatch.setenv("WM_BENCHMARK_BASE_URL", "http://fallback/v1")
    monkeypatch.setenv("WM_BENCHMARK_ENDPOINT_RECOVERY_TIMEOUT", "0")
    assert not dp._wait_for_endpoint_recovery(env)
    assert not nanoastra._wait_for_endpoint("http://worker/v1")
    env["WM_BENCHMARK_ENDPOINT_RECOVERY_TIMEOUT"] = "3"

    def probe(url, timeout):
        calls.append(url)
        raise HTTPError(url, 401 if len(calls) == 2 else 503, "test", {}, None)

    monkeypatch.setattr(dp, "build_opener", lambda proxy: SimpleNamespace(open=probe))
    assert dp._wait_for_endpoint_recovery(env)
    assert calls == ["http://worker/health", "http://worker/v1/models"]
    with pytest.raises(dp._Aborted):
        dp._wait_for_endpoint_recovery(env, wait=lambda seconds: True)
    assert len(calls) == 4


@pytest.mark.parametrize("recovered", [True, False])
def test_shard_retries_only_after_endpoint_recovers(cluster, monkeypatch, recovered):
    calls = []
    endpoint = "http://slot-0/v1"

    def launch(req, data, files, monitor, overrides=None):
        if data["unit"]["unit_id"] == "unit_000000":
            calls.append(overrides["WM_BENCHMARK_BASE_URL"])
            if len(calls) == 1:
                raise BenchmarkError("outage", "MODEL_UNAVAILABLE", 503)
        return cluster.launch(req, data, files, monitor, overrides)

    def recover(env, *, interval, wait):
        assert env["WM_BENCHMARK_BASE_URL"] == endpoint and interval == 0.05
        assert not wait(0)
        return recovered

    monkeypatch.setattr(dp, "_wait_for_endpoint_recovery", recover)
    monkeypatch.setattr(execution, "launch_worker", launch)
    options = replace(cluster.options, endpoints=(endpoint,))
    if recovered:
        assert cluster.run(options)["status"] == "completed"
        assert calls == [endpoint, endpoint]
    else:
        with pytest.raises(BenchmarkError, match="outage") as failure:
            cluster.run(options)
        assert failure.value.code == "MODEL_UNAVAILABLE" and calls == [endpoint]


def test_gpu_check_retries_transient_driver_stall_and_reclamation(cluster, monkeypatch):
    # 1. Transient nvidia-smi timeout + temporary low VRAM (<8192 MB) recovers cleanly.
    samples = iter(
        [
            subprocess.TimeoutExpired("nvidia-smi", 30),
            subprocess.CalledProcessError(1, "nvidia-smi"),
            "4096\n",
            "12288\n",
        ]
    )

    def flaky_smi(*args, **kwargs):
        item = next(samples)
        if isinstance(item, BaseException):
            raise item
        return item

    monkeypatch.setattr(subprocess, "check_output", flaky_smi)
    dp._check_gpu({"CUDA_VISIBLE_DEVICES": "6"}, 8192, interval=0.01)

    # 2. Missing nvidia-smi binary fails immediately without retry loops.
    calls = []

    def missing_smi(*args, **kwargs):
        calls.append(1)
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(subprocess, "check_output", missing_smi)
    with pytest.raises(BenchmarkError, match="无法检查 GPU 6") as exc:
        dp._check_gpu({"CUDA_VISIBLE_DEVICES": "6"}, 8192, interval=0.01)
    assert exc.value.code == "GPU_UNAVAILABLE" and len(calls) == 1

    # 3. Transient native signal exit (e.g. SIGSEGV returncode=-11 / 245) in a worker shard retries and succeeds.
    flaky_units = {}

    def signal_once(req, data, files, monitor, overrides=None):
        uid = data["unit"]["unit_id"]
        count = flaky_units.get(uid, 0)
        flaky_units[uid] = count + 1
        if uid == "unit_000001" and count == 0:
            raise BenchmarkError("运行时退出 (245)", "WORKER_EXIT", 500, returncode=245)
        return cluster.launch(req, data, files, monitor, overrides)

    monkeypatch.setattr(execution, "launch_worker", signal_once)
    summary = cluster.run(replace(cluster.options, resume=False))
    assert summary["status"] == "completed" and summary["completed"] == cluster.plan.expected
    assert flaky_units["unit_000001"] == 2


def test_named_restart_and_checkpoint_guards(cluster, tmp_path):
    from wmllm.eval.benchmarks.recipe import resolve_recipe_data

    cluster.local.rank = 0
    hf = tmp_path / "train/checkpoint-400/hf"
    hf.parent.mkdir(parents=True)
    for export in ("first", "second"):
        (hf.parent / export).mkdir()
    hf.symlink_to("first")
    data = {
        "name": "run", "model": str(hf), "tasks": [{"task": "cv-bench"}],
        "distributed": {"poll_interval": 0.01, "resume": True},
    }
    service = BenchmarkService()

    def run(**overrides):
        recipe = resolve_recipe_data(data, environ={}, **overrides)
        result = service.run_recipe(recipe.items, execution=recipe.execution)
        return result["items"][0]["summary"]["run_id"]

    start = resolve_recipe_data(data, environ={})
    key = run()
    output = results.lookup(key).path
    folder = tmp_path / "run/iter-400"
    assert output == tmp_path / "benchmarks/cv-bench" / key
    assert results.read(output / "environment.json")["checkpoint_identity"] == str(hf.resolve())
    assert len(cluster.calls) == 4
    assert run(workers_per_node=2) == key and len(cluster.calls) == 4
    assert run(resume=False) == key and len(cluster.calls) == 8
    other = run(name="other", run_key="shared")
    another = run(name="third", run_key="shared")
    base = run(name="third", iter="base", run_key="shared")
    assert len({key, other, another, base}) == 4
    assert len(cluster.calls) == 20
    assert results.detail(key)["summary"]["run_id"] == key
    assert {r["run_id"] for r in results.history("cv-bench")} == {key, other, another, base}
    assert not output.is_symlink() and (folder / "01-cv-bench").samefile(output)
    marker = folder / ".identity.json"
    summary = results.read(folder / "summary.json")
    assert summary["checkpoint"] == str(hf)
    assert summary["checkpoint_identity"] == str(hf.resolve())
    assert summary["run_key"] == start.execution.run_key
    child = replace(start.execution, run_key=summary["items"][0]["run_key"])
    supervisor = dp._Supervisor(cluster.plan, child)
    assert supervisor.output == output
    report = recipe_summary.RecipeSummary(folder, start.items, start.execution)
    before = {p: p.stat().st_mtime_ns for d in (folder, output, supervisor.base) for p in d.rglob("*")}
    hf.unlink()
    hf.symlink_to("second")
    for operation in (run, report.publish, supervisor._join):
        with pytest.raises(BenchmarkError, match="first.*second") as exc:
            operation()
        assert (exc.value.code, exc.value.status) == ("CHECKPOINT_MISMATCH", 409)
    assert all(p.stat().st_mtime_ns == mtime for p, mtime in before.items())
    assert results.read(marker)["checkpoint_identity"].endswith("/first")
    assert len(cluster.calls) == 20


@pytest.mark.parametrize("change", [
    {"name": "other"}, {"iter": "base"}, {"checkpoint_identity": "/new"}, {"layout": "legacy"},
])
def test_layout_consensus(tmp_path, monkeypatch, change):
    from wmllm.eval.benchmarks.recipe import resolve_recipe_data

    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    first = ExecutionOptions(
        nnodes=2, layout="named", name="same", iter="iter-400", run_key="shared",
        checkpoint_identity="/old", poll_interval=0.01, node_timeout=2,
    )
    second = replace(first, node_rank=1, **change)
    pairs = [(first, second)]
    if "name" in change:
        pairs.append(tuple(
            resolve_recipe_data(
                {"model": "/old", "tasks": [{"task": "erqa"}]}, environ={},
                name=name, nnodes=2, node_rank=rank, poll_interval=0.01, node_timeout=2,
            ).execution
            for rank, name in enumerate(("same", "other"))
        ))
        leader = pairs[-1][0]
        pairs.append((leader, replace(leader, node_rank=1, name="changed")))
    for pair in pairs:
        with ThreadPoolExecutor(2) as pool:
            votes = [pool.submit(dp.recipe_consensus, opts, []) for opts in pair]
            assert [vote.exception().code for vote in votes] == ["PLAN_CHANGED"] * 2


@pytest.mark.parametrize("index", [-1, False, 1.0, "2"])
def test_batch_index_validation(index):
    with pytest.raises(BenchmarkError, match="batch_index"):
        dp.validate_execution(ExecutionOptions(batch_index=index))


def test_batch_rendezvous_does_not_change_resume_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    base = ExecutionOptions(run_key="same", checkpoint_identity="/export")
    plan = plan_for()
    for k in range(3):
        opts = replace(base, batch_index=k, nnodes=2, node_rank=1)
        assert dp.resolve_run_id(plan, opts) == dp.resolve_run_id(plan, base)
        assert dp.execution_digest(plan, opts) == dp.execution_digest(plan, base)
    assert dp.batch_barrier(base, "plan") is None
    assert dp.batch_barrier(base, "finish", rc=9) == 9
    assert not list(tmp_path.iterdir())


def test_batch_plan_rejects_different_lists_and_uses_fresh_sessions(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    first = ExecutionOptions(nnodes=2, node_timeout=3, poll_interval=0.01, auto_run_key=True, run_key="one")
    second = replace(first, node_rank=1, run_key="other")
    with ThreadPoolExecutor(2) as pool:
        votes = [
            pool.submit(dp.batch_barrier, opts, "plan", plan_digest=plan)
            for opts, plan in ((first, "400,800,2000"), (second, "400,800"))
        ]
        assert [v.exception().code for v in votes] == ["PLAN_CHANGED"] * 2
        sessions = set()
        for _ in range(2):
            follower = pool.submit(dp.batch_barrier, second, "plan", plan_digest="400,800,2000")
            time.sleep(0.04)
            assert not follower.done()
            session = dp.batch_barrier(first, "plan", plan_digest="400,800,2000")
            assert session == follower.result() and session not in sessions
            sessions.add(session)


@pytest.mark.parametrize("failed_rank", [0, 1])
def test_batch_skip_rounds_and_final_failure(tmp_path, monkeypatch, failed_rank):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    options = ExecutionOptions(
        nnodes=2, auto_run_key=True, run_key="same", node_timeout=3, poll_interval=0.01,
    )

    def node(rank):
        opts = replace(options, node_rank=rank)
        session = dp.batch_barrier(opts, "plan", plan_digest="ordered")
        statuses = []
        for k in range(3):
            current = replace(opts, batch_index=k, iter=f"iter-{k + 1}")
            dp.recipe_consensus(current, [({"benchmark": "erqa"}, "skip", "BENCHMARK_UNAVAILABLE")])
            rc = 23 if rank == failed_rank and k == 2 else 0
            if rc:
                time.sleep(0.04)
            statuses.append(dp.batch_barrier(current, "finish", session=session, rc=rc))
        return statuses

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(node, [0, 1])) == [[0, 0, 23]] * 2
    folders = results.root() / ".distributed/recipes"
    assert len(list(folders.glob("*/generation.json"))) == 7
    base = ("auto", os.getenv("MASTER_ADDR"), os.getenv("MASTER_PORT"), None)
    assert all((folders / dp._sha((*base, k)) / "generation.json").exists() for k in range(3))
    assert not (folders / dp._sha(base)).exists()


def test_batch_round_disagreement_is_not_a_timeout(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    opts = ExecutionOptions(
        nnodes=2, auto_run_key=True, run_key="one", batch_index=0,
        iter="iter-400", node_timeout=2, poll_interval=0.01,
    )
    other = replace(opts, node_rank=1, run_key="two", iter="iter-800")
    with ThreadPoolExecutor(2) as pool:
        votes = [pool.submit(dp.recipe_consensus, x, []) for x in (opts, other)]
        assert [v.exception().code for v in votes] == ["PLAN_CHANGED"] * 2
