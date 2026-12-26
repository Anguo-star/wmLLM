"""Job lifecycle, storage and score boundaries."""

import time

import pytest

from wmllm.eval.benchmarks.execution import JobManager
from wmllm.eval.benchmarks.service import BenchmarkService
from wmllm.eval.benchmarks.types import BenchmarkError, RunRequest


@pytest.fixture
def service(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path / "eval"))
    return BenchmarkService()


@pytest.mark.parametrize("field", ["seed", "episodes", "config", "task", "policy", "case", "pairs"])
def test_vqa_rejects_simulation(service, field):
    with pytest.raises(BenchmarkError, match=field):
        service.plan({"benchmark": "erqa", field: 1})


@pytest.mark.parametrize(
    "request_data",
    [
        {"benchmark": "roboquiz", "protocol": "vqa3"},
        {"benchmark": "libero-max", "event": "camera_shift", "pairs": 1},
        {"benchmark": "mail-bench", "protocol": "robocasa-full"},
        {"benchmark": "inspatio", "protocol": "official-isaac"},
    ],
)
def test_unavailable(service, request_data):
    with pytest.raises(BenchmarkError) as error:
        service.submit(request_data)
    assert (error.value.status, error.value.code) == (503, "BENCHMARK_UNAVAILABLE")
    assert error.value.details["availability"]["guidance"]
    assert not service.jobs.active()


def test_foreground_storage_and_lookup(service, tmp_path):
    if service.check("erqa").installation != "installed":
        pytest.skip("no local ERQA")
    req = RunRequest("erqa", question_id="ERQA_116", model="mock", purpose="official")
    assert not service.run(req, dry_run=True).eligible_for_official_score
    result = service.run(req)
    assert result["status"] == "completed" and not result["eligible_for_official_score"]
    key = result["run_id"]
    other = BenchmarkService()
    assert other.status(key)["result"] == result
    assert other.result(key)["samples"][0]["id"] == "ERQA_116"
    assert result in other.results("erqa")
    assert {p.name for p in (tmp_path / "eval/benchmarks/erqa" / key).iterdir()} == {
        "request.json",
        "plan.json",
        "environment.json",
        "status.json",
        "events.jsonl",
        "samples.jsonl",
        "summary.json",
        "upstream",
    }


def test_resource_busy_cancellation_and_release():
    jobs = JobManager()
    req = RunRequest("erqa", protocol="official")
    job = jobs.submit("preview", req, lambda job: job.cancel.wait(5))
    try:
        with pytest.raises(BenchmarkError, match="资源") as exc:
            JobManager().submit("preview", req, lambda job: None)
        assert exc.value.code == "RESOURCE_BUSY"
    finally:
        jobs.cancel(job.id)
    assert job.done.wait(2) and jobs.status(job.id)["status"] == "cancelled"
    assert jobs.wait(jobs.submit("preview", req, lambda _: 42)) == 42


def test_timeout_and_worker_failure(monkeypatch, service):
    from wmllm.eval.benchmarks.adapters import erqa

    monkeypatch.setattr(erqa, "interpreter", lambda: "/bin/false")
    job = service.jobs.submit("preview", RunRequest("erqa"), lambda job: job.worker())
    with pytest.raises(BenchmarkError) as exc:
        service.jobs.wait(job)
    assert exc.value.code == "WORKER_EXIT"
    assert service.status(job.id)["status"] == "failed"
    start = time.monotonic()

    class Hanging:
        def poll(self):
            return None

    job = service.jobs.submit("check", RunRequest("erqa", timeout=1), lambda job: job.monitor(Hanging()))
    assert job.done.wait(3)
    assert job.error.code == "TIMEOUT" and time.monotonic() - start < 3
    assert not service.jobs.active()


def test_named_links_archive_queries_and_legacy_import(service, tmp_path, monkeypatch):
    import subprocess
    import sys
    from dataclasses import replace
    from pathlib import Path
    from types import SimpleNamespace

    from wmllm.eval.benchmarks import (
        comparison,
        distributed,
        recipe,
        recipe_layout,
        recipe_summary,
        results,
    )
    from wmllm.eval.benchmarks.types import ExecutionOptions

    path = Path(__file__).resolve().parents[1] / "configs/eval/base/qwen3_5_9b.yaml"
    config = recipe.load_recipe(path, environ={"MODEL_DIR": str(tmp_path / "weights")})
    labels = [
        "01-robotwin-nanoastra-paused", "02-libero_spatial", "03-libero_object",
        "04-libero_goal", "05-libero_10", "06-erqa", "07-cv-bench", "08-mmmu",
    ]

    def ready(request, action):
        return SimpleNamespace(expected=1, request=RunRequest(**request)), {}

    def execute(request, *, prepared, execution, **kwargs):
        key = distributed.resolve_run_id(prepared[0], execution)
        directory = results.root() / request["benchmark"] / key
        directory.mkdir(parents=True)
        summary = {
            "status": "completed", "benchmark": request["benchmark"], "protocol": request["protocol"],
            "run_id": key, "metric": "success_rate", "score": 1, "completed": 1, "expected": 1,
        }
        results.atomic(directory / "summary.json", summary)
        results.atomic(directory / "samples.jsonl", [{"id": "sample", "correct": True}], lines=True)
        results.atomic(directory / "plan.json", {})
        results.atomic(directory / "environment.json", {})
        return summary

    monkeypatch.setattr(service, "_ready", ready)
    monkeypatch.setattr(service, "run", execute)

    def check_view(folder):
        snapshot = results.read(folder / "summary.json")
        markdown = (folder / "summary.md").read_text()
        assert [row["artifacts"] for row in snapshot["items"]] == [f"{name}/" for name in labels]
        for row, label in zip(snapshot["items"], labels, strict=True):
            key = row["run_id"]
            assert f"[{label}]({label}/)" in markdown
            assert (folder / label).readlink() == Path("../../benchmarks") / row["request"]["benchmark"] / key
            assert results.read(folder / row["artifacts"] / "summary.json") == row["summary"]
            assert (folder / label).samefile(results.lookup(key).path)
            assert results.detail(key)["samples"] == [{"id": "sample", "correct": True}]
        return snapshot["items"][0]["run_id"]

    service.run_recipe(config.items, execution=config.execution)
    first = check_view(tmp_path / "eval/qwen3_5_9b/base")
    service.run_recipe(config.items, execution=replace(config.execution, name="second"))
    second = check_view(tmp_path / "eval/second/base")
    assert {entry["run_id"] for entry in results.history("robotwin")} == {first, second}
    assert comparison.compare(first, second)["delta_sr"] == 0

    options = ExecutionOptions(run_key="original", checkpoint_identity=config.execution.checkpoint)
    service.run_recipe(config.items, execution=options)
    source = recipe_summary.recipe_dir("original")
    (source / "logs").mkdir()
    (source / "logs/node-00-example.log").write_text("legacy output")
    before = {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in source.rglob("*") if p.is_file()}
    target = recipe_layout.materialize_legacy_view(source, "imported", "base")
    assert target == tmp_path / "eval/imported/base"
    assert (target / "logs/node-00-example.log").read_text() == "legacy output"
    assert results.read(target / ".identity.json")["run_key"] == "original"
    original = check_view(target)
    assert comparison.compare(original, first)["delta_sr"] == 0
    assert original == results.read(source / "summary.json")["items"][0]["run_id"]
    with recipe_summary.publication(config.items[-1:], config.execution, False):
        assert not any((tmp_path / "eval/qwen3_5_9b/base" / name).is_symlink() for name in labels)
        assert results.lookup(first).path.is_dir()
    subprocess.run([
        sys.executable, "-m", "wmllm.eval.benchmarks.recipe_layout", "link-legacy",
        "--legacy-dir", str(source), "--name", "imported", "--iter", "base",
    ], check=True)
    assert {p: (p.stat().st_mtime_ns, p.read_bytes()) for p in source.rglob("*") if p.is_file()} == before
