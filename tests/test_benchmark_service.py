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
