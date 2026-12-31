"""Scheduling regression tests. All images, packets and model replies are local."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from test_cot_episode_m1_m2 import SyntheticInvoker, packet, plan, views
from test_cot_episode_m3_m4 import Model

from wmllm.agent.backends import InvokeResult
from wmllm.dataset.cot import episode, pipeline
from wmllm.dataset.cot.core.contracts import BudgetExceededError
from wmllm.dataset.cot.core.scheduling import InvokerPool, ModelUnavailable, schedule


def options(out, *args):
    return episode.parse_options(
        [
            "--stage",
            "annotate",
            "--model",
            "local:mock",
            "--allow-models",
            "--source",
            "bridge",
            "--data-dir",
            str(out.parent),
            "--out",
            str(out),
            *args,
        ]
    )


def test_schedule_settings_and_recipe(tmp_path):
    args = options(tmp_path)
    assert args.workers == args.max_active == args.slots == args.initial_slots == 1
    args = options(tmp_path, "--concurrency-profile", "batch")
    assert (args.max_active, args.authors, args.reviewers) == (80, 80, 20)
    assert (args.workers, args.initial_slots, args.slots) == (16, 8, 24)
    step = {
        "id": "job",
        "op": "episode",
        "stage": "annotate",
        "source": "bridge",
        "model": "local:mock",
        "concurrency_profile": "batch",
        "max_active": 3,
        "authors": 2,
        "reviewers": 1,
        "units": 5,
        "slots": 4,
        "initial_slots": 2,
        "gap": 0.1,
    }
    ((_, _, args),) = pipeline._plan({"steps": [step]}, tmp_path, True)
    assert (args.workers, args.initial_slots, args.slots, args.gap) == (5, 2, 4, 0.1)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize(
    "flag,value",
    [
        ("--max-active", "0"),
        ("--authors", "-1"),
        ("--reviewers", "0"),
        ("--units", "0"),
        ("--slots", "0"),
        ("--initial-slots", "3"),
        ("--gap", "nan"),
        ("--gap", "inf"),
        ("--gap", "-1"),
    ],
)
def test_reject_invalid_settings(tmp_path, flag, value):
    with pytest.raises(ValueError):
        options(tmp_path, "--slots", "2", flag, value)


def local_inputs(monkeypatch, ids):
    p = packet()
    monkeypatch.setattr(
        episode,
        "episode_inputs",
        lambda **kw: (p.profile, [{"episode_id": i} for i in ids]),
    )
    monkeypatch.setattr(
        episode,
        "load_episode_source",
        lambda job, **kw: replace(p, episode=job["episode_id"]),
    )
    monkeypatch.setattr(
        episode, "episode_view_reader", lambda *a: lambda t: views(p, t)
    )


def test_live_slots_rotation_order_and_replay(tmp_path, monkeypatch):
    ids = [3, 1, 2, 0]
    local_inputs(monkeypatch, ids)
    clients = []
    barrier = threading.Barrier(2, timeout=10)

    class Server(SyntheticInvoker):
        backend = "codex_app_server"
        closes = 0

        def invoke(self, request):
            if not self.calls:
                barrier.wait()  # Fails if one shared rotation lock serializes requests.
            return super().invoke(request)

        def close(self):
            self.closes += 1

    def create(*a, **kw):
        clients.append(Server())
        return clients[-1]

    monkeypatch.setattr(episode, "create_invoker", create)
    out = tmp_path / "live"
    result = episode.execute(
        options(
            out,
            "--max-active",
            "4",
            "--authors",
            "3",
            "--units",
            "3",
            "--slots",
            "2",
            "--server-max-calls",
            "2",
        )
    )
    assert result["status"] == "sealed"
    assert result["concurrency"]["peak_slots"] == len(clients) == 2
    assert all(c.closes == (len(c.calls) + 1) // 2 for c in clients)
    assert result["budget"]["live_calls"] == 12
    assert result["budget"]["live_total_tokens"] == 180
    progress = json.loads((out / "progress.json").read_bytes())
    assert progress["state"] == "completed" and progress["finished"] == 4
    assert progress["active_slots"] == progress["waiting_calls"] == 0
    assert progress["live_calls"] == 12 and progress["status_counts"] == {"sealed": 4}
    assert [r["episode"] for r in result["episodes"]] == ids
    assert [
        json.loads(line) for line in (out / "report.jsonl").read_text().splitlines()
    ] == result["episodes"]

    resumed = episode.execute(
        options(tmp_path / "resume", "--resume-from", str(out), "--slots", "1")
    )
    assert resumed["concurrency"]["peak_slots"] == 0
    assert resumed["budget"]["replayed_calls"] == 12
    assert resumed["episodes"] == result["episodes"]
    monkeypatch.setattr(
        episode, "create_invoker", lambda *a, **kw: pytest.fail("offline")
    )
    replay = episode.execute(
        episode.parse_options(
            [
                "--stage",
                "replay",
                "--out",
                str(tmp_path / "offline"),
                "--resume-from",
                str(out),
                "--max-active",
                "2",
            ]
        )
    )
    assert replay["episodes"] == result["episodes"]
    assert replay["budget"]["live_calls"] == 0


def test_single_episode_parallel_units(tmp_path, monkeypatch):
    local_inputs(monkeypatch, [0])
    barrier = threading.Barrier(2, timeout=10)

    class Client(SyntheticInvoker):
        def invoke(self, request):
            if request.schema_name == "episode_unit":
                barrier.wait()
            return super().invoke(request)

    monkeypatch.setattr(episode, "create_invoker", lambda *a, **kw: Client())
    result = episode.execute(
        options(tmp_path / "out", "--workers", "2", "--slots", "2")
    )
    assert result["status"] == "sealed"
    assert result["concurrency"]["peak_slots"] == 2


def test_budget_stops_waiters_and_closes_transport(tmp_path, monkeypatch):
    local_inputs(monkeypatch, range(6))

    class Client(SyntheticInvoker):
        closed = False

        def close(self):
            self.closed = True

    client = Client()
    monkeypatch.setattr(episode, "create_invoker", lambda *a, **kw: client)
    with pytest.raises(BudgetExceededError):
        episode.execute(
            options(
                tmp_path / "out",
                "--max-active",
                "6",
                "--slots",
                "1",
                "--max-weighted-credits",
                "600",
            )
        )
    assert client.closed
    assert client.calls == ["plan"]


def test_author_and_reviewer_limits(tmp_path, monkeypatch):
    p = packet(physical_review={"non_high_sample_rate": 0})
    jobs = [
        (replace(p, episode=i), lambda t: views(p, t), plan((0, p.n))) for i in range(4)
    ]
    batch = episode.EpisodeBatch(tmp_path, Model(), "test", author="author")
    active = [0, 0]
    peak = [0, 0]
    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=10)

    def track(fn, stage):
        def wrapped(*a, **kw):
            with lock:
                active[stage] += 1
                peak[stage] = max(peak[stage], active[stage])
                assert sum(active) <= 3
            try:
                if stage == 0 and a[0].episode < 2:
                    barrier.wait()
                return fn(*a, **kw)
            finally:
                with lock:
                    active[stage] -= 1

        return wrapped

    monkeypatch.setattr(batch, "_run", track(batch._run, 0))
    monkeypatch.setattr(batch, "_audit", track(batch._audit, 1))
    result = batch.run_batch(
        jobs, reviewer="reader", max_active=3, authors=2, reviewers=1
    )
    assert peak == [2, 1]
    assert all(r["status"] == "awaiting_verdict" for r in result)
    assert len(list(tmp_path.glob("*/handoff.json"))) == 4


def test_adaptive_growth_and_backoff():
    pool = InvokerPool(
        SyntheticInvoker(), SyntheticInvoker, slots=6, initial_slots=1, gap=0
    )
    for _ in range(2):
        pool.call(lambda c: InvokeResult(text=""))
    assert pool.limit == 5
    for _ in range(2):
        pool.call(lambda c: InvokeResult(text="", reconnects=1))
    assert pool.limit == 2

    def throttled(client):
        raise RuntimeError("HTTP 429")

    with pytest.raises(ModelUnavailable):
        pool.call(throttled)
    assert pool.limit == 1
    assert pool.stats()["slot_decreases"] == 2


def test_stop_wakes_queued_request():
    pool = InvokerPool(
        SyntheticInvoker(), SyntheticInvoker, slots=1, initial_slots=1, gap=60
    )
    pool.call(lambda c: InvokeResult(text=""))
    with ThreadPoolExecutor(1) as executor:
        waiting = executor.submit(
            pool.call, lambda c: pytest.fail("started after stop")
        )
        pool.stop()
        with pytest.raises(RuntimeError, match="stopped"):
            waiting.result(timeout=2)


def test_unit_share_and_progress_with_a_slow_first_episode():
    pool = InvokerPool(
        SyntheticInvoker(), SyntheticInvoker, slots=8, initial_slots=8, gap=0
    )
    observed = threading.Event()
    report = []

    def process(job, audit, width):
        if job == 0:
            assert observed.wait(timeout=5)
            assert width() == 8
        else:
            assert width() == 4
        return {"status": "sealed", "episode": job}

    def progress(snapshot):
        if snapshot["finished"] == 1:
            assert snapshot["authoring"] == 1 and not report
            observed.set()

    rows = schedule(
        range(2),
        process,
        report.append,
        max_active=2,
        authors=2,
        reviewers=1,
        pool=pool,
        progress=progress,
    )
    assert report == rows and [r["episode"] for r in rows] == [0, 1]


def test_adaptive_failure_isolated_without_retry(tmp_path, monkeypatch):
    local_inputs(monkeypatch, [0, 1])

    class Flaky(SyntheticInvoker):
        def invoke(self, request):
            if not self.calls:
                self.calls.append("failed")
                raise RuntimeError("HTTP 503 from test")
            return super().invoke(request)

    client = Flaky()
    monkeypatch.setattr(episode, "create_invoker", lambda *a, **kw: client)
    result = episode.execute(
        options(
            tmp_path / "run",
            "--slots",
            "2",
            "--initial-slots",
            "1",
        )
    )
    assert [r["status"] for r in result["episodes"]] == ["quarantined", "sealed"]
    assert client.calls == ["failed", "plan", 0, 4]
