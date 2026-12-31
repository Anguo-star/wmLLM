"""Bounded overview, congestion isolation, restart and native-evidence regressions."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from queue import Queue
from types import SimpleNamespace

import pytest
from test_cot_episode_m1_m2 import packet, plan, views
from test_cot_episode_m3_m4 import Model

from wmllm.dataset.cot.annotate.planner import plan_whole_episode
from wmllm.dataset.cot.annotate.units import plan_units, split_unit
from wmllm.dataset.cot.core.request_size import OversizedPlan, estimate_input
from wmllm.dataset.cot.core.scheduling import InvokerPool, ModelUnavailable
from wmllm.dataset.cot.episode import EpisodeBatch
from wmllm.dataset.cot.ingest.vision import native_views


def window(q):
    lo, hi = q["lo"], q["hi"]
    item = plan((lo, hi))
    item["inventory"][0]["first_visible_frame"] = lo
    aliases = [{"local_id": "red_block", "canonical_id": "red_block"}] if lo else []
    return dict(item, seam={"frame": lo, "aliases": aliases, "continuation": False})


def test_sheet_clock_and_cap():
    p = packet(95, fps=1)

    def read(t):
        return native_views(views(p, t, (640, 360)), p.profile)

    m = Model(episode_plan=window)
    budget = {"target": 14500, "limit": 18000, "cached_prefix": 0}
    out = plan_whole_episode(p, read, m, "model", overview=budget)
    assert len(out["spans"]) > 1
    assert any(r.frames[0].mime_type == "image/jpeg" for r in m.requests)
    clock = []
    for r, q in zip(m.requests, m.calls("episode_plan"), strict=True):
        assert estimate_input(r) <= budget["limit"]
        if "sheet_frames" in q:
            pages = q["sheet_frames"]
            assert len(pages) == len(r.frames)
            assert all(1 <= len(page) <= 9 for page in pages)
            frames = [x for page in pages for x in page]
            assert all(f.width <= 1920 and f.height <= 1080 for f in r.frames)
        else:
            frames = [int(f.camera.split("_")[-1]) for f in r.frames]
        if q["lo"]:
            assert frames.pop(0) == q["lo"] - 1
        clock.extend(frames)
    assert clock == list(range(p.n))
    before = len(m.requests)
    with pytest.raises(OversizedPlan):
        plan_whole_episode(
            p, read, m, "model", overview=dict(budget, target=1, limit=1)
        )
    assert len(m.requests) == before


class Timeouts(Model):
    def __init__(self, which):
        super().__init__(episode_plan=window)
        self.which = which
        self.failures = 0

    def invoke(self, request):
        if self.which == request.schema_name and not self.failures:
            self.failures += 1
            raise TimeoutError("provider timed out")
        return super().invoke(request)


@pytest.mark.parametrize("stage", ["episode_unit", "episode_plan"])
def test_timeout_reduction_and_replay(tmp_path, stage):
    p, m = packet(), Timeouts(stage)
    folder = tmp_path / "live"
    batch = EpisodeBatch(folder, m, "model")
    kwargs = (
        {"plan": plan((0, 2), (2, 4), (4, 6), (6, 10))}
        if stage == "episode_unit"
        else {}
    )
    result = batch.run(p, lambda t: views(p, t), **kwargs)
    assert m.failures == 1
    steps = m.calls(stage)
    assert len(steps) == 2
    if stage == "episode_unit":
        assert [q["start_action"] for q in steps] == [0, 2]
        assert [len(q["spans"]) for q in steps] == [2, 2]
        assert not set(steps[0]["required_states"]) & set(steps[1]["required_states"])
        assert all(f.mime_type == "image/png" for r in m.requests for f in r.frames)
    else:
        assert [(q["lo"], q["hi"]) for q in steps] == [(0, 5), (5, 10)]
    fake = Model()
    replay = EpisodeBatch(
        tmp_path / "replay", fake, "model", resume_from=folder, replay_only=True
    )
    assert replay.run(p, lambda t: views(p, t), **kwargs).digest == result.digest
    assert not fake.requests


def test_subunits_keep_delayed_confirmations():
    p = packet(15)
    g = plan((0, 2), (2, 5), (5, 7), (7, 15))
    g["spans"][0]["confirm"] = 9
    (unit,), _ = plan_units(p, g)
    a, b = split_unit(p, unit)
    assert set(a.required_states).isdisjoint(b.required_states)
    assert set(a.required_states) | set(b.required_states) == set(unit.required_states)
    assert 9 in a.required_states and 9 in a.frames
    assert set(a.frames) | set(b.frames) == set(unit.frames)


def test_incomplete_legacy_prefix_is_cache_only(tmp_path):
    p = packet(n=60, fps=1, planning={"max_single_plan_duration_s": 30.0})

    class Interrupted(Model):
        def invoke(self, request):
            if self.requests:
                raise ConnectionError("test interruption")
            return super().invoke(request)

    m = Interrupted(episode_plan=window)
    batch = EpisodeBatch(tmp_path, m, "model")
    # Recreate an incomplete historical run with only the original response.
    batch._overview_policy = lambda root: None
    with pytest.raises(ConnectionError):
        batch.run(p, lambda f: views(p, f))
    replacement = Model(episode_plan=window)
    resumed = EpisodeBatch(tmp_path, replacement, "model")
    bundle = resumed.run(p, lambda f: views(p, f))
    assert resumed.tracker.replayed_calls == 1
    assert [q["lo"] for q in replacement.calls("episode_plan")] == [30]
    assert (
        json.loads((bundle.directory / "evidence.json").read_bytes())["overview"][
            "cached_prefix"
        ]
        == 1
    )
    assert "sheet_frames" in replacement.calls("episode_plan")[0]


def sized_request(frame_count):
    return SimpleNamespace(
        messages=[],
        schema={},
        frames=[SimpleNamespace(width=640, height=360)] * frame_count,
    )


def wait_for_queue(pool, expected):
    deadline = time.monotonic() + 5
    while pool.current()["waiting_by_class"] != expected:
        assert time.monotonic() < deadline, pool.current()
        time.sleep(0.005)


def test_heavy_only_uses_all_slots_and_grows_at_capacity():
    pool = InvokerPool(Model(), Model, slots=24, initial_slots=8, gap=0)
    heavy = sized_request(144)
    started = Queue()
    release = threading.Semaphore(0)

    def block(client):
        started.put(True)
        assert release.acquire(timeout=20)

    # Keep the queue full, releasing one request at a time. Each admission
    # replaces a finished call, with four extra admissions on every increase.
    with ThreadPoolExecutor(max_workers=26) as ex:
        jobs = [ex.submit(pool.call, block, request=heavy) for _ in range(140)]
        try:
            for _ in range(8):
                started.get(timeout=5)
            current = pool.current()
            assert current["active_by_class"] == {"heavy": 8}
            assert current["heavy_share"] == 2 and current["heavy_borrowed"] == 6
            for width in (8, 12, 16, 20):
                for _ in range(2 * width):
                    release.release()
                    started.get(timeout=5)
                for _ in range(4):
                    started.get(timeout=5)
                assert pool.current()["active_slots"] == pool.limit == width + 4
        finally:
            release.release(len(jobs))
        for job in jobs:
            job.result()
    assert pool.stats()["peak_slots"] == 24
    assert pool.stats()["slot_increases"] == 4


@pytest.mark.parametrize("short_frames", [0, 60])
def test_short_calls_reclaim_borrowed_slots_before_waiting_heavy(short_frames):
    pool = InvokerPool(Model(), Model, slots=4, initial_slots=4, gap=0)
    heavy, short = sized_request(144), sized_request(short_frames)
    started = threading.Barrier(5, timeout=5)
    release = threading.Semaphore(0)
    order = []

    def block(client):
        started.wait()
        assert release.acquire(timeout=10)

    with ThreadPoolExecutor(max_workers=6) as ex:
        active = [ex.submit(pool.call, block, request=heavy) for _ in range(4)]
        try:
            started.wait()
            later = ex.submit(pool.call, lambda c: order.append("heavy"), request=heavy)
            wait_for_queue(pool, {"heavy": 1})
            first = ex.submit(pool.call, lambda c: order.append("short"), request=short)
            wait_for_queue(pool, {"heavy": 1, "normal" if short_frames else "light": 1})
            release.release()
            first.result(timeout=5)
            later.result(timeout=5)
            assert order == ["short", "heavy"]
        finally:
            release.release(4)
        for job in active:
            job.result()


def test_heavy_backoff_is_local_and_recovers_beyond_the_share():
    pool = InvokerPool(Model(), Model, slots=24, initial_slots=8, gap=0)
    heavy, light = sized_request(144), sized_request(0)

    def fail(client):
        raise TimeoutError("timed out")

    with pytest.raises(ModelUnavailable):
        pool.call(fail, request=heavy)
    assert pool.current()["class_limits"] == {"light": 8, "normal": 8, "heavy": 4}
    pool.call(lambda c: SimpleNamespace(reconnects=1), request=heavy)
    assert pool.current()["class_limits"]["heavy"] == 2
    for _ in range(4):
        pool.call(lambda c: 1, request=heavy)
    assert pool.current()["class_limits"]["heavy"] == 3
    assert pool.limit == 8

    def throttle(client):
        raise RuntimeError("HTTP 429")

    with pytest.raises(ModelUnavailable):
        pool.call(throttle, request=light)
    assert pool.limit == 4
    assert pool.current()["class_limits"]["heavy"] == 3


def test_short_queue_at_backoff_cap_does_not_keep_spare_slots_idle():
    pool = InvokerPool(Model(), Model, slots=4, initial_slots=4, gap=0)
    heavy, light = sized_request(144), sized_request(0)
    for _ in range(2):
        pool.call(lambda c: SimpleNamespace(reconnects=1), request=light)
    assert pool.current()["class_limits"]["light"] == 1

    started = Queue()
    release = threading.Event()

    def block(client):
        started.put(True)
        assert release.wait(10)

    with ThreadPoolExecutor(max_workers=5) as ex:
        active = [ex.submit(pool.call, block, request=r) for r in (light, heavy)]
        try:
            for _ in range(2):
                started.get(timeout=5)
            waiting = ex.submit(pool.call, lambda c: 1, request=light)
            wait_for_queue(pool, {"light": 1})
            active.extend(ex.submit(pool.call, block, request=heavy) for _ in range(2))
            for _ in range(2):
                started.get(timeout=5)
            assert pool.current()["heavy_borrowed"] == 2 and not waiting.done()
        finally:
            release.set()
        for job in active:
            job.result()
        assert waiting.result(timeout=5) == 1
