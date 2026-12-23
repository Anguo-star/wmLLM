"""Directory invariants and shared local probes, with no simulator workers."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest

from wmllm.eval.benchmarks import cli, registry
from wmllm.eval.benchmarks.adapters import libero, robotwin
from wmllm.eval.benchmarks.collections import collection_requests
from wmllm.eval.benchmarks.execution import JobManager
from wmllm.eval.benchmarks.service import BenchmarkService, validate
from wmllm.eval.benchmarks.types import BenchmarkError, CheckItem, CollectionNode


def walk(nodes):
    for node in nodes:
        yield node
        yield from walk(node["children"])


def test_directory_is_static_and_complete(monkeypatch, capsys):
    monkeypatch.setattr(registry, "adapter", lambda *_: pytest.fail("probe during navigation"))
    data = BenchmarkService().collections()
    assert cli.main(["collections", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == data
    assert cli.main(["collections"]) == 0
    output = capsys.readouterr().out
    assert "简化版" in output and "manifest=sampled56" in output
    assert [env["id"] for env in data["environments"]] == [
        "robotwin-2",
        "libero-original",
        "libero-plus",
        "simpler",
        "erqa",
        "cv-bench",
        "mmmu",
        "inspatio-mujoco",
        "inspatio-isaac62",
        "libero-max",
        "mail-bench",
        "roboquiz-vqa",
        "roboquiz-isaac51",
    ]
    assert len(registry.SPECS) == 11
    protocols = {(b.id, p.id): p for b in registry.SPECS for p in b.protocols}
    assert len(protocols) == 26
    assert {p.env_id for p in protocols.values()} == registry.ENV_INDEX.keys()
    assert all(p.training_exposure for p in protocols.values())
    groups = data["collections"]
    assert [g["id"] for g in groups] == ["open-lite", "open-full", "own-suite"]
    assert [g["title"] for g in groups] == [
        "开源评测集（简化版）",
        "开源评测集（完整版）",
        "自有评测集",
    ]
    lite, full, own = (g["children"] for g in groups)
    assert full[-1]["id"] == "open-extensions" and full[-1]["title"] == "其他开源扩展"
    assert len(full[-1]["children"]) == len(collection_requests("open-extensions")) == 11
    assert [n["count"] for n in own[-1]["children"][6:]] == [64, 200, 64]
    assert [n["count"] for n in lite[-2:]] == [438, 29]
    assert [n["count"] for n in full[-3:-1]] == [438, 580]
    track = collection_requests("track-b")
    assert [r.get("config", r["protocol"]) for r in track] == [
        "next_state",
        "counterfactual",
        "language_idm",
        "offline1",
        "offline3",
        "closed_loop",
    ]
    assert (
        collection_requests("own-suite")
        == [{"benchmark": "inspatio", "protocol": p} for p in ("public-mujoco", "official-isaac")]
        + track
    )
    assert all(n["benchmark"] not in ("track-b", "inspatio") for n in walk(lite + full))
    for tier in ("lite", "full"):
        mainline = collection_requests("open-" + tier)
        assert len(mainline) == 9
        assert len(collection_requests(tier)) == 15
        assert collection_requests(tier) == mainline + track
    with pytest.raises(BenchmarkError):
        collection_requests("t0-daily")
    assert [n["kind"] for n in own] == ["catalog", "protocol", "protocol", "group"]
    assert own[-1]["id"] == "track-b" and len(own[-1]["children"]) == 9
    refs = [n for n in walk(groups) if n["kind"] == "protocol"]
    assert {(n["benchmark"], n["protocol"]) for n in refs} == protocols.keys()
    for n in refs:
        validate({"benchmark": n["benchmark"], "protocol": n["protocol"], **(n["preset"] or {})})
        assert not {"availability", "env_id", "path"} & n.keys()
    for nodes, episodes in ((lite, 50), (full, 50)):
        suites = [n for n in nodes if n["protocol"] in registry.SUITES]
        assert len(suites) == 4 and all(
            n["preset"] == {"all": True, "episodes": episodes} for n in suites
        )
    with pytest.raises(BenchmarkError):
        CollectionNode("x", "x", "invalid")


def test_concurrent_shared_probe_and_refresh(monkeypatch):
    calls = []
    gate = threading.Barrier(4)

    def shared(env):
        calls.append(env)
        time.sleep(0.015)
        return [CheckItem("asset", True, str(len(calls)))]

    monkeypatch.setattr(libero, "environment_checks", shared)
    service = BenchmarkService()

    def query(suite):
        gate.wait(timeout=5)
        return service.check("libero", suite)

    with ThreadPoolExecutor(max_workers=4) as pool:
        first = list(pool.map(query, registry.SUITES))
    assert calls == ["libero-original"]
    assert all(c.environment_checks == first[0].environment_checks for c in first)
    cache = service.cache
    ready = replace(first[1], status="ready", level="smoke")
    cache.put(ready)
    assert cache.latest(first[1]) == ready
    assert cache.latest(first[0]) == first[0]
    service.check("libero", registry.SUITES[0], refresh=True)
    assert cache.latest(first[1]) == first[1]
    cache.put(ready, quick=first[1])
    assert cache.latest(first[1]) == first[1]
    other = service.check("libero", registry.SUITES[1])
    assert other.checks != first[1].checks and calls == ["libero-original"] * 2
    for options in ({"execution_mode": "rua-clean"}, {"budget_profile": "fastwam-long"}):
        check = service.check("libero", **options)
        assert check.environment_checks == other.environment_checks
    monkeypatch.setenv("MUJOCO_GL", "changed")
    service.check("libero")
    service.check("libero", "libero_plus")
    assert calls == ["libero-original"] * 3 + ["libero-plus"]


def test_shared_probe_failure_and_render_isolation(monkeypatch, tmp_path):
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    monkeypatch.setattr(
        robotwin, "environment_checks", lambda _: (_ for _ in ()).throw(OSError("oops"))
    )
    service = BenchmarkService()
    assert service.check("robotwin").checks[0].detail == "oops"
    assert service.check("libero").checks[0].name != "adapter"
    monkeypatch.setattr(robotwin, "environment_checks", lambda _: ())
    quick = service.check("robotwin", refresh=True)
    service.cache.put(replace(quick, status="ready", level="smoke", render_ready=True))
    for options in (
        {"protocol": "nanoastra"},
        {"config": "demo_randomized"},
        {"execution_mode": "rua-clean"},
    ):
        assert service.cache.latest(service.check("robotwin", **options)).render_ready is False


@pytest.mark.parametrize(
    "options", [{"budget_profile": "fastwam-long"}, {"execution_mode": "rua-sim"}, {}]
)
def test_checking_identity(options):
    jobs = JobManager()
    req = validate({"benchmark": "libero", **options})
    job = jobs.submit("check", req, lambda job: job.cancel.wait(4))
    try:
        assert jobs.checking("libero", req.protocol, req)
        assert jobs.checking("libero", req.protocol) == (not options)
        assert not jobs.checking("libero", "libero_goal")
    finally:
        jobs.cancel(job.id)
        assert job.done.wait(2)
