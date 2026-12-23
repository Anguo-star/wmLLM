"""Frozen scope, transport round trips and fail-closed execution without simulation."""

import csv
import hashlib
import json
import shlex
from collections import Counter
from types import SimpleNamespace

import pytest

from apps.console.benchmark_api import BenchmarkAPI
from wmllm.eval.benchmarks import cli, manifest, registry, results
from wmllm.eval.benchmarks.adapters import libero, nanoastra
from wmllm.eval.benchmarks.availability import digest, runtime
from wmllm.eval.benchmarks.service import BenchmarkService, validate
from wmllm.eval.benchmarks.types import BenchmarkError

NANO = {"benchmark": "robotwin", "protocol": "nanoastra", "manifest": "sampled50"}
PLUS = {"benchmark": "libero", "protocol": "libero_plus", "manifest": "sampled56"}


def test_frozen_rounds():
    rows = manifest.expand("full500")
    assert manifest.expand("sampled50") == rows[:50]
    assert manifest.expand("sampled100") == rows[:100]
    assert len({(r["task"], r["seed"]) for r in rows}) == len(rows) == 500
    assert set(Counter(r["task"] for r in rows).values()) == {10}
    for i in range(10):
        part = rows[i * 50 : i * 50 + 50]
        assert len({r["task"] for r in part}) == 50 and {r["round"] for r in part} == {f"s{i + 1}"}
    data = manifest.load("sampled50")
    assert sum(r["task"] in data["anchored40"] for r in rows[:100]) == 40
    assert len({manifest.digest(k) for k in manifest.INDEX}) == 5


def test_original_sources():
    data = manifest.load("full500")
    source = runtime() / "eval/runs" / data["source"]
    if not source.exists() or not nanoastra.root().exists():
        pytest.skip("local calibration sources absent")
    for key, rows in data["rounds"].items():
        assert rows == json.loads((source / "plans" / (key + ".json")).read_bytes())
    with (source / "verified-1400/episodes.csv").open(encoding="utf-8-sig") as stream:
        assert set(data["anchored40"]) == {
            r["task"] for r in csv.DictReader(stream) if r["anchored"] == "True"
        }
    files = nanoastra.seed_files()
    assert len(nanoastra.manifest_rows("full500", files)) == 500
    files["click_bell"] = files["stack_bowls_two"]
    with pytest.raises(BenchmarkError, match="种子"):
        nanoastra.manifest_rows("sampled50", files)


@pytest.mark.parametrize("key,n,counts", [("sampled56", 2, {1, 2}), ("sampled140", 5, {3, 4})])
def test_balanced_plus(key, n, counts):
    rows = manifest.expand(key)
    assert manifest.spec(key).status == "pending_verification"
    assert manifest.expand("sampled140")[: len(rows)] == rows
    assert len({(r["suite"], r["task_id"]) for r in rows}) == 28 * n
    cells = Counter((r["suite"], r["category"]) for r in rows)
    tasks = Counter((r["suite"], r["original"]) for r in rows)
    assert len(cells) == 28 and set(cells.values()) == {n}
    assert len(tasks) == 40 and set(tasks.values()) == counts
    assert Counter(str(r["difficulty"]) for r in rows) == manifest.load(key)["difficulty"][
        "daily56" if n == 2 else "dev140"
    ]
    mapping = {f"{r['suite']}:{r['task_id']}": r["name"] for r in rows}
    assert libero.manifest_selection(key, mapping) == tuple(mapping)
    mapping[next(iter(mapping))] = "wrong"
    with pytest.raises(BenchmarkError, match="索引"):
        libero.manifest_selection(key, mapping)


def test_plus_index_and_deterministic_sampling():
    p = libero.paths("libero_plus")
    file = (
        p.root if p.root.exists() else p.local
    ) / "libero/libero/benchmark/task_classification.json"
    if not file.is_file():
        pytest.skip("local Plus sources absent")
    data = manifest.load("sampled140")
    assert digest(file) == data["classification_sha256"]
    assert data["tasks_sha256"] == p.info["tasks"]
    mapping = libero.catalog("libero_plus")
    classes = json.loads(file.read_bytes())
    assert len(mapping) == sum(map(len, classes.values())) == 10030
    for suite, rows in classes.items():
        for i, row in enumerate(rows):
            assert row["id"] == i + 1 and mapping[f"{suite}:{i}"] == row["name"]
    categories = sorted({r["category"] for rows in classes.values() for r in rows})
    for position, r in enumerate(data["samples"]):
        turn, cell = divmod(position, 28)
        suite_index, category_index = divmod(cell, 7)
        suite = registry.SUITES[suite_index]
        original = sorted(libero.catalog(suite).values())[(turn * 7 + category_index) % 10]
        category = categories[category_index]
        target = 1 + (cell + turn) % 5
        candidates = (
            x
            for x in classes[suite]
            if x["category"] == category
            and x["difficulty_level"]
            and libero.source_task(x["name"]) == original
        )
        expected = min(
            candidates,
            key=lambda x: (
                abs(x["difficulty_level"] - target),
                hashlib.sha256(x["name"].encode()).digest(),
            ),
        )
        assert (r["suite"], r["category"], r["original"], r["name"]) == (
            suite,
            category,
            original,
            expected["name"],
        )
        row = classes[r["suite"]][r["task_id"]]
        assert (row["name"], row["id"], row["category"], row["difficulty_level"]) == (
            r["name"],
            r["classification_id"],
            r["category"],
            r["difficulty"],
        )
    assert {(r["suite"], r["original"]) for r in data["samples"]} == {
        (s, t) for s in registry.SUITES for t in libero.catalog(s).values()
    }


@pytest.mark.parametrize(
    "key", ["../sampled50", "sampled50.json", "/tmp/sampled50", "https://a", "anchored40", "sampled140", [], ""]
)
def test_unregistered(key):
    with pytest.raises(BenchmarkError):
        validate({**NANO, "manifest": key})
    if key != "sampled140":
        with pytest.raises(BenchmarkError):
            manifest.expand(key)


@pytest.mark.parametrize("data", [NANO, PLUS])
@pytest.mark.parametrize(
    "field,value",
    [
        ("task", "a"),
        ("case", "a"),
        ("all", True),
        ("seed", 0),
        ("episodes", 1),
        ("question_id", "x"),
        ("question_type", "x"),
        ("event", "x"),
        ("config", "blocking"),
    ],
)
def test_conflicts(data, field, value):
    with pytest.raises(BenchmarkError):
        validate({**data, field: value})


def test_preview_and_mode():
    for data in (NANO, PLUS):
        with pytest.raises(BenchmarkError, match="预览"):
            BenchmarkService().preview(data)
    with pytest.raises(BenchmarkError):
        validate({**NANO, "execution_mode": "rua-clean"})


@pytest.mark.parametrize("key", ["sampled50", "sampled56"])
def test_tamper(key, tmp_path, monkeypatch):
    data = manifest.load(key)
    if key == "sampled50":
        data["rounds"]["s10"][1] = data["rounds"]["s10"][0]
    else:
        data["samples"][-1]["task_id"] += 1
    name = manifest.spec(key).source_file
    results.atomic(tmp_path / name, data)
    monkeypatch.setattr(manifest, "DIRECTORY", tmp_path)
    with pytest.raises(BenchmarkError, match="SHA256"):
        manifest.expand(key)
    monkeypatch.setitem(manifest.SHA256, name, digest(tmp_path / name))
    with pytest.raises(BenchmarkError):
        manifest.expand(key)


@pytest.mark.parametrize("m", manifest.MANIFESTS, ids=lambda m: m.id)
def test_plan_and_cli(m, capsys, monkeypatch):
    data = {"benchmark": m.benchmark, "protocol": m.protocol, "manifest": m.id}
    if m.benchmark == "robotwin" and not nanoastra.root().exists():
        pytest.skip("no local seeds")
    if m.benchmark == "libero":
        mapping = {f"{r['suite']}:{r['task_id']}": r["name"] for r in manifest.expand("sampled140")}
        monkeypatch.setattr(libero, "catalog", lambda _: mapping)
    api = BenchmarkAPI()
    response, status = api.post("/benchmark/plan", data)
    plan = response["plan"]
    assert status == 200 and plan.expected == len(plan.selection) == m.count
    assert (
        not plan.request.all
        and plan.request.task is plan.request.episodes is plan.request.seed is None
    )
    assert plan.request.timeout == m.default_timeout and plan.request.config == m.config
    assert plan.manifest == m.id and plan.manifest_digest == manifest.digest(m.id)
    assert plan.manifest_digest in plan.fingerprint and not plan.eligible_for_official_score
    assert plan.env_id == registry.protocol(m.benchmark, m.protocol).env_id
    args = vars(cli.parser().parse_args(shlex.split(response["command"])[4:] + ["--dry-run"]))
    args.pop("json")
    assert cli.dispatch(api.service, args.pop("operation"), args) == plan
    assert (
        cli.main(["plan", m.benchmark, "--protocol", m.protocol, "--manifest", m.id, "--json"]) == 0
    )
    assert json.loads(capsys.readouterr().out)["selection"] == list(plan.selection)


def test_nano_calibrated_batches(monkeypatch, tmp_path):
    if not nanoastra.root().exists():
        pytest.skip("no local seeds")
    plan = BenchmarkService().plan({**NANO, "manifest": "sampled100"})
    sink = results.RunFiles(tmp_path / "run")
    sink.start(NANO, plan, {})
    seen = set()
    rows = manifest.expand("sampled100")

    def calibrated(cmd, **options):
        assert cmd[1] == str(nanoastra.CALIBRATED) and cmd[-1] == "--no_video"
        args = dict(zip(cmd[2:-1:2], cmd[3:-1:2], strict=True))
        r = rows[len(seen)]
        assert args["--task"] == r["task"] and args["--mode"] == "paused"
        assert args["--episodes"] == "1" and int(args["--start_episode"]) == r["episode"]
        assert args["--api_base"] and args["--model"]
        output = sink.upstream / "sampled100" / r["round"] / r["task"]
        assert args["--output"] == str(output) and output not in seen
        seen.add(output)
        path = output / f"episode_{r['episode']:03d}"
        path.mkdir(parents=True)
        results.atomic(path / "result.json", {**r, "mode": "paused", "success": True})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(nanoastra.subprocess, "run", calibrated)
    nanoastra.run(plan.request, plan.selection, sink, tmp_path)
    assert len(seen) == len(sink.samples) == 100 and sink.samples[0]["episode"] > 0
    for row, entry in zip(sink.samples, rows, strict=True):
        assert row["manifest"] == "sampled100"
        assert (row["episode"], row["round"], row["seed"]) == (
            entry["episode"],
            entry["round"],
            entry["seed"],
        )
    with pytest.raises(BenchmarkError):
        nanoastra.run(plan.request, plan.selection[::-1], sink, tmp_path)


def test_plus_only_selected_and_legacy_results(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    monkeypatch.setenv("WM_RUNTIME", str(tmp_path))
    mapping = {f"{r['suite']}:{r['task_id']}": r["name"] for r in manifest.expand("sampled140")}
    monkeypatch.setattr(libero, "catalog", lambda _: mapping)
    api = BenchmarkAPI()
    plan = api.service.plan(PLUS)
    with pytest.raises(BenchmarkError, match="setup_libero"):
        api.service.submit(PLUS)
    sink = results.RunFiles(results.root() / "libero" / ("a" * 32))
    sink.start(PLUS, plan, {})
    monkeypatch.setattr(libero, "fingerprint", lambda _: plan.fingerprint)

    def rollout(req, key, i, sink):
        assert req.seed == i == 0 and req.episodes == 1
        return {"id": key, "correct": False}

    monkeypatch.setattr(libero, "rollout", rollout)
    with pytest.raises(BenchmarkError):
        libero.run(plan.request, tuple(mapping), sink)
    libero.run(plan.request, plan.selection, sink)
    assert [r["id"] for r in sink.samples] == list(mapping)[:56]
    summary = sink.finish(plan, "completed")
    assert summary["manifest_digest"] == plan.manifest_digest and summary["env_id"] == "libero-plus"
    old = sink.path.parent / ("b" * 32)
    old.mkdir()
    results.atomic(old / "summary.json", {"protocol": "libero_plus"})
    assert results.summary_file(old / "summary.json")["manifest_digest"] == ""
    assert api.get("/benchmark/results", {"manifest": ["sampled56"]}) == [summary]
    assert api.service.results(manifest="sampled140") == []
    assert cli.main(["results", "--manifest", "sampled56", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [summary]
