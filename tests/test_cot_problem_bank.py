"""Offline contract tests for the V1.0 problem bank and resumable collector."""

import json
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.cot import run_v1_10k_production as runner
from wmllm.dataset.cot import generate
from wmllm.dataset.cot import problem_bank as bank
from wmllm.dataset.cot import sim_adapters as sim
from wmllm.dataset.cot.core.codec import file_sha256, iter_jsonl
from wmllm.paths import current_paths, use_paths


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    # Reuse the CLI build when present. A clean checkout builds in isolation.
    root = bank.DEFAULT_OUT
    if not (root / bank.BANK).is_file():
        root = tmp_path_factory.mktemp("sim_cot")
        bank.build(root, root / bank.MANIFEST.name)
        assert (root / bank.MANIFEST.name).read_bytes() == bank.MANIFEST.read_bytes()
    manifest = json.loads(bank.MANIFEST.read_bytes())
    assert file_sha256(root / bank.BANK) == manifest["sha256"]
    return root, manifest, list(iter_jsonl(root / bank.BANK))


def test_all_cards_and_recipes(built):
    root, manifest, cards = built
    assert (
        len({c["problem_id"] for c in cards})
        == len(cards)
        == manifest["count"]
        == 10000
    )
    shards = manifest["shards"]
    assert len(shards) == len(list((root / "recipes").glob("shard_*.yaml"))) == 26
    assert [s["env_id"] for s in shards] == list(bank.SIZES) * 2 + [
        sim.DEFAULT_ENV,
        "libero",
        "robotwin",
    ] * 6
    assert manifest["task_map"] == bank.task_map()
    matrix = defaultdict(Counter)
    pos = 0
    with use_paths(current_paths()):
        for shard in shards:
            path = root / shard["recipe"]
            assert file_sha256(path) == shard["sha256"]
            (step,) = json.loads(path.read_bytes())["steps"]
            assert step.pop("id") == shard["id"] and step.pop("op") == "generate"
            options = generate.prepare(step, preflight=False)
            env, jobs = options["env_id"], options["jobs"]
            assert len(jobs) == shard["count"] == bank.SIZES[env]
            assert Counter(j["request_mode"] for j in jobs) == shard["modes"]
            assert Counter(j["start"] for j in jobs) == shard["starts"]
            if env == "robotwin":
                assert all(options[k] == v for k, v in bank.ALOHA.items())
            if env != sim.DEFAULT_ENV:
                assert set(shard["starts"]) == {"autonomous"}
            for job in jobs:
                c = cards[pos]
                pos += 1
                assert c["env_id"] == env and c["shard"] == shard["id"]
                assert c["problem_id"] == job["id"] and job.items() <= c.items()
                assert c["task_col"] == manifest["task_map"][env][job["scenario"]]
                assert c["mechanism_col"] in bank.MECHANISMS
                matrix[env].update([c["task_col"], c["mechanism_col"]])
    assert pos == 10000
    for env, counts in manifest["matrix"].items():
        assert list(counts) == bank.TASKS + bank.MECHANISMS
        assert all(matrix[env][k] == v for k, v in counts.items())


def test_fineart_pairs_and_holdouts(built):
    rows = [c for c in built[2] if c["env_id"] == sim.DEFAULT_ENV]
    seeds = {c["seed"] for c in rows}
    assert len(seeds) == len({c["layout_hash"] for c in rows}) == 3200
    assert min(seeds) >= 63001 and seeds.isdisjoint(bank.HOLDOUT)
    assert seeds.isdisjoint(j["seed"] for j in bank.history())
    for family in bank.FAMILIES:
        group = [c for c in rows if c["scenario"] == family]
        assert Counter(c["request_mode"] for c in group) == dict.fromkeys(
            bank.MODES, 160
        )
        assert Counter(c["start"] for c in group) == dict.fromkeys(bank.STARTS, 160)
        assert {c["checkpoint"] for c in group if "checkpoint" in c} == set(
            bank.CHECKPOINTS[family]
        )
        assert {c["intervention"] for c in group if "intervention" in c} == set(
            bank.INTERVENTIONS[family]
        )
        pairs = defaultdict(list)
        for c in group:
            if "mirror" in c:
                assert c["start"] == "autonomous" and c["mechanism_col"] == "主动取证"
                pairs[c["split_group_id"]].append(c)
        assert Counter(a["mirror"]["axis"] for a, b in pairs.values()) == {
            "x": 32,
            "y": 32,
        }
        for a, b in pairs.values():
            assert a["shard"] == b["shard"] and a["request_mode"] == b["request_mode"]
            axis = "xy".index(a["mirror"]["axis"])
            x, y = a["mirror"]["xy_mm"], b["mirror"]["xy_mm"]
            assert x[axis] + y[axis] == bank.FAMILIES[family][2][axis]
            assert abs(x[axis] - y[axis]) >= 25 and abs(x[1 - axis] - y[1 - axis]) <= 2


def test_open_task_coverage(built):
    _, manifest, cards = built
    for env, size, target in [
        ("libero", 3200, {35: 40, 36: 50}),
        ("robotwin", 3344, {66: 6, 67: 44}),
    ]:
        group = [c for c in cards if c["env_id"] == env]
        counts = Counter(c["scenario"] for c in group)
        assert Counter(counts.values()) == target
        assert len({(c["scenario"], c["seed"]) for c in group}) == len(group) == size
        if env == "libero":
            assert {c["task_id"] for c in group} == set(range(90))
            assert all(0 <= c["seed"] < 50 for c in group)
        else:
            pairs, blocked = sim.robotwin_holdout()
            assert all(
                c["seed"] not in blocked and (c["scenario"], c["seed"]) not in pairs
                for c in group
            )
    mapping = manifest["task_map"]
    for i, label in {
        0: "铰链机关",
        1: "长程编排",
        12: "方位消歧",
        16: "堆叠排序",
        20: "开关触控",
        27: "姿态对位",
        34: "方位消歧",
        42: "深度净空",
        46: "容器置入",
        73: "姿态对位",
    }.items():
        assert list(mapping["libero"].values())[i] == label
    assert mapping["robotwin"]["press_stapler"] == "工具施力"
    assert mapping["robotwin"]["click_bell"] == "开关触控"
    assert mapping["robotwin"]["hanging_mug"] == "堆叠排序"


def test_signed_retail_layouts(built):
    from wmllm.env.inspatio.layouts import digest

    rows = [c for c in built[2] if c["env_id"] == "inspatio_mujoco"]
    signed = (
        current_paths().runtime / f"assets/inspatio/batches/{sim.INSPATIO_BATCH}.json"
    )
    batch = json.loads(signed.read_bytes())
    assert digest(batch) == sim.INSPATIO_BATCH
    hashes = {
        str(c["seed"]): digest(
            {k: v for k, v in c.items() if k not in {"partition", "case_id", "seed"}}
        )
        for c in batch["cases"]
        if c["partition"] == "train"
    }
    assert len(hashes) == 128
    adapter = sim.get_sim_adapter("inspatio_mujoco")
    for jobs, modes in [
        (rows[:128], {"actions", "adaptive"}),
        (rows[128:], {"rollout"}),
    ]:
        assert {c["request_mode"] for c in jobs} == modes
        expected = adapter.check_layouts(
            jobs, {"piper_retail": hashes}, unique_seeds=True
        )
        assert len(set(expected)) == 128 and expected == [
            c["layout_hash"] for c in jobs
        ]
        with pytest.raises(ValueError, match="Duplicate"):
            adapter.check_layouts(
                jobs + jobs[:1], {"piper_retail": hashes}, unique_seeds=True
            )


@pytest.fixture
def production(tmp_path, monkeypatch, built):
    root, manifest, _ = built
    for path in (bank.BANK, "recipes"):
        (tmp_path / path).symlink_to(root / path)
    monkeypatch.setattr(
        runner, "quota", lambda: {"used_percent": 80, "window_minutes": 10080}
    )
    monkeypatch.setattr(
        subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected collection")
    )
    return tmp_path, manifest["shards"]


def write_summary(dest, n, used=81):
    dest.mkdir(parents=True, exist_ok=True)
    summary = {
        "distribution_summary": {"trajectories": n, "accepted": 36},
        "billing": {"all": {"total_tokens": 200}},
        "batch": {"stage": "collect", "stop_reason": ""},
        "quota_telemetry": {"after": {"used_percent": used}, "used_percent_delta": 1},
    }
    (dest / "summary.json").write_text(json.dumps(summary))


def test_resume_and_limits(production, monkeypatch):
    root, shards = production
    write_summary(root / "runs" / shards[0]["id"], 400)
    partial = root / "runs" / shards[1]["id"]
    write_summary(partial, 399)
    (partial / "responses").mkdir()

    class Fake:
        returncode = 0

        def __init__(self, command, **kwargs):
            assert (
                "--allow-models" in command
                and "--allow-transport-reconnects" in command
            )
            assert (
                Path(command[command.index("--resume-from") + 1]) / "responses"
            ).is_dir()
            assert Path(command[command.index("--out") + 1]) == partial
            status = json.loads((root / "production_status.json").read_bytes())
            assert status["current_shard"] == shards[1]["id"]
            write_summary(partial, 400)

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Fake)
    state = runner.run(root, max_shards=1)
    assert state["stop_reason"] == "max_shards" and state["current_shard"] is None
    assert list(state["completed_shards"]) == [s["id"] for s in shards[:2]]
    assert (
        state["episodes"],
        state["accepted"],
        state["tokens"],
        state["used_percent_delta"],
    ) == (800, 72, 400, 2)
    assert json.loads((root / "production_status.json").read_bytes()) == state
    assert runner.run(root, max_shards=0)["episodes"] == 800


@pytest.mark.parametrize(
    "sample,reason",
    [
        (None, "weekly_quota_unavailable"),
        ({"used_percent": 85, "window_minutes": 10080}, "quota_limit"),
        ({"window_minutes": 300, "used_percent": 5}, "weekly_quota_unavailable"),
    ],
)
def test_quota_stops_before_launch(production, monkeypatch, sample, reason):
    monkeypatch.setattr(runner, "quota", lambda: sample)
    assert runner.run(production[0])["stop_reason"] == reason


@pytest.mark.parametrize("success", [False, True])
def test_quota_retries_fresh_clients(monkeypatch, success):
    weekly = {"window_minutes": 10080, "used_percent": 31}
    readings = iter([None, {"window_minutes": 300, "used_percent": 1}, weekly if success else None])
    calls, sleeps = [], []

    def create(*args, **kwargs):
        calls.append("open")
        if len(calls) == 1:
            raise TimeoutError
        return SimpleNamespace(close=lambda: calls.append("close"))

    monkeypatch.setattr(runner.generate, "create_invoker", create)
    monkeypatch.setattr(runner.generate, "_read_quota", lambda client: next(readings))
    monkeypatch.setattr(runner, "time", SimpleNamespace(sleep=sleeps.append))
    assert runner.quota() == (weekly if success else None)
    assert calls == ["open"] + ["open", "close"] * 3
    assert sleeps == [2, 2, 2]


def test_quota_fallback_at_shard_boundary(production, monkeypatch):
    root, shards = production
    write_summary(root / "runs" / shards[0]["id"], 400, used=81.9)
    monkeypatch.setattr(runner, "quota", lambda: None)

    def finish(root, shard, state, limit):
        assert shard == shards[1] and state["used_percent"] == 81.9
        assert state["quota_warning"] == "weekly_quota_unavailable"
        write_summary(root / "runs" / shard["id"], shard["count"], used=82)

    monkeypatch.setattr(runner, "collect", finish)
    state = runner.run(root)
    assert state["used_percent"] == 82 and state["episodes"] == 800
    assert state["stop_reason"] == "weekly_quota_unavailable"


def test_stop_after_shard(production, monkeypatch):
    def finish(root, shard, state, limit):
        write_summary(root / "runs" / shard["id"], shard["count"], used=limit)

    monkeypatch.setattr(runner, "collect", finish)
    state = runner.run(production[0], stop_at_used_percent=82)
    assert state["stop_reason"] == "quota_limit" and state["episodes"] == 400
    assert state["used_percent"] == 82


def test_stale_run_is_not_skipped(production):
    root, shards = production
    dest = root / "runs" / shards[0]["id"]
    write_summary(dest, 400)
    (dest / "manifest.json").write_text('{"settings":{"env_id":"libero"}}')
    with pytest.raises(ValueError, match="Run settings mismatch"):
        runner.run(root)


@pytest.mark.parametrize(
    "readings, ticks, reason, last",
    [
        ([84, 85], [0, 299, 300], "quota_limit", 85),
        ([82, None], [0, 299, 300], "weekly_quota_unavailable", 82),
        ([31, None, 85], [0, 299, 300, 304, 603, 604], "quota_limit", 85),
    ],
)
def test_running_quota_pause(production, monkeypatch, readings, ticks, reason, last):
    root, _ = production
    stopped = []
    times = iter(ticks)
    monkeypatch.setattr(
        runner, "time", type("Clock", (), {"monotonic": lambda: next(times)})
    )
    monkeypatch.setattr(runner.os, "killpg", lambda pid, sig: stopped.append(pid))
    samples = iter(readings)

    def sample():
        used = next(samples)
        if used == 85 and readings[0] == 31:
            status = json.loads((root / "production_status.json").read_bytes())
            assert status["quota_warning"] == "weekly_quota_unavailable"
            assert status["used_percent"] == 31 and status["stop_reason"] is None
        return {"window_minutes": 10080, "used_percent": used} if used is not None else None

    monkeypatch.setattr(runner, "quota", sample)

    class Collecting:
        pid = 123

        def __init__(self, command, **kwargs):
            dest = Path(command[command.index("--out") + 1])
            dest.mkdir()
            (dest / "progress.json").write_text(
                '{"completed_episodes": 5,"live_tokens": 42}'
            )

        def poll(self):
            return None

        def wait(self, timeout):
            if not stopped:
                raise subprocess.TimeoutExpired("collect", timeout)

    monkeypatch.setattr(subprocess, "Popen", Collecting)
    state = runner.run(root)
    assert stopped == [123] and state["current_shard"] is None
    assert list(times) == [] and "quota_warning" not in state
    assert state["stop_reason"] == reason and state["used_percent"] == last
    assert (
        state["progress"]["completed_episodes"] == 5 and not state["completed_shards"]
    )
