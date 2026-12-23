"""Protocol-specific scores and strict cluster pairing, including legacy simulations."""

from copy import deepcopy

import pytest

from wmllm.eval.benchmarks import comparison, metrics, results
from wmllm.eval.benchmarks.types import BenchmarkError, BenchmarkRunPlan, RunRequest


def plan(protocol, config=None):
    return BenchmarkRunPlan(
        RunRequest("track-b", protocol, config=config, model="test"),
        "simulation",
        "v1",
        tuple(str(i) for i in range(5)),
        5,
        False,
        ("dev",),
        "judge",
        "pinned",
    )


def archive(directory, spec, values, status="completed"):
    files = results.RunFiles(directory)
    files.start({}, spec, {})
    for i, value in enumerate(values):
        eligible = i != 4
        valid = eligible and value is not None
        files.sample(
            {
                "id": str(i),
                "source_group": str(i // 2),
                "seed": i,
                "eligible": eligible,
                "valid": valid,
                "correct": bool(value) if spec.request.protocol != "next_state" else None,
                "value": value,
                "reason": None if eligible else "restore_failed",
                "metrics": {},
            }
        )
    return {"summary": files.finish(spec, status), "samples": files.samples}


@pytest.mark.parametrize(
    ("protocol", "config", "metric"),
    [
        ("next_state", None, "pos_l2_mm"),
        ("counterfactual", None, "pair_accuracy"),
        ("language_idm", None, "reach_rate"),
        ("postgrasp", "offline1", "action_match_rate_1"),
        ("postgrasp", "offline3", "action_match_rate_3"),
        ("postgrasp", "closed_loop", "takeover_success_rate"),
    ],
)
def test_paired_complete_clusters(tmp_path, protocol, config, metric):
    spec = plan(protocol, config)
    continuous = protocol == "next_state"
    x, y = (
        ([6, 6, 3, 3, None], [2, 2, 3, 3, None])
        if continuous
        else ([0, 0, 1, 1, None], [1, 1, 1, 1, None])
    )
    a, b = archive(tmp_path / "a", spec, x), archive(tmp_path / "b", spec, y)
    s = a["summary"]
    assert (s["metric"], s["unit"], s["higher_is_better"]) == (
        metric,
        "mm" if continuous else "fraction",
        not continuous,
    )
    assert s["eligible"] == s["valid"] == 4 and s["excluded"] == 1
    assert (
        s["coverage"] == 0.8
        and s["valid_rate"] == 1
        and s["exclusion_reasons"] == {"restore_failed": 1}
    )
    b["samples"].reverse()
    pairs, report = comparison.paired([a, b])
    assert len(pairs) == report["n"] == 4 and report["groups"] == 2
    assert report["delta_" + metric] == (-2 if continuous else 0.5)
    assert report["ci95"] == ([-4, 0] if continuous else [0, 1])
    assert report["scores"] == [s["score"], b["summary"]["score"]]
    assert comparison.paired([a, b])[1] == report
    for field in (
        "benchmark",
        "protocol",
        "config",
        "metric",
        "unit",
        "budget_profile",
        "fingerprint",
        "version",
        "evaluator",
    ):
        bad = deepcopy(b)
        bad["summary"][field] = "changed"
        with pytest.raises(BenchmarkError):
            comparison.paired([a, bad])
    for field, value in [
        ("source_group", "x"),
        ("seed", 10),
        ("id", "2"),
        ("eligible", True),
    ]:
        bad = deepcopy(b)
        bad["samples"][0][field] = value
        with pytest.raises(BenchmarkError):
            comparison.paired([a, bad])


def test_invalid_and_incomplete(tmp_path):
    spec = plan("next_state")
    a = archive(tmp_path / "a", spec, [None, 6, 3, 3, None])
    b = archive(tmp_path / "b", spec, [2, 2, 3, 3, None])
    assert a["summary"]["score"] == 4 and a["summary"]["valid_rate"] == 0.75
    with pytest.raises(BenchmarkError, match="无效预测"):
        comparison.paired([a, b])
    for value in (0, -1, None, float("inf"), float("nan")):
        a["samples"][0].update(value=value, valid=value != 0)
        with pytest.raises(BenchmarkError):
            comparison.paired([b, a])
    assert archive(tmp_path / "short", spec, [1, 2])["summary"]["score"] is None
    assert archive(tmp_path / "cancel", spec, [1] * 5, "cancelled")["summary"]["score"] is None
    assert archive(tmp_path / "none", spec, [None] * 5)["summary"]["score"] is None
    spec = plan("language_idm")
    a = archive(tmp_path / "bad", spec, [1, None, 1, 1, None])
    b = archive(tmp_path / "good", spec, [1, 1, 1, 1, None])
    assert (
        a["summary"]["score"] == 0.75 and comparison.paired([a, b])[1]["delta_reach_rate"] == 0.25
    )
    assert archive(tmp_path / "invalid", spec, [None] * 5)["summary"]["score"] is None


def test_legacy_defaults_and_retention(tmp_path):
    rows = [{"correct": True}, {"correct": False}]
    assert metrics.aggregate("libero", rows, "simulation") == ("success_rate", 0.5, {})
    path = tmp_path / "summary.json"
    results.atomic(path, {"score": 0.5})
    defaults = results.summary_file(path)
    assert (
        defaults["eligible"] is None
        and defaults["higher_is_better"]
        and defaults["unit"] == "fraction"
    )
    runs = []
    for mode, n in [("native", 0), ("rua-clean", 2), ("native", 1)]:
        runs.append(
            {
                "summary": {
                    **defaults,
                    "benchmark": "libero",
                    "protocol": "libero_10",
                    "metric": "success_rate",
                    "completed": 2,
                    "expected": 2,
                    "status": "completed",
                    "execution_mode": mode,
                },
                "samples": [{"id": str(i), "correct": i < n} for i in range(2)],
            }
        )
    assert comparison.paired(runs[:2])[1]["delta_sr"] == 1
    assert comparison.paired(runs)[1]["retention"] == 0.5


def test_horizon_diagnostic_identical_cuts_only(tmp_path, monkeypatch):
    monkeypatch.setenv("WM_EVAL_OUTPUT", str(tmp_path))
    directory = results.root() / "track-b" / ("a" * 32)
    spec = plan("postgrasp", "offline1")
    first = results.RunFiles(directory)
    first.start({}, spec, {})
    first.raw("track_b", {"shared_cuts": {"0": True, "1": False}})
    for i in range(5):
        first.sample({"id": str(i), "eligible": True, "valid": True, "correct": i == 0})
    first.finish(spec, "completed")
    second = plan("postgrasp", "offline3")
    assert results.paired_horizons(second, {"0": True}) is None
    report = results.paired_horizons(second, {"0": False, "1": False})
    assert report["count"] == 2 and report["only_offline1"] == 1
    assert report["action_match_rate_1"] == 0.5 and report["action_match_rate_3"] == 0
