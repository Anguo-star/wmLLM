import json

import pytest
import yaml

from wmllm.dataset.cot.distribution import DEFAULT, coverage
from wmllm.dataset.cot.inventory import freeze
from wmllm.dataset.cot.pipeline import run


def batch(root, op, name, **files):
    path = root / name
    data = path / "data"
    data.mkdir(parents=True)
    step = {"id": "data", "op": op, "status": "completed"}
    (path / "run.json").write_text(json.dumps({"status": "completed", "steps": [step]}))
    for key, rows in files.items():
        if isinstance(rows, list):
            (data / f"{key}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in rows)
            )
        else:
            (data / f"{key}.json").write_text(json.dumps(rows))
    return path


def row(report, source, field, item, split="all", task=""):
    return report["table"][
        json.dumps([source, field, item, split, task], ensure_ascii=False)
    ]


def real(root, source):
    r = {
        "source": source,
        "task": "pick",
        "family": "取放",
        "group": "1",
        "sampling": "random",
    }
    summary = {"source": source, "families": [{"family": "取放", "target": 2}]}
    return batch(root, "real", source, summary=summary, candidates=[r, r])


def pilot(root, split="train_candidate"):
    pair = {
        "question": "q",
        "layout_id": "L",
        "scene": "scene",
        "task": "dual_bin_sort",
        "comparison": True,
    }
    r = dict(pair, split=split, stage=["移动", "合爪"])
    return batch(root, "pilot", "p", summary={}, pairs=[pair], windows=[r, r])


def online(root):
    first = {
        "turn": 1,
        "layout_id": "scene",
        "question_id": "q",
        "before": {"images": {"front": "a"}},
        "decision": {"action": "无有效指令"},
        "executed": False,
        "feedback": {"error": "IK unreachable"},
    }
    second = dict(
        first,
        turn=2,
        executed=True,
        decision={"expectation": "抓取"},
        feedback={"ticks": 1},
    )
    return batch(root, "collect", "o", online=[first, second])


def test_distinct_parents_and_targets(tmp_path):
    cfg = yaml.safe_load(DEFAULT.read_bytes())
    cfg["targets"] = [
        {
            "source": "real",
            "field": "task",
            "item": "new",
            "split": "review",
            "target": 6,
        }
    ]
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(cfg))
    batches = [str(real(tmp_path, k)) for k in ("a", "b")]
    step = {
        "op": "snapshot",
        "id": "snap",
        "batches": batches,
        "version": "01",
        "config": str(path),
    }
    run({"steps": [step]}, tmp_path / "report")
    frozen = coverage(tmp_path)["versions"][0]
    a = row(frozen, "real", "family", "取放")
    assert (a["base"], a["count"], a["records"], a["target"]) == (2, 2, 4, 4)
    empty = row(frozen, "real", "task", "new", "review")
    assert empty["count"] == 0 and empty["included"] and empty["target"] == 6
    assert not row(frozen, "pilot", "task", "dual_bin_sort")["included"]


def test_task_conditioned_signals(tmp_path):
    report = freeze(
        tmp_path / "v", batches=[pilot(tmp_path), online(tmp_path)], version="01"
    )
    assert report["first_turn"] == {"逆解失败": 1}
    assert row(
        report, "online", "capability", "识错", "train_candidate", "dual_bin_sort"
    )["pending"]
    assert row(report, "online", "capability", "动作选择")["count"] == 0
    assert row(report, "online", "capability", "事前预判")["count"] == 1
    assert row(report, "pilot", "stage", "合爪")["count"] == 1
    assert row(report, "online", "outcome", "执行无报错")["count"] == 1
    assert row(report, "online", "outcome", "未执行 · 报错")["count"] == 1


def test_comparison_requires_full_replay(tmp_path):
    bad = batch(
        tmp_path,
        "compare",
        "c",
        summary={
            "replay_verified": True,
            "branches": [
                {"episode_id": "e", "offset": 0, "recorded": 1},
                {"episode_id": "f", "offset": 1, "recorded": 1},
            ],
        },
        trajectory=[],
    )
    with pytest.raises(ValueError, match="分支不完整"):
        freeze(tmp_path / "v", batches=[pilot(tmp_path), bad], version="v")


def test_holdout_and_duplicate_input(tmp_path):
    p = pilot(tmp_path, split="sealed")
    with pytest.raises(ValueError, match="跨分区"):
        freeze(tmp_path / "a", batches=[p, online(tmp_path)], version="1")
    with pytest.raises(ValueError, match="不重复"):
        freeze(tmp_path / "b", batches=[p, p], version="1")


def test_versions_preserve_missing_rows_and_only_compare_matched_results(tmp_path):
    a, b = real(tmp_path, "a"), real(tmp_path, "b")
    exp = tmp_path / "measure.jsonl"
    report = {
        "source": "real",
        "field": "family",
        "item": "取放",
        "split": "all",
        "experiment": "first",
        "cohort": "A",
        "metric": "ok",
        "passed": 1,
        "total": 2,
        "protocol": "v1",
        "unit": "次",
    }

    def snapshot(v, previous=None, **change):
        exp.write_text(json.dumps(dict(report, **change)))
        return freeze(
            tmp_path / v,
            batches=[a, b] if not previous else [a],
            experiments=exp,
            previous=previous,
            version=v,
        )

    snapshot("01")
    last = tmp_path / "01/distribution.json"
    same = row(snapshot("02", last, experiment="second"), "real", "family", "取放")
    assert (same["previous"], same["count"]) == (2, 1)
    assert same["prior_result"] == report
    for i, edit in enumerate(
        ({}, {"cohort": "B"}, {"total": 4}, {"protocol": "v2"}, {"unit": "组"})
    ):
        assert not row(snapshot(f"new{i}", last, **edit), "real", "family", "取放")[
            "prior_result"
        ]
    for edit in (
        {"passed": True},
        {"passed": 3},
        {"split": "sealed"},
        {"item": "absent"},
    ):
        with pytest.raises(ValueError, match="实验"):
            snapshot("bad", last, **edit)
