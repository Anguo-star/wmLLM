import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from tools.data.compile_slow_sft_jsonl import compile_world_state_records
from wmllm.eval.physical_metrics import PhysicalMetrics
from wmllm.eval.state_predict import evaluate_world_state_tasks


def label():
    return {
        "stage_id": "place",
        "outcome_category": "no_visible_change",
        "failure_code": "RETAINED_GRASP",
        "after_state": {"objects": [{"name": "cube", "held_by": "left"}]},
        "physical_facts": {
            "schema_version": "physical_facts_v1",
            "stage_goal_met": False,
            "objects": {
                "cube": {
                    "held_by": "left",
                    "inside_bin_xy_extent": True,
                    "inside_target": False,
                    "supported_by_bin_floor": False,
                    "supported": False,
                    "pos_cm": [1, 2, 3],
                }
            },
        },
    }


def test_raw_values_missing_answer_and_parse_error(tmp_path):
    gt = label()
    partial = label()
    partial["physical_facts"]["objects"]["cube"] = {"pos_cm": [4, 6, 3], "supported": 0}
    partial.pop("failure_code")
    old = {"after_state": {"objects": [{"name": "old", "held_by": "none"}, {"name": "other"}]}}
    cases = {
        "perfect": (gt, json.dumps(gt)),
        "partial": (gt, json.dumps(partial)),
        "bad": (gt, "not json"),
        "empty": (gt, "{}"),
        "legacy": (old, json.dumps({"after_state": {"objects": [{"name": "old"}]}})),
    }
    rows = [
        {
            "task_type": "predict",
            "messages": [
                {"role": "user", "content": key},
                {"role": "assistant", "content": json.dumps(target)},
            ],
        }
        for key, (target, _) in cases.items()
    ]
    path = tmp_path / "predict.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))

    class Policy:
        def generate(self, messages, frames, turn):
            return SimpleNamespace(text=cases[messages[0]["content"]][1])

    result = evaluate_world_state_tasks(path, Policy())["predict"]
    assert result["count"] == 5 and result["parse_success_rate"] == 0.8
    assert "pairwise_fork_contrast_accuracy" in result and "after_state_fidelity" in result
    scores = result["physical_facts"]
    assert scores["stage_goal_met_accuracy"] == 0.5
    assert scores["held_by_accuracy"] == 0.2
    assert scores["coverage"]["held_by"] == 0.2
    for field in ("inside_bin_xy_extent", "inside_target", "supported", "supported_by_bin_floor"):
        assert scores[f"{field}_accuracy"] == 0.25
        assert scores["coverage"][field] == 0.25
    assert scores["pos_l2_cm_mean"] == 2.5 and scores["pos_l2_cm_p95"] == 5
    assert scores["position_coverage"] == 0.5
    assert scores["failure_code_macro_f1"] == 0.4
    assert scores["per_stage"]["place"]["count"] == 4
    assert scores["per_failure_code"]["RETAINED_GRASP"]["denominators"]["held_by"] == 4
    assert evaluate_world_state_tasks(path)["predict"]["physical_facts"]["held_by_accuracy"] == 1


def test_sparse_legacy_and_null_code():
    m = PhysicalMetrics()
    m.add({"after_state": {"objects": [{"name": "x", "zone": "left"}]}}, None)
    scores = m.summary()
    assert scores["held_by_accuracy"] is None
    assert scores["stage_goal_met_accuracy"] is None
    assert scores["failure_code_macro_f1"] is None
    m.add({"failure_code": None, "after_state": {"objects": [{"name": "x", "pos_cm": [1, 2, 3]}]}}, {})
    scores = m.summary()
    assert scores["position_coverage"] == 0
    assert scores["pos_l2_cm_mean"] is None and scores["pos_l2_cm_p95"] is None
    assert scores["failure_code_macro_f1"] == 0 and scores["coverage"]["failure_code"] == 0


def test_named_alignment_and_multiclass_macro_f1():
    m = PhysicalMetrics()
    for code, guess in [("A", "A"), ("B", "A"), ("B", "B"), ("B", None)]:
        m.add({"failure_code": code}, {"failure_code": guess})
    assert m.summary()["failure_code_macro_f1"] == pytest.approx((2 / 3 + 1 / 2) / 2, abs=1e-6)
    m.add(
        {"after_state": {"objects": [{"name": "x", "held_by": "left"}, {"name": "y", "held_by": "none"}]}},
        {"after_state": {"objects": [{"name": "y", "held_by": "none"}, {"name": "x", "held_by": "left"}]}},
    )
    assert m.summary()["held_by_accuracy"] == 1


def test_new_labels_only_in_targets(tmp_path):
    gt = label()
    rec = dict(
        gt,
        sample_id="s",
        scene_id="scene",
        task="sort",
        images_before=["prior.jpg"],
        images_after=["future.jpg"],
        branch_type="counterfactual",
        candidate_skills=[
            {"kind": "place", "arm": "left", "failure_code": "SECRET", "recovery_result": "HIDDEN"}
        ],
        transition={
            "outcome_category": "progressed",
            "failure_code": "RETAINED_GRASP",
            "continuation_success": False,
        },
    )
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(rec) + "\n")
    for profile in ("legacy", "physical_facts_v1"):
        dst = tmp_path / profile
        compile_world_state_records(
            [source], dst, tasks=("predict", "compare"), label_profile=profile, val_ratio=0
        )
        rows = list(map(json.loads, (dst / "train_sft.jsonl").read_text().splitlines()))
        assert len(rows) == 2
        for row in rows:
            _, user, assistant = row["messages"]
            target = json.loads(assistant["content"])
            assert "HIDDEN" not in user["content"] and "SECRET" not in user["content"]
            if profile == "legacy":
                assert "physical_facts" not in target
                continue
            assert target["physical_facts"] == gt["physical_facts"]
            assert (
                target["outcome_category"] == "no_visible_change"
                and target["failure_code"] == "RETAINED_GRASP"
            )
            for token in (
                "physical_facts",
                "failure_code",
                "continuation_success",
                "RETAINED_GRASP",
                "SECRET",
                "HIDDEN",
            ):
                assert token not in user["content"]
            if row["task_type"] == "predict":
                assert row["images"] == ["prior.jpg"]


def test_lightweight_imports():
    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, wmllm.eval.state_predict, wmllm.eval.physical_metrics; "
                "assert 'torch' not in sys.modules and not any(k.startswith('wmllm.reward') for k in sys.modules)"
            ),
        ],
        check=True,
    )


@pytest.mark.parametrize(
    ("code", "expected", "outcome"),
    [
        (None, "RETAINED_GRASP", "no_visible_change"),
        ("UNKNOWN_CODE", "UNKNOWN_CODE", "uncertain"),
    ],
)
def test_derived_release_and_unknown_code_preserved(tmp_path, code, expected, outcome):
    rec = dict(
        label(),
        sample_id="s",
        task="sort",
        images_before=["prior.jpg"],
        candidate_skills=[{"kind": "place", "arm": "left"}],
        transition={"outcome_category": "progressed", "failure_code": code},
    )
    source = tmp_path / "records.jsonl"
    source.write_text(json.dumps(rec) + "\n")
    compile_world_state_records(
        [source], tmp_path, tasks=("predict",), label_profile="physical_facts_v1", val_ratio=0
    )
    row = json.loads((tmp_path / "train_sft.jsonl").read_text())
    answer = json.loads(row["messages"][-1]["content"])
    assert answer["failure_code"] == expected
    assert answer["outcome_category"] == outcome
    assert expected not in row["messages"][1]["content"]
