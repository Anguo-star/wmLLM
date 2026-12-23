import json

import pytest
from PIL import Image

from wmllm.dataset.cot import pipeline, review
from wmllm.eval.blind_shortcut import BlindShortcutGate


def write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_plan_execution_and_formal_failure(tmp_path):
    dest = tmp_path / "batch"
    step = {"id": "gate", "op": "blind_gate"}
    for params in (
        {},
        {"dataset": "@bad/x.jsonl"},
        {"dataset": tmp_path / "missing"},
        {"dataset": "bad", "formal_release": 1},
        {"policy_file": "bad"},
    ):
        with pytest.raises(ValueError):
            pipeline.run({"steps": [{**step, **params}]}, dest)
        assert not dest.exists()
    row = {"task": "lift", "candidate_skills": ["wait"], "task_success": True, "parent_episode_id": "P"}
    data = write(tmp_path / "d.jsonl", [row])
    ref = write(tmp_path / "r.jsonl", [dict(row, parent_episode_id="R")])
    recipe = {"steps": [dict(step, dataset=data, reference=ref)]}
    entry = pipeline.run(recipe, dest)["steps"][0]
    assert entry["blind_gate"]["status"] == "insufficient_data"
    assert set(entry["files"]) == {"summary.json", "blind_gate.json"}
    before = entry["blind_gate"]
    write(ref, [row])
    write(data, [dict(row, task="changed")])
    after = BlindShortcutGate().check(data, dest, reference=ref)
    assert all(after[key] != before[key] for key in ("input_digest", "reference_digest"))
    recipe["steps"][0]["formal_release"] = True
    with pytest.raises(ValueError, match="train_eval_group_overlap"):
        pipeline.run(recipe, tmp_path / "blocked")
    assert (
        json.loads((tmp_path / "blocked/run.json").read_text())["steps"][0]["blind_gate"]["status"] == "fail"
    )


def sim(i, success):
    arm = {"position_mm": [i, 1, 2], "quaternion_xyzw": [0, 0, 0, 1], "carriage_mm": 10}
    state = {"objects": [{"name": "cube", "pos_cm": [i, 2, 3]}]}
    return {
        "scene_id": f"S{i}",
        "fork_group_id": f"F{i}",
        "branch_id": str(success),
        "branch_type": "counterfactual",
        "task": "Push",
        "scenario_name": "s",
        "images_before": ["x.jpg"] * 4,
        "before_state": state,
        "arms_before": {"left": arm, "right": arm},
        "ee_delta_execution": {
            "position_unit": "cm",
            "executed_steps": 1,
            "task_success": success,
            "error": None,
            "images_after": ["x.jpg"] * 4,
            "after_state": state,
            "requested_action": {"steps": [{"left": ["move x +1"], "right": ["wait"]}]},
        },
    }


def test_review_mandatory_and_unknown_gt(tmp_path):
    Image.new("RGB", (3, 3)).save(tmp_path / "x.jpg")
    source = write(tmp_path / "sim.jsonl", [sim(1, True)])
    review.main(["--sim", str(source), "--out", str(tmp_path / "dev")])
    a = json.loads((tmp_path / "dev/blind_gate.json").read_text())
    assert a["status"] == "insufficient_data"
    assert BlindShortcutGate().evaluate(tmp_path / "dev/predict.jsonl")["label_coverage"]["known"] == 1
    write(source, [sim(1, None)])
    out = tmp_path / "blocked"
    with pytest.raises(ValueError, match="unknown_ground_truth"):
        review.main(["--sim", str(source), "--formal-release", "--out", str(out)])
    assert json.loads((out / "blind_gate.json").read_text())["input_digest"] != a["input_digest"]
    assert read(out / "review.jsonl") and read(out / "evidence.jsonl")
    from wmllm.dataset.cot.timeline import get_turn

    assert get_turn(out, "S1", "None", 1)["model_visible"]["command"]["steps"]
    assert not list(out.glob("sft*"))


def test_selected_predictions_rechecked_after_approval(tmp_path):
    import random

    Image.new("RGB", (3, 3)).save(tmp_path / "x.jpg")
    rng = random.Random(12)
    # Same public action, distinct visual parents. Select only successes during review.
    rows = [sim(i, y) for i in range(40) for y in rng.sample([True, False], 2)]
    for row in rows:
        row["ee_delta_execution"]["requested_action"]["steps"][0]["left"] = [
            "move x +1" if rng.random() < 0.5 else "move x +2"
        ]
    for i in range(0, len(rows), 2):
        value = rows[i]["ee_delta_execution"]["requested_action"]["steps"][0]["left"][0]
        rows[i + 1]["ee_delta_execution"]["requested_action"]["steps"][0]["left"] = [
            "move x +2" if value == "move x +1" else "move x +1"
        ]
    source = write(tmp_path / "sim.jsonl", rows)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"train": [f"scene:S{i}" for i in range(40)]}))
    args = ["--sim", str(source), "--splits", str(splits)]
    first, second, final = (tmp_path / name for name in ("one", "two", "three"))
    review.main([*args, "--out", str(first)])
    answers = write(
        tmp_path / "answers.jsonl",
        [
            {"author": "a", "input_id": r["input_id"], "answer": "guess"}
            for r in read(first / "predict.jsonl")
        ],
    )
    args.extend(["--answers", str(answers)])
    review.main([*args, "--out", str(second)])
    approvals = write(
        tmp_path / "approve.jsonl",
        [
            {
                "reviewer": "b",
                "proposal_id": r["proposals"][0]["proposal_id"],
                "verdict": "approved",
                "evidence": "ok",
            }
            for r in read(second / "review.jsonl")
            if r["task_success"]
        ],
    )
    with pytest.raises(ValueError, match="selected:"):
        review.main([*args, "--reviews", str(approvals), "--formal-release", "--out", str(final)])
    report = json.loads((final / "blind_gate.json").read_text())
    assert report["input_status"] in ("pass", "warn")
    assert report["selected"]["status"] == "fail"
    assert report["selected"]["sample_count"] == 40
    assert not (final / "sft_chat.jsonl").exists()


def test_policy_preflight_and_reference_to_prepared_questions(tmp_path):
    from wmllm.eval.blind_shortcut import DEFAULT_POLICY

    Image.new("RGB", (3, 3)).save(tmp_path / "x.jpg")
    source = write(tmp_path / "sim.jsonl", [sim(1, False)])
    prepare = {
        "id": "questions",
        "op": "prepare",
        "sim": [source],
        "formal_release": False,
        "blind_gate_policy": DEFAULT_POLICY,
    }
    gate = {
        "id": "check",
        "op": "blind_gate",
        "dataset": "@questions/predict.jsonl",
        "policy_file": DEFAULT_POLICY,
    }
    dest = tmp_path / "pack"
    with pytest.raises(ValueError):
        pipeline.run({"steps": [prepare, dict(gate, policy_file=tmp_path / "bad.yaml")]}, dest)
    assert not dest.exists()
    first, second = pipeline.run({"steps": [prepare, gate]}, dest)["steps"]
    assert first["blind_gate"]["input_digest"] == second["blind_gate"]["input_digest"]
    assert second["blind_gate"]["status"] == "insufficient_data"


def test_compile_checks_emitted_candidate_action_and_prevents_default_label(tmp_path):
    from tools.data.compile_slow_sft_jsonl import compile_world_state_records
    from wmllm.eval.blind_shortcut import DEFAULT_POLICY

    row = {
        "sample_id": "single",
        "task": "lift",
        "images_before": ["before.png"],
        "action_payload": {"steps": [{"left": ["grip +1"]}]},
        "after_state": {},
    }
    path = write(tmp_path / "source.jsonl", [row])
    with pytest.raises(ValueError, match="unknown_ground_truth"):
        compile_world_state_records([path], tmp_path / "blocked", tasks=("predict",), formal_release=True)
    assert not list((tmp_path / "blocked").glob("*sft*"))
    write(path, [dict(row, transition={"outcome_category": "progressed"})])
    dest = tmp_path / "dev"
    compile_world_state_records(
        [path], dest, tasks=("predict",), val_ratio=0, blind_gate_policy=DEFAULT_POLICY
    )
    assert json.loads((dest / "blind_gate.json").read_text())["status"] == "insufficient_data"
    assert "candidate_action" in (dest / "train_sft.jsonl").read_text()


def test_simulate_rejects_tiny_formal_export(tmp_path):
    from wmllm.dataset.cot.simulate import synthesize_dataset
    from wmllm.env.bimanual_code import discover_mujoco_python

    if not discover_mujoco_python():
        pytest.skip("Trossen runtime unavailable")
    with pytest.raises(ValueError, match="insufficient_data"):
        synthesize_dataset(
            tmp_path,
            scenarios=("dual_bin_sort",),
            episodes_per_scenario=1,
            seed_offset=0,
            render_frames=False,
            formal_release=True,
        )
    assert json.loads((tmp_path / "blind_gate.json").read_text())["independent_parent_count"] == 1
    assert read(tmp_path / "world_state_records.jsonl")
    assert not list(tmp_path.glob("sft*.jsonl"))
