import json
import random
import subprocess
import sys

import pytest

from wmllm.eval.blind_shortcut import BlindShortcutGate, load_gate_samples
from wmllm.eval.state_predict import (
    _build_blind_template_lookup,
    _extract_predict_template_key,
)


def pairs(count, *, shortcut=False):
    rng = random.Random(42)
    for i in range(count):
        for y in rng.sample([True, False], 2):
            yield {
                "parent_episode_id": str(i),
                "fork_group_id": f"f{i}",
                "task": "Lift",
                "command": {
                    "steps": [{"left": ["move z +4", "grip -5" if y or not shortcut else "grip +5"]}]
                },
                "task_success": y,
                "intervention_type": str(y),
            }


def test_high_accuracy_shortcut_even_with_noise():
    rows = list(pairs(48, shortcut=True))
    for r in rows[:2]:
        r["task_success"] = not r["task_success"]
    report = BlindShortcutGate().evaluate(rows)
    assert report["status"] == "fail"
    assert report["baselines"]["action_rule"]["accuracy"] == pytest.approx(94 / 96)
    assert report["baselines"]["text_only"]["balanced_accuracy"] > 0.9
    assert report["distribution"]["group_outcomes"]["mixed"] == 48


def test_structure_and_order_are_independent_controls():
    data = list(pairs(32))
    for row in data:
        if row["task_success"]:
            row["command"]["steps"] *= 2
    report = BlindShortcutGate().evaluate(data)
    assert report["status"] == "fail"
    assert report["baselines"]["action_rule"]["pair_contrast_accuracy"] == 1
    ordered = sorted(pairs(40), key=lambda r: (r["parent_episode_id"], r["task_success"]))
    report = BlindShortcutGate().evaluate(ordered)
    assert report["baselines"]["order"]["accuracy"] == 1
    assert report["baselines"]["template"]["accuracy"] == 0.5


def test_visual_only_contrast_and_grouped_cv():
    rows = list(pairs(40))
    for r in rows:
        r["images_before"] = [str(r["task_success"])]
        r["task"] += r["parent_episode_id"]
    report = BlindShortcutGate().evaluate(rows)
    assert report["status"] == "pass"
    assert report["independent_parent_count"] == 40
    assert all(b["accuracy"] == 0.5 for k, b in report["baselines"].items() if k != "order")
    assert report["baselines"]["order"]["accuracy"] <= 0.75
    assert BlindShortcutGate().evaluate(rows[:12])["status"] == "insufficient_data"
    assert BlindShortcutGate().evaluate([])["status"] == "not_applicable"


def test_parent_and_layout_leakage_even_across_transitive_aliases():
    rows = list(pairs(4))
    rows[0]["layout_id"] = "shared"
    rows[2]["source_layout_id"] = "shared"
    assert len({s.group_key for s in load_gate_samples(rows)}) == 3
    for ref in (rows[1], rows[2]):
        report = BlindShortcutGate().evaluate([rows[0]], [dict(ref, fork_group_id="other")])
        assert report["blocking_reasons"] == ["train_eval_group_overlap"]
        assert report["baselines"]["template"]["accuracy"] is None


@pytest.mark.parametrize(
    "field",
    [
        "after_state",
        "images_after",
        "failure_code",
        "stage_goal_met",
        "continuation_success",
        "outcome_category",
        "recovery_result",
    ],
)
def test_future_fields_block_even_small_samples(field):
    row = next(pairs(1))
    row["command"]["steps"][0][field] = 0
    assert BlindShortcutGate().evaluate([row])["blocking_reasons"] == ["future_field_leakage"]
    row["command"]["steps"] = []
    row["task"] += " " + field
    assert BlindShortcutGate().evaluate([row])["status"] == "fail"


@pytest.mark.parametrize("key", ["candidate_skills", "command", "candidate_action"])
def test_public_formats_and_legacy_lookup(key, tmp_path):
    action = [{"kind": "move", "pos_cm": [0, 3, 2]}] if key == "candidate_skills" else {"steps": ["wait"]}
    prompt = "<image>\n" + json.dumps({"task": "x", key: action, "arms": {"left": 2}})
    answer = json.dumps({"outcome_category": "progressed"})
    row = {
        "scene_id": "S",
        "task_type": "predict",
        "task_success": True,
        "messages": [
            {"role": "system", "content": "return failure_code"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": answer},
        ],
    }
    path = tmp_path / "predict.jsonl"
    path.write_text(json.dumps(row))
    (sample,) = load_gate_samples(path)
    assert sample.public_action == action and sample.ground_truth is True
    if key == "candidate_skills":
        template = _extract_predict_template_key(prompt)
        assert "pos_cm" not in template
        assert _build_blind_template_lookup(path) == {template: answer}


def test_cli_and_light_import(tmp_path):
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(map(json.dumps, pairs(40))))
    subprocess.run([sys.executable, "-m", "wmllm.eval", "blind-shortcut", "--dataset", str(path)], check=True)
    assert json.loads((tmp_path / "blind_gate.json").read_text())["status"] == "pass"
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
import wmllm.eval.blind_shortcut
import wmllm.eval.state_predict
import wmllm.dataset.cot.timeline
assert not any(k.split('.')[0] in ('torch', 'mujoco') or k.startswith('wmllm.reward') for k in sys.modules)
""",
        ],
        check=True,
    )


def test_explicit_reference_and_warn_thresholds():
    train = [
        dict(r, parent_episode_id="ref" + r["parent_episode_id"], fork_group_id="ref" + r["fork_group_id"])
        for r in pairs(40, shortcut=True)
    ]
    data = list(pairs(40, shortcut=True))
    for item in data[:20]:
        item["task_success"] = not item["task_success"]
    report = BlindShortcutGate().evaluate(data, train)
    assert report["status"] == "fail"
    assert report["blocking_reasons"] == ["max_gain_over_majority"]
    assert "max_balanced_accuracy" in report["warnings"]
    assert report["baselines"]["template"]["accuracy"] == 0.75
    for item in data[20:28]:
        item["task_success"] = not item["task_success"]
    report = BlindShortcutGate().evaluate(data, train)
    assert report["status"] == "warn"
    assert "max_gain_over_majority" in report["warnings"]


@pytest.mark.parametrize(
    "task,actions",
    [
        ("release", ["grip +5", "grip -5"]),
        ("release", ["grip +5", "wait"]),
        ("move", ["move x +1", "move x 0"]),
    ],
)
def test_explicit_action_predicates(task, actions):
    data = list(pairs(40))
    for row in data:
        row.update(task=task, command={"steps": [{"left": [actions[int(not row["task_success"])]]}]})
    report = BlindShortcutGate().evaluate(data)
    assert report["baselines"]["action_rule"]["accuracy"] == 1


def test_exact_gain_limit_does_not_fail_due_to_float_subtraction():
    def fixture(prefix):
        rows = []
        for i in range(50):
            label = i < 30
            signal = label if i % 5 else not label
            rows.append(
                {
                    "task": "lift",
                    "command": {"steps": ["grip -1" if signal else "grip +1"]},
                    "task_success": label,
                    "parent_episode_id": prefix + str(i),
                }
            )
        random.Random(11).shuffle(rows)
        return rows

    report = BlindShortcutGate().evaluate(fixture("eval"), fixture("train"))
    assert report["baselines"]["action_rule"]["gain_over_majority"] == 0.20
    assert report["status"] == "warn"
