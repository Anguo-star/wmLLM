"""Real MuJoCo subprocess rollouts. Teacher I/O is exclusively a local fixture."""

import base64
import json
from contextlib import closing
from pathlib import Path

import pytest

from wmllm.agent.backends import InvokeResult, TokenUsage
from wmllm.dataset.cot import generate, pipeline
from wmllm.dataset.cot.core.codec import iter_jsonl
from wmllm.dataset.cot.core.contracts import ReplayError
from wmllm.dataset.cot.forks import trossen_snapshot_hash
from wmllm.dataset.cot.validation.generate import (
    check_layouts,
    compact,
    paired_success,
    prediction_metrics,
)
from wmllm.dataset.fineart_fast import CAMERAS
from wmllm.env.bimanual_code import discover_mujoco_python

pytestmark = pytest.mark.skipif(not discover_mujoco_python(), reason="Trossen runtime unavailable")
RECIPE = Path("configs/data/cot/recipes/generate_pilot.yaml")
OPEN = {"left_gripper": {"width": 4.4}}
RETREAT = {"left_arm": {"z": 9}}
EASE_GRIP = {"right_gripper": {"width": 1.4}}
APPROACH = {"left_arm": {"x": 5.66, "y": -4.32, "z": -6.32}, "right_arm": {"x": 5.66, "y": 4.19, "z": -7.72}}
DRAWER = [
    dict(APPROACH, left_gripper={"width": -6.4}),
    APPROACH,
    APPROACH,
    {"left_arm": {"z": -4.5}, "right_arm": {"z": -4.0}, "right_gripper": {"width": -5.2}},
    {"right_arm": {"y": -5.0}},
    {"right_arm": {"y": -5}},
]


@pytest.fixture(scope="module")
def env():
    with closing(generate.simulator()) as worker:
        yield worker


def start(env, scenario="dual_bin_sort", seed=61006, **kwargs):
    data = env._call("start", {"scenario": scenario, "seed": seed, **kwargs})
    obs = data["observation"]
    assert obs["state_hash"] == data["start_state_hash"]
    assert list(obs["frames"]) == [k for k, _ in CAMERAS]
    assert all(base64.b64decode(frame).startswith(b"\xff\xd8") for frame in obs["frames"].values())
    return data


def execute(env, *actions, final=False):
    result = env._call("execute", {"actions": list(actions), "final": final})
    assert len(result["observation"]["frames"]) == 4
    assert result["observation"]["state_hash"] == result["stop_state_hash"]
    return result


def test_physical_rotation_measured_origin_hold_and_preload(env):
    start(env)
    move = {"left_arm": {"x": 1.5, "roll": 0.035, "pitch": -0.04, "yaw": 0.06}}
    result = execute(env, {**move, "left_gripper": {"width": -7.2}}, move, {}, {}, {}, {})
    assert result["feedback"]["status"] == "ok" and result["feedback"]["executed_steps"] == 6
    for i, record in enumerate(result["step_records"]):
        assert record["physics_ticks"] > 0 and record["completed"] and record["advanced"]
        assert record["commanded_state"]["left_gripper"]["width"] == 0
        assert "frames" not in record
        if i:
            assert result["step_records"][i - 1]["after_state"] == record["before_state"]
        for key in ("x", "roll", "pitch", "yaw"):
            before = record["before_state"]["left_arm"][key]
            delta = move["left_arm"][key] if i < 2 else 0
            assert record["commanded_state"]["left_arm"][key] == pytest.approx(before + delta, abs=1e-12)
            if i == 0:
                assert abs(record["after_state"]["left_arm"][key] - before) > 0.001


def test_open_only_prediction_without_contact(env):
    start(env)
    assert execute(env, {"left_gripper": {"width": -4.4}})["feedback"]["status"] == "ok"
    result = execute(env, OPEN)
    assert prediction_metrics([OPEN], result["measured_outcomes"])["tolerant_match"]


@pytest.mark.parametrize("bad", [{"right_gripper": {"width": 2}}, {"right_arm": {"x": 30, "y": 30, "z": 30}}])
def test_atomic_rejection_and_prefix_truncation(env, bad):
    initial = start(env)
    result = execute(env, {"left_arm": {"x": 1}, **bad}, {"left_arm": {"x": 3}})
    assert result["stop_state_hash"] == initial["start_state_hash"]
    assert result["feedback"]["status"] == "error"
    assert result["feedback"]["failed_arms"] == ["right"]
    assert result["feedback"]["skipped_steps"] == 2 and not result["measured_outcomes"]
    (record,) = result["step_records"]
    assert record["attempted"] and not record["advanced"] and not record["completed"]
    assert record["before_state"] == record["after_state"] and record["physics_ticks"] == 0
    assert ("carriage" if "right_gripper" in bad else "unreachable") in record["error_code"]
    result = execute(env, {}, bad, {})
    assert result["feedback"]["executed_steps"] == 1 and len(result["step_records"]) == 2
    assert result["step_records"][0]["end_state_hash"] == result["stop_state_hash"]


@pytest.mark.parametrize(
    "scenario,checkpoint",
    [
        ("dual_bin_sort", "first_skill"),
        ("hold_and_pull", "before_grasp"),
        ("obstacle_deconfliction", "first_skill"),
        ("simultaneous_lift", "before_grasp"),
    ],
)
def test_reference_prefix_is_private_and_loaded_drive_is_retained(env, scenario, checkpoint):
    data = start(env, scenario, 61005, start="checkpoint_takeover", checkpoint=checkpoint)
    assert data["prefix_steps"] > 0 and "reference_steps" not in data
    width = data["observation"]["state"]["left_gripper"]["width"]
    if scenario == "simultaneous_lift":
        assert width > 7
    if scenario == "dual_bin_sort":
        assert width > 2.01
        result = execute(env, {"left_arm": {"z": 0.5}}, {})
        assert all(
            step["commanded_state"]["left_gripper"]["width"] == pytest.approx(2.0)
            for step in result["step_records"]
        )


@pytest.mark.parametrize("seed", [61006, 61007])
def test_verified_failure_pair(env, seed):
    data = start(env, seed=seed, start="failure_recovery", intervention="retained_grasp")
    pair = data["pair"]
    assert trossen_snapshot_hash(pair["canonical_snapshot"]) == data["start_state_hash"] == pair["f_hash"]
    assert pair["failure_code"] == "RETAINED_GRASP" and pair["B"]["task_success"] is False
    result = execute(env, OPEN)
    assert result["task_success"] and paired_success(result["pair"])
    assert result["pair"]["C"]["start_state_hash"] == result["stop_state_hash"]
    assert result["pair"]["C"]["end_state_hash"] != result["stop_state_hash"]
    # Settling the released cube must not pry open the opposite loaded jaw.
    assert "right_gripper" not in result["measured_outcomes"][0]
    assert prediction_metrics([OPEN], result["measured_outcomes"])["tolerant_match"]
    pair = result["pair"]
    for branch, key, bad in [
        ("A", "task_success", False),
        ("A", "error_code", "IK_UNREACHABLE"),
        ("B", "error_code", "OUT_OF_RANGE"),
        ("B", "start_state_hash", "0" * 64),
        ("B", "end_state_hash", ""),
        ("B", "end_state_hash", "fake"),
        ("R", "start_state_hash", "a" * 64),
        ("C", "error_code", "IK_UNREACHABLE"),
        ("C", "mode", "teacher_end_to_end"),
        ("C", "task_success", 1),
    ]:
        assert not paired_success({**pair, branch: {**pair[branch], key: bad}})
    assert not paired_success({key: value for key, value in pair.items() if key != "A"})
    for invalid in ("", "same but invalid", None):
        assert not paired_success({**pair, **{k: dict(pair[k], remaining_plan_id=invalid) for k in "BC"}})
    result["pair"]["C"]["remaining_plan_id"] = "different"
    assert not paired_success(result["pair"])


def test_teacher_completes_both_bins_without_repeating_suffix(env):
    start(env, seed=61007, start="failure_recovery", intervention="retained_grasp")
    # First pilot rollout. Each predicted outcome matched its requested delta.
    moves = [
        {"left_gripper": {"width": 4.6}, "right_arm": {"x": -1.5, "y": -9.5}},
        {"left_arm": {"z": 8}, "right_arm": {"y": -1.5, "z": -6}},
        {"left_arm": {"z": 5}, "right_arm": {"z": -4.5}},
        {"right_gripper": {"width": 4.9}},
        {"right_arm": {"z": 9}},
    ]
    result = execute(env, *moves)
    pair, stop = result["pair"], result["stop_state_hash"]
    assert result["feedback"]["status"] == "ok" and result["stage_progress"] == 1.0
    assert result["task_success"] and paired_success(pair)
    assert all("right_gripper" not in step for step in result["measured_outcomes"][:3])
    assert prediction_metrics(moves, result["measured_outcomes"])["tolerant_match"]
    assert pair["C"] == {
        "mode": "teacher_end_to_end",
        "remaining_plan_id": None,
        "start_state_hash": stop,
        "end_state_hash": stop,
        "error_code": None,
        "task_success": True,
    }
    assert not paired_success(dict(pair, C=dict(pair["C"], remaining_plan_id=pair["B"]["remaining_plan_id"])))
    assert not paired_success(dict(pair, f_hash=stop))
    for branch, field, value in (
        ("B", "task_success", 0),
        ("R", "stage_goal_met", 1),
        ("C", "task_success", 1),
        ("R", "start_state_hash", stop),
        ("C", "start_state_hash", pair["f_hash"]),
        ("C", "end_state_hash", pair["f_hash"]),
    ):
        assert not paired_success({**pair, branch: {**pair[branch], field: value}})


@pytest.mark.parametrize("complete", [True, False])
def test_teacher_retains_control_after_moving_right_arm(env, complete):
    start(env, seed=61006, start="failure_recovery", intervention="retained_grasp")
    first = execute(env, {"left_gripper": {"width": 4.0}, "right_arm": {"y": -10.0, "z": -2.0}})
    assert first["pair"]["R"]["stage_goal_met"] and not first["task_success"]
    assert "C" not in first["pair"] and not paired_success(first["pair"])
    moves = [
        {"left_arm": {"z": 8}, "right_arm": {"y": -3, "z": -5}},
        {"right_arm": {"z": -4}},
        {"right_gripper": {"width": 4.9}},
        {"right_arm": {"z": 9}},
    ]
    result = execute(env, *(moves if complete else [{}]), final=True)
    assert result["step_records"][0]["start_state_hash"] == first["stop_state_hash"]
    if complete:
        assert result["pair"]["C"]["start_state_hash"] == result["pair"]["C"]["end_state_hash"]
        assert result["pair"]["C"]["remaining_plan_id"] is None
    else:
        assert "C" not in result["pair"]
    assert result["task_success"] is complete
    assert paired_success(result["pair"]) is complete


def test_unsupported_placement_and_early_goal(env):
    data = start(env, start="failure_recovery", intervention="unsupported_placement")
    assert data["pair"]["failure_code"] == "UNSUPPORTED_PLACEMENT"
    assert data["pair"]["f_hash"] == data["observation"]["state_hash"]
    # Regrasp the dropped cube and lower it to make a supported release.
    repair = [
        {
            "left_arm": {"roll": 0.0035, "pitch": 0.0017, "yaw": -0.0035, "x": 0.01, "y": -0.04, "z": -0.2},
            "left_gripper": {"width": 0.21},
        },
        {
            "left_arm": {"roll": 0.0768, "pitch": 0.0297, "yaw": -0.0489, "z": -9.2},
            "left_gripper": {"width": -5.2},
        },
        {"left_arm": {"roll": -0.1484, "pitch": -0.0384, "yaw": 0.0471, "z": 7.75}},
        {"left_arm": {"roll": -0.0297, "yaw": -0.0017, "z": 7.75}},
        {"left_arm": {"roll": 0.1047, "pitch": 0.0175, "yaw": 0.0052, "x": -0.02, "y": 0.08, "z": -6.3}},
        {
            "left_arm": {"roll": 0.0716, "pitch": 0.0279, "yaw": -0.0471, "z": -9.2},
            "left_gripper": {"width": 5.2},
        },
        {"left_arm": {"roll": -0.1641, "pitch": -0.0401, "yaw": 0.0471, "z": 9.0}},
    ]
    recovered = execute(env, *repair)
    assert recovered["feedback"]["status"] == "ok" and paired_success(recovered["pair"])
    start(env, "hold_and_pull")
    result = execute(env, *DRAWER, {})
    assert result["task_success"] and result["feedback"]["status"] == "ok"
    assert result["feedback"]["skipped_steps"] == 0 and len(result["step_records"]) == 7
    assert result["step_records"][-1]["action"] == {} and len(result["measured_outcomes"]) == 7


def test_final_physical_state_overrides_transient_success(env):
    start(env, "hold_and_pull")
    result = execute(env, *DRAWER, {"right_arm": {"y": 5}})
    assert result["feedback"]["status"] == "ok" and result["feedback"]["executed_steps"] == 7
    assert not result["task_success"] and result["stage_progress"] < 1


def test_preview_holdout_hash_collision_without_models(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(generate, "create_invoker", lambda *a, **kw: pytest.fail("unexpected live invoker"))
    pipeline.main(["--preview", "--recipe", str(RECIPE), "--out", str(tmp_path / "unused")])
    assert "9 局" in capsys.readouterr().out and not (tmp_path / "unused").exists()
    for name in ("hold_and_pull", "simultaneous_lift"):
        hashes = generate._layouts(name, (61004,))
        assert hashes["61004"] == hashes["13042"]
        with pytest.raises(ValueError, match="13042"):
            check_layouts([{"scenario": name, "seed": 61004}], {name: hashes})


def test_same_layout_release_and_retreat_in_actions_and_rollout(tmp_path):
    from wmllm.dataset.cot.audit.generate import export

    step = json.loads(RECIPE.read_bytes())["steps"][0]
    job = dict(step["jobs"][7], request_mode="action")
    jobs = [dict(job, next_mode="actions"), dict(job, id="paired-rollout", next_mode="rollout")]
    options = generate.prepare({"model": step["model"], "jobs": jobs, "max_turns": 2})
    seen = []

    class Fixture:
        backend = "offline_fixture"
        mode = "single_call"

        def invoke(self, request):
            user = request.messages[1]["content"]
            seen.append(request)
            if "Executed prefix" not in user:
                plan = {"subtask": "Maintain contact", "action": EASE_GRIP}
                reason = (
                    "The right jaw is at 2.1 cm around a cube roughly 3.6 cm wide. Ease the squeeze "
                    "by 1.4 cm to maintain contact before releasing the left cube over its bin."
                )
            else:
                moves = [OPEN, RETREAT]
                plan = {"subtask": "Release and withdraw"}
                if 'Return a "rollout"' in user:
                    plan["rollout"] = [{"action": move, "outcome": move} for move in moves]
                else:
                    plan["actions"] = moves
                reason = (
                    "The left cube is still between the fingers. Open the left jaw by 4.4 cm before "
                    "raising the wrist by 9 cm so it clears the rim without pulling the cube out."
                )
            raw = f"<think>{reason}</think>\n\n" + compact(plan)
            return InvokeResult(
                text=raw,
                data={"think": reason if raw != "invalid" else raw, "action_json": compact(plan)},
                usage=TokenUsage(input_tokens=50, output_tokens=20),
            )

    generate._collect(options, tmp_path, lambda *a, **kw: Fixture())
    summary = export(tmp_path, tmp_path)
    rows = list(iter_jsonl(tmp_path / "turns.jsonl"))
    assert len(seen) == len(rows) == 4 and seen[0] == seen[2]
    assert rows[0]["calls"][0]["request_digest"] != rows[2]["calls"][0]["request_digest"]
    assert len(list((tmp_path / "responses").glob("*.json"))) == 4
    assert summary["distribution_summary"]["accepted"] == 2
    assert {r["split_group_id"] for r in rows} == {r["layout_hash"] for r in rows} == {options["layouts"][0]}
    assert rows[0]["episode_id"] == "dual_bin_sort_s61007_failure_recovery_action"
    assert rows[2]["episode_id"] == "paired-rollout"
    for row in rows[1::2]:
        assert row["feedback_in"] == {}
        for prompt in (row["messages"], row["fast_messages"]):
            assert "Executed prefix" in prompt[1]["content"] and "Feedback:" not in prompt[1]["content"]
        run = row["execution"]
        receipt = run["feedback"]
        assert receipt["status"] == "ok" and receipt["skipped_steps"] == 0
        assert receipt["executed_steps"] == receipt["planned_steps"] == len(run["measured_outcomes"]) == 2
        assert [s["action"] for s in run["step_records"]] == [OPEN, RETREAT]
        assert run["task_success"] and paired_success(run["pair"])
        stop = run["step_records"][-1]["end_state_hash"]
        assert row["stop_observation"]["state_hash"] == stop == run["pair"]["C"]["start_state_hash"]
        assert row["supervision"]["loss"] and not row["eligibility"]["reasons"]
    assert rows[-1]["teacher_reply"]["predicted_outcomes"] == [OPEN, RETREAT]
    release = rows[-1]["execution"]["measured_outcomes"][0]
    assert release["right_arm"]["z"] == -0.1
    assert prediction_metrics([OPEN], [release])["tolerant_match"]
    assert rows[-1]["prediction_metrics"]["tolerant_match"]
    for name in ("sft_cot", "fast_measured_rollout"):
        candidates = list(iter_jsonl(tmp_path / f"candidates/{name}.jsonl"))
        assert [c["episode_id"] for c in candidates] == [r["episode_id"] for r in rows]
        assert all(c["split_group_id"] == options["layouts"][0] for c in candidates)
        if name == "sft_cot":
            assert [c["messages"][-1]["content"] for c in candidates] == [
                r["teacher_reply"]["raw_text"] for r in rows
            ]


def test_metered_fixture_replay_and_views(tmp_path, monkeypatch):
    """Three physical successes, one failure, no external model."""
    step = json.loads(RECIPE.read_bytes())["steps"][0]
    jobs = [step["jobs"][i] for i in (6, 8, 0, 7)]
    options = generate.prepare(
        {
            "jobs": jobs,
            "max_turns": 1,
            "workers": 3,
            "slots": 2,
            "initial_slots": 2,
            "model": step["model"],
            "max_steps_per_turn": 16,
        }
    )
    seen = []

    class Fixture:
        backend = "offline_fixture"
        mode = "single_call"

        def invoke(self, request):
            user = request.messages[1]["content"]
            seen.append(user)
            assert len(request.frames) == 4 and "world_state" not in user and "6100" not in user
            if "Feedback: " in user:
                assert user.count("Feedback: ") == 1 and '"status":"error"' in user
                assert "8.8" not in user
                reply = {"subtask": "Brace and pull", "actions": DRAWER}
                paragraphs = (
                    "The opening attempt was rejected and the right jaw remains open.",
                    "Pulling without support would slide the base.",
                    "Close the left hand, press down 4.5 cm and pull twice by 5 cm with the right.",
                    "These pulls should clear the required 7 cm.",
                )
            elif 'Return a "rollout"' in user:
                action = {**OPEN, **EASE_GRIP}
                reply = {"subtask": "Release the cube", "rollout": [{"action": action, "outcome": action}]}
                paragraphs = (
                    "The left fingers surround a block above the bin.",
                    "Lifting now could carry the block away.",
                    "Open the left grip by 4.4 cm and ease the right by 1.4 cm to about 3.5 cm.",
                    "This releases the block while keeping contact with the other cube.",
                )
            elif "Return one step" in user:
                reply = {"subtask": "Release the blue cube", "action": OPEN}
                paragraphs = (
                    "The left hand is at the bin and the cube is still between the fingers.",
                    "Raising it before opening would carry it away.",
                    "Widen the left grip by 4.4 cm without moving the arm.",
                    "This lets the cube settle in the bin.",
                )
            else:
                reply = {"subtask": "Observe", "actions": [{}]}
                paragraphs = (
                    "The table and both hands are visible.",
                    "A 2 cm shift now could strike the edge because clearance is uncertain.",
                    "Hold both arms still for one cycle.",
                    "Check the next wrist reading for clearance.",
                )
            assert request.schema["required"] == ["think", "action_json"]
            data = {"think": " ".join(paragraphs), "action_json": compact(reply)}
            return InvokeResult(
                text=compact(data),
                data=data,
                usage=TokenUsage(input_tokens=100, cached_input_tokens=20, output_tokens=50),
                backend=self.backend,
            )

    root = tmp_path / "run"
    monkeypatch.setattr(generate, "create_invoker", lambda *a, **kw: pytest.fail("unexpected live invoker"))
    root.mkdir()
    generate._collect(options, root, lambda *a, **kw: Fixture())
    from wmllm.dataset.cot.audit.generate import export

    summary = export(root, root)
    assert len(seen) == 4
    rows = list(iter_jsonl(root / "turns.jsonl"))
    assert len(rows) == 5 and rows[1]["injected_fault"] and not rows[1]["supervision"]["loss"]
    assert rows[0]["trajectory_subcategory"] == "failure_recovery_success"
    assert rows[2]["trajectory_subcategory"] == "feedback_self_correction_success"
    assert rows[3]["trajectory_category"] == "failed_or_quarantined"
    assert rows[4]["eligibility"]["tolerant_rollout_pass"]
    assert not rows[4]["eligibility"]["strict_rollout_pass"]
    assert summary["per_accepted_trajectory"]["total_tokens"] == 200
    assert summary["billing"]["live"]["weighted_credits"] == 1324
    assert len(list(iter_jsonl(root / "audit/rejected.jsonl"))) == 2
    slow = list(iter_jsonl(root / "candidates/sft_cot.jsonl"))
    fast = list(iter_jsonl(root / "candidates/fast_measured_rollout.jsonl"))
    assert len(slow) == len(fast) == 3
    assert rows[4]["teacher_reply"]["predicted_outcomes"] == [{**OPEN, **EASE_GRIP}]
    assert '"width":4.4' in slow[-1]["messages"][-1]["content"]
    assert '"width":3.4' in fast[-1]["messages"][-1]["content"]
    for s, f, source in zip(slow, fast, (rows[0], rows[2], rows[4]), strict=True):
        assert s["messages"][-1]["content"] == source["teacher_reply"]["raw_text"]
        assert all((root / "candidates" / img).is_file() for img in s["images"])
        rollout = json.loads(f["messages"][-1]["content"])["rollout"]
        assert [p["outcome"] for p in rollout] == source["execution"]["measured_outcomes"]
    html = (root / "report.html").read_text()
    assert "data:image/jpeg;base64," in html and "&lt;think&gt;" in html and "<script" not in html
    table = html.split("在线慢思考蒸馏与事后标注对比</h2>")[1].split("</table>")[0]
    for value in ("基线 A", "基线 B", "130k–260k", "65–70", "350k–700k", "3.41M", "本批/基线额度"):
        assert value in table
    assert str(tmp_path) not in html and "ljx" not in table
    assert json.loads((root / "manifest.json").read_bytes())["version"] == "generate_v2"
    assert summary["distribution_summary"]["recovery_modes"] == {
        "paired_recovery": 2,
        "teacher_end_to_end": 0,
    }
    assert summary["direct_per_accepted_trajectory"]["total_tokens"] == 150
    assert sum(summary["distribution_summary"]["behaviors"].values()) == 4
    assert summary["distribution_summary"]["behavior_kinds"]["failed_or_quarantined"]["actions"] == {
        "trajectories": 1,
        "supervised_turns": 0,
    }
    assert html.count("<section ") == 8 and html.count('<details class="episode ') == 4
    for phrase in (
        "<noscript>",
        "<svg",
        "stroke-dasharray",
        "具身五维",
        "事后打标（ljx）字段拼接 SFT 示例",
        "自然推理反模板质量核验表",
        "未纳入训练 · 原始采集记录",
        "私有物理真值区",
        "candidates/sft_cot.jsonl",
        "candidates/fast_measured_rollout.jsonl",
        "audit/episode_actions_view.jsonl",
        "任务族 × 最终行为",
        "任务族 × 任务起点",
        "任务族 × 输出形式",
        "最终行为 × 输出形式",
        "冻结后缀终态 C",
        "模型预测变化",
        "合格轨迹直接均值",
        "全口径均值",
        "#b4:checked",
        "#pass:checked",
        "loss=False",
    ):
        assert phrase in html
    assert "http://" not in html and "https://" not in html
    inputs = set()
    for reference, row in zip(slow, (rows[0], rows[2], rows[4]), strict=True):
        for path, (camera, _) in zip(reference["images"], CAMERAS, strict=True):
            data = (root / "candidates" / path).read_bytes()
            assert data == base64.b64decode(row["observation"]["frames"][camera])
            inputs.add(data)
    for key in ("stop_observation", "c_observation"):
        for image in rows[0][key]["frames"].values():
            assert image in html
            assert base64.b64decode(image) not in inputs
    assert "c_observation" not in compact(slow) + compact(fast)
    replay = generate.prepare({"stage": "replay", "source": root})
    again = tmp_path / "replay"
    result = generate.execute(replay, again)
    assert result["batch"]["live_calls"] == 0 and result["batch"]["replayed_calls"] == 4
    assert result["billing"]["replayed"]["total_tokens"] == 600
    assert result["posthoc_comparison"]["baselines"]["A"]["wall_seconds_ratio"] is None
    assert (again / "candidates/sft_cot.jsonl").read_bytes() == (
        root / "candidates/sft_cot.jsonl"
    ).read_bytes()
    for operation in ("report", "export"):
        dest = tmp_path / operation
        mirror = tmp_path / "wm_plan" / f"{operation}.html"
        generate.main([operation, "--source", str(root), "--out", str(dest), "--mirror-html", str(mirror)])
        assert mirror.read_bytes() == (dest / "report.html").read_bytes()
        assert (dest / "report.html").read_text() == html
    _check_rethink(root, tmp_path, monkeypatch)
    original = (root / "turns.jsonl").read_bytes()
    from wmllm.dataset.cot.audit.generate import _verified

    image_path = root / "candidates" / slow[0]["images"][0]
    observed = image_path.read_bytes()
    image_path.write_bytes(base64.b64decode(rows[0]["c_observation"]["frames"]["cam_high"]))
    with pytest.raises(ValueError, match="Exported image"):
        _verified(root)
    image_path.write_bytes(observed)

    def reject_change(change, match):
        edited = json.loads(original.splitlines()[0])
        change(edited)
        (root / "turns.jsonl").write_bytes(compact(edited).encode() + b"\n" + original.split(b"\n", 1)[1])
        with pytest.raises(ValueError, match=match):
            _verified(root)
        (root / "turns.jsonl").write_bytes(original)

    for field in ("messages", "fast_messages"):
        for index in (0, 1):

            def change_message(row, field=field, index=index):
                row[field][index]["content"] += " The cube will be in the left bin."

            reject_change(change_message, "Unsafe supervision context")
    for future in ("stop_observation", "c_observation"):

        def swap_images(row, future=future):
            row["observation"]["frames"] = row[future]["frames"]

        reject_change(swap_images, "camera evidence")
    reject_change(lambda r: r.pop("c_observation"), "final observation")
    reject_change(lambda r: r["c_observation"].update(state_hash=r["start_state_hash"]), "final observation")
    reject_change(lambda r: r["feedback_in"].update(status="error"), "settings or feedback")
    rows[-1]["teacher_reply"]["predicted_outcomes"][0]["left_gripper"]["width"] = 3.8
    (root / "turns.jsonl").write_text("\n".join(map(compact, rows)) + "\n")
    with pytest.raises(ValueError, match="Teacher reply changed"):
        generate.main(["report", "--source", str(root), "--out", str(tmp_path / "changed")])
    (root / "turns.jsonl").write_bytes(original)
    next((root / "responses").glob("*.json")).unlink()
    with pytest.raises(ReplayError):
        generate.execute(replay, tmp_path / "missing")


def _check_rethink(root, tmp_path, monkeypatch):
    from wmllm.dataset.cot.audit.generate import _verified
    from wmllm.dataset.cot.core.codec import file_sha256

    def forbidden(*args, **kwargs):
        pytest.fail("rethink must not create a simulator or a real model")

    calls = []

    class Reasoner:
        backend = "offline_fixture"
        mode = "single_call"

        def invoke(self, request):
            calls.append(request)
            assert request.schema["required"] == ["think"]
            user = request.messages[-1]["content"]
            if "Feedback:" in user:
                reason = (
                    "The rejected opening left the right fingers apart. Keeping the cabinet pressed "
                    "down with the left hand should keep it from following the two 5 cm pulls."
                )
            else:
                reason = (
                    "The blue cube is between the left jaws inside the bin. Opening by 4.4 cm "
                    "should remove the squeeze so the floor can support it before withdrawal."
                )
            if len(calls) == 1:
                reason += " S₈."
            if len(calls) == 2:
                reason += " A subsequent observation is needed."
            return InvokeResult(
                text=reason, data={"think": reason}, usage=TokenUsage(input_tokens=9, output_tokens=6)
            )

    with monkeypatch.context() as local:
        local.setattr(generate, "simulator", forbidden)
        local.setattr(generate, "create_invoker", forbidden)
        options = generate.prepare({"stage": "rethink", "source": root, "model": "codex:gpt-6.3-astra"})
        assert generate.preview_rethink(options)["pending_turns"] == 3
        dest = tmp_path / "aligned"
        factory = lambda *a, **kw: Reasoner()
        summary = generate.execute(options, dest, allow_models=True, factory=factory)
        assert len(calls) == 5 and calls[0].frames == calls[1].frames == calls[2].frames
        assert "state numbering" in calls[1].messages[1]["content"]
        assert "stock observation ending" in calls[2].messages[1]["content"]
        assert summary["rethink"]["billing"]["live"]["total_tokens"] == 75
        assert summary["billing"]["live"]["total_tokens"] == 600
        assert not (dest / "turns.jsonl").exists()
        path = dest / "revision_manifest.json"
        manifest = json.loads(path.read_bytes())
        assert manifest["source_manifest_sha256"] == file_sha256(root / "manifest.json")
        assert manifest["source_turns_sha256"] == file_sha256(root / "turns.jsonl")
        assert (dest / "audit/rejected.jsonl").read_bytes() == (root / "audit/rejected.jsonl").read_bytes()
        views = list(iter_jsonl(dest / "audit/episode_actions_view.jsonl"))
        assert len(views) == 5 and all(r["reasoning_version"] == "natural_v2" for r in views)
        html = (dest / "report.html").read_text()
        assert "固定控制 JSON 逐字节一致" in html and "3/3" in html and "12/12" in html
        assert "RoboDojo" in html and "FineART" in html and "试抬验真" in html and "[assistant]" in html
        showcase = html.partition('<section id="showcase">')[2].partition("</section>")[0]
        assert "未纳入训练" not in showcase and showcase.count("监督入选") == 3
        for kind in ("sft_cot", "fast_measured_rollout"):
            a, b = (iter_jsonl(folder / f"candidates/{kind}.jsonl") for folder in (root, dest))
            for orig, revised in zip(a, b, strict=True):
                assert orig["images"] == revised["images"] and orig["messages"][:2] == revised["messages"][:2]
                body = lambda r: r["messages"][-1]["content"].partition("</think>\n\n")[-1]
                assert body(orig) == body(revised)
        for stage in ("export", "report"):
            out = tmp_path / f"recheck-{stage}"
            generate.main([stage, "--source", str(dest), "--out", str(out)])
            assert html == (out / "report.html").read_text()
        resumed = generate.execute(
            dict(options, resume_from=dest),
            tmp_path / "resumed",
            allow_models=True,
            factory=factory,
        )
        assert len(calls) == 5 and resumed["rethink"]["billing"]["replayed"]["calls"] == 5

        ledger = dest / "reasoning_revisions.jsonl"
        original = ledger.read_bytes()
        for field, error in [
            ("fixed_action_json", "Fixed action"),
            ("raw_text", "Fixed action"),
            ("image_sha256", "public images"),
            ("request_digest", "request digest"),
            ("think", "Revised reasoning"),
        ]:
            rows = list(iter_jsonl(ledger))
            drawer = next(r for r in rows if "5.0" in r["fixed_action_json"])
            if field == "think":
                drawer["raw_text"] = drawer["raw_text"].replace("<think>", "<think>S8 ")
            elif field == "image_sha256":
                drawer[field][0] = "a" * 64
            elif field == "request_digest":
                drawer[field] = "a" * 64
            else:
                drawer[field] = drawer[field].replace("5.0", "5")
            ledger.write_text("\n".join(map(compact, rows)) + "\n")
            # Recomputing a file hash alone must never bypass the independent checks.
            path.write_text(compact(dict(manifest, revisions_sha256=file_sha256(ledger))))
            with pytest.raises(ValueError, match=error):
                _verified(dest)
            ledger.write_bytes(original)
        path.write_text(compact(dict(manifest, source_turns_sha256="f" * 64)))
        with pytest.raises(ValueError, match="source fingerprint"):
            _verified(dest)


@pytest.mark.parametrize(
    "folder, version, count, accepted",
    [
        ("sim_distill_pilot_v3_20261230/pilot", "distill_v1", 33, 7),
        ("sim_generate_batch1_20261230/batch1", "generate_v1", 191, 73),
    ],
)
def test_historical_collection_replay(tmp_path, monkeypatch, folder, version, count, accepted):
    from wmllm.dataset.cot.audit.generate import _verified
    from wmllm.dataset.cot.core.codec import file_sha256

    root = Path("work") / folder
    if not root.exists():
        pytest.skip("Archived collection is not installed")
    monkeypatch.setattr(generate, "create_invoker", lambda *a, **kw: pytest.fail("live model"))
    before = file_sha256(root / "turns.jsonl")
    rows = _verified(root, generate._legacy_controls(root))
    assert len(rows) == count and sum(r["supervision"]["loss"] for r in rows) == accepted
    options = generate.prepare({"stage": "replay", "source": root}, preflight=False)
    assert options["version"] == version
    out = tmp_path / "offline"
    result = generate.execute(options, out)
    assert result["batch"]["live_calls"] == 0
    assert result["batch"]["replayed_calls"] > 0
    assert (out / "candidates/sft_cot.jsonl").read_bytes() == (root / "candidates/sft_cot.jsonl").read_bytes()
    assert before == file_sha256(root / "turns.jsonl")


def test_natural_rejection_correction_and_format_retry(tmp_path):
    """The rejected teacher action has context and cost, but only its correction has loss."""
    settings = generate.prepare(
        {
            "model": "codex:gpt-6.3-astra",
            "jobs": [
                {
                    "scenario": "hold_and_pull",
                    "seed": 61006,
                    "request_mode": "adaptive",
                    "start": "autonomous",
                }
            ],
            "max_turns": 2,
            "max_calls": 3,
        }
    )
    requests = []

    class Script:
        mode = "single_call"
        backend = "offline_script"

        def invoke(self, req):
            requests.append(req)
            user = req.messages[-1]["content"]
            if len(requests) == 1:
                assert "Feedback: " not in user
                plan = {
                    "subtask": "Reach",
                    "actions": [{"right_gripper": {"width": 3.7}}, {"left_arm": {"y": 18}}],
                }
                reason = (
                    "The right wrist is high and clear. Opening by 3.7 cm should permit a grasp "
                    "before the left arm crosses 18 cm. I need to check the moving cabinet for slip."
                )
            else:
                assert '"status":"error"' in user and '"skipped_steps":2' in user
                assert "Executed prefix" not in user and '"width":3.7' not in user and '"y":18' not in user
                plan = {"subtask": "Stabilize and open", "actions": DRAWER}
                reason = (
                    "The right hand is already open at 7.2 cm and widening was rejected. "
                    "I will press the left hand down before closing the right by 5.2 cm. "
                    "Pulling 5 cm twice should clear the stop without sliding the case."
                )
            raw = "invalid" if len(requests) == 2 else f"<think>{reason}</think>\n\n" + compact(plan)
            return InvokeResult(
                text=raw,
                data={"think": reason if raw != "invalid" else raw, "action_json": compact(plan)},
                usage=TokenUsage(input_tokens=50, output_tokens=20),
            )

    from wmllm.dataset.cot.audit.generate import export

    generate._collect(settings, tmp_path, lambda *a, **kw: Script())
    result = export(tmp_path, tmp_path)
    assert len(requests) == 3 and requests[1].frames == requests[2].frames
    first, second = iter_jsonl(tmp_path / "turns.jsonl")
    assert first["execution"]["feedback"] == second["feedback_in"]
    assert not first["supervision"]["loss"] and second["supervision"]["loss"]
    assert second["trajectory_subcategory"] == "feedback_self_correction_success"
    assert result["per_accepted_trajectory"]["total_tokens"] == 210
    assert len(list(iter_jsonl(tmp_path / "candidates/sft_cot.jsonl"))) == 1


BATCH = json.loads(RECIPE.with_name("generate_batch1.yaml").read_bytes())["steps"][0]
BATCH_JOBS = BATCH["jobs"]
REPAIRS = {
    "dual_bin_sort": OPEN,
    "simultaneous_lift": {"left_gripper": {"width": -2.6}, "right_gripper": {"width": -2.6}},
    "hold_and_pull": {"left_arm": {"z": -4.5}},
    "obstacle_deconfliction": {"left_gripper": {"width": -2.6}},
    "handover_reorient": {"right_gripper": {"width": 4.4}},
}


def test_batch1_physical_layouts():
    from wmllm.dataset.cot.validation.generate import HOLDOUT

    hashes = {
        name: generate._layouts(name, tuple(j["seed"] for j in BATCH_JOBS if j["scenario"] == name))
        for name in REPAIRS
    }
    layouts = check_layouts(BATCH_JOBS, hashes)
    protected = {lookup[str(seed)] for lookup in hashes.values() for seed in HOLDOUT}
    assert len(layouts) == len(set(layouts)) == 60
    assert protected.isdisjoint(layouts)


@pytest.fixture(scope="module")
def checkpoint_evidence():
    """Production has no MuJoCo bindings. Inspect private geometry only in the simulation runtime."""
    import subprocess

    from wmllm.real2sim import mujoco_environment

    python = discover_mujoco_python()
    script = """
import json, sys
from contextlib import closing
from dataclasses import asdict
from wmllm.env.bimanual_code.continuation import advance_checkpoint
from wmllm.env.bimanual_code.generate_worker import GenerateWorker

results = {}
with closing(GenerateWorker()) as worker:
    for job in json.load(sys.stdin):
        family = job['scenario']
        worker._reset(family, job['seed'])
        engine = worker.engine
        steps = advance_checkpoint(engine, worker.inst, job['checkpoint'])
        results[str(job['seed'])] = {
            'steps': steps,
            'world': asdict(engine.build_world_state()),
            'arms': {side: asdict(arm) for side, arm in engine.arm_states().items()},
            'tilt': engine.object_tilt_deg('balance_beam') if family == 'simultaneous_lift' else None,
            'drawer': engine.drawer_open_cm() if family == 'hold_and_pull' else None,
        }
print(json.dumps(results))
"""
    jobs = [j for j in BATCH_JOBS if "checkpoint" in j]
    return json.loads(
        subprocess.check_output(
            [python, "-c", script],
            env=mujoco_environment(python),
            text=True,
            input=json.dumps(jobs),
            timeout=180,
        )
    )


@pytest.mark.parametrize(
    "job",
    [job for job in BATCH_JOBS if "checkpoint" in job],
    ids=lambda j: f"{j['scenario']}-{j['checkpoint']}-{j['seed']}",
)
def test_batch1_physical_checkpoint(job, checkpoint_evidence):
    from wmllm.api.types import ArmState, WorldState

    family, checkpoint = job["scenario"], job["checkpoint"]
    evidence = checkpoint_evidence[str(job["seed"])]
    assert evidence["steps"] > 0
    ws = WorldState.from_dict(evidence["world"])
    objects = {obj.name: obj for obj in ws.objects}
    left, right = (ArmState.from_dict(evidence["arms"][side]) for side in ("left", "right"))
    if checkpoint == "before_grasp":
        assert right.carriage_mm > 30 and all(obj.held_by == "none" for obj in objects.values())
    elif family == "dual_bin_sort":
        for name, side in (("blue_cube", "left"), ("orange_cube", "right")):
            assert objects[name].held_by == side and objects[name].pos_cm[2] > 12
    elif family == "simultaneous_lift":
        beam = objects["balance_beam"]
        assert beam.held_by == "none" and evidence["tilt"] < 2
        for arm, offset in ((left, 13.7), (right, -13.7)):
            assert arm.carriage_mm > 30
            x, y, z = beam.pos_cm
            assert [v / 10 for v in arm.position_mm] == pytest.approx([x, y + offset, z + 5], abs=0.5)
    elif family == "hold_and_pull":
        assert objects["drawer_box"].stabilized_by == "left" and evidence["drawer"] < 1
        assert right.carriage_mm > 30 and objects["drawer_handle"].held_by == "none"
        assert [v / 10 for v in right.position_mm] == pytest.approx(objects["drawer_handle"].pos_cm, abs=1)
    else:
        if family == "obstacle_deconfliction":
            assert ("red_obstacle", "blocking", "yellow_tray") not in ws.relations
            item, target = objects["green_cube"], objects["yellow_tray"]
            if checkpoint == "first_skill":
                assert item.held_by == "none"
                return
            assert item.held_by == "left"
        else:
            item, target = objects["blue_rod"], objects["target_socket"]
            assert item.held_by == ("left" if checkpoint == "first_skill" else "right")
            assert item.grasp_part != "insert_tip"
        assert item.pos_cm[2] > 10
        if checkpoint == "before_place":
            assert item.pos_cm[:2] == pytest.approx(target.pos_cm[:2], abs=2)


@pytest.mark.parametrize(
    "scenario,seed,case",
    [
        (
            j["scenario"],
            j["seed"],
            next(
                k["intervention"]
                for k in BATCH_JOBS
                if k["scenario"] == j["scenario"] and "intervention" in k
            ),
        )
        for j in BATCH_JOBS
        if j["start"] in ("failure_recovery", "feedback_self_correction")
    ],
)
def test_five_family_physical_pair(env, scenario, seed, case):
    data = start(env, scenario, seed, start="failure_recovery", intervention=case)
    pair = data["pair"]
    a, b = pair["A"], pair["B"]
    assert a["task_success"] is True and a["error_code"] is None
    assert b["start_state_hash"] == pair["f_hash"] == data["start_state_hash"]
    assert b["task_success"] is False and b["error_code"] is None
    assert b["end_state_hash"] != pair["f_hash"]
    assert trossen_snapshot_hash(pair["canonical_snapshot"]) == pair["f_hash"]
    if scenario == "hold_and_pull":
        assert b["facts"]["cabinet_slip_cm"] >= 3 and b["facts"]["drawer_open_cm"] < 7
    elif scenario == "simultaneous_lift":
        assert b["facts"]["held_by"] == "none" and b["facts"]["beam_z_cm"] < 3
    elif scenario == "obstacle_deconfliction":
        assert b["facts"]["obstacle_cleared"] and not b["facts"]["cube_inside"]
    elif scenario == "handover_reorient":
        assert b["facts"]["rod_zone"] == "in_air" and not b["facts"]["in_socket"]
    result = execute(env, REPAIRS[scenario])
    pair = result["pair"]
    assert result["feedback"]["status"] == "ok" and result["task_success"] is True
    assert paired_success(pair) and pair["C"]["mode"] == "paired_recovery"
    assert pair["R"]["start_state_hash"] == pair["f_hash"]
    assert pair["C"]["remaining_plan_id"] == b["remaining_plan_id"]
    assert pair["C"]["error_code"] is None and pair["C"]["task_success"] is True
    assert result["c_observation"]["state_hash"] == pair["C"]["end_state_hash"]
    assert set(result["c_observation"]["frames"]) == {name for name, _ in CAMERAS}
    assert result["observation"]["state_hash"] == pair["C"]["start_state_hash"]
    assert result["observation"]["frames"] != result["c_observation"]["frames"]
