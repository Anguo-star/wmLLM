import json

import pytest

from wmllm.api import TaskSpec
from wmllm.api.forks import ForkSegment
from wmllm.dataset.cot import counterfactual, trajectory
from wmllm.dataset.cot.correction import bind_recovery, episode_id
from wmllm.env.bimanual_code import discover_mujoco_python
from wmllm.workflow.native import bank, episode


def grip(mm):
    return [{"left": [None] * 6 + [mm]}]


CHANGE = {"turn": 1, "point": 1, "arm": "left", "axis": "opening", "offsets": [-1]}


def test_observations_cannot_upgrade_recovery(tmp_path):
    rows = [{"before": {"step": 0}, "after": {"step": 1}}]
    key = episode_id(rows)
    f = ForkSegment(
        fork_group_id=key,
        comparison_id="pair",
        parent_episode_id=key,
        stage_id="grasp",
        branch_id="F",
        branch_role="failure",
        execution_source="native",
        verification_level="observed",
    )
    kwargs = {"branch_id": "R", "budget": 1, "used": 1, "original_after": rows[0]["after"]}
    r = bind_recovery(f, replay_before={"step": 1}, **kwargs)
    assert not r.same_state_verified and r.verification_level == "observed"
    assert r.start_state_hash is None and r.recovery_from_hash is None
    assert episode_id(rows) == key
    with pytest.raises(ValueError, match="observation"):
        bind_recovery(f, replay_before={"step": 0}, **kwargs)
    with pytest.raises(ValueError, match="state_restore_mismatch"):
        bind_recovery(f, replay_before={"step": 1}, start_hash="1" * 64, **kwargs)
    assert trajectory.trajectory_forks(tmp_path / "trajectory.jsonl") == []


@pytest.mark.skipif(not discover_mujoco_python(), reason="Trossen runtime unavailable")
def test_native_replays_real_state_and_same_suffix(monkeypatch, tmp_path):
    case = {"id": "Q", "scene": "S", "layout": "layout", "instruction": "sort"}
    task = TaskSpec(
        "dual_bin_sort",
        "sort",
        "bimanual_code",
        seed=0,
        init_kwargs={
            "scenario_name": "dual_bin_sort",
            "render_steps": True,
            "render_width": 160,
            "render_height": 90,
        },
    )
    monkeypatch.setattr(episode, "scenes", lambda _: {"S": task})
    monkeypatch.setattr(bank, "catalog", lambda tasks, config: {"items": [case]})
    out = tmp_path / "native"
    result = counterfactual.compare(
        "Q",
        [grip(30), grip(34)],
        CHANGE,
        out,
        verify_physical=True,
        continuation={"recovery_commands": [grip(30)], "recovery_budget": 1},
    )
    assert result["same_state_verified"] and result["verification_level"] == "physical"
    assert result["continuation"]["both_failed"] == 1
    path = out / "trajectory.jsonl"
    a, f, b, r, c = trajectory.trajectory_forks(path)
    assert a.branch_id == result["parent_episode_id"] and b.remaining_plan_id == c.remaining_plan_id
    assert f.end_state_hash == r.recovery_from_hash == b.start_state_hash
    assert r.end_state_hash == c.start_state_hash
    rows = list(map(json.loads, path.read_text().splitlines()))
    assert rows[3]["action"] == rows[-1]["action"]
    assert result["recorded"] == len(rows) == 7
    assert result["branches"][1]["same_observation"] == (rows[3]["after"] == rows[1]["after"])


def test_native_budget_checked_before_execution(tmp_path):
    with pytest.raises(ValueError, match="budget"):
        counterfactual.compare(
            "Q",
            [grip(30)],
            CHANGE,
            tmp_path,
            continuation={"recovery_commands": [grip(30)], "recovery_budget": 0},
        )


@pytest.mark.parametrize("mismatch", [True, False])
def test_correction_verifies_before_request(mismatch):
    from wmllm.dataset.cot.collect import Recorder
    from wmllm.dataset.cot.correction import Continuation

    row = {
        "before": {"step": 1},
        "after": {"step": 1},
        "decision": {"action": "stop"},
        "opening_mm": 44,
        "gripper_measurement": "single_finger",
    }
    expected = {"state_hash": "a" * 64, "state_hash_profile": "trossen_snapshot_v1"}
    live = dict(expected, state_hash="b" * 64) if mismatch else expected
    replay = Continuation(
        [row],
        "goal_failed",
        Recorder(None),
        lambda frame, actual: {"step": 1},
        expected_state=expected,
        state_summary=lambda: live,
    )
    replay.emit("frame", actual={}, step=1, opening_mm=44, gripper_measurement="single_finger")
    if mismatch:
        with pytest.raises(RuntimeError, match="state_restore_mismatch"):
            replay.emit("turn", number=1)
        assert not replay.ready and not replay.same_state_verified
    else:
        replay.emit("turn", number=1)
        assert replay.ready and replay.same_state_verified and replay.verification_level == "physical"


def test_native_observed_sidecar_does_not_imply_task_success(monkeypatch, tmp_path):
    from PIL import Image

    def run(question, lines, directory, bank_config, **kwargs):
        directory.mkdir()
        Image.new("RGB", (2, 2)).save(directory / "view.png")
        rows = []
        for number, action in enumerate(lines, 1):
            images = {"front": "view.png"}
            rows.append(
                {
                    "episode_id": episode_id(lines),
                    "layout_id": "layout",
                    "task": "sort",
                    "environment": "sim",
                    "turn": number,
                    "question_id": question,
                    "action": action,
                    "before": {"step": number - 1, "images": images},
                    "after": {"step": number, "images": images},
                    "feedback": {"ticks": 1},
                    "executed": True,
                }
            )
        (directory / "trajectory.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return {"recorded": len(rows)}

    monkeypatch.setattr(counterfactual.collect, "execute_actions", run)
    path = tmp_path / "observed"
    result = counterfactual.compare(
        "Q", [grip(30), grip(34)], CHANGE, path, continuation={"recovery_commands": [grip(30)]}
    )
    assert result["branches"][1]["same_observation"]
    assert result["verification_level"] == "observed" and not result["same_state_verified"]
    assert result["continuation"]["paired"] == 0 and result["continuation"]["unscored"] == 1
    segments = trajectory.trajectory_forks(path / "trajectory.jsonl")
    assert len(segments) == 5
    assert all(not row.same_state_verified and row.continuation_success is None for row in segments)
    with pytest.raises(ValueError, match="Incomplete physical"):
        counterfactual.compare("Q", [grip(30)], CHANGE, tmp_path / "invalid", verify_physical=True)
    assert not (tmp_path / "invalid" / "trajectory.jsonl").exists()
