import json

import pytest

from wmllm.api.forks import ForkSegment
from wmllm.dataset.cot.forks import read_fork_segments, validate_fork_segments
from wmllm.dataset.cot.simulate import synthesize_dataset
from wmllm.env.bimanual_code import BimanualCodeEnvBackend, discover_mujoco_python
from wmllm.env.bimanual_code.continuation import run_continuations

requires_mujoco = pytest.mark.skipif(not discover_mujoco_python(), reason="Trossen runtime unavailable")


@requires_mujoco
def test_real_sort_continuations_and_restore():
    env = BimanualCodeEnvBackend(timeout_s=120)
    try:
        info = env.inspect_scenario("dual_bin_sort", seed=0, render_init=False, continuation={})
    finally:
        env.close()
    result = info["continuation"]
    assert not result["quarantined"]
    rows = [ForkSegment.from_dict(row) for row in result["segments"]]
    validate_fork_segments(rows)
    assert len(rows) == 20 and result["summary"]["paired"] == 4
    assert all(s.same_state_verified for s in rows)
    assert {s.failure_code for s in rows if s.branch_id == "F"} == {
        "RETAINED_GRASP",
        "MISSED_GRASP",
        "NOT_HOLDING",
        "UNSUPPORTED_PLACEMENT",
    }
    assert all(s.continuation_success for s in rows if s.branch_id == "A")
    evidence = {r["failure_code"]: r for r in result["comparisons"]}
    retained = evidence["RETAINED_GRASP"]
    assert retained["outcome_category"] == "no_visible_change"
    facts = retained["physical_facts"]
    assert facts["F"]["objects"]["blue_cube"]["held_by"] == "left"
    assert not facts["B"]["stage_goal_met"]
    assert facts["R"]["objects"]["blue_cube"]["supported_by_bin_floor"]
    assert facts["R"]["objects"]["orange_cube"]["held_by"] == "right"
    assert facts["C"]["objects"]["orange_cube"]["inside_target"]
    air = evidence["UNSUPPORTED_PLACEMENT"]["physical_facts"]["F"]["objects"]["blue_cube"]
    assert air["held_by"] == "none" and air["inside_bin_xy_extent"]
    assert not air["inside_target"] and not air["supported_by_bin_floor"] and not air["supported"]


@requires_mujoco
def test_opt_in_synthesis_zero_budget(tmp_path):
    result = synthesize_dataset(
        tmp_path,
        scenarios=("dual_bin_sort",),
        episodes_per_scenario=1,
        seed_offset=0,
        render_frames=False,
        label_profile="physical_facts_v1",
        continuation={"interventions": ["not_holding"], "recovery_budget": 0},
    )
    assert result["continuation"]["both_failed"] == 1
    assert json.loads((tmp_path / "summary.json").read_text()) == result
    _, f, b, r, c = read_fork_segments(tmp_path / "fork_segments.jsonl")
    assert f.physical_facts["objects"]["blue_cube"]["held_by"] == "none"
    assert r.physical_facts == f.physical_facts
    assert r.budget_used == 0 and r.termination_reason == "budget_exhausted"
    assert f.end_state_hash == r.start_state_hash == r.end_state_hash
    assert b.end_state_hash == c.end_state_hash
    for row in map(json.loads, (tmp_path / "sft_predict.jsonl").read_text().splitlines()):
        user, answer = row["messages"][1:]
        assert "physical_facts" not in user["content"] and "failure_code" not in user["content"]
        assert json.loads(answer["content"])["physical_facts"]["schema_version"] == "physical_facts_v1"


def test_restore_mismatch_quarantines_without_observation_fallback(monkeypatch):
    from types import SimpleNamespace

    from wmllm.env.bimanual_code import continuation

    class InvalidRestore:
        def restore(self, snapshot):
            self.state = snapshot

        def state_hash(self):
            return "a" * 64

    monkeypatch.setattr(continuation, "trossen_snapshot_hash", lambda _: "0" * 64)
    result = run_continuations(
        InvalidRestore(),
        SimpleNamespace(scenario_name="dual_bin_sort", seed=1),
        {},
        {"interventions": ["not_holding"]},
        adapter=SimpleNamespace(),
    )
    assert result["segments"] == [] and result["summary"]["paired"] == 0
    assert result["quarantined"][0]["termination_reason"] == "state_restore_mismatch"
