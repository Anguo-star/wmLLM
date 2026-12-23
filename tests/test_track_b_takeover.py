"""Tiny raw frames and deterministic RPC measurements, with the real pinned roster."""

import json
import sys
from dataclasses import replace

import pytest
from test_track_b_replay import LIMITS, _rows, captures, cli, measurement, png, step

from wmllm.api.types import StepOutcome
from wmllm.eval.benchmarks import manifest
from wmllm.eval.benchmarks.track_b import takeover as b2
from wmllm.eval.benchmarks.track_b.action_adapter import (
    DELTA,
    encode_state,
    profile_config,
)
from wmllm.eval.benchmarks.track_b.prompting import PublicObservation
from wmllm.eval.benchmarks.track_b.replay import (
    NON_GRASP_TASKS,
    SCHEMA,
    FrozenBundle,
    anchored40_tasks,
    physical_record,
    postgrasp_roster,
)

CAMERAS = profile_config("robotwin")["cameras"]


def obs(x):
    raw = measurement(x)
    return replace(
        raw,
        frames=tuple(replace(f, camera=c) for f, c in zip(raw.frames, CAMERAS)),
        extra={"joint_limits_mm": {key: [0, 44] for key in raw.arms}},
    )


def physical(n, *, success=False):
    return physical_record(
        budget=2 - n,
        success=success,
        objects=[
            {
                "name": "box",
                "position": [n * 0.02, 0, 0],
                "held": True,
                "velocity": [0, 0, 0],
            }
        ],
    )


class Env:
    def __init__(self, *, succeed=True, drift=False):
        self.n = self.calls = 0
        self.succeed = succeed
        self.drift = drift
        self.closed = False

    def reset(self, task):
        self.task = task
        self.n = 0

    def snapshot(self):
        return "after_grasp"

    def restore(self, key, *, drop):
        assert key == "after_grasp" and not drop
        self.n = int(self.drift)

    def physical_state(self):
        return physical(self.n, success=self.succeed and self.n == 2)

    def raw_observation(self):
        return obs(self.n)

    def step(self, batch):
        assert len(batch.steps) == 1
        self.calls += 1
        self.n += 1
        return StepOutcome(self.raw_observation(), 1)

    def close(self):
        self.closed = True


def evidence():
    state = encode_state(obs(0), "robotwin")
    for i, roster in enumerate(postgrasp_roster()):
        before = {"state": state, "images": dict.fromkeys(CAMERAS, "images/0.png")} if i else None
        snapshot = (
            {
                "prefix": [step()],
                "before_digest": physical(0)["state_hash"],
                "remaining_budget": 2,
                "targets": {"box": {"goal_mm": [40, 0, 0], "radius_mm": 5}},
            }
            if i not in (0, 2)
            else None
        )
        judge = {
            "schema_version": SCHEMA,
            "version": "v1",
            "postgrasp_id": roster["id"],
            "cut_index": 1 if i else None,
            "snapshot": snapshot,
            "reference_steps": [step()] * (0 if i in (0, 4) else 1 if i == 1 else 3),
            "restore_verified": i not in (0, 2, 3),
            "applicable_process_metrics": list(b2.process_metrics(roster["task"])),
        }
        judge["exclusion_reasons"] = b2.exclusions(before, judge)
        yield dict(roster, before=before, judge_ref=roster["id"]), judge


def cases():
    before = PublicObservation(
        "robotwin", dict.fromkeys(CAMERAS, png(0)), encode_state(obs(0), "robotwin")
    )
    return [
        b2.Postgrasp(roster, before if row["before"] else None, judge, LIMITS)
        for roster, (row, judge) in zip(postgrasp_roster(), evidence(), strict=True)
    ]


def write_b2(path):
    (path / "snapshots").mkdir(exist_ok=True, parents=True)
    rows = []
    for row, judge in evidence():
        rows.append(row)
        (path / "snapshots" / (row["judge_ref"] + ".json")).write_text(json.dumps(judge))
    _rows(path / "postgrasp.jsonl", rows)
    return rows


def test_roster_and_no_replacements():
    assert NON_GRASP_TASKS == {
        "click_alarmclock",
        "click_bell",
        "press_stapler",
        "turn_switch",
        "open_laptop",
        "open_microwave",
    }
    expected = [r for r in manifest.expand("sampled100") if r["task"] not in NON_GRASP_TASKS]
    roster = postgrasp_roster()
    assert len(roster) == 88 and len({r["task"] for r in roster}) == 44
    anchored = anchored40_tasks()
    assert len(anchored) == 20
    assert sum(r["task"] in anchored for r in roster) == 40
    assert [{k: v for k, v in row.items() if k != "id"} for row in roster] == expected
    assert any(r["episode"] > 1 for r in roster)
    data = cases()
    for bad in (data[:-1], data[::-1], [data[0], *data[:-1]]):
        with pytest.raises(ValueError, match="roster"):
            b2.postgrasp(bad, None, config="offline1")


def test_online_cut_and_contiguous_references():
    task = "pick_dual_bottles"
    targets = {"left": "a", "right": "b"}
    trace = [
        {"stable_holds": h, "success": False, "step": step(i + 1)}
        for i, h in enumerate(
            [{"left": "a"}, {"left": "a", "right": "wrong"}, targets, targets, targets]
        )
    ]

    def stream():
        yield from trace[:3]
        pytest.fail("read the future")

    assert b2.select_cut(stream(), targets, task=task) == 2
    assert b2.expert_trace(trace, targets, task=task) == {
        "cut_index": 2,
        "reference_steps": [step(3), step(4), step(5)],
    }
    trace[3]["step"] = None
    assert b2.expert_trace(trace, targets, task=task)["reference_steps"] == [step(3)]
    trace[2]["success"] = True
    assert b2.select_cut(trace, targets, task=task) is None
    with pytest.raises(ValueError, match="dual"):
        b2.select_cut(trace, {"left": "a"}, task=task)
    converted = b2.record_expert_step(step(20), protocol=DELTA, observation=obs(0))
    assert float(converted["left"][0].split()[-1]) == 2


def test_independent_horizons_and_errors():
    def predict(prompt):
        assert prompt.images == (png(0),) * 3 and not prompt.history
        assert "after" not in prompt.user and "seed" not in prompt.user
        steps = [step(), step(5), step()] if "Predict 3 steps" in prompt.user else [step()]
        return json.dumps({"steps": steps})

    data = cases()
    one, three = (b2.postgrasp(data, predict, config=m) for m in b2.MODES[:2])
    assert one["count"] == three["count"] == 88
    assert one["eligible"] == 86 and three["eligible"] == 85
    assert one["action_match_rate_1"] == 1 and three["action_match_rate_3"] == 0
    assert one["anchored40_slice"] == {
        "count": 40,
        "eligible": 39,
        "valid": 39,
        "coverage": 39 / 40,
        "valid_rate": 1,
        "action_match_rate_1": 1,
    }
    assert three["anchored40_slice"]["action_match_rate_3"] == 0
    assert one["rows"][1]["eligible"] and not three["rows"][1]["eligible"]
    assert three["rows"][2]["eligible"] and three["rows"][3]["eligible"]
    assert three["rows"][1]["reason"] == "insufficient_reference_steps"
    assert one["shared_cuts"].keys() == three["shared_cuts"].keys()
    errors = three["rows"][2]["metrics"]["steps"]
    assert [s["match"] for s in errors] == [True, False, False]
    assert errors[1]["pos_l2_mm"] == pytest.approx(5)
    assert all(k in errors[0] for k in ("hand_error", "opening_mae", "rot_deg"))
    assert b2.postgrasp(data, lambda _: "bad", config="offline3")["action_match_rate_3"] is None


def test_anchored_slice_uses_only_pinned_tasks_and_includes_invalid_predictions():
    data = cases()
    pinned = set(manifest.load("sampled100")["anchored40"])
    answers = iter(
        json.dumps({"steps": [step()]}) if case.task in pinned and i != 2 else "invalid"
        for i, case in enumerate(data)
        if case.judge["exclusion_reasons"]["offline1"] is None
    )
    result = b2.postgrasp(data, lambda _: next(answers), config="offline1")
    assert result["action_match_rate_1"] == 38 / 86
    assert result["anchored40_slice"] == {
        "count": 40,
        "eligible": 39,
        "valid": 38,
        "coverage": 39 / 40,
        "valid_rate": 38 / 39,
        "action_match_rate_1": 38 / 39,
    }


def test_closed_loop_budget_native_success_history_and_no_release():
    env = Env()
    answer = json.dumps({"steps": [step()]})

    def predict(prompt):
        n = len(prompt.history)
        assert n == env.n and prompt.images == (png(n),) * 3
        if n:
            assert prompt.history[0][1] == answer and prompt.history[0][0].images == (png(0),) * 3
        return answer

    data = cases()
    report = b2.postgrasp(data, predict, lambda _: env, config="closed_loop")
    assert len(report["rows"]) == 88 and report["snapshot_coverage"] == 85 / 88
    assert report["anchored40_slice"] == {
        "count": 40,
        "eligible": 38,
        "valid": 38,
        "coverage": 38 / 40,
        "valid_rate": 1,
        "takeover_success_rate": 1,
    }
    assert report["rows"][4]["eligible"] and report["rows"][3]["reason"] == "restore_failed"
    assert env.calls == 85 * 3 and report["takeover_success_rate"] == 1
    assert set(report["process_by_task"]["pick_dual_bottles"]) == {
        "carry_toward_goal",
        "hold_at_goal",
    }
    assert (env.task.layout_index, env.task.seed) == (
        data[-1].roster["episode"],
        data[-1].roster["seed"],
    )
    for row in report["rows"]:
        if row["eligible"] and row["task"] == "pick_dual_bottles":
            assert row["metrics"]["process"] == {
                "carry_toward_goal": True,
                "hold_at_goal": True,
            }
    never = Env(succeed=False)
    report = b2.postgrasp(
        data, lambda _: answer, lambda _: (never, "after_grasp"), config="closed_loop"
    )
    assert never.calls == 85 * 2 and report["takeover_success_rate"] == 0
    drift = b2.postgrasp(
        data, None, lambda _: (Env(drift=True), "after_grasp"), config="closed_loop"
    )
    assert drift["snapshot_coverage"] == 0 and drift["takeover_success_rate"] is None
    assert drift["rows"][4]["reason"] == "restore_state_mismatch"


def test_process_strict_threshold_and_release():
    trace = [physical(i) for i in range(3)]
    trace[1]["objects"][0]["position"][0] = 0.01
    trace[2]["objects"][0]["held"] = False
    goal = {"box": {"goal_mm": [40, 0, 0], "radius_mm": 5}}
    names = b2.process_metrics("place_shoe")
    assert b2._process(trace, goal, names) == {
        "in_zone_release": True,
        "settled_placement": True,
        "premature_release": False,
        "carry_toward_goal": False,
    }
    trace[1]["objects"][0]["held"] = False
    assert b2._process(trace, goal, names)["premature_release"]


def test_b2_dry_run_and_upgrade(tmp_path, capsys):
    modules = set(sys.modules)
    cli(tmp_path, "b2", "--dry-run")
    assert not list(tmp_path.iterdir())
    assert not (set(sys.modules) - modules) & {"torch", "sapien", "mujoco"}
    assert json.loads(capsys.readouterr().out)["quotas"]["postgrasp"] == 88
    captures(tmp_path / "sources/v1")
    cli(tmp_path)
    source = tmp_path / "captures"
    rows = write_b2(source)
    original = (tmp_path / "staging/v1/manifest.json").read_bytes()
    for invalid in (rows[:-1], rows[::-1], [dict(rows[0], seed=1), *rows[1:]]):
        _rows(source / "postgrasp.jsonl", invalid)
        with pytest.raises(SystemExit):
            cli(tmp_path, "b2", "--source", str(source))
        assert (tmp_path / "staging/v1/manifest.json").read_bytes() == original
    _rows(source / "postgrasp.jsonl", rows)
    capsys.readouterr()
    cli(tmp_path, "b2", "--source", str(source))
    report = json.loads(capsys.readouterr().out)
    assert report["snapshot_coverage"] == 85 / 88
    assert report["exclusion_reasons"]["offline3"]["insufficient_reference_steps"] == 2
    with pytest.raises(SystemExit):
        cli(tmp_path, "b2", "--source", str(source))
    cli(tmp_path, "freeze")
    bundle = FrozenBundle(tmp_path / "v1")
    assert list(bundle.postgrasp_cases()) == cases()


def test_cannot_forge_eligibility_or_force_release():
    row, judge = next(
        (r, j) for r, j in evidence() if r["task"] == "pick_dual_bottles" and j["restore_verified"]
    )
    judge["exclusion_reasons"]["closed_loop"] = "skip_failed"
    with pytest.raises(ValueError, match="exclude"):
        b2.validate_judge(row, judge, "v1")
    judge["applicable_process_metrics"].append("in_zone_release")
    with pytest.raises(ValueError, match="inapplicable"):
        b2.validate_judge(row, judge, "v1")


@pytest.mark.parametrize("task", ["grab_roller", "lift_pot", "scan_object"])
def test_verified_dual_assignments(task):
    assert b2.process_metrics(task) == ("carry_toward_goal", "hold_at_goal")
    shared = {"left": "a", "right": "a"}
    distinct = {"left": "a", "right": "b"}
    good, bad = (distinct, shared) if task == "scan_object" else (shared, distinct)
    trace = [{"success": False, "stable_holds": targets} for targets in (bad, good)]
    assert b2.select_cut(trace, good, task=task) == 1
    for invalid in (bad, {"left": "a"}):
        with pytest.raises(ValueError):
            b2.select_cut(trace, invalid, task=task)


def test_closed_standard_cap_and_full_budget():
    class LongEpisode(Env):
        def physical_state(self):
            return physical_record(budget=49 - self.n, success=self.n == 49, objects=[])

    case = cases()[1]
    env = LongEpisode()
    case.judge["snapshot"].update(
        remaining_budget=49, before_digest=env.physical_state()["state_hash"]
    )
    answer = json.dumps({"steps": [step()]})
    args = case, lambda _: answer, lambda _: (env, "after_grasp")
    short = b2.evaluate_postgrasp_unit(*args, config="closed_loop")
    full = b2.evaluate_postgrasp_unit(*args, config="closed_loop", max_turns=None)
    assert short["metrics"]["executed"] == 45 and not short["correct"]
    assert full["metrics"]["executed"] == 49 and full["correct"]
