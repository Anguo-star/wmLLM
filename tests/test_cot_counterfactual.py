"""Exercise the real recorder and trajectory import with a deterministic test worker."""

import base64
import io
import json
from copy import deepcopy
from types import SimpleNamespace

import pytest
from PIL import Image

from wmllm.dataset.cot import counterfactual, pipeline
from wmllm.workflow.native import bank, episode


def grip(mm):
    return [None] * 6 + [mm]


COMMANDS = [
    json.dumps([{"left": grip(30)}]),
    [{"left": grip(25)}, {"left": grip(20), "right": grip(12)}],
    [{"right": grip(10)}],
]
CHANGE = {
    "turn": 2,
    "point": 2,
    "arm": "left",
    "axis": "opening",
    "offsets": [-5, 5, 7, 8],
}


def picture(n):
    buf = io.BytesIO()
    Image.new("RGB", (4, 4), (n * 20, 0, 0)).save(buf, "JPEG")
    return {"front": base64.b64encode(buf.getvalue()).decode()}


def pose(value):
    return {"left": [0] * 6 + [value], "right": [0] * 6 + [12]}


@pytest.fixture
def sim(monkeypatch):
    """Two equal observations, a changed one, a rejection and a partial motion."""
    case = {"id": "Q", "scene": "S", "layout": "layout", "instruction": "取杯"}
    task = SimpleNamespace(env_name="test")
    monkeypatch.setattr(episode, "scenes", lambda _: {"S": task})
    monkeypatch.setattr(bank, "catalog", lambda tasks, config: {"items": [case]})
    state = SimpleNamespace(runs=[], mutate=lambda run, events: None)

    def run(worker, goal, model, emit, checkpoint, *, stride, actions):
        assert (worker, goal, model) == (task, "取杯", None)
        commands = list(map(json.loads, actions))
        state.runs.append(commands)
        target = commands[1][1]["left"][6] if len(commands) > 1 else None
        events = [
            {
                "kind": "frame",
                "step": 0,
                "images": picture(0),
                "actual": pose(0),
                "opening_mm": 44,
                "gripper_measurement": "single_finger",
            }
        ]
        step = 0
        for turn, action in enumerate(actions, 1):
            error = (
                {27: "rejected", 28: "interrupted"}.get(target) if turn == 2 else None
            )
            ticks = int(error != "rejected") if error else len(commands[turn - 1])
            step += ticks
            frame = step + int(target == 25 and turn >= 2)
            events.extend(
                [
                    {"kind": "turn", "number": turn},
                    {"kind": "action", "name": action},
                    {"kind": "frame", "step": step, "images": picture(frame)},
                    {
                        "kind": "feedback",
                        "step": step,
                        "ticks": ticks,
                        "actual": pose(frame),
                        "via": [{"step": step - 1, "actual": pose(step - 1)}]
                        if ticks == 2
                        else [],
                        "error": error,
                    },
                ]
            )
            if error:
                break
        state.mutate(len(state.runs), events)
        for event in events:
            emit(**event)

    monkeypatch.setattr(episode, "run", run)
    return state


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def test_one_variable_replays_and_prepare(tmp_path, sim):
    root = tmp_path / "audit"
    out = root / "compare"
    commands = deepcopy(COMMANDS)
    compare = {
        "id": "compare",
        "op": "compare",
        "question": "Q",
        "commands": commands,
        "change": CHANGE,
    }
    step = {"op": "prepare", "id": "pack", "trajectory": "@compare/trajectory.jsonl"}
    pipeline.run({"steps": [compare, step]}, root)
    summary = json.loads((out / "summary.json").read_text())
    assert commands == COMMANDS
    assert "selection" not in summary and summary["change"] == CHANGE
    assert summary["replay_verified"] and sim.runs[0] == sim.runs[1]
    branches = summary["branches"]
    parent = summary["parent_episode_id"]
    assert parent == branches[0]["episode_id"]
    assert [b["offset"] for b in branches] == [0, -5, 5, 7, 8]
    assert [b["value"] for b in branches] == [20, 15, 25, 27, 28]
    assert [b["same_observation"] for b in branches] == [
        True,
        True,
        False,
        False,
        False,
    ]
    assert [b["executed"] for b in branches] == [3, 3, 3, 1, 2]
    assert [b["error"] for b in branches] == [
        None,
        None,
        None,
        "rejected",
        "interrupted",
    ]
    assert [b["stopped_early"] for b in branches] == [False, False, False, True, True]
    for value, run in zip((20, 20, 15, 25, 27, 28), sim.runs, strict=True):
        expected = deepcopy(COMMANDS)
        expected[0] = json.loads(COMMANDS[0])
        expected[1][1]["left"][6] = value
        assert run == expected

    source = out / "trajectory.jsonl"
    rows = read(source)
    assert summary["recorded"] == len(rows) == 13
    assert {r["parent_episode_id"] for r in rows} == {parent}
    assert {r["episode_id"] for r in rows} == {b["episode_id"] for b in branches}
    assert all(r["before"] == rows[1]["before"] for r in rows if r["turn"] == 2)
    assert not any(
        r.keys() & {"result", "success", "decision", "corrected_turn"} for r in rows
    )
    assert not rows[-3]["executed"] and rows[-1]["executed"]
    assert rows[-1]["feedback"]["error"] == "interrupted"

    pack = root / "pack"
    reviews = read(pack / "review.jsonl")
    assert len(reviews) == len(rows)
    assert all(
        r["mode"] == "action_only" and r["aliases"] == reviews[0]["aliases"]
        for r in reviews
    )
    assert read(pack / "posthoc.jsonl")
    assert not read(pack / "sft_chat.jsonl") and not read(pack / "sft_posthoc.jsonl")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"holdout": ["trajectory:sim:" + parent]}))
    pipeline.run(
        {"steps": [dict(step, trajectory=source, splits=splits)]}, tmp_path / "reserved"
    )
    assert not read(tmp_path / "reserved/pack/posthoc.jsonl")


def test_rejected_original_is_still_a_valid_reference(tmp_path, sim):
    commands = deepcopy(COMMANDS)
    commands[1][1]["left"] = grip(27)
    summary = counterfactual.compare(
        "Q", commands, dict(CHANGE, offsets=[-7]), tmp_path / "trial"
    )
    original, branch = summary["branches"]
    assert original["error"] == "rejected" and original["stopped_early"]
    assert branch["error"] is None and branch["executed"] == 3
    assert len(sim.runs) == 3


@pytest.mark.parametrize(
    "fault", ["changed_replay", "prefix", "image", "stopped", "action"]
)
def test_unreproducible_or_unreached_start_never_publishes(tmp_path, sim, fault):
    def mutate(run, events):
        if fault == "changed_replay" and run == 2:
            events[-1]["actual"] = {"left": -1}
        if run == 3:
            if fault == "prefix":
                events[4]["warning"] = "different receipt"
            elif fault == "image":
                events[0]["images"] = picture(8)
            elif fault == "stopped":
                del events[5:]
            elif fault == "action":
                events[6]["name"] = COMMANDS[0]

    sim.mutate = mutate
    out = tmp_path / "trial"
    with pytest.raises(ValueError, match="不一致|已停止"):
        counterfactual.compare("Q", COMMANDS, CHANGE, out)
    assert not (out / "trajectory.jsonl").exists()


@pytest.mark.parametrize(
    "fields",
    [
        {"turn": True},
        {"turn": 0},
        {"point": 3},
        {"arm": "both"},
        {"axis": "grip"},
        {"axis": "x"},
        {"arm": "right", "point": 1},
        {"unexpected": 1},
        {"offsets": []},
        {"offsets": list(range(1, 18))},
        {"offsets": [True]},
        {"offsets": [-21]},
        {"offsets": [float("inf")]},
        {"offsets": [float("nan")]},
        {"offsets": [0]},
        {"offsets": [1, 1.0]},
        {"offsets": [1e-30]},
    ],
)
def test_invalid_change_rejected_before_any_execution(tmp_path, sim, fields):
    out = tmp_path / "invalid"
    with pytest.raises(ValueError):
        counterfactual.compare("Q", COMMANDS, dict(CHANGE, **fields), out)
    assert not sim.runs and not out.exists()


def test_validate_uses_native_parser_without_mutation():
    commands = [[{"left": [1, 2, 3, 4, 5, 6, 7], "right": None}]]
    before = deepcopy(commands)
    for axis in ("x", "y", "z", "roll", "pitch", "yaw", "opening"):
        counterfactual.validate(
            commands, dict(CHANGE, turn=1, point=1, axis=axis, offsets=[-0.5])
        )
    assert commands == before
    with pytest.raises(ValueError):
        counterfactual.validate(
            COMMANDS + ['[{"left":null,"left":[1,2,3,4,5,6,7]}]'], CHANGE
        )


def test_auto_measured_waypoint_keeps_requests_and_controller_errors(tmp_path, sim):
    change = {"auto": True, "axis": "opening", "offsets": CHANGE["offsets"]}
    step = {
        "op": "compare",
        "id": "group",
        "question": "Q",
        "commands": COMMANDS,
        "change": change,
    }
    root = tmp_path / "audit"
    pipeline.run({"steps": [step]}, root)
    summary = json.loads((root / "group/summary.json").read_text())
    assert summary["selection"] == "auto" and summary["requested_change"] == change
    assert summary["change"] == CHANGE  # The third turn's right gripper did not move.
    assert [b["value"] for b in summary["branches"]] == [20, 15, 25, 27, 28]
    assert [b["error"] for b in summary["branches"]][-2:] == ["rejected", "interrupted"]
    rows = read(root / "group/trajectory.jsonl")
    assert all(r["selection"] == "auto" and r["change"] == CHANGE for r in rows)
    assert all(
        r["source_layout_id"] == "layout" and r["opening_mm"] == 44 for r in rows
    )


def test_auto_near_limit_shrinks_only_default_offsets(tmp_path, sim):
    commands = deepcopy(COMMANDS)
    commands[1][1]["left"] = grip(43)
    default = counterfactual.compare(
        "Q", commands, {"auto": True}, tmp_path / "default"
    )
    assert default["change"] == dict(CHANGE, offsets=[-1, 1])
    assert [b["value"] for b in default["branches"]] == [43, 42, 44]
    request = {"auto": True, "offsets": [-2, 3]}
    explicit = counterfactual.compare("Q", commands, request, tmp_path / "explicit")
    assert explicit["change"] == dict(CHANGE, point=1, offsets=[-2, 3])
    assert commands[1][1]["left"][6] == 43


def test_auto_skips_unmeasured_points_and_stopped_turns(tmp_path, sim):
    def mutate(run, events):
        del events[8]["via"]

    sim.mutate = mutate
    summary = counterfactual.compare(
        "Q", COMMANDS, {"auto": True}, tmp_path / "missing"
    )
    assert summary["change"] == dict(CHANGE, turn=1, point=1, offsets=[-5, 5])
    commands = deepcopy(COMMANDS)
    commands[1][1]["left"] = grip(27)
    rejected = counterfactual.compare("Q", commands, {"auto": True}, tmp_path / "stop")
    assert rejected["change"]["turn"] == 1
    assert rejected["branches"][0]["error"] == "rejected"


def test_auto_requires_per_axis_movement_and_recorded_limits(tmp_path, sim):
    def missing_limit(run, events):
        del events[0]["opening_mm"]

    for name, action, mutate in (
        ("no_motion", {"right": grip(10)}, lambda *_: None),
        ("no_limit", {"left": grip(10)}, missing_limit),
    ):
        sim.mutate = mutate
        with pytest.raises(ValueError, match="逐点实测"):
            counterfactual.compare("Q", [[action]], {"auto": True}, tmp_path / name)
        assert not (tmp_path / name / "trajectory.jsonl").exists()


def test_auto_selects_requested_axis_only_after_measured_movement(tmp_path, sim):
    def moved(run, events):
        events[4]["actual"]["left"][0] = 10

    request = {"auto": True, "axis": "x", "offsets": [-3, 2]}
    commands = [[{"left": [10, None, None, None, None, None, 15]}]]
    with pytest.raises(ValueError, match="逐点实测"):
        counterfactual.compare("Q", commands, request, tmp_path / "stationary")
    sim.mutate = moved
    summary = counterfactual.compare("Q", commands, request, tmp_path / "moved")
    assert summary["change"]["axis"] == "x"
    assert [b["value"] for b in summary["branches"]] == [10, 7, 12]


@pytest.mark.parametrize(
    "options",
    [
        {"auto": 1},
        {"auto": False},
        {"turn": 1},
        {"axis": "grip"},
        {"axis": "x"},
        {"offsets": [1, 2]},
        {"offsets": [-1]},
        {"offsets": [0, -1, 1]},
        {"offsets": [1, -1, True]},
        {"offsets": [1, float("-inf")]},
    ],
)
def test_auto_options_validated_before_execution(tmp_path, sim, options):
    with pytest.raises(ValueError):
        counterfactual.compare(
            "Q", COMMANDS, {"auto": True, **options}, tmp_path / "invalid"
        )
    assert not sim.runs


def test_auto_never_converts_reference_delta_actions(tmp_path, sim):
    reference = [{"position_unit": "cm", "steps": [{"left": grip(10)}]}]
    with pytest.raises(ValueError):
        counterfactual.compare("Q", reference, {"auto": True}, tmp_path / "invalid")
    assert not sim.runs
