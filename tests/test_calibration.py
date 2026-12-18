"""Synthetic delta records. No environment or robot drivers required."""

import json
import math

import pytest

from wmllm.calibration import fit, probes


def record(command, **response):
    return {"command": command, "response": response}


def test_plan_is_ordered_and_prevalidated():
    assert list(probes({"waist": 5, "ankle": 2})) == [
        {"waist": 5},
        {"waist": -5},
        {"ankle": 2},
        {"ankle": -2},
    ]
    for invalid in (math.inf, -math.inf, math.nan, -1, 0, True, "2", None):
        with pytest.raises(ValueError):
            next(probes({"waist": 5, "ankle": invalid}))


def test_hand_with_tactile_and_cloth_displacement_channels_and_no_cameras():
    axes = {f"digit.{i}.joint.{j}": "deg" for i in range(5) for j in range(3)}
    channels = {"pressure": "kPa", "fold": "mm", "stretch": "mm"}
    tolerances = {"touch": (["pressure"], 0), "cloth": (["fold", "stretch"], 0)}

    def measurements(size):
        for cmd in probes(dict.fromkeys(axes, size)):
            d = sum(cmd.values())
            yield record(cmd, pressure=d / 2, fold=-d, stretch=abs(d))

    holds = list(measurements(2))
    holds.append(
        record(
            {"digit.0.joint.0": -1, "digit.4.joint.2": 2},
            pressure=0.5,
            fold=-1,
            stretch=3,
        )
    )
    model = fit(axes, channels, list(measurements(4)), holds, tolerances)
    assert list(model["axes"]) == list(axes) and model["channels"] == channels
    assert model["plus"]["digit.0.joint.0"]["stretch"] == 1
    assert model["minus"]["digit.0.joint.0"]["stretch"] == -1
    assert model["checks"][-1]["predicted"] == holds[-1]["response"]
    assert model["checks"][-1]["errors"] == {"touch": 0, "cloth": 0}
    for group in tolerances:
        for sign in ("plus", "minus"):
            assert model["verified"][group][sign] == dict.fromkeys(axes, True)
    assert json.loads(json.dumps(model, allow_nan=False)) == model


@pytest.mark.parametrize("count", [1, 5])
def test_views_are_independent_of_control_and_of_each_other(count):
    axes = {"lift": "mm"}
    channels = {"position": "mm"}
    groups = {"control": (["position"], 0)}
    sample, hold = {"position": 2}, {"position": 1}
    for i in range(count):
        u, v = f"{i}.u", f"{i}.v"
        channels.update({u: "px", v: "px"})
        groups[f"camera {i}"] = ([u, v], 5)
        sample.update({u: 8, v: 2})
        hold.update({u: 7, v: 5})  # Exactly 5 px of vector error.
    sample["0.u"] = None
    if count > 1:
        del hold["1.v"]
        hold["2.v"] += 0.0001
    model = fit(
        axes,
        channels,
        [record({"lift": 2}, **sample)],
        [record({"lift": 1}, **hold)],
        groups,
    )
    check = model["checks"][0]
    assert check["ok"]["control"]
    assert check["predicted"]["0.u"] is None
    assert check["errors"]["camera 0"] is None
    if count > 1:
        assert check["response"]["1.v"] is None
        assert check["errors"]["camera 1"] is None
        assert check["errors"]["camera 2"] > 5
        assert check["errors"]["camera 3"] == 5
    for group in groups:
        expected = group not in ("camera 0", "camera 1", "camera 2")
        assert check["ok"][group] is expected
        assert model["verified"][group]["plus"]["lift"] is expected
        assert not model["verified"][group]["minus"]["lift"]


def response_model(holds):
    return fit(
        {"a": "mm", "b": "deg"},
        {"y": "N"},
        [
            record({"a": 2, "b": 0}, y=4),
            record({"a": -3}, y=-9),
            record({"b": -2}, y=2),
        ],
        holds,
        {"force": (["y"], 0)},
    )


def test_only_a_smaller_isolated_holdout_can_verify_a_direction():
    holds = [record({"a": 2}, y=4), record({"a": 1, "b": -1}, y=3)]
    for cases in ([], holds):
        model = response_model(cases)
        assert all(check["ok"]["force"] for check in model["checks"])
        assert model["verified"]["force"] == {
            "plus": {"a": False, "b": False},
            "minus": {"a": False, "b": False},
        }
    model = response_model(holds + [record({"a": 1, "b": 0}, y=2)])
    assert model["verified"]["force"] == {
        "plus": {"a": True, "b": False},
        "minus": {"a": False, "b": False},
    }


def test_one_failed_combination_invalidates_every_participating_sign_only():
    model = response_model(
        [
            record({"a": 1}, y=2),
            record({"a": -1}, y=-3),
            record({"b": -1}, y=1),
            record({"a": 1, "b": -1}, y=4),
        ]
    )
    assert model["checks"][-1]["errors"]["force"] == 1
    assert model["verified"]["force"] == {
        "plus": {"a": False, "b": False},
        "minus": {"a": True, "b": False},
    }


@pytest.mark.parametrize(
    "invalid",
    [
        record({"a": 1}),
        record({"a": 1}, y=None),
        record({"a": 3}, y=6),
        record({"a": 1, "b": 1}, y=2),
    ],
)
def test_missing_evidence_unknown_direction_and_extrapolation_fail_closed(invalid):
    model = response_model([record({"a": 1}, y=2), invalid])
    assert model["plus"]["b"]["y"] is None
    assert model["checks"][-1]["errors"]["force"] is None
    assert not model["verified"]["force"]["plus"]["a"]


@pytest.mark.parametrize(
    "invalid",
    [
        {"axes": {"a": ""}},
        {"channels": {"": "N"}},
        {"tolerances": {}},
        {"tolerances": {"g": ([], 1)}},
        {"tolerances": {"g": (["z"], 1)}},
        {"tolerances": {"g": (["x", "y"], 1)}},
        {"tolerances": {"g": (["x", "x"], 1)}},
        {"tolerances": {"g": (["x"], math.inf)}},
        {"tolerances": {"g": (["x"], -1)}},
        {"samples": [record({"a": 0})]},
        {"samples": [record({"a": 1, "b": 1})]},
        {"samples": [record({"a": 1}), record({"a": 2})]},
        {"samples": [record({"a": True})]},
        {"samples": [record({"c": 1})]},
        {"samples": [record({"a": 1}, z=2)]},
        {"holdouts": [record({"a": math.nan})]},
        {"holdouts": [record({"b": 1}, y=math.inf)]},
    ],
)
def test_invalid_inputs_are_rejected(invalid):
    args = {
        "axes": {"a": "mm", "b": "mm"},
        "channels": {"x": "mm", "y": "N"},
        "samples": [],
        "holdouts": [],
        "tolerances": {"position": (["x"], 0)},
    }
    with pytest.raises(ValueError):
        fit(**{**args, **invalid})
