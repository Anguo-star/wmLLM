from copy import deepcopy

import pytest

from wmllm.dataset.cot.forks import trossen_snapshot_hash


@pytest.fixture
def state():
    return {
        "time": 0.02,
        "step_count": 2,
        "qpos": [1.0],
        "qvel": [0.0],
        "qacc_warmstart": [-1.0],
        "act": [],
        "ctrl": [0.0],
        "held": {"left": None, "right": None},
        "stabilized_by": {},
        "commanded_arms_exact": {"left": {"position_mm": [0.000001, 4.0, 5.0]}},
        "invalid_socket_releases": [("b", "c"), ("d", "e")],
        "world_state": {"objects": [{"name": "cube", "pos_cm": [1, 2, 3]}]},
    }


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("qvel", [0.01]),
        ("ctrl", [1.0]),
        ("qacc_warmstart", [1.0]),
        ("time", 0.03),
        ("held", {"left": {"obj": "cube", "local_pos_m": [0, 0, 0]}, "right": None}),
        ("stabilized_by", {"cube": "right"}),
        ("step_count", 3),
        ("act", [0]),
        ("commanded_arms_exact", {"left": {"position_mm": [0.000002, 4.0, 5.0]}}),
        ("stretch_dropped_objects", ["cube"]),
        ("track_orientation", False),
    ],
)
def test_same_world_state_different_dynamics(state, field, value):
    changed = deepcopy(state)
    changed[field] = value
    assert state["world_state"] == changed["world_state"]
    assert trossen_snapshot_hash(state) != trossen_snapshot_hash(changed)


def test_canonical_types_paths_and_key_order(state):
    import numpy as np

    other = dict(reversed(list(state.items())))
    other.update(qpos=np.asarray([1], dtype=">f8"), images=["a.jpg"], commanded_arms={"left": "rounded"})
    other["invalid_socket_releases"] = state["invalid_socket_releases"][::-1]
    assert trossen_snapshot_hash(other) == trossen_snapshot_hash(state)
    del other["qvel"]
    with pytest.raises(ValueError):
        trossen_snapshot_hash(other)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_reject_nonfinite_hidden_state(state, bad):
    state["held"]["left"] = {"local_pos_m": [bad, 0.0, 0.0]}
    with pytest.raises(ValueError):
        trossen_snapshot_hash(state)
