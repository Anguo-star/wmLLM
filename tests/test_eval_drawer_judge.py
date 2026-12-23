"""Metric comparisons never depend on the display rounding or recovery anchor."""

from copy import deepcopy

import pytest

from wmllm.env.bimanual_code.judges import DrawerJudgeState


class Window:
    def __init__(self, opening=0.070, slip=0.0):
        self.opening = opening
        self.slip = slip
        self.steps = 0

    def advance_terminal_window(self, duration_s, sample):
        assert duration_s == 0.5
        for i in range(251):
            self.steps += 1
            sample(
                i / 500,
                self.opening if i == 125 else 0.070,
                (self.slip if i == 125 else 0, 0),
            )


@pytest.mark.parametrize(
    ("opening", "slip", "reason"),
    [
        (0.06999, 0, "insufficient_opening"),
        (0.070, 0, None),
        (0.070, 0.02999, None),
        (0.070, 0.030, "cabinet_slip"),
    ],
)
def test_raw_thresholds_and_transient_rebound(opening, slip, reason):
    engine = Window(opening, slip)
    state = DrawerJudgeState((0, 0))
    result = state.finalize(engine)
    assert state.finalized and result["task_success"] is (reason is None)
    assert result["failure_reason"] == reason
    metrics = result["metrics"]
    assert metrics["samples"] == 251 and metrics["window_s"] == 0.5
    assert metrics["min_open_mm"] == pytest.approx(opening * 1000)
    assert metrics["max_slip_mm"] == pytest.approx(slip * 1000)
    assert metrics["first_failure_t_s"] == (0.25 if reason else None)
    assert state.finalize(engine) == result and engine.steps == 251
    metrics.clear()
    assert state.finalize(engine)["metrics"]["samples"] == 251


def test_restore_keeps_settled_origin():
    state = DrawerJudgeState((0.02, 0.025))
    saved = deepcopy(state)
    assert not state.finalize(Window())["task_success"]
    engine = Window()
    engine._cabinet_anchor_xy_m = {"drawer_box": (0, 0)}
    result = saved.finalize(engine)
    assert result["failure_reason"] == "cabinet_slip"
    assert result["metrics"]["first_failure_t_s"] == 0
    assert saved.origin_xy_m == (0.02, 0.025)


@pytest.mark.parametrize("reading", [float("inf"), float("nan")])
def test_invalid_physics_is_not_a_verdict(reading):
    state = DrawerJudgeState((0, 0))
    with pytest.raises(ValueError):
        state.finalize(Window(reading))
    assert not state.finalized
