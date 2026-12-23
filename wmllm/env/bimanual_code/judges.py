"""Terminal drawer evaluation. No simulator or training dependencies."""

import math
from copy import deepcopy
from dataclasses import dataclass, field


@dataclass(frozen=True)
class DrawerRule:
    ref: str = "drawer_terminal@v1"
    min_open_m: float = 0.070
    max_slip_m: float = 0.030
    stable_seconds: float = 0.5


DRAWER_TERMINAL_V1 = DrawerRule()


@dataclass
class DrawerJudgeState:
    """One settled origin per reset. Snapshot the verdict along with its branch."""

    origin_xy_m: tuple[float, float]
    judge_ref: str = DRAWER_TERMINAL_V1.ref
    finalized: bool = field(default=False, init=False)
    _result: dict | None = field(default=None, init=False)

    def __post_init__(self):
        self.origin_xy_m = tuple(self.origin_xy_m)
        if (
            self.judge_ref != DRAWER_TERMINAL_V1.ref
            or len(self.origin_xy_m) != 2
            or not all(map(math.isfinite, self.origin_xy_m))
        ):
            raise ValueError("Invalid drawer judge or origin")

    @property
    def task_success(self):
        return self.finalized and self._result["task_success"]

    def finalize(self, engine):
        if self.finalized:
            return deepcopy(self._result)
        rule = DRAWER_TERMINAL_V1
        minimum, maximum = math.inf, 0.0
        samples, last = 0, -1.0
        failure = first = None

        def sample(t, opening, xy):
            nonlocal minimum, maximum, samples, last, failure, first
            slip = math.dist(self.origin_xy_m, xy)
            if (
                not all(map(math.isfinite, (t, opening, slip)))
                or t <= last
                or (not samples and t != 0)
                or t > rule.stable_seconds
            ):
                raise ValueError("Invalid terminal sample")
            samples += 1
            last = t
            minimum = min(minimum, opening)
            maximum = max(maximum, slip)
            if failure is None:
                if opening < rule.min_open_m:
                    failure = "insufficient_opening"
                elif slip >= rule.max_slip_m:
                    failure = "cabinet_slip"
                if failure:
                    first = t

        engine.advance_terminal_window(rule.stable_seconds, sample)
        if last != rule.stable_seconds:
            raise ValueError("Incomplete terminal window")
        self._result = {
            "evaluated": True,
            "judge_ref": self.judge_ref,
            "task_success": failure is None,
            "failure_reason": failure,
            "metrics": {
                "window_s": last,
                "samples": samples,
                "min_open_mm": minimum * 1000,
                "max_slip_mm": maximum * 1000,
                "first_failure_t_s": first,
            },
        }
        self.finalized = True
        return deepcopy(self._result)
