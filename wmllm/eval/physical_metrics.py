"""Score explicit JSON evidence before WorldState defaults or rounding are applied."""

from __future__ import annotations

import math
import statistics
from collections import Counter, defaultdict
from typing import Any

from wmllm.api.causal import VALID_HELD_BY
from wmllm.api.physical_facts import OBJECT_FLAGS, valid_position

_FIELDS = ("stage_goal_met", "held_by", *OBJECT_FLAGS)
_MISSING = object()


def _facts(row):
    state = row.get("after_state")
    state = state if isinstance(state, dict) else {}
    facts = row.get("physical_facts", state.get("physical_facts", {}))
    facts = facts if isinstance(facts, dict) else {}
    goal = facts.get("stage_goal_met", row.get("stage_goal_met", state.get("stage_goal_met")))
    objects = facts.get("objects", state.get("objects", []))
    if isinstance(objects, list):
        objects = {o["name"]: o for o in objects if isinstance(o, dict) and isinstance(o.get("name"), str)}
    if not isinstance(objects, dict):
        objects = {}
    return goal, {k: v for k, v in objects.items() if isinstance(v, dict)}


def _code(row):
    # An explicit null means no failure. Absence is an unanswered field.
    value = row.get("failure_code", _MISSING)
    if value is None:
        return None
    return value if isinstance(value, str) and value.strip() else _MISSING


def _ratio(n, d):
    return round(n / d, 6) if d else None


class _Scores:
    def __init__(self):
        self.count = 0
        self.total = Counter()
        self.covered = Counter()
        self.correct = Counter()
        self.distances = []
        self.actual = Counter()
        self.predicted = Counter()
        self.hits = Counter()

    def _categorical(self, field, gt, pred):
        def valid(value):
            if field == "held_by":
                return isinstance(value, str) and value in VALID_HELD_BY
            return type(value) is bool

        if valid(gt):
            self.total[field] += 1
            if valid(pred):
                self.covered[field] += 1
                self.correct[field] += gt == pred

    def add(self, gt, pred):
        self.count += 1
        goal, objects = _facts(gt)
        answer, guesses = _facts(pred)
        self._categorical("stage_goal_met", goal, answer)
        for name, obj in objects.items():
            guess = guesses.get(name, {})
            for field in ("held_by", *OBJECT_FLAGS):
                self._categorical(field, obj.get(field), guess.get(field))
            pos, estimate = obj.get("pos_cm"), guess.get("pos_cm")
            if valid_position(pos):
                self.total["pos_cm"] += 1
                if valid_position(estimate):
                    distance = math.dist(pos, estimate)
                    if math.isfinite(distance):
                        self.distances.append(distance)
                        self.covered["pos_cm"] += 1

        code, prediction = _code(gt), _code(pred)
        if code is not _MISSING:
            self.total["failure_code"] += 1
            self.actual[code] += 1
            if prediction is not _MISSING:
                self.covered["failure_code"] += 1
                self.predicted[prediction] += 1
                self.hits[code] += prediction == code

    def summary(self):
        distances = sorted(self.distances)
        f1 = [2 * self.hits[c] / (self.actual[c] + self.predicted[c]) for c in self.actual]
        fields = (*_FIELDS, "pos_cm", "failure_code")
        return {
            "count": self.count,
            **{f"{k}_accuracy": _ratio(self.correct[k], self.total[k]) for k in _FIELDS},
            "pos_l2_cm_mean": statistics.fmean(distances) if distances else None,
            "pos_l2_cm_p95": distances[math.ceil(0.95 * len(distances)) - 1] if distances else None,
            "position_coverage": _ratio(len(distances), self.total["pos_cm"]),
            "failure_code_macro_f1": round(statistics.fmean(f1), 6) if f1 else None,
            "coverage": {k: _ratio(self.covered[k], self.total[k]) for k in fields},
            "denominators": {k: self.total[k] for k in fields},
        }


class PhysicalMetrics:
    """Macro F1 averages GT classes. Missing predictions incur FN without inventing a class."""

    def __init__(self):
        self.all = _Scores()
        self.by_stage = defaultdict(_Scores)
        self.by_code = defaultdict(_Scores)

    def add(self, gt: dict[str, Any], pred: dict[str, Any] | None, *, stage: str | None = None) -> None:
        stage = stage or gt.get("stage_id") or gt.get("stage")
        self.all.add(gt, pred or {})
        if stage:
            self.by_stage[str(stage)].add(gt, pred or {})
        code = _code(gt)
        if code is not _MISSING:
            self.by_code[code].add(gt, pred or {})

    def summary(self) -> dict[str, Any]:
        return {
            **self.all.summary(),
            "per_stage": {k: v.summary() for k, v in self.by_stage.items()},
            "per_failure_code": {
                "no_failure" if code is None else code: {
                    **scores.summary(),
                    "f1": _ratio(2 * self.all.hits[code], self.all.actual[code] + self.all.predicted[code]),
                    "precision": _ratio(self.all.hits[code], self.all.predicted[code]),
                    "recall": _ratio(self.all.hits[code], self.all.actual[code]),
                }
                for code, scores in self.by_code.items()
            },
        }
