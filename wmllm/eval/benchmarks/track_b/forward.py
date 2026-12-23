"""B1 forward prediction and paired counterfactual evaluation on frozen transitions."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from wmllm.api.physical_facts import PhysicalFacts
from wmllm.eval.blind_shortcut import BlindShortcutGate, GateSample
from wmllm.eval.physical_metrics import PhysicalMetrics
from wmllm.protocols.robot_profile import ARMS

from .action_adapter import (
    arm_errors,
    command_target,
    exact,
    finite,
    strict_json,
    validate_state,
)
from .prompting import (
    CounterfactualPromptInput,
    NextStatePromptInput,
    PublicObservation,
    render_prompt,
)
from .replay import EVENTS, _steps, canonical, digest

ERRORS = ("pos_l2_mm", "rot_deg", "opening_mae")


def ratio(n, d):
    return n / d if d else None


def mean(values):
    values = list(values)
    return ratio(sum(values), len(values))


def _aggregate(rows):
    return {k: mean(e[k] for e in rows) for k in ERRORS}


def _errors(actual, expected):
    errors = {s: arm_errors(actual[s], expected[s]) for s in ARMS}
    if not all(math.isfinite(x) for v in errors.values() for x in v.values()):
        raise ValueError("non-finite error")
    return errors


def evaluate_next_state_unit(case, predict):
    """Keep arm-level errors and both baselines, including on invalid responses."""
    step, expected = case.reference["step"], case.reference["state"]
    before = case.before
    prompt = render_prompt(NextStatePromptInput(before, case.task, step))
    target = command_target(_steps([step]), before.state, case.profile)
    baselines = {
        name: _aggregate(_errors(state, expected).values())
        for name, state in (("stay_put", before.state), ("command_target", target))
    }
    row = {"id": case.id, "eligible": True, "valid": False}
    response = predict(prompt)
    try:
        errors = _errors(validate_state(strict_json(response)), expected)
    except (ValueError, TypeError, OverflowError, RecursionError):
        errors = {}
        row["reason"] = "invalid_state"
    else:
        row.update(valid=True, **_aggregate(errors.values()))
    return {
        "row": row,
        "profile": case.profile,
        "errors": errors,
        "activity": {s: "stationary" if step[s] == ["wait"] else "active" for s in ARMS},
        "baselines": baselines,
    }


def reduce_next_state(evidences):
    rows, valid = [], []
    counts = Counter()
    groups, arms, baselines, matched = (defaultdict(list) for _ in range(4))
    for evidence in evidences:
        row, profile = evidence["row"], evidence["profile"]
        rows.append(row)
        counts[profile] += 1
        for label, values in evidence["baselines"].items():
            baselines[label].append(values)
            if row["valid"]:
                matched[label].append(values)
        if row["valid"]:
            valid.append(row)
            groups[profile].append(row)
            for side in ARMS:
                arms[evidence["activity"][side]].append(evidence["errors"][side])
    breakdown = {name: _aggregate(values) for name, values in baselines.items()}
    breakdown.update(
        by_profile={
            name: {**_aggregate(groups[name]), "count": n, "valid_rate": len(groups[name]) / n}
            for name, n in counts.items()
        },
        by_arm={k: _aggregate(arms[k]) for k in ("active", "stationary")},
        valid_subset={k: _aggregate(matched[k]) for k in baselines},
    )
    eligible = sum(row["eligible"] for row in rows)
    return dict(
        **_aggregate(valid),
        valid_rate=ratio(len(valid), eligible),
        coverage=ratio(eligible, len(rows)),
        count=len(rows),
        rows=rows,
        breakdown=breakdown,
    )


def next_state(cases, predict):
    return reduce_next_state(evaluate_next_state_unit(case, predict) for case in cases)


@dataclass(frozen=True)
class Pair:
    id: str
    group: str
    kind: str
    before: PublicObservation
    task: str
    candidates: tuple
    outcomes: tuple

    @classmethod
    def shuffled(cls, case, branch, seed):
        # Stable across Python versions and independent of loader iteration order.
        flip = int(digest(canonical([seed, branch["id"]]))[:2], 16) % 2
        order = (flip, 1 - flip)
        return cls(
            branch["id"],
            case.trajectory_id,
            branch["kind"],
            case.before,
            case.task,
            tuple(branch["candidates"][i] for i in order),
            tuple(case.judge["outcomes"][i] for i in order),
        )


def blind_gate(pairs):
    return BlindShortcutGate().evaluate(
        [
            GateSample(
                pair.group,
                pair.id,
                pair.before.profile,
                pair.kind,
                pair.task,
                {"steps": steps},
                result["physical_facts"]["stage_goal_met"],
                pair.id + label,
            )
            for pair in pairs
            for label, steps, result in zip("AB", pair.candidates, pair.outcomes, strict=True)
        ]
    )


def _prediction(obj):
    if type(obj) is not dict or set(obj) - {"physical_facts", "probability", "events"}:
        raise ValueError("unexpected prediction")
    facts = PhysicalFacts.from_dict(obj.get("physical_facts"))
    if facts.stage_goal_met is None:
        raise ValueError("missing stage_goal_met")
    p = obj.get("probability")
    if "probability" in obj and (not finite(p) or not 0 <= p <= 1):
        raise ValueError("invalid probability")
    events = obj.get("events", {})
    if (
        type(events) is not dict
        or set(events) - set(EVENTS)
        or any(type(v) is not bool for v in events.values())
    ):
        raise ValueError("invalid event")
    return {"physical_facts": facts.to_dict(), "events": events}, p


def _preference(goals):
    return "tie" if goals[0] == goals[1] else "A" if goals[0] else "B"


def _evaluate_pass(pair, predict, blind):
    data = CounterfactualPromptInput(pair.before, pair.task, pair.candidates)
    response = predict(render_prompt(data, blind=blind))
    try:
        obj = exact(strict_json(response), "A", "B")
    except (ValueError, TypeError, RecursionError, OverflowError):
        obj = {}
    targets, goals = [], []
    predictions, probabilities = {}, {}
    for label, truth in zip("AB", pair.outcomes, strict=True):
        goal = PhysicalFacts.from_dict(truth["physical_facts"]).stage_goal_met
        if goal is None:
            raise ValueError("unlabeled branch")
        targets.append(goal)
        try:
            pred, probability = _prediction(obj.get(label))
        except (TypeError, ValueError, OverflowError):
            pred, probability = {}, None
        predictions[label] = pred
        probabilities[label] = probability
        goals.append(pred.get("physical_facts", {}).get("stage_goal_met"))
    preference = _preference(goals) if None not in goals else None
    row = {
        "id": pair.id,
        "valid": None not in goals,
        "correct": targets == goals,
        "targets": targets,
        "predicted": goals,
        "preference": preference,
        "preference_correct": preference == _preference(targets),
    }
    return {"row": row, "predictions": predictions, "probabilities": probabilities}


def evaluate_counterfactual_unit(pair, predict, *, blind_predict=None):
    return {
        "full": _evaluate_pass(pair, predict, False),
        "blind": _evaluate_pass(pair, blind_predict or predict, True),
    }


def _reduce_pass(pairs, evidences, mode):
    metrics = PhysicalMetrics()
    brier, rows = [], []
    totals, covered, hits = Counter(), Counter(), Counter()
    for pair, evidence in zip(pairs, evidences, strict=True):
        result = evidence[mode]
        if result["row"]["id"] != pair.id:
            raise ValueError("counterfactual pair order mismatch")
        rows.append(result["row"])
        for label, truth in zip("AB", pair.outcomes, strict=True):
            pred = result["predictions"][label]
            probability = result["probabilities"][label]
            if probability is not None:
                brier.append((probability - truth["physical_facts"]["stage_goal_met"]) ** 2)
            metrics.add(truth, pred, stage=pair.kind)
            for key, value in truth["events"].items():
                guess = pred.get("events", {}).get(key)
                totals[key] += 1
                covered[key] += guess is not None
                hits[key] += guess is value
    return {
        "pair_accuracy": mean(r["correct"] for r in rows),
        "valid_rate": mean(r["valid"] for r in rows),
        "preference_accuracy": mean(r["preference_correct"] for r in rows),
        "physical": metrics.summary(),
        "brier": mean(brier),
        "brier_coverage": ratio(len(brier), 2 * len(rows)),
        "rows": rows,
        "events": {
            k: {"accuracy": ratio(hits[k], n), "coverage": ratio(covered[k], n)}
            for k, n in totals.items()
        },
    }


def reduce_counterfactual(pairs, evidences):
    pairs, evidences = list(pairs), list(evidences)
    report = blind_gate(pairs)
    full = _reduce_pass(pairs, evidences, "full")
    blind = _reduce_pass(pairs, evidences, "blind")
    gain = full["pair_accuracy"] - blind["pair_accuracy"] if pairs else None
    return dict(
        **full,
        blind=blind,
        visual_gain=gain,
        blind_gate=report,
        freeze_allowed=report["status"] == "pass",
    )


def counterfactual(pairs, predict, *, blind_predict=None):
    pairs = list(pairs)
    evidences = (
        evaluate_counterfactual_unit(pair, predict, blind_predict=blind_predict) for pair in pairs
    )
    return reduce_counterfactual(pairs, evidences)
