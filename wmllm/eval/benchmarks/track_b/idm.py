"""Language-IDM. Only the replayed physical result determines reach."""

from __future__ import annotations

import io
from collections import Counter

from wmllm.protocols.robot_profile import ARMS

from .action_adapter import arm_errors, command_target, decode_action
from .forward import mean, ratio
from .prompting import IdmPromptInput, render_prompt
from .replay import (
    ReplayMismatch,
    _steps,
    distinguishable,
    evaluate_reach,
    restore_verified,
)

WAIT = _steps([{"left": ["wait"], "right": ["wait"]}])
CONTROLS = ("occluded_after", "swapped_after", "start_only_blind")


def _gray(data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        buf = io.BytesIO()
        Image.new("RGB", image.size, (128, 128, 128)).save(buf, format="PNG")
        return buf.getvalue()


def _diagnostics(batch, case):
    state = case.before.state
    reference = _steps([case.reference["step"]])
    predicted, target = [command_target(b, state, case.profile) for b in (batch, reference)]
    errors = [arm_errors(predicted[s], target[s]) for s in ARMS]

    def active(b):
        return {s for s in ARMS if b.steps[0][s][0].kind != "wait"}

    def directions(b):
        return {
            (s, c.kind, c.axis): c.value > 0
            for s in ARMS
            for c in b.steps[0][s]
            if c.kind in ("move", "rotate")
        }

    def grips(b):
        return {s for s in ARMS if any(c.kind == "gripper" for c in b.steps[0][s])}

    return dict(
        **{k: mean(e[k] for e in errors) for k in errors[0]},
        hand_error=active(batch) != active(reference),
        direction_error=directions(batch) != directions(reference),
        grip_command_error=grips(batch) != grips(reference),
    )


def _trial(replay, batch, alternative=None):
    case = replay.case
    try:
        state, facts = replay.run(batch)
    except ReplayMismatch:
        raise
    except (ValueError, RuntimeError, TimeoutError):
        return {
            "valid": True,
            "reached": False,
            "alternative": False,
            "reason": "execution_failed",
        }

    def reached(target):
        return evaluate_reach(state, target["state"], case.thresholds, (facts, target["facts"]))

    return {
        "valid": True,
        "reached": reached(case.reference),
        "alternative": alternative is not None and reached(alternative),
    }


def _model_trial(replay, predict, mode, alternative):
    case = replay.case
    images = case.after_images
    if mode == "occluded_after":
        images = {k: _gray(v) for k, v in images.items()}
    elif mode == "swapped_after":
        images = case.alternative_images
    prompt = render_prompt(IdmPromptInput(case.before, images), blind=mode == "start_only_blind")
    response = predict(prompt)
    try:
        batch = decode_action(response)
    except (ValueError, TypeError, RecursionError, OverflowError):
        return {
            "valid": False,
            "reached": False,
            "alternative": False,
            "reason": "invalid_action",
        }
    result = _trial(replay, batch, alternative)
    result["wait"] = batch.steps == WAIT.steps
    if mode == "full":
        result["command"] = _diagnostics(batch, case)
    return result


def _verify_alternative(replay):
    case = replay.case
    alt = case.judge["alternative"]
    if (
        not alt
        or not case.alternative_images
        or not distinguishable(
            case.reference,
            alt,
            case.after_images,
            case.alternative_images,
            case.thresholds,
        )
    ):
        return None
    replay.run(_steps([alt["step"]]), reference=alt, images=case.alternative_images)
    replay.restore()
    return alt


def _evaluate(case, predict, env_for, read_facts):
    backend = env_for(case)
    env, key = backend if isinstance(backend, tuple) else (backend, None)
    replay = restore_verified(env, case, snapshot_id=key, read_facts=read_facts)
    alt = _verify_alternative(replay)
    row = {
        "id": case.id,
        "eligible": True,
        "wait_baseline": _trial(replay, WAIT)["reached"],
    }
    for mode in ("full", *CONTROLS):
        if mode == "swapped_after" and alt is None:
            continue
        replay.restore()
        row[mode] = _model_trial(replay, predict, mode, alt)
    return row


def _control_summary(rows, mode):
    matched = [r for r in rows if mode in r]
    original = mean(r[mode]["reached"] for r in matched)
    valid = [r for r in matched if r["full"]["valid"] and r[mode]["valid"]]
    delta = mean(int(r["full"]["reached"]) - int(r[mode]["reached"]) for r in valid)
    report = {
        "count": len(matched),
        "coverage": ratio(len(matched), len(rows)),
        "paired_valid_coverage": ratio(len(valid), len(rows)),
        "reach_rate": original,
        "delta": delta,
    }
    if mode == "swapped_after":
        report.update(
            original_residual_rate=original,
            alternative_reach_rate=mean(r[mode]["alternative"] for r in matched),
            switch_rate=mean(
                r["full"]["reached"]
                and not r["full"]["alternative"]
                and r[mode]["alternative"]
                and not r[mode]["reached"]
                for r in matched
            ),
        )
    return report


def idm(cases, predict, env_for, *, read_facts=None):
    """env_for returns a reusable RPC backend or (backend, live snapshot ID).

    Real episodes rebuild by registered reset + prefix. A judge may supply a
    read-only facts extractor. Missing required facts fail reference verification.
    """
    return reduce_idm(
        evaluate_idm_unit(case, predict, env_for, read_facts=read_facts) for case in cases
    )


def evaluate_idm_unit(case, predict, env_for, *, read_facts=None):
    try:
        return _evaluate(case, predict, env_for, read_facts)
    except ReplayMismatch as exc:
        return {"id": case.id, "eligible": False, "reason": str(exc)}


def reduce_idm(rows):
    rows = list(rows)
    eligible = [r for r in rows if r["eligible"]]
    valid = [r["full"] for r in eligible if r["full"]["valid"]]
    waits = [v for v in valid if v["wait"]]
    controls = {mode: _control_summary(eligible, mode) for mode in CONTROLS}
    passed = (
        all((ctrl["delta"] or 0) > 0 for ctrl in controls.values())
        and (controls["swapped_after"]["switch_rate"] or 0) > 0
    )
    return {
        "count": len(rows),
        "eligible": len(eligible),
        "coverage": ratio(len(eligible), len(rows)),
        "reasons": dict(Counter(r["reason"] for r in rows if not r["eligible"])),
        "reach_rate": mean(r["full"]["reached"] for r in eligible),
        "valid_rate": ratio(len(valid), len(eligible)),
        "command_errors": {k: mean(v["command"][k] for v in valid) for k in valid[0]["command"]}
        if valid
        else {},
        "wait_baseline": mean(r["wait_baseline"] for r in eligible),
        "wait_share": ratio(len(waits), len(valid)),
        "wait_hit_rate": mean(v["reached"] for v in waits),
        "controls": controls,
        "visual_dependence_passed": passed,
        "rows": rows,
    }
