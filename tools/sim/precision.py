"""Compare a single-arm replay with independent observations in the robot world frame."""

import numpy as np


def score_samples(run, arm, checks):
    """Compare exact approach, carry and release samples. A list is the legacy positive example."""
    if isinstance(checks, list):
        checks = {"frames": checks, "held": [False, True, False]}
    if not isinstance(checks, dict) or checks.keys() - {"frames", "held", "target_mm", "tolerance_mm", "success"}:
        raise ValueError("Invalid observation checks")
    frames = checks.get("frames")
    held = checks.get("held")
    if not isinstance(held, list) or len(held) != 3 or any(type(v) is not bool for v in held):
        raise ValueError("Expected three boolean grasp labels")
    steps = {s["frame"]: s for s in run["contacts"]}
    if (
        not isinstance(frames, list)
        or len(frames) != 3
        or any(type(f) is not int or f not in steps for f in frames)
        or frames != sorted(set(frames))
    ):
        raise ValueError("Expected three ordered, exact replay frames")
    observed = [steps[f]["held"] for f in frames]
    result = {
        "held": observed,
        "matches": observed == [[arm] if value else [] for value in held],
        "task_success": run["task_success"],
    }
    if "success" in checks:
        if type(checks["success"]) is not bool:
            raise ValueError("Expected an observed boolean task outcome")
        result["outcome_matches"] = run["task_success"] == checks["success"]
    if "target_mm" in checks or "tolerance_mm" in checks:
        truth = np.asarray(checks.get("target_mm"))
        limit = checks.get("tolerance_mm")
        xyz = np.asarray([steps[f]["target_mm"] for f in frames])
        if (
            truth.shape != (3, 3) or truth.dtype.kind not in "fiu" or not np.isfinite(truth).all()
            or xyz.shape != truth.shape or not np.isfinite(xyz).all()
            or type(limit) not in (int, float) or not 0 < limit < np.inf
        ):
            raise ValueError("Need three finite XYZ samples and a positive tolerance in mm")
        errors = np.linalg.norm(xyz - truth, axis=1)
        result["errors_mm"] = errors.tolist()
        result["within_tolerance"] = bool(np.all(errors <= limit))
    return result


def sample_status(scores):
    """An absent measurement never counts as agreement, even if the simulation succeeds."""
    if not scores:
        raise ValueError("Missing replay scores")
    if any(
        not s["matches"] or s.get("within_tolerance") is False or s.get("outcome_matches") is False
        for s in scores
    ):
        return "mismatch"
    if any("within_tolerance" not in s or "outcome_matches" not in s for s in scores):
        return "unverified"
    return "matched"


def branch_outcomes(trials):
    """A failed execution or an excessive penetration is missing evidence, not a negative label."""
    return {
        f"{point['phase']}/{name}": (
            None if result["error"] or result["finger_table_mm"] > 1 else result["task_success"]
        )
        for point in trials
        for name, result in point["trials"].items()
    }


def branch_stability(trials, variants):
    """Compare both sides of each action pair. Never certify a counterfactual as real."""
    baseline = branch_outcomes(trials)
    result = {}
    for key in baseline:
        phase, action = key.split("/")
        if action == "reference":
            continue
        ref = phase + "/reference"
        pairs = [(row.get(ref), row.get(key)) for row in [baseline, *variants]]
        valid = [pair for pair in pairs if None not in pair]
        status = "unchanged"
        if len(set(valid)) > 1:
            status = "changed"
        elif len(valid) != len(pairs) or not variants:
            status = "incomplete"
        result[key] = dict(
            status=status, valid_pairs=len(valid), total_pairs=len(pairs),
            contrast=pairs[0] == (True, False),
        )
    return result


def review_pairs(comparison, controls, bounded):
    """Prioritize simulation-only contrasts for inspection. This never grants a training label."""
    blockers = []
    if comparison["sample_status"] == "mismatch":
        blockers.append("reference_mismatch")
    if bounded:
        blockers.append("bounded_plane")
    if not all(row["task_success"] for row in comparison["cadence"].values()):
        blockers.append("cadence_failure")
    if any(run["error"] or run["success"] != (key == "default") for key, run in controls.items()):
        blockers.append("control_failure")
    pairs = comparison["branch_stability"]
    shortlist = [k for k, v in pairs.items() if v["status"] == "unchanged" and v["contrast"]]
    return {"blockers": blockers, "inspect": [] if blockers else shortlist}
