"""Score causal actuator prediction separately from autonomous RUA imitation."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
from scipy.spatial.transform import Rotation

from wmllm.agent.rua.nero import factory, resample, rollout
from wmllm.env.nero_twin import Twin, forward


def errors(pred, reference, flange):
    xyz, rot = forward(pred)
    actual = Rotation.from_euler("xyz", flange[:, :, 3:].reshape(-1, 3))
    delta = Rotation.from_matrix(rot.reshape(-1, 3, 3)).inv() * actual
    diff = np.abs(pred - reference).reshape(-1, 2, 8)
    # Each sample contributes one observation for each arm. Joint error is the worst joint.
    return np.stack(
        [
            np.linalg.norm(xyz - flange[:, :, :3], axis=-1) * 1000,
            np.degrees(delta.magnitude()).reshape(-1, 2),
            diff[:, :, :7].max(axis=2),
            diff[:, :, 7] * 1000,
        ],
        axis=-1,
    )


def p95(values):
    return dict(
        zip(
            ("flange_mm", "angle_deg", "joint_rad", "width_mm"),
            np.quantile(values.reshape(-1, 4), 0.95, axis=0).round(6).tolist(),
        )
    )


def select_context(bundle, records, mode):
    """Pick conditioning strength per task on development demonstrations only."""
    make = factory(bundle["tasks"])
    trials = {}
    for key, task in bundle["tasks"].items():
        candidates = []
        for weight in bundle["recipe"]["color_weights"]:
            task["color_weight"] = weight
            scores = []
            for r in records:
                if str(len(r.colors) - 1) != key:
                    continue
                controller = make(bundle, r.colors, r.image, mode)
                pred, _ = rollout(controller, bundle["servo"], r.state[0])
                _, err = phase_errors(r, controller, pred)
                scores.append(p95(err)["flange_mm"])
            if not scores:
                raise ValueError(f"No development episodes for task {key}")
            candidates.append({"color_weight": weight, "mean_p95_mm": round(float(np.mean(scores)), 4)})
        chosen = min(candidates, key=lambda x: x["mean_p95_mm"])
        task["color_weight"] = chosen["color_weight"]
        trials[key] = {"chosen": chosen, "candidates": candidates}
    return trials


def phase_errors(record, policy, predicted):
    if list(record.stages) != list(policy.stages):
        raise ValueError(f"Task stages do not match: {record.episode}")
    start = next(iter(record.stages.values())).start
    aligned = []
    slices = {}
    for name, span in record.stages.items():
        window = policy.stages[name]
        aligned.append(resample(predicted[window], span.stop - span.start))
        slices[name] = slice(span.start - start, span.stop - start)
    return slices, errors(np.vstack(aligned), record.state[start:], record.flange[start:])


def compare(bundle, record, make, mode):
    # End the autonomous rollout before consulting commands, annotations or future states.
    initial = record.state[0].copy()
    policy = make(bundle, record.colors, record.image, mode)
    predicted, usage = rollout(policy, bundle["servo"], initial)
    twin = Twin(bundle["servo"], initial)
    simulated = np.array([twin.step(u) for u in record.commands[:-1]])
    q, flange = record.state[1:], record.flange[1:]
    results = {
        "twin": errors(simulated, q, flange),
        "direct": errors(record.commands[:-1], q, flange),
        "fk": errors(q, q, flange),
    }
    # Phase alignment is diagnostic only. Keep a second, unwarped comparison on the common clock.
    start = next(iter(record.stages.values())).start
    t = np.minimum(np.arange(len(q) - start) + 1, len(predicted) - 1)
    results["clock"] = errors(predicted[t], q[start:], flange[start:])
    slices, results["policy"] = phase_errors(record, policy, predicted)
    worst = {}
    for name, seg in slices.items():
        worst[name] = p95(results["policy"][seg])["flange_mm"]
    row = {
        "episode": record.episode,
        "score": record.score,
        "colors": record.colors,
        "inputs": record.evidence,
        "transitions": len(q),
        "usage": usage,
        "support": policy.support,
        "stage_p95_mm": worst,
        "p95": {key: p95(arr) for key, arr in results.items()},
    }
    return row, results


def evaluate(bundle, records, mode):
    make = factory(bundle["tasks"])
    rows = []
    all_errors = defaultdict(list)
    by_stage = defaultdict(list)
    for record in records:
        row, values = compare(bundle, record, make, mode)
        rows.append(row)
        for k, v in values.items():
            all_errors[k].append(v)
        for name, error in row["stage_p95_mm"].items():
            by_stage[name].append((error, row["episode"]))
    metrics = {k: p95(np.concatenate(blocks)) for k, blocks in all_errors.items()}
    limits = bundle["recipe"]["p95_limits"]
    checks = {
        name: {key: metrics[name][key] <= limit for key, limit in group.items()}
        for name, group in limits.items()
    }
    hardest = sorted(
        [
            {
                "stage": k,
                "episode": max(v)[1],
                "worst_mm": max(v)[0],
                "median_mm": round(float(np.median([e for e, _ in v])), 3),
                "episodes": len(v),
            }
            for k, v in by_stage.items()
        ],
        key=lambda x: -x["median_mm"],
    )
    by_task = {}
    for n in (1, 3):
        indices = [i for i, r in enumerate(rows) if len(r["colors"]) == n + 1]
        if indices:
            by_task[str(n)] = {
                k: p95(np.concatenate([blocks[i] for i in indices])) for k, blocks in all_errors.items()
            }
    return {
        "episodes": rows,
        "by_task": by_task,
        "mode": mode,
        "p95": metrics,
        "limits": limits,
        "checks": checks,
        "stages": hardest,
        "transitions": sum(row["transitions"] for row in rows),
        "steps": sum(row["usage"]["steps"] for row in rows),
    }
