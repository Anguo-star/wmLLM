"""Compare upstream PiPER with wmLLM on the same commands. Run in inspatio-py312."""

import argparse
import base64
import json
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import numpy as np
from r2s2r.code_policy.contract import load_contract
from r2s2r.code_policy.evaluate import load_backend, load_policy

from wmllm.api.types import ActionChunk, TaskSpec
from wmllm.env import create_env
from wmllm.env.inspatio import NAME, public_tasks, task_dir
from wmllm.env.inspatio.skills import PLACEMENTS, skill


def compare(native, policy, env, task, limit, output):
    regime = task.init_kwargs["regime"]
    obs = native.reset(regime, task.seed)
    policy.reset(native.task_info())
    other = env.reset(task)
    sides = list(obs.q_pos)
    rows = []
    carry = []
    done = False
    elapsed = 0.0
    max_error = 0.0
    for index in range(limit + 1):
        assert not other.frames and obs.step == other.step_index
        for side in sides:
            arm = other.arms[side]
            difference = np.r_[
                obs.q_pos[side] - arm.qpos,
                obs.q_vel[side] - other.extra["qvel"][side],
                obs.gripper_pos[side] * 1000 - arm.carriage_mm,
            ]
            if not np.isfinite(difference).all():
                raise ValueError("Non-finite state")
            max_error = max(max_error, float(abs(difference).max()))
        if index == limit or done:
            break
        action = policy.act(obs)
        obs, done = native.step(action)
        row = [v for s in sides for v in (*action.joint_targets[s], 1000 * action.gripper_targets[s])]
        rows.append(row)
        if action.metadata.get("phase") == "carry":
            carry.append(len(rows))
        flags = {"done": done, "hold": action.hold}
        command = ActionChunk.from_vectors([row], metadata=flags)
        start = perf_counter()
        result = env.step(command)
        elapsed += perf_counter() - start
        other = result.observation
        assert result.terminated == done
        assert not result.truncated
    grade = native.grade()
    score = env.finalize()
    assert score == env.finalize() == env.privileged_state()
    assert grade.success and grade.success == score["task_success"]
    assert grade.metrics == score["metrics"] and grade.safety_violations == score["violations"]
    assert max_error < 1e-8, (task.task_id, max_error)

    # Repeat with 32 control ticks per RPC, then read only three front views.
    env.reset(task)
    start = perf_counter()
    for offset in range(0, len(rows), 32):
        end = offset + 32
        env.step(ActionChunk.from_vectors(rows[offset:end], metadata=flags if end >= len(rows) else {}))
    batch_seconds = perf_counter() - start
    assert env.finalize() == score
    visual = replace(task, init_kwargs={**task.init_kwargs, "views": ["front"]})
    initial = env.reset(visual)
    mid = carry[len(carry) // 2] if carry else len(rows) // 2
    middle = env.step(ActionChunk.from_vectors(rows[:mid])).observation
    final = env.step(ActionChunk.from_vectors(rows[mid:], metadata=flags))
    assert final.success and env.privileged_state() == score
    for label, view in [("start", initial), ("carry", middle), ("end", final.observation)]:
        (output / f"{task.seed}-{label}.png").write_bytes(base64.b64decode(view.frames[0].image_base64))

    # A policy that stops immediately must receive no success reward.
    start = env.reset(task)
    wait = [v for s in sides for v in (*start.arms[s].qpos, start.arms[s].carriage_mm)]
    idle = env.step(ActionChunk.from_vectors([wait], metadata={"hold": True, "done": True}))
    assert idle.terminated and idle.success is False
    return {
        "case": task.task_id,
        "seed": task.seed,
        "score": score,
        "idle_success": idle.success,
        "max_state_difference": max_error,
        "step_seconds": elapsed,
        "batch_seconds": batch_seconds,
        "mid": mid,
    }


def replay_batch(batch, output):
    """Exercise the same TaskSpec, worker and terminal judge used by rollout clients."""
    env = create_env(NAME)
    records = []
    try:
        for split in ("train", "validation"):
            lines = (batch / f"{split}.jsonl").read_text().splitlines()
            if not lines:
                raise ValueError(f"Empty split: {split}")
            for line in lines:
                task = TaskSpec.from_dict(json.loads(line))
                if task.init_kwargs["split"] != split:
                    raise ValueError("Unexpected task split")
                task = replace(task, init_kwargs={**task.init_kwargs, "views": ["front"]})
                with np.load(batch / "traces" / f"{task.seed}.npz") as trace:
                    rows = trace["commands"]
                    flags = {"done": bool(trace["done"][-1]), "hold": bool(trace["hold"][-1])}
                    if trace["done"][:-1].any() or trace["hold"][:-1].any():
                        raise ValueError("Expected a continuous reference before termination")
                start = env.reset(task)
                mid = len(rows) // 2
                carry = env.step(ActionChunk.from_vectors(rows[:mid])).observation
                end = env.step(ActionChunk.from_vectors(rows[mid:], metadata=flags))
                score = env.finalize()
                if not score["task_success"] or score["steps"] != len(rows):
                    raise RuntimeError(f"Replay mismatch for {task.task_id}: {score}")
                for label, view in [("start", start), ("mid", carry), ("end", end.observation)]:
                    (output / f"{task.seed}-{label}.png").write_bytes(
                        base64.b64decode(view.frames[0].image_base64)
                    )
                env.reset(task)
                if env.finalize()["task_success"]:
                    raise RuntimeError(f"Idle reward for {task.task_id}")
                records.append(
                    {
                        "case": task.task_id,
                        "split": split,
                        "seed": task.seed,
                        "score": score,
                        "idle_success": False,
                    }
                )
                print(split, task.task_id, score["steps"], flush=True)
    finally:
        env.close()
    (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")


def check_placement(zone, output):
    """Audit four public starts without a language model or a live camera stream."""
    from wmllm.env.inspatio.audit import contacts
    from wmllm.env.inspatio.worker import PiperWorker

    records = []
    worker = PiperWorker(placement=PLACEMENTS[zone])
    try:
        for task in public_tasks(views=[]):
            worker.reset(task)
            side = worker.cases[task.seed]["side"]
            with contacts(worker.env) as (physics, phase):
                for action in (side, "grasp", "carry", "release", "park"):
                    phase[0] = action
                    step = worker.step(skill(action))
                    if step.terminated or step.truncated:
                        break
                grade = worker.rpc_finalize()
            depth = -min(physics["contact_mm"].values())
            passed = grade["task_success"] and depth <= 2.0
            row = {
                "case": task.task_id,
                **grade["metrics"]["placement"],
                "zone": zone,
                "passed": passed,
                "rejection": step.execution_error,
                "max_overlap_mm": depth,
                "arm_bin_force_n": worker.env._max_robot_bin,
                "violations": grade["violations"],
            }
            records.append(row)
            print(json.dumps(row), flush=True)
    finally:
        worker.close()
    (output / f"{zone}.json").write_text(json.dumps(records, indent=2) + "\n")
    if not records or not all(r["passed"] for r in records):
        raise SystemExit("Placement check failed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--batch", type=Path, help="Replay both manifests from a prepared directory")
    group.add_argument("--placement", choices=PLACEMENTS, help="Audit upright placement")
    args = parser.parse_args()
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    if args.placement:
        return check_placement(args.placement, output)
    if args.batch:
        return replay_batch(args.batch, output)
    root = task_dir()
    contract, _ = load_contract(root)
    env = create_env(NAME)
    native = load_backend(root, contract)
    native.list_regimes("dev")
    policy, _ = load_policy("policies/qwen_pickbin.py", root, native.task_info())
    records = []
    try:
        for task in public_tasks(views=()):
            record = compare(
                native, policy, env, task, contract["evaluation"]["max_episode_steps"], output
            )
            records.append(record)
            print(task.task_id, record["score"]["steps"], record["max_state_difference"], flush=True)
    finally:
        policy.close()
        native.close()
        env.close()
    (output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
    steps = sum(r["score"]["steps"] for r in records)
    for key in ("step_seconds", "batch_seconds"):
        print(f"{key}: {steps} steps, {steps / sum(r[key] for r in records):.1f} steps/s including RPC")


if __name__ == "__main__":
    main()
