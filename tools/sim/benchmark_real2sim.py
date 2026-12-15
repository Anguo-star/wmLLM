"""Measure the actual recorded scene, excluding dataset loading, RPC and model inference."""

from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import TaskSpec
from wmllm.env.bimanual_code.onboarding import (
    build_from_onboarding_spec,
    load_onboarding_spec,
)
from wmllm.env.bimanual_code.replay import FineARTReplayWorker


def stats(samples):
    p50, p95 = np.percentile(samples, [50, 95])
    return {"n": len(samples), "p50_ms": round(float(p50), 4), "p95_ms": round(float(p95), 4)}


def benchmark(worker, task, record, repeats, render):
    steps = record["compiled_ee_delta_cm"]["steps"]
    proto = FineARTEeDeltaProtocol(position_unit="cm", max_steps_per_turn=len(steps))
    commands = [proto.parse_response(json.dumps({"progress": "", "steps": [s]})) for s in steps]
    reset, restore = [], []
    for _ in range(repeats + 1):
        t = perf_counter()
        worker.reset(task)
        reset.append((perf_counter() - t) * 1000)
    e = worker.engine
    # Alternate two observations of the same geometry. Never use the probe for scoring.
    probe = copy.deepcopy(task)
    kw = probe.init_kwargs
    target = next(o for o in kw["scene"]["objects"] if o["name"] == kw["goal"]["object"])
    target["pos_m"][0] += 0.001
    kw["q14_start"][0] += 0.001
    changed = []
    for i in range(repeats):
        t = perf_counter()
        worker.reset(task if i % 2 else probe)
        changed.append((perf_counter() - t) * 1000)
        if worker.engine is not e:
            raise RuntimeError("Changing the initial state rebuilt the simulator")
    worker.reset(task)
    snap = e.snapshot()
    if "default_control" in record:
        # Review saves two clocks. Recreate the default-clock batch outside the timed runs.
        expected = record["default_control"]
        out = worker.step(proto.parse_response(json.dumps({"progress": "", "steps": steps})))
        if out.execution_error or out.executed_steps != len(steps):
            raise RuntimeError(f"Incomplete batch replay: {out.execution_error}")
        if expected["error"] or out.success != expected["success"]:
            raise RuntimeError("Batch replay differs from the default-clock control")
        record = dict(record, world_state_after=worker.privileged_state()["world_state"], task_success=out.success)
    report = {
        "task": task.task_id,
        "steps": len(steps),
        "first_reset_ms": reset[0],
        "warm_reset": stats(reset[1:]),
        "changed_observation_reset": stats(changed),
        "cameras": worker.cameras,
        "resolution": task.init_kwargs["scene"]["render_resolution"],
    }

    def run(mode):
        t = perf_counter()
        e.restore(snap)
        restore.append((perf_counter() - t) * 1000)
        states, latencies = [], []
        t = perf_counter()
        for i, cmd in enumerate(commands):
            worker.render_steps = mode == "all" or (mode == "once" and i == 0)
            start = perf_counter()
            out = worker.step(cmd)
            latencies.append((perf_counter() - start) * 1000)
            if out.execution_error or out.executed_steps != 1:
                raise RuntimeError(f"Step {i} failed: {out.execution_error}")
            if len(out.observation.frames) != (len(worker.cameras) if worker.render_steps else 0):
                raise RuntimeError("Unexpected camera count")
            states.append(
                (e.data.qpos.tobytes(), e.data.qvel.tobytes(), out.observation.timestamp_s, out.success)
            )
        return (perf_counter() - t) * 1000, latencies, states, worker.privileged_state()

    _, _, reference, verdict = run("none")
    if (
        verdict["world_state"] != record["world_state_after"]
        or verdict["task_success"] != record["task_success"]
    ):
        raise RuntimeError("One-step execution differs from batch replay")
    report["simulation_s"] = reference[-1][2]
    report["task_success"] = verdict["task_success"]
    if render and not worker.cameras:
        raise ValueError("No cameras declared for rendering")
    for mode in ("none", "once", "all") if render else ("none",):
        if mode == "once":
            t = perf_counter()
            e.render_cameras(worker.cameras)
            report["first_render_ms"] = (perf_counter() - t) * 1000
        total, times = [], []
        for _ in range(repeats):
            ms, durations, states, result = run(mode)
            if states != reference or result != verdict:
                raise RuntimeError(f"Simulation diverged after restore with rendering mode {mode}")
            total.append(ms)
            times.extend(durations)
        report[mode] = {
            "episode": stats(total),
            "step": stats(times),
            "realtime_factor": round(float(1000 * reference[-1][2] / np.median(total)), 3),
        }
    report["restore"] = stats(restore)
    report["same_dynamics"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--spec", type=Path)
    source.add_argument("--episode-dir", type=Path, help="Existing build or review episode directory")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--render", action="store_true", help="Also benchmark one and all rendered steps")
    parser.add_argument("--out-json", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    with TemporaryDirectory() as tmp:
        directory = args.episode_dir or Path(tmp)
        if args.spec:
            spec = load_onboarding_spec(args.spec)
            if spec["dataset"]["mode"] != "real_lerobot_replay":
                parser.error("Expected a recorded FineART episode")
            build_from_onboarding_spec(spec, out_dir_override=directory)
        task = TaskSpec.from_dict(json.loads((directory / "task.jsonl").read_text()))
        replay = directory / "replay_twin_episode.json"
        if replay.is_file():
            record = json.loads(replay.read_text())
        else:
            record = json.loads((directory / "reference.json").read_text())
            record["default_control"] = json.loads((directory / "controls.json").read_text())["default"]
        worker = FineARTReplayWorker()
        try:
            report = benchmark(worker, task, record, args.repeats, args.render)
        finally:
            worker.close()
    result = json.dumps(report, indent=2, allow_nan=False)
    print(result)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(result + "\n")


if __name__ == "__main__":
    main()
