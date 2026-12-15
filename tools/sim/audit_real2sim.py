"""CPU diagnostics for a Trossen Real2Sim scene. All distances are in mm unless specified."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from wmllm.api.causal import _trossen_fk_and_jac
from wmllm.api.protocol import FineARTEeDeltaProtocol
from wmllm.api.types import TaskSpec
from wmllm.env.bimanual_code.engine import (
    _quat_xyzw_to_rotmat,
    _so3_world_error,
    mujoco,
)
from wmllm.env.bimanual_code.onboarding import (
    _read_lerobot_episode_q14,
    build_from_onboarding_spec,
    load_onboarding_spec,
)
from wmllm.env.bimanual_code.replay import FineARTReplayWorker

PROTO = FineARTEeDeltaProtocol(position_unit="cm")


def parse(steps):
    return PROTO.parse_response(json.dumps({"progress": "", "steps": steps}))


def summary(values):
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "median": round(float(np.median(values)), 4),
        "p95": round(float(np.percentile(values, 95)), 4),
        "max": round(max(values), 4),
    }


def target_pixels(engine, renderer, frame, name, image_dir):
    # A yellow target against the wood/grey background in the right wrist image.
    # Keep the two masks independent. Never select real pixels using the simulated pose.
    path = image_dir / f"f{frame:06d}_cam_right_wrist.jpg"
    if not path.is_file():
        return {"frame": frame, "excluded": "missing RGB"}
    with Image.open(path) as img:
        rgb = np.asarray(img.convert("RGB"), dtype=float)
    if rgb.shape != (360, 640, 3):
        raise ValueError(f"Expected 640x360 at {path}")
    r, g, b = rgb.transpose(2, 0, 1)
    renderer.update_scene(engine.data, camera="cam_right_wrist")
    seg = renderer.render()
    body = engine.model.body("obj_" + name).id
    ids = np.flatnonzero(engine.model.geom_bodyid == body)
    sim = np.isin(seg[:, :, 0], ids) & (seg[:, :, 1] == int(mujoco.mjtObj.mjOBJ_GEOM))
    record = {"frame": frame, "sim_area": int(sim.sum())}
    if sim.sum() < 100 or sim[0].any() or sim[-1].any() or sim[:, 0].any() or sim[:, -1].any():
        return dict(record, excluded="sim target hidden or clipped")
    sy, sx = np.nonzero(sim)
    for threshold in (35, 50, 65):
        mask = (g - b > threshold) & (r - b > threshold) & (g > 75) & (r > 85) & (np.abs(r - g) < 75)
        y, x = np.nonzero(mask)
        if len(x) < 100:
            continue
        record[str(threshold)] = {
            "real_area": len(x),
            "centroid_delta_px": round(math.hypot(x.mean() - sx.mean(), y.mean() - sy.mean()), 3),
            "real_center": [round(float(x.mean()), 2), round(float(y.mean()), 2)],
            "sim_center": [round(float(sx.mean()), 2), round(float(sy.mean()), 2)],
            "iou": round(float((mask & sim).sum() / (mask | sim).sum()), 4),
        }
    return record


def replay_metrics(worker, task, record, dense, image_dir=None, *, empty_scene=False, recorded_clock=False):
    frames, states, times = dense
    ts = np.asarray(times) - times[0]
    if not np.all(np.diff(frames) == 1) or not np.all(np.diff(ts) > 0):
        raise ValueError("Non-contiguous frames or timestamps")
    reference = {}
    for arm, off in (("left", 0), ("right", 7)):
        poses = [_trossen_fk_and_jac(arm, q[off : off + 6])[:2] for q in states]
        reference[arm] = (
            np.array([p for p, _ in poses]) * 1000,
            [m for _, m in poses],
            [1000 * q[off + 6] for q in states],
        )
    rows, pixels, contacts = [], [], []
    obs = worker.reset(task, empty_scene=empty_scene)
    engine = worker.engine
    renderer = None
    if image_dir is not None:
        renderer = mujoco.Renderer(engine.model, height=360, width=640)
        renderer.enable_segmentation_rendering()
    try:
        for k, frame in enumerate(record["frames"]):
            i = frame - frames[0]
            if k:
                command = parse([record["compiled_ee_delta_cm"]["steps"][k - 1]])
                if recorded_clock:
                    # This offline control may use the demonstrated clock. The policy never sees it.
                    ticks = max(1, round((ts[i] - obs.timestamp_s) / engine.model.opt.timestep))
                    outcome = worker.step(command, waypoint_ticks=ticks)
                else:
                    outcome = worker.step(command)
                if outcome.execution_error or outcome.executed_steps != 1:
                    raise ValueError(f"Replay failed at frame {frame}: {outcome.execution_error}")
                obs = outcome.observation
            if not empty_scene:
                body = engine.model.body("obj_" + worker.goal["object"]).id
                overlaps = {}
                for c in engine.data.contact:
                    for a, b in (c.geom, c.geom[::-1]):
                        if engine.model.geom_bodyid[a] == body and c.dist < 0:
                            other = engine.model.geom(int(b)).name
                            overlaps[other] = max(overlaps.get(other, 0.0), round(float(-1000 * c.dist), 4))
                target = worker.goal["object"]
                contacts.append({
                    "frame": frame,
                    "penetration_mm": overlaps,
                    "finger_table_mm": round(1000 * engine._step_finger_depth_m, 4) if k else 0.0,
                    "target_mm": (1000 * engine.data.xpos[body]).tolist(),
                    "touched": [a for a, objs in engine._step_arm_obj_contacts.items() if k and target in objs],
                    "held": [a for a, grip in engine._held.items() if grip and grip["obj"] == target],
                })
            t = obs.timestamp_s
            row = {
                "frame": frame,
                "recorded_s": round(float(ts[i]), 6),
                "replay_s": round(t, 6),
            }
            for arm, state in obs.arms.items():
                p, rot, grips = reference[arm]
                _, angle = _so3_world_error(np.asarray(rot[i]), _quat_xyzw_to_rotmat(state.quaternion_xyzw))
                row[arm] = {
                    "waypoint_mm": float(np.linalg.norm(state.position_mm - p[i])),
                    "angle_deg": math.degrees(angle),
                    "carriage_mm": abs(state.carriage_mm - grips[i]),
                }
                if t <= ts[-1]:
                    at_time = [np.interp(t, ts, axis) for axis in p.T]
                    row[arm]["same_clock_mm"] = float(np.linalg.norm(np.subtract(state.position_mm, at_time)))
            rows.append(row)
            if renderer is not None:
                pixels.append(target_pixels(engine, renderer, frame, worker.goal["object"], image_dir))
    finally:
        if renderer is not None:
            renderer.close()
    metrics = {}
    for group, arms in (
        ("left", ["left"]),
        ("right", ["right"]),
        ("pooled", ["left", "right"]),
    ):
        metrics[group] = {
            key: summary([row[a][key] for row in rows[1:] for a in arms if key in row[a]])
            for key in ("waypoint_mm", "angle_deg", "carriage_mm", "same_clock_mm")
        }
    metrics["elapsed_offset_s"] = summary([abs(row["replay_s"] - row["recorded_s"]) for row in rows[1:]])
    metrics["right_wrist"] = {
        k: summary([r[k]["centroid_delta_px"] for r in pixels if k in r]) for k in ("35", "50", "65")
    }
    return {
        "summary": metrics,
        "waypoints": rows,
        "masks": pixels,
        "contacts": contacts,
        "task_success": worker.privileged_state()["task_success"] if not empty_scene else None,
    }


def trials(worker, task, record):
    steps = record["compiled_ee_delta_cm"]["steps"]

    def run(label, current, moves):
        worker.reset(current)
        out = worker.step(parse(moves))
        state = worker.privileged_state()
        return {
            "test": label,
            "error": out.execution_error,
            "steps": out.executed_steps,
            "success": out.success,
            "inside": state["inside"],
            "contact": state["floor_contact"],
            "release_violation": state["release_rule_violated"],
        }

    baseline = run("original", task, steps)
    results = [
        baseline,
        run("wait", task, [{"left": ["wait"], "right": ["wait"]}]),
        run("prefix", task, steps[: len(steps) // 2]),
    ]
    for param in ("x", "y", "table"):
        for mm in (-20, -10, -5, 5, 10, 20):
            scene = json.loads(json.dumps(task.init_kwargs["scene"]))
            if param == "table":
                scene["table_z_m"] += mm / 1000
            for o in scene["objects"]:
                if param == "table":
                    o["pos_m"][2] += mm / 1000
                elif o["name"] == task.init_kwargs["goal"]["object"]:
                    o["pos_m"][int(param == "y")] += mm / 1000
            shifted = replace(task, init_kwargs=dict(task.init_kwargs, scene=scene))
            results.append(run(f"{param}{mm:+d}mm", shifted, steps))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", type=Path, required=True)
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="New directory for task, demonstration and audit",
    )
    parser.add_argument("--yellow-wrist-frames", type=Path, help="Optional ep08691 RGB directory")
    parser.add_argument(
        "--strict", action="store_true", help="Exit 1 if loaded tracking or replay controls fail"
    )
    args = parser.parse_args()
    spec = load_onboarding_spec(args.spec)
    ds = spec["dataset"]
    if ds["mode"] != "real_lerobot_replay":
        parser.error("Expected a real LeRobot replay")
    if not ds.get("frame_indices"):
        parser.error("Specify frame_indices for the selected vs automatic comparison")
    if args.yellow_wrist_frames and (
        ds["episode_index"] != 8691
        or not args.yellow_wrist_frames.is_dir()
        or spec["task"]["goal"]["object"] != "yellow_cube"
    ):
        parser.error("Provide the ep08691 RGB directory for the yellow cube only")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    worker = FineARTReplayWorker()
    try:
        report = {}
        for mode in ("selected", "automatic"):
            data = dict(ds)
            if mode == "automatic":
                data.pop("frame_indices", None)
            variant = dict(spec, dataset=data)
            dest = args.out_dir / mode
            build_from_onboarding_spec(variant, out_dir_override=dest)
            record = json.loads((dest / "replay_twin_episode.json").read_text())
            if record["execution_error"] or record["executed_steps"] != len(record["frames"]) - 1:
                raise ValueError("Incomplete demonstration")
            task = TaskSpec.from_dict(json.loads((dest / "task.jsonl").read_text()))
            dense = _read_lerobot_episode_q14(
                dict(
                    variant,
                    dataset=dict(
                        data,
                        frame_indices=None,
                        max_waypoints=record["frames"][-1] - record["frames"][0] + 1,
                        frame_start=record["frames"][0],
                        frame_end=record["frames"][-1],
                    ),
                )
            )
            metrics = replay_metrics(
                worker,
                task,
                record,
                dense,
                args.yellow_wrist_frames if mode == "selected" else None,
            )
            # Same commands, clock, FK reference, and simulator with only the scene objects removed.
            metrics["empty_scene"] = replay_metrics(worker, task, record, dense, empty_scene=True)
            print(
                mode,
                "empty scene (mm)",
                metrics["empty_scene"]["summary"]["pooled"]["waypoint_mm"],
                flush=True,
            )
            metrics["recorded_clock"] = replay_metrics(worker, task, record, dense, recorded_clock=True)
            metrics["trials"] = trials(worker, task, record)
            summary_by_arm = metrics["summary"]
            checks = {
                arm: summary_by_arm[arm]["waypoint_mm"]["p95"] <= 2
                and summary_by_arm[arm]["angle_deg"]["p95"] <= 1.5
                for arm in ("left", "right", "pooled")
            }
            original, wait, prefix = metrics["trials"][:3]
            checks["controls"] = original["success"] and not (wait["success"] or prefix["success"])
            timed = metrics["recorded_clock"]
            checks["recorded_clock"] = timed["task_success"] and all(
                timed["summary"][arm]["waypoint_mm"]["p95"] <= 2
                and timed["summary"][arm]["angle_deg"]["p95"] <= 1.5
                for arm in ("left", "right", "pooled")
            )
            metrics["checks"] = checks
            metrics["model_version"] = record["model_version"]
            metrics["real_fidelity"] = "unverified" if all(checks.values()) else "failed"
            report[mode] = metrics
            print(mode, metrics["summary"], flush=True)
            print([(x["test"], x["success"]) for x in metrics["trials"]], flush=True)
        (args.out_dir / "audit.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        failed = any(m["real_fidelity"] == "failed" for m in report.values())
        print("Loaded replay checks:", "FAILED" if failed else "passed (real fidelity unverified)")
        if args.strict and failed:
            raise SystemExit(1)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
