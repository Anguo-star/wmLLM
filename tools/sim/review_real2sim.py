"""Rebuild a reviewed FineART cohort offline. Never add camera or Parquet reads to reset/step."""

import argparse
import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from tools.sim.audit_real2sim import PROTO, FineARTReplayWorker, parse, replay_metrics
from tools.sim.fit_wrist_cube import fit_box
from wmllm.env.bimanual_code.engine import discover_trossen_urdf
from wmllm.env.bimanual_code.model import load_model, observe
from wmllm.env.bimanual_code.onboarding import (
    _read_lerobot_episode_q14,
    compile_replay_steps,
    default_path_env,
)
from wmllm.env.bimanual_code.vision import _centers, project

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / "configs/real2sim/scenes/fineart_yellow_bin.yaml"


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")


def reference(dense, table, stride=6):
    frames, states, times = dense
    idx = [*range(0, len(states) - 1, stride), len(states) - 1]
    steps = compile_replay_steps([states[i] for i in idx], table, PROTO)
    return {
        "frames": [frames[i] for i in idx],
        "timestamps": [times[i] for i in idx],
        "compiled_ee_delta_cm": {"steps": steps},
    }


def direct_contacts(engine, frames, states):
    """Check the same model against measured joints, without IK or interpolation."""
    hits, self_frames = [], set()
    left, right = (engine._arm_body_ids[a] for a in ("left", "right"))
    for frame, q in zip(frames, states):
        engine.set_joint_state_14d(q)
        for c in engine.data.contact:
            a, b = map(int, engine.model.geom_bodyid[c.geom])
            if (a in left and b in left) or (a in right and b in right):
                self_frames.add(frame)
            if (a in left and b in right) or (b in left and a in right):
                hits.append(
                    {
                        "frame": frame,
                        "mm": round(-1000 * float(c.dist), 3),
                        "pair": [engine.model.body(i).name for i in (a, b)],
                    }
                )
    return {
        "frames": sorted({h["frame"] for h in hits}),
        "self_frames": sorted(self_frames),
        "worst": max(hits, key=lambda h: h["mm"], default=None),
    }


def align_bin(engine, floor_state, anchors, marks):
    """Correct nominal high-camera rotation using two table landmarks, keeping its origin fixed."""
    engine.set_joint_state_14d(floor_state)
    tips = [i for pair in engine._finger_geom_ids.values() for i in pair]
    vertical = np.abs(engine.data.geom_xmat[tips].reshape(-1, 3, 3)[:, 2])
    lower = engine.data.geom_xpos[tips, 2] - (vertical * engine.model.geom_size[tips]).sum(axis=1)
    table = round(float(lower.min()) * 1000, 1)
    camera = engine.data.cam("cam_high")
    eye = camera.xpos * 1000
    rotation = camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
    intrinsics = json.loads((discover_trossen_urdf().parent / "cameras/intrinsics.json").read_text())
    k = intrinsics["cameras"]["cam_high"]
    pixels = np.asarray(marks["table_px"])
    anchors = np.asarray(anchors)
    if any(v.shape != (2, 2) or not np.isfinite(v).all() for v in (pixels, anchors)):
        raise ValueError("Expected two finite table landmarks")
    rays = _centers(pixels, table, eye, rotation, k) - eye
    xyz = np.column_stack((anchors, [table, table]))
    directions = xyz - eye
    for vectors in (rays, directions):
        if np.linalg.matrix_rank(vectors) < 2:
            raise ValueError("Need two distinct table landmarks")
        vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    # A proper rotation, never a reflection. No actions, task labels or outcomes enter the fit.
    u, _, vt = np.linalg.svd(rays.T @ directions)
    corrected = (u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt).T @ rotation
    rim = np.asarray(marks["rim_px"])
    if rim.shape != (4, 2) or not np.isfinite(rim).all() or len(np.unique(rim, axis=0)) != 4:
        raise ValueError("Expected four finite bin corners")
    size = np.asarray(marks["bin_size"])
    if size.shape != (3,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("Expected three positive bin dimensions in mm")
    corners = _centers(rim, table + size[2], eye, corrected, k)
    return {
        "table_z_mm": table,
        "bin_xy": corners.mean(axis=0)[:2].round().astype(int).tolist(),
        "rim_edges_mm": np.linalg.norm(corners - np.roll(corners, 1, axis=0), axis=1).round(1).tolist(),
        "anchor_residual_px": np.linalg.norm(project((xyz - eye) @ corrected, k) - pixels, axis=1).round(2).tolist(),
    }


def fit_target(engine, spec, path, states, table):
    ids, count = spec["silhouettes"], spec["fit"]
    grasp, release = spec["decisions"]
    if not 0 < count < len(ids) or ids != sorted(set(ids)) or not ids[-1] < grasp < release <= spec["window"][1]:
        raise ValueError("Need ordered pre-grasp fit and check frames")
    name = f"cam_{spec['arm']}_wrist"
    camera = json.loads((discover_trossen_urdf().parent / "cameras/intrinsics.json").read_text())["cameras"][
        name
    ]
    with Image.open(path) as image:
        if image.size != (640, 360 * len(ids)):
            raise ValueError(f"Wrong mask dimensions in {path}")
        masks = np.asarray(image, dtype=bool).reshape(len(ids), 360, 640)
    eyes, rotations, centers = [], [], []
    for i, frame in enumerate(ids):
        engine.set_joint_state_14d(states[frame])
        cam = engine.data.cam(name)
        eyes.append(1000 * cam.xpos)
        rotations.append(cam.xmat.reshape(3, 3) @ np.diag([1, -1, -1]))
        if i < count:
            uv = np.mean(np.nonzero(masks[i]), axis=1)[::-1]
            centers.append(_centers(uv, table + 14, eyes[-1], rotations[-1], camera)[:2])
    initial = [*np.median(centers, axis=0), 27, 0]
    result = fit_box(
        masks,
        np.array(eyes),
        np.array(rotations),
        camera,
        table,
        initial,
        count,
        aspect=spec["aspect"],
    )
    return dict(result, camera=name, fit_frames=ids[:count], check_frames=ids[count:])


def build_scene(out, spec, fit, q):
    config = yaml.safe_load(TEMPLATE.read_text())
    scene = config["scene"]
    if "table_z_mm" in spec:
        config["robot"]["physics_profile"] = "assisted_v3"
        scene["table_z_mm"] = spec["table_z_mm"]
    assets = {obj["name"]: obj for obj in scene["objects"]}
    goal = config["task"]["goal"]
    target, tray = assets[goal["object"]], assets[goal["socket"]]
    edge = fit["edge_mm"]
    target.update(name="yellow_block", dimensions_mm=[round(edge * spec["aspect"], 1), edge, edge])
    size = spec.get("bin_size", tray["dimensions_mm"])
    tray.update(
        name="gray_bin",
        dimensions_mm=size,
        center_mm=[*spec["bin_xy"], round(scene["table_z_mm"] + size[2] / 2, 4)],
    )
    scene["objects"] = [target, tray]
    goal.update(object=target["name"], socket=tray["name"])
    config["task"]["instruction"] = "Place the yellow block in the gray bin."
    path = out / "scene.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=110))
    start = fit["fit_frames"][-1]
    pos = [*fit["xy_mm"], scene["table_z_mm"] + edge / 2]
    pose = {"pos_m": [v / 1000 for v in pos], "yaw_rad": fit["yaw_rad"]}
    obs = {
        "id": f"fineart_{out.name}_{start}",
        "q14": q,
        "objects": {target["name"]: pose},
    }
    save(out / "observation.json", obs)
    task = observe(load_model(path), obs)
    save(out / "task.jsonl", task.to_dict())
    return task


def edit(step, side, field, delta):
    """Modify one scalar of a relative command, leaving the suffix unchanged."""
    values = dict(v.rsplit(" ", 1) for v in step[side] if v != "wait")
    values[field] = f"{float(values.get(field, 0)) + delta:+.2f}"
    order = (
        "rotate roll",
        "rotate pitch",
        "rotate yaw",
        "move x",
        "move y",
        "move z",
        "grip",
    )
    return {**step, side: [f"{key} {values[key]}" for key in order if key in values]}


def branches(worker, task, record, spec):
    steps = record["compiled_ee_delta_cm"]["steps"]
    times = np.array(record["timestamps"]) - record["timestamps"][0]
    frames = record["frames"]
    engine = worker.engine
    side = spec["arm"]

    def advance(i, command):
        ticks = round((times[i + 1] - (engine.data.time - worker.t0)) / engine.model.opt.timestep)
        result = worker.step(parse([command]), waypoint_ticks=max(1, ticks))
        return result.execution_error

    def outcome(error):
        state = worker.privileged_state()
        xyz = engine.data.body("obj_" + worker.goal["object"]).xpos * 1000
        return dict(
            error=error,
            held=engine._held[side] is not None,
            xyz_mm=xyz.round(2).tolist(),
            **{
                k: state[k]
                for k in (
                    "inside",
                    "floor_contact",
                    "release_rule_violated",
                    "task_success",
                )
            },
        )

    results = []
    for phase, frame in zip(("grasp", "release"), spec["decisions"]):
        point = next(i for i, f in enumerate(frames[1:]) if f >= frame)
        worker.reset(task)
        for i in range(point):
            if error := advance(i, steps[i]):
                raise ValueError(error)
        trials = {}
        for label, command in (
            ("reference", steps[point]),
            ("x_minus_30mm", edit(steps[point], side, "move x", -3)),
            ("x_plus_30mm", edit(steps[point], side, "move x", 3)),
            ("open_6mm", edit(steps[point], side, "grip", 6)),
        ):
            snapshot = worker.rpc_snapshot()
            try:
                error = advance(point, command)
                for i in range(point + 1, len(steps)):
                    if error:
                        break
                    error = advance(i, steps[i])
                trials[label] = dict(command=command, **outcome(error))
            finally:
                worker.rpc_restore(snapshot["snapshot_id"])
        results.append(
            {
                "phase": phase,
                "prefix_steps": point,
                "frame": frames[point + 1],
                "trials": trials,
            }
        )
    return results


def controls(worker, task, steps):
    """Use only the environment clock for all three controls."""

    def run(commands):
        worker.reset(task)
        for i, command in enumerate(commands, start=1):
            result = worker.step(parse([command]))
            if result.execution_error:
                break
        return {
            "success": result.success,
            "error": result.execution_error,
            "steps": i,
            "elapsed_s": round(result.observation.timestamp_s, 4),
        }

    wait = {"left": ["wait"], "right": ["wait"]}
    return {"default": run(steps), "wait": run([wait] * len(steps)), "prefix": run(steps[: len(steps) // 2])}


def bin_checks(worker, task, record, segment):
    """Perturb one coordinate of the estimated bin center, keeping all controls fixed."""
    for axis in (0, 1):
        for mm in (-10, 10):
            kw = copy.deepcopy(task.init_kwargs)
            tray = next(obj for obj in kw["scene"]["objects"] if obj["name"] == kw["goal"]["socket"])
            tray["pos_m"][axis] += mm / 1000
            shifted = replace(task, init_kwargs=kw)
            result = replay_metrics(worker, shifted, record, segment, recorded_clock=True)
            yield {"axis": "xy"[axis], "mm": mm, "success": result["task_success"]}


def review(worker, root, out, episode, spec, calibration=None):
    start, end = spec["window"]
    loaded = "silhouettes" in spec
    first = start
    if calibration and loaded:
        marks = calibration["episodes"][episode]
        first = marks["floor_frame"]
        if not 0 <= first < start or not 0 <= marks["image_frame"] <= spec["silhouettes"][spec["fit"] - 1]:
            raise ValueError("Calibration cannot use future frames")
    # Keep the annotated window intact. Allow 0.6 s of follow-through for the separate object test.
    stop = end + (18 if loaded else 0)
    shard = (
        Path(default_path_env()["DATA_DIR"])
        / f"lerobot/FineART/data/chunk-000/file-{spec['shard']:03}.parquet"
    )
    dense = _read_lerobot_episode_q14(
        {
            "dataset": {
                "parquet_path": str(shard),
                "episode_index": episode,
                "frame_start": first,
                "frame_end": stop,
                "max_waypoints": stop - first + 1,
            }
        }
    )
    if dense[0] != list(range(first, stop + 1)):
        raise ValueError(f"Incomplete episode {episode}")
    floor_state = dense[1][0]
    dense = tuple(col[start - first:] for col in dense)
    window = tuple(col[: end - start + 1] for col in dense)
    base = load_model(TEMPLATE)
    table = base["template"]["scene"]["table_z_m"]
    # The empty control removes all objects, including this template placeholder.
    empty = observe(
        base,
        {
            "id": str(episode),
            "q14": dense[1][0],
            "objects": {"yellow_cube": {"pos_m": [0, 0, 0]}},
        },
    )
    if calibration:
        empty.init_kwargs["robot"]["physics_profile"] = "assisted_v3"
        if loaded:
            worker.reset(empty, empty_scene=True)
            layout = align_bin(worker.engine, floor_state, calibration["table_xy"], marks)
            save(out / "layout.json", {**marks, **layout})
            spec = dict(spec, bin_size=marks["bin_size"], aspect=marks.get("aspect", spec["aspect"]), **layout)
            table = layout["table_z_mm"] / 1000
            empty.init_kwargs["scene"]["table_z_m"] = table
    record = reference(window, table)
    try:
        metrics = replay_metrics(worker, empty, record, window, empty_scene=True, recorded_clock=True)
    except ValueError as exc:
        if "ARM_ARM_COLLISION" not in str(exc):
            raise
        metrics = {"error": str(exc)}
    metrics["direct_contacts"] = direct_contacts(worker.engine, *window[:2])
    save(out / "empty.json", metrics)
    if not loaded:
        return
    states = dict(zip(*dense[:2]))
    fit = fit_target(worker.engine, spec, root / f"mask_{episode}.png", states, table * 1000)
    save(out / "fit.json", fit)
    initial = fit["fit_frames"][-1]
    task = build_scene(out, spec, fit, states[initial])
    segment = tuple(col[initial - start :] for col in dense)
    record = reference(segment, table)
    save(out / "reference.json", record)
    metrics = replay_metrics(worker, task, record, segment, recorded_clock=True)
    save(out / "loaded.json", metrics)
    trials = branches(worker, task, record, spec)
    references = [t["trials"]["reference"] for t in trials]
    if any(r["error"] or r["task_success"] != metrics["task_success"] for r in references):
        raise ValueError(f"Branch reference diverged in {episode}")
    save(out / "branches.json", trials)
    save(out / "controls.json", controls(worker, task, record["compiled_ee_delta_cm"]["steps"]))
    save(out / "bin_checks.json", list(bin_checks(worker, task, record, segment)))
    if calibration:
        # Keep the reference and the two denser clock checks separate from the reset.
        cadence = {}
        for stride in (6, 3, 1):
            if stride != 6:
                moves = reference(segment, table, stride)
                metrics = replay_metrics(worker, task, moves, segment, recorded_clock=True)
            cadence[stride] = {"success": metrics["task_success"], "summary": metrics["summary"]}
        save(out / "cadence.json", cadence)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=ROOT / "examples/real2sim/batch_01/review.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="Use Stationary AI geometry and pre-grasp landmarks")
    args = parser.parse_args()
    calibration = yaml.safe_load(args.calibration.read_text()) if args.calibration else None
    if args.calibration and (not isinstance(calibration, dict) or not calibration.get("episodes")):
        parser.error("Expected a calibration with episode landmarks")
    worker = FineARTReplayWorker()
    try:
        for episode, spec in yaml.safe_load(args.review.read_text()).items():
            if type(episode) is not int or episode < 0:
                raise ValueError("Expected a non-negative FineART episode index")
            out = args.out_dir / str(episode)
            out.mkdir(parents=True, exist_ok=False)
            review(worker, args.review.parent, out, episode, spec, calibration)
            print(f"{episode}  {out}", flush=True)
    finally:
        worker.close()


if __name__ == "__main__":
    main()
