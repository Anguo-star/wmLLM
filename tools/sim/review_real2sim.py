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
from tools.sim.fit_wrist_cube import box_dimensions, fit_candidates, wrist_views
from tools.sim.precision import branch_outcomes, branch_stability, review_pairs, sample_status, score_samples
from tools.sim.table_plane import estimate_plane, wrist_textures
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


def fingertip_height(engine, floor_state):
    engine.set_joint_state_14d(floor_state)
    tips = [i for pair in engine._finger_geom_ids.values() for i in pair]
    lower = engine.finger_bottom_m(tips)
    desk = engine.model.geom("table_top")
    xy = engine.data.geom_xpos[tips, :2]
    on_table = np.all(np.abs(xy - desk.pos[:2]) <= desk.size[:2], axis=1)
    return round(float(lower[on_table].min()) * 1000, 1) if on_table.any() else np.inf


def grasp_clearance(worker, task, segment, side, release):
    """Lower bound on finger clearance against the fixed initial box, along its three axes."""
    worker.reset(task)
    e = worker.engine
    g = e.model.geom("geom_" + worker.goal["object"])
    rotation = e.data.geom_xmat[g.id].reshape(3, 3).copy()
    center = e.data.geom_xpos[g.id].copy()
    pads = {jaw: [] for jaw in ("left", "right")}
    for gid, (arm, jaw) in e._finger_geom_to_side_jaw.items():
        if arm == side:
            pads[jaw].append(gid)
    ids = np.array(list(pads.values()))
    closest = simultaneous = (float("inf"), None)
    worst = {"mm": 0.0, "frame": None, "arm": None}
    min_gap = np.inf
    fingers = np.array(list(e._finger_geom_to_side_jaw))
    desk = e.model.geom("table_top")
    for frame, state in zip(*segment[:2]):
        e.set_joint_state_14d(state)
        # Prescribed joints can cross the entire table without producing a contact.
        xy = e.data.geom_xpos[fingers, :2]
        over = np.all(np.abs(xy - desk.pos[:2]) <= desk.size[:2], axis=1)
        depths = np.where(over, e.table_z_m - e.finger_bottom_m(fingers), -np.inf)
        min_gap = min(min_gap, -depths.max() * 1000)
        i = depths.argmax()
        if depths[i] * 1000 > worst["mm"]:
            arm, _ = e._finger_geom_to_side_jaw[fingers[i]]
            worst = {"mm": round(1000 * float(depths[i]), 4), "frame": frame, "arm": arm}
        if frame >= release:
            continue
        delta = np.abs((e.data.geom_xpos[ids] - center) @ rotation)
        axes = e.data.geom_xmat[ids].reshape(*ids.shape, 3, 3)
        radii = (np.abs(rotation.T @ axes) @ e.model.geom_size[ids, :, None]).squeeze(-1)
        gaps = (delta - radii - g.size).max(axis=-1).min(axis=1)
        closest = min(closest, (min(gaps), frame))
        simultaneous = min(simultaneous, (max(gaps), frame))
    return {
        "recorded_finger_table": worst,
        "min_finger_clearance_mm": round(float(min_gap), 4) if np.isfinite(min_gap) else None,
        "nearest_mm": round(float(max(0, closest[0])) * 1000, 2),
        "nearest_frame": closest[1],
        "both_mm": round(float(max(0, simultaneous[0])) * 1000, 2),
        "both_frame": simultaneous[1],
    }


def align_bin(engine, table, anchors, marks, bin_height=None):
    """Correct nominal high-camera rotation using two table landmarks, keeping its origin fixed."""
    camera = engine.data.cam("cam_high")
    eye = camera.xpos * 1000
    rotation = camera.xmat.reshape(3, 3) @ np.diag([1, -1, -1])
    k = intrinsics("cam_high")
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
    size = marks.get("bin_size")
    if size is not None:
        if np.shape(size) != (3,) or not np.isfinite(size).all() or min(size) <= 0:
            raise ValueError("Expected three positive bin dimensions in mm")
        bin_height = size[2]
    if not isinstance(bin_height, (int, float)) or not np.isfinite(bin_height) or bin_height <= 0:
        raise ValueError("Missing or invalid bin height in mm")
    corners = _centers(rim, table + bin_height, eye, corrected, k)
    edges = corners - np.roll(corners, 1, axis=0)
    lengths = np.linalg.norm(edges, axis=1)
    if size is None:
        # Approximate an upright, axis-aligned bin from opposite pairs of rim edges.
        x, y = edges[:, :2].T
        cross = x * np.roll(y, 1) - y * np.roll(x, 1)
        if not (np.all(cross > 0) or np.all(cross < 0)):
            raise ValueError("Expected bin corners in perimeter order")
        xy = lengths.reshape(2, 2).mean(axis=0)
        if abs(x[0]) < abs(y[0]):
            xy = xy[::-1]
        size = [*xy.round().astype(int).tolist(), bin_height]
    return {
        "table_z_mm": table,
        "bin_xy": corners.mean(axis=0)[:2].round().astype(int).tolist(),
        "bin_size": size,
        "rim_edges_mm": lengths.round(1).tolist(),
        "anchor_residual_px": np.linalg.norm(project((xyz - eye) @ corrected, k) - pixels, axis=1).round(2).tolist(),
    }


def intrinsics(name):
    path = discover_trossen_urdf().parent / "cameras/intrinsics.json"
    return json.loads(path.read_text())["cameras"][name]


def table_from_wrist(engine, dataset, episode, arm, states, wrist):
    """The final state passed here must be the reset, never a later replay waypoint."""
    name = f"cam_{arm}_wrist"
    delays = [wrist["delay_frames"]] if "delay_frames" in wrist else [0, 0.5, 1]
    end = max(states)
    first = max(min(states) + int(np.ceil(max(delays))), end - 120)
    frames = list(range(end, first - 1, -6))[::-1]
    if len(frames) < 5:
        return {"status": "short_history", "pairs": 0}
    chunk, index = divmod(episode, 1000)
    video = dataset / f"videos/observation.images.{name}/chunk-{chunk:03}/file-{index:03}.mp4"
    textures = wrist_textures(video, frames)
    views = {
        lag: list(wrist_views(engine, states, frames, name, dict(wrist, delay_frames=lag)))
        for lag in delays
    }
    result = estimate_plane(textures, views, intrinsics(name), np.arange(-60, 62, 2))
    return dict(result, frames=frames)


def fit_target(engine, spec, path, states, table, *, probe_mm=None, estimate_delay=False):
    ids, count = spec["silhouettes"], spec["fit"]
    grasp, release = spec["decisions"]
    if not 0 < count < len(ids) or ids != sorted(set(ids)) or not ids[-1] < grasp < release <= spec["window"][1]:
        raise ValueError("Need ordered pre-grasp fit and check frames")
    name = f"cam_{spec['arm']}_wrist"
    camera = intrinsics(name)
    with Image.open(path) as image:
        if image.size != (640, 360 * len(ids)):
            raise ValueError(f"Wrong mask dimensions in {path}")
        masks = np.asarray(image, dtype=bool).reshape(len(ids), 360, 640)
    size = spec.get("target_size")
    support = sum(box_dimensions(item["size_in_widths"])[2] for item in spec.get("supports", []))
    wrist = spec.get("wrist", {})
    delays = [wrist.get("delay_frames", 0)]
    if estimate_delay and "delay_frames" not in wrist and count >= 3 and ids[0] - 1 in states:
        delays = [0, 0.5, 1]
    poses = {
        lag: list(wrist_views(engine, states, ids, name, dict(wrist, delay_frames=lag)))
        for lag in delays
    }
    result = fit_candidates(
        masks, poses, camera, table, count, aspect=spec["aspect"],
        size=size, support=support, probe_mm=probe_mm,
    )
    return dict(result, camera=name, fit_frames=ids[:count], check_frames=ids[count:])


def build_scene(out, spec, fit, q, *, calibration=None):
    config = yaml.safe_load(TEMPLATE.read_text())
    scene = config["scene"]
    if "table_z_mm" in spec:
        config["robot"]["physics_profile"] = "assisted_v3"
        scene["table_z_mm"] = spec["table_z_mm"]
    assets = {obj["name"]: obj for obj in scene["objects"]}
    goal = config["task"]["goal"]
    target, tray = assets[goal["object"]], assets[goal["socket"]]
    edge = fit["edge_mm"]
    if "instruction" in spec:
        target.update(name="target", rgba=spec["target_rgba"])
        tray.update(name="bin", rgba=spec["bin_rgba"])
    else:
        target.update(name="yellow_block")
        tray.update(name="gray_bin")
    target["dimensions_mm"] = fit.get("dimensions_mm", [round(edge * fit["aspect"], 1), edge, edge])
    size = spec.get("bin_size", tray["dimensions_mm"])
    tray.update(
        dimensions_mm=size,
        center_mm=[*spec["bin_xy"], round(scene["table_z_mm"] + size[2] / 2, 4)],
    )
    # Use scene YAML units and let the existing scene validator check physical ranges.
    if calibration:
        for key, obj, allowed in (
            ("target_physics", target, {"mass_kg", "friction"}),
            ("bin_physics", tray, {"wall_thickness_mm", "floor_thickness_mm", "friction"}),
        ):
            values = calibration.get(key, {})
            if not isinstance(values, dict) or values.keys() - allowed:
                raise ValueError(f"Invalid {key}, expected a subset of {sorted(allowed)}")
            obj.update(values)
    scene["objects"] = [target, tray]
    level = scene["table_z_mm"]
    poses = {}
    # Centered, movable layers, bottom first. Poses belong to the observation.
    for i, item in enumerate(spec.get("supports", [])):
        dims = [round(v * edge, 4) for v in box_dimensions(item["size_in_widths"])]
        name = f"support_{i}"
        scene["objects"].append(dict(target, name=name, dimensions_mm=dims, rgba=item["rgba"]))
        pos = [*fit["xy_mm"], level + dims[2] / 2]
        poses[name] = {"pos_m": [v / 1000 for v in pos], "yaw_rad": item["yaw_rad"]}
        level += dims[2]
    goal.update(object=target["name"], socket=tray["name"])
    config["task"]["instruction"] = spec.get("instruction", "Place the yellow block in the gray bin.")
    path = out / "scene.yaml"
    path.write_text(yaml.safe_dump(config, sort_keys=False, default_flow_style=None, width=110))
    start = fit["fit_frames"][-1]
    pos = [*fit["xy_mm"], level + target["dimensions_mm"][2] / 2]
    pose = {"pos_m": [v / 1000 for v in pos], "yaw_rad": fit["yaw_rad"]}
    obs = {
        "id": f"fineart_{out.name}_{start}",
        "q14": q,
        "objects": {target["name"]: pose, **poses},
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
    side = spec["arm"]

    def advance(i, command):
        nonlocal peak
        ticks = round((times[i + 1] - (engine.data.time - worker.t0)) / engine.model.opt.timestep)
        result = worker.step(parse([command]), waypoint_ticks=max(1, ticks))
        peak = max(peak, engine._step_finger_depth_m)
        return result.execution_error

    def outcome(error):
        state = worker.privileged_state()
        xyz = engine.data.body("obj_" + worker.goal["object"]).xpos * 1000
        return dict(
            error=error,
            finger_table_mm=round(1000 * peak, 4),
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
        engine = worker.engine
        peak = 0.0
        for i in range(point):
            if error := advance(i, steps[i]):
                raise ValueError(error)
        prefix_peak = peak
        trials = {}
        for label, command in (
            ("reference", steps[point]),
            ("x_minus_30mm", edit(steps[point], side, "move x", -3)),
            ("x_plus_30mm", edit(steps[point], side, "move x", 3)),
            ("open_6mm", edit(steps[point], side, "grip", 6)),
        ):
            peak = prefix_peak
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


def stress_branches(worker, task, record, spec, run):
    results = branches(worker, task, record, spec)
    refs = [point["trials"]["reference"] for point in results]
    if any(r["error"] or r["task_success"] != run["task_success"] for r in refs):
        raise ValueError("Branch reference diverged under perturbation")
    return branch_outcomes(results)


def bin_checks(worker, task, record, segment, stress_spec=None, offset_mm=10):
    """Perturb one coordinate of the estimated bin center, keeping all controls fixed."""
    for axis in (0, 1):
        for mm in (-offset_mm, offset_mm):
            kw = copy.deepcopy(task.init_kwargs)
            tray = next(obj for obj in kw["scene"]["objects"] if obj["name"] == kw["goal"]["socket"])
            tray["pos_m"][axis] += mm / 1000
            shifted = replace(task, init_kwargs=kw)
            result = replay_metrics(worker, shifted, record, segment, recorded_clock=True)
            item = {"axis": "xy"[axis], "mm": mm, "success": result["task_success"]}
            if stress_spec:
                item["branches"] = stress_branches(worker, shifted, record, stress_spec, result)
            yield item


def check_grasp(worker, task, record, segment, scores, spec, checks, probes, limit, min_gap, stress):
    """Compare recorded cadences first. Scale probes are separate sensitivity tests."""
    frames = checks["frames"] if isinstance(checks, dict) else checks
    grasp, release = spec["decisions"]
    if not record["frames"][0] < frames[0] < grasp < frames[1] < release < frames[2]:
        raise ValueError("Expected exact replay frames before, during and after the grasp")
    result = {
        "frames": frames,
        "arm": spec["arm"],
        "nominal": scores[6],
        "cadence": scores,
        "sample_status": sample_status(list(scores.values())),
        "probes": [],
    }
    for probe in probes:
        kw = copy.deepcopy(task.init_kwargs)
        scene = kw["scene"]
        dz = probe["dz_mm"] / 1000
        scene["table_z_m"] += dz
        trial = {"dz_mm": probe["dz_mm"]}
        result["probes"].append(trial)
        if scene["table_z_m"] * 1000 > limit + 1e-6:
            trial["invalid"] = "fingertips_below_table"
            continue
        if min_gap is not None and probe["dz_mm"] > min_gap + 0.1:
            trial["invalid"] = "recorded_fingers_below_table"
            continue
        for obj in scene["objects"]:
            if obj.get("static"):
                obj["pos_m"][2] += dz
                continue
            # Target and its supports undergo the same similarity about the original table.
            scale = probe["scale"]
            height = obj["pos_m"][2] - task.init_kwargs["scene"]["table_z_m"]
            obj["size_m"] = [s * scale for s in obj["size_m"]]
            obj["pos_m"] = [*(v / 1000 for v in probe["xy_mm"]), scene["table_z_m"] + height * scale]
        shifted = replace(task, init_kwargs=kw)
        run = replay_metrics(worker, shifted, record, segment, recorded_clock=True)
        trial.update(score_samples(run, spec["arm"], checks))
        trial["finger_table_mm"] = max(c["finger_table_mm"] for c in run["contacts"])
        if stress:
            trial["branches"] = stress_branches(worker, shifted, record, spec, run)
    return result


def review(worker, root, out, episode, spec, calibration=None, *, use_history=False, use_texture=False, checks=None, stress_mm=None):
    use_history = use_history or use_texture
    start, end = spec["window"]
    loaded = "silhouettes" in spec
    first = start
    if loaded and not calibration and "bin_xy" not in spec:
        raise ValueError("This review requires --calibration for bin landmarks")
    if calibration and loaded:
        marks = calibration["episodes"][episode]
        fixed = marks.get("table_z_mm", calibration.get("table_z_mm"))
        if ("floor_frame" in marks) == (fixed is not None):
            raise ValueError("Specify either table_z_mm or an earlier floor_frame")
        if use_history and ("floor_frame" in marks or "table_z_mm" in marks or start == 0):
            raise ValueError("History requires earlier frames and no per-episode table calibration")
        if "target_size" in marks:
            length, width, height = box_dimensions(marks["target_size"])
            spec = dict(spec, target_size=[length, width, height], aspect=length / width)
        first = 0 if use_history else marks.get("floor_frame", start)
        if ("floor_frame" in marks and not 0 <= first < start) or not (
            0 <= marks["image_frame"] <= spec["silhouettes"][spec["fit"] - 1]
        ):
            raise ValueError("Calibration cannot use future frames")
    # Keep the annotated window intact. Allow 0.6 s of follow-through for the separate object test.
    stop = end + (18 if loaded else 0)
    dataset = Path(default_path_env()["DATA_DIR"]) / "lerobot/FineART"
    shard = dataset / f"data/chunk-000/file-{spec['shard']:03}.parquet"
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
    prior = dense[1][: start - first]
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
            if use_history:
                # Sample the earlier trajectory at 10 Hz. A fingertip minimum is only a table-height estimate.
                height, frame = min((fingertip_height(worker.engine, prior[i]), i) for i in range(0, len(prior), 3))
                marks = dict(marks, floor_frame=frame)
            else:
                height = fingertip_height(worker.engine, prior[0]) if prior else fixed
            initial = spec["silhouettes"][spec["fit"] - 1] - start
            if not 0 <= initial <= end - start:
                raise ValueError("Reset must be inside the review window")
            limit = min(fingertip_height(worker.engine, dense[1][i]) for i in {0, initial})
            if use_texture:
                history = dict(zip(dense[0][: initial + 1], dense[1][: initial + 1]))
                wrist = marks.get("wrist", {})
                plane = table_from_wrist(worker.engine, dataset, episode, spec["arm"], history, wrist)
                marks["plane"] = plane
                if plane["status"] == "accepted":
                    # A visual estimate above a recorded finger is only a constrained hypothesis.
                    limit = min(fingertip_height(worker.engine, q) for q in history.values())
                    height = min(plane["z_mm"], limit)
                    if height < plane["z_mm"]:
                        plane["status"] = "bounded"
                    marks.pop("floor_frame")
                    marks["wrist"] = dict(wrist, delay_frames=plane["delay_frames"])
            if type(height) not in (float, int) or not np.isfinite(height) or height > limit:
                raise ValueError("Invalid table height or fingertips below the table at reset")
            layout = align_bin(worker.engine, height, calibration["table_xy"], marks, calibration.get("bin_height_mm"))
            save(out / "layout.json", {**marks, **layout})
            spec = dict(spec, aspect=marks.get("aspect", spec["aspect"]), wrist=marks.get("wrist", {}), **layout)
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
    fit = fit_target(
        worker.engine,
        spec,
        root / f"mask_{episode}.png",
        states,
        table * 1000,
        probe_mm=(stress_mm or 10) if checks is not None else None,
        estimate_delay=use_texture,
    )
    save(out / "fit.json", fit)
    initial = fit["fit_frames"][-1]
    task = build_scene(out, spec, fit, states[initial], calibration=marks if calibration else None)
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
    control = controls(worker, task, record["compiled_ee_delta_cm"]["steps"])
    save(out / "controls.json", control)
    bins = list(bin_checks(worker, task, record, segment, spec if stress_mm else None, stress_mm or 10))
    save(out / "bin_checks.json", bins)
    if calibration:
        # Keep the reference and the two denser clock checks separate from the reset.
        cadence, scores = {}, {}
        for stride in (6, 3, 1):
            if stride != 6:
                moves = reference(segment, table, stride)
                run = replay_metrics(worker, task, moves, segment, recorded_clock=True)
            else:
                run = metrics
            peak = max(c["finger_table_mm"] for c in run["contacts"])
            cadence[stride] = {"success": run["task_success"], "summary": run["summary"], "finger_table_mm": peak}
            if checks is not None:
                scores[stride] = score_samples(run, spec["arm"], checks)
        save(out / "cadence.json", cadence)
        clearance = grasp_clearance(worker, task, segment, spec["arm"], spec["decisions"][1])
        save(out / "clearance.json", clearance)
        if checks is not None:
            comparison = check_grasp(
                worker, task, record, segment, scores, spec, checks, fit["scale_probes"],
                limit, clearance["min_finger_clearance_mm"], stress_mm is not None,
            )
            dynamic = {k: v["finger_table_mm"] for k, v in cadence.items()}
            recorded = clearance["recorded_finger_table"]
            comparison["table_check"] = {"recorded": recorded, "replay_mm": dynamic}
            bounded = marks.get("plane", {}).get("status") == "bounded"
            if recorded["mm"] > 0.1 or max(dynamic.values()) > 1:
                comparison["sample_status"] = "mismatch"
            elif bounded and comparison["sample_status"] == "matched":
                comparison["sample_status"] = "unverified"
            if stress_mm:
                variations = [item.get("branches", {}) for item in bins + comparison["probes"]]
                comparison["stress_mm"] = stress_mm
                comparison["branch_stability"] = branch_stability(trials, variations)
                comparison["pair_review"] = review_pairs(comparison, control, bounded)
            save(out / "precision.json", comparison)
            return comparison["sample_status"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review", type=Path, default=ROOT / "examples/real2sim/batch_01/review.yaml")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, help="Use Stationary AI geometry and pre-grasp landmarks")
    parser.add_argument("--use-history", action="store_true", help="Estimate table height from frames before the window")
    parser.add_argument("--use-texture", action="store_true", help="Fit the table from wrist video, with history fallback")
    parser.add_argument("--stress-mm", type=float, help="Repeat action pairs under bin and scale offsets in mm")
    parser.add_argument("--checks", type=Path, help="Compare held states with wrist annotations and probe scale")
    parser.add_argument(
        "--strict", action="store_true", help="Require measured XYZ, holds and outcome to match at every cadence"
    )
    args = parser.parse_args()
    if args.stress_mm is not None and (not args.checks or not 0 < args.stress_mm < np.inf):
        parser.error("--stress-mm requires --checks and a finite positive offset")
    if args.strict and not args.checks:
        parser.error("--strict requires --checks")
    if args.checks and not args.calibration:
        parser.error("--checks requires --calibration")
    checks = yaml.safe_load(args.checks.read_text()) if args.checks else None
    cohort = yaml.safe_load(args.review.read_text())
    loaded = {n for n, spec in cohort.items() if "silhouettes" in spec}
    if args.checks and (
        not isinstance(checks, dict)
        or not checks
        or set(checks) != loaded
        or any(not isinstance(row, (list, dict)) for row in checks.values())
    ):
        parser.error("Need wrist checks for every reconstructed episode and no others")
    if (args.use_history or args.use_texture) and not args.calibration:
        parser.error("--use-history and --use-texture require --calibration")
    calibration = yaml.safe_load(args.calibration.read_text()) if args.calibration else None
    if args.calibration and (not isinstance(calibration, dict) or not calibration.get("episodes")):
        parser.error("Expected a calibration with episode landmarks")
    worker = FineARTReplayWorker()
    rejected = []
    try:
        for episode, spec in cohort.items():
            if type(episode) is not int or episode < 0:
                raise ValueError("Expected a non-negative FineART episode index")
            out = args.out_dir / str(episode)
            out.mkdir(parents=True, exist_ok=False)
            status = review(
                worker, args.review.parent, out, episode, spec, calibration,
                use_history=args.use_history,
                use_texture=args.use_texture,
                stress_mm=args.stress_mm,
                checks=checks.get(episode) if checks else None,
            )
            if checks and episode in checks and status != "matched":
                rejected.append(episode)
            print(f"{episode}  {out}  {status or ''}", flush=True)
    finally:
        worker.close()
    if args.strict and rejected:
        raise SystemExit(f"Missing or mismatched real measurements in {rejected}")


if __name__ == "__main__":
    main()
