"""Reproduce FineART ep08691 and export a self-contained visual inspection page."""

import argparse
import base64
import copy
import json
import subprocess
import sys
from itertools import pairwise, product
from pathlib import Path

import numpy as np

from tools.sim.audit_real2sim import PROTO, parse, replay_metrics
from tools.sim.fit_wrist_cube import fit_ep08691
from wmllm.env.bimanual_code.engine import mujoco
from wmllm.env.bimanual_code.model import digest, load_model, observe, variant
from wmllm.env.bimanual_code.onboarding import (
    _read_lerobot_episode_q14,
    compile_replay_steps,
    default_path_env,
    load_onboarding_spec,
)
from wmllm.env.bimanual_code.replay import FineARTReplayWorker

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples/real2sim"
BUNDLE = EXAMPLE / "fineart_yellow_bin"
SPEC = ROOT / "configs/headless/fineart_real_ep08691_replay.yaml"
SCENE = ROOT / "configs/real2sim/scenes/fineart_yellow_bin.yaml"
CAMERAS = ("cam_high", "cam_right_wrist")
FILES = ("model.json", "observation.json", "task.jsonl", "replay_twin_episode.json")


def run(worker, task, steps, timestamps=None):
    """Restore the same initial state after waiting, then compare stepwise and batch replay."""
    obs = worker.reset(task)
    snap = worker.rpc_snapshot()
    wait = worker.step(parse([{"left": ["wait"], "right": ["wait"]}]))
    worker.rpc_restore(**snap)
    if wait.execution_error or wait.success:
        raise ValueError("Wait control failed")

    frames, rows = [], []
    engine = worker.engine

    def execute(index, current_s):
        ticks = None
        if timestamps is not None:
            elapsed = timestamps[index + 1] - timestamps[0]
            ticks = max(1, round((elapsed - current_s) / engine.model.opt.timestep))
        result = worker.step(parse([steps[index]]), waypoint_ticks=ticks)
        if result.execution_error or result.executed_steps != 1:
            raise ValueError(f"Step {index + 1} failed: {result.execution_error}")
        return result.observation

    cube = engine.model.geom("geom_yellow_cube")
    config = {
        "size_mm": (2000 * cube.size).round(5).tolist(),
        "mass_g": round(float(engine.model.body("obj_yellow_cube").mass[0]) * 1000, 5),
        "friction": cube.friction.tolist(),
        "rgba": cube.rgba.round(4).tolist(),
        "wall_mm": round(2000 * float(engine.model.geom("geom_right_bin_w0").size[0]), 5),
        "floor_mm": round(2000 * float(engine.model.geom("geom_right_bin_floor").size[2]), 5),
    }
    for i in range(len(steps) + 1):
        if i:
            obs = execute(i - 1, obs.timestamp_s)
        state = worker.privileged_state()
        world = state.pop("world_state")
        rows.append(
            {
                "step": i,
                "time_s": round(obs.timestamp_s, 6),
                "center_mm": (engine.data.body("obj_yellow_cube").xpos * 1000).round(3).tolist(),
                "held": world["held_by"]["right"] == "yellow_cube",
                **state,
            }
        )
        frames.append({f.camera: f.image_base64 for f in engine.render_cameras(CAMERAS)})

    end = worker.privileged_state()
    qpos, qvel, t = engine.data.qpos.copy(), engine.data.qvel.copy(), engine.data.time
    obs = worker.reset(task)
    if timestamps is None:
        batch = worker.step(parse(steps))
        if batch.execution_error or batch.executed_steps != len(steps):
            raise ValueError("Incomplete batch")
    else:
        for i in range(len(steps)):
            obs = execute(i, obs.timestamp_s)
    if (
        worker.privileged_state() != end
        or not (engine.data.qpos == qpos).all()
        or not (engine.data.qvel == qvel).all()
        or engine.data.time != t
    ):
        raise ValueError("Headless and rendered execution diverged")
    return {"version": task.metadata["model_version"], "physics": config, "rows": rows}, frames, end


def rebuild(out, image_dir):
    """Repeat both source builds. The audit must remain visible even if accuracy fails."""
    images = image_dir or Path(default_path_env()["DATA_DIR"]) / (
        "processed/llm_wm/fineart_file_groups_7/runs/group-0/events/images/ep08691"
    )
    if not images.is_dir():
        raise FileNotFoundError("Use --images for the ep08691 RGB directory or omit --rebuild")
    spec = load_onboarding_spec(SPEC)
    fit = fit_ep08691(spec, images)
    cube = spec["scene"]["objects"][0]
    half = fit["edge_mm"] / 2000
    xyz = [v / 1000 for v in fit["xy_mm"]] + [spec["scene"]["table_z_m"] + half]
    if (
        cube["size_m"] != [half] * 3
        or cube["yaw_rad"] != fit["yaw_rad"]
        or max(abs(a - b) for a, b in zip(cube["pos_m"], xyz)) > 1e-8
    ):
        raise ValueError(f"Wrist fit differs from the stored scene: {fit}")
    audit_dir = out / "audit"
    subprocess.run(
        [
            sys.executable,
            str(ROOT / "tools/sim/audit_real2sim.py"),
            "--spec",
            str(SPEC),
            "--out-dir",
            str(audit_dir),
            "--yellow-wrist-frames",
            str(images),
        ],
        check=True,
    )
    source = audit_dir / "selected"
    for name in FILES:
        if (source / name).read_bytes() != (BUNDLE / name).read_bytes():
            raise ValueError(f"Rebuild differs from the checked-in example: {name}")
    audit = json.loads((audit_dir / "audit.json").read_text())
    audit["fit"] = fit
    real = []
    for row in audit["selected"]["waypoints"]:
        real.append(
            {
                cam: base64.b64encode((images / f"f{row['frame']:06d}_{cam}.jpg").read_bytes()).decode()
                for cam in CAMERAS
            }
        )
    return source, audit, real


def check_vision(worker, model, task):
    """Render known initial poses. Feed only pixels and joints back through observe()."""
    worker.reset(task)
    engine = worker.engine
    pose = engine.data.joint("free_yellow_cube").qpos
    rows = []
    with mujoco.Renderer(engine.model, height=360, width=640) as renderer:
        for x, y, yaw in product((-0.08, -0.06, -0.04), (0.12, 0.14, 0.16), (-0.60, -0.33, 0, 0.24, 0.71)):
            pose[:] = [x, y, pose[2], np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            mujoco.mj_forward(engine.model, engine.data)
            images = {}
            for cam in CAMERAS:
                renderer.update_scene(engine.data, camera=cam)
                images[cam] = renderer.render()
            obs = {"id": "synthetic", "q14": task.init_kwargs["q14_start"], "images": images}
            info = {}
            row = {"center_m": pose[:3].tolist(), "yaw_rad": yaw}
            rows.append(row)
            try:
                observe(model, obs, diagnostics=info)
            except ValueError as exc:
                row["rejected"] = str(exc)
                continue
            estimate = info["objects"]["yellow_cube"]
            row.update(
                estimate=estimate,
                center_mm=float(np.linalg.norm(pose[:3] - estimate["pos_m"]) * 1000),
                angle_deg=abs(float(np.degrees(yaw - estimate["yaw_rad"]) + 45) % 90 - 45),
            )
    return rows


def refine_interval(demo, automatic, dense, table_z):
    """Fill the longest gap from the alternate sampling. Freeze all commands outside it."""
    frames = demo["frames"]
    start, stop = max(pairwise(frames), key=lambda pair: pair[1] - pair[0])
    extra = [f for f in automatic["frames"] if start < f < stop]
    if not extra:
        raise ValueError("No intermediate samples for the comparison")
    ids, joints, timestamps = dense
    expanded = sorted(frames + extra)
    indices = [ids.index(f) for f in expanded]
    prefix = [joints[i] for i in indices[: expanded.index(stop) + 1]]
    encoded = compile_replay_steps(prefix, table_z, PROTO)
    payload = demo["compiled_ee_delta_cm"]
    steps = payload["steps"].copy()
    i = frames.index(start)
    steps[i : i + 1] = encoded[i:]
    return {
        "frames": expanded,
        "timestamps": [timestamps[j] for j in indices],
        "compiled_ee_delta_cm": dict(payload, steps=steps),
    }


def check_first_frame(worker, task, demo, dense, out, files, runs, pictures):
    automatic = json.loads((out / "audit/automatic/replay_twin_episode.json").read_text())
    refined = refine_interval(demo, automatic, dense, task.init_kwargs["scene"]["table_z_m"])
    results = {}
    for key, record in (("selected", demo), ("automatic", automatic), ("refined", refined)):
        for timed in (False, True):
            if key == "refined" and not timed:
                continue
            name = key + ("_timed" if timed else "")
            metrics = replay_metrics(worker, task, record, dense, recorded_clock=timed)
            results[name] = metrics
            if timed and key != "automatic":
                steps = record["compiled_ee_delta_cm"]["steps"]
                data, images, end = run(worker, task, steps, record["timestamps"])
                if end["task_success"] != metrics["task_success"]:
                    raise ValueError(f"First-frame audit disagrees with replay for {name}")
                # Pair images by source frame even when one replay has more actions.
                indices = [record["frames"].index(f) for f in demo["frames"]]
                pictures[name] = [images[i] for i in indices]
                runs[name] = dict(data, rows=[data["rows"][i] for i in indices])
    files["refined_actions.json"] = refined
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-dir", type=Path, required=True, help="New directory for index.html and run.json"
    )
    parser.add_argument("--rebuild", action="store_true", help="Also read source Parquet, RGB and run audit")
    parser.add_argument("--images", type=Path, help="Directory containing f000443_cam_high.jpg etc.")
    args = parser.parse_args()
    if args.images and not args.rebuild:
        parser.error("--images requires --rebuild")
    out = args.out_dir
    out.mkdir(parents=True, exist_ok=False)
    source, audit, real = rebuild(out, args.images) if args.rebuild else (BUNDLE, None, [])
    files = {name: json.loads((source / name).read_text()) for name in FILES}
    model, obs, task, demo = (files[name] for name in FILES)
    if load_model(SCENE) != model:
        raise ValueError("Scene YAML differs from the offline model")
    files[SCENE.name] = SCENE.read_text()
    folder = EXAMPLE / "first_frame"
    first = files["first_observation.json"] = json.loads((folder / "observation.json").read_text())
    if first["q14"] != obs["q14"] or (
        real
        and any(
            base64.b64encode((folder / first["images"][cam]).read_bytes()).decode() != real[0][cam]
            for cam in CAMERAS
        )
    ):
        raise ValueError("First observation differs from the recorded start")
    diagnostic = files["localization.json"] = {}
    initial = observe(model, first, root=folder, diagnostics=diagnostic)
    files["first_task.jsonl"] = initial.to_dict()
    files["properties.json"] = json.loads((BUNDLE / "properties.json").read_text())
    files["variant.json"] = variant(model, files["properties.json"])
    files["shifted.json"] = copy.deepcopy(obs)
    files["shifted.json"]["objects"]["yellow_cube"]["pos_m"][0] -= 0.005
    old = copy.deepcopy(model)
    del old["version"]
    old["template"]["robot"]["physics_profile"] = "assisted_v1"
    old["template"]["scene"]["objects"][0]["size_m"] = [0.017] * 3
    old["version"] = digest(old)
    prior = copy.deepcopy(obs)
    prior["objects"]["yellow_cube"] = {"pos_m": [-0.071, 0.172, -0.028], "yaw_rad": 0.0}
    prior["source"] = "recorded_q14_and_spec_layout"
    steps = demo["compiled_ee_delta_cm"]["steps"]
    if (
        observe(model, obs).to_dict() != task
        or model["version"] != demo["model_version"]
        or len(steps) + 1 != len(demo["frames"])
    ):
        raise ValueError("Mismatched observation, task or reference")
    jobs = {
        "base": observe(model, obs),
        "old": observe(old, prior),
        "shift": observe(model, files["shifted.json"]),
        "variant": observe(files["variant.json"], obs),
        "first": initial,
    }
    if audit:
        jobs["timed"] = jobs["base"]
    runs, pictures = {}, {"real": real}
    worker = FineARTReplayWorker()
    try:
        for name, current in jobs.items():
            clock = demo["timestamps"] if name == "timed" else None
            runs[name], pictures[name], end = run(worker, current, steps, clock)
            if clock:
                check = audit["selected"]["recorded_clock"]
                if end["task_success"] != check["task_success"] or any(
                    row["time_s"] != point["replay_s"]
                    for row, point in zip(runs[name]["rows"], check["waypoints"])
                ):
                    raise ValueError("Recorded clock disagrees with the independent audit")
            if name == "base" and (
                end["world_state"] != demo["world_state_after"] or end["task_success"] != demo["task_success"]
            ):
                raise ValueError("Replay diverged from the saved demonstration")
            if audit and name in ("base", "shift"):
                label = "original" if name == "base" else "x-5mm"
                trial = next(x for x in audit["selected"]["trials"] if x["test"] == label)
                if trial["success"] != end["task_success"]:
                    raise ValueError(f"Unexpected result for {label}")
            print(name, "success", end["task_success"], "headless matches", flush=True)
        if audit:
            spec = load_onboarding_spec(SPEC)
            spec["dataset"].update(frame_indices=None, max_waypoints=182)
            dense = _read_lerobot_episode_q14(spec)
            audit["old"] = replay_metrics(worker, jobs["old"], demo, dense)
            files["first_audit.json"] = check_first_frame(
                worker, initial, demo, dense, out, files, runs, pictures
            )
            if (
                files["first_audit.json"]["selected"]["task_success"]
                != runs["first"]["rows"][-1]["task_success"]
            ):
                raise ValueError("First-frame audit disagrees with default replay")
            files["vision_check.json"] = check_vision(worker, model, initial)
    finally:
        worker.close()
    log = {
        "mujoco": mujoco.__version__,
        "rebuilt": args.rebuild,
        "frame_ids": demo["frames"],
        "steps": steps,
        "runs": runs,
    }
    (out / "run.json").write_text(json.dumps(log, indent=2, allow_nan=False) + "\n")
    files["run.json"] = log
    for name in (
        "first_task.jsonl",
        "localization.json",
        "first_audit.json",
        "refined_actions.json",
        "vision_check.json",
    ):
        if name in files:
            (out / name).write_text(json.dumps(files[name], allow_nan=False) + "\n")
    if audit:
        files["audit.json"] = audit
        files[SPEC.name] = SPEC.read_text()
    page = (EXAMPLE / "demo.html.in").read_text()
    data = json.dumps({"files": files, "pictures": pictures}, separators=(",", ":"), allow_nan=False)
    (out / "index.html").write_text(page.replace("__DATA__", data.replace("<", "\\u003c")))
    print(out / "index.html", "real fidelity", audit["selected"]["real_fidelity"] if audit else "not checked")


if __name__ == "__main__":
    main()
