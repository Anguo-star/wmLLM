"""Reconstruct Nero cup layouts and compare controllers on the same granular scene."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from tools.sim import nero_records as data
from tools.sim import nero_table as table
from tools.sim.nero_lab import ROOT, frozen, save
from wmllm.agent.rua.nero import factory, rollout
from wmllm.env.kinematics import PROFILES, asset_sha256, digest
from wmllm.env.nero_twin import Twin
from wmllm.real2sim import dataset_dir, inspatio_python, mujoco_environment

CONFIG = PROFILES.parent / "nero_pour.json"
CAMERA = PROFILES.parent / "nero_camera.json"
MODES = ("recorded", "learned", "cartesian", "ik")


def build_inputs(bundle, root, row, exports, cal):
    r = data.read(root, row, exports)
    points, slots, confidence = table.locate(table.head_frame(root, row, exports), r.colors)
    xy = table.project(cal["params"], points)
    scene = {
        "colors": r.colors,
        "xy": xy.tolist(),
        "pixels": points.tolist(),
        "slot_ids": slots,
        "goals": [cal["slots"][s] for s in slots],
        "rim_scores": confidence.tolist(),
    }
    evidence = {"episode": r.episode, "source": row["source"], "inputs": r.evidence, "score": r.score}
    if any(r.evidence["telemetry"] == v["inputs"]["telemetry"] for v in bundle["training"].values()):
        raise ValueError("Repeated training telemetry")
    if row not in bundle["split"]["dev"] and any(
        r.evidence["telemetry"] == v["telemetry"] for v in bundle["development"].values()
    ):
        raise ValueError("Repeated development telemetry")
    try:
        evidence["grasp_error_mm"] = table.alignment(cal, r, xy)
    except ValueError:
        evidence["grasp_error_mm"] = None
    return r, scene, evidence


def prepare(folder, bundle, cal, cfg, scene, record, mode):
    folder.mkdir()
    control = None
    if mode == "recorded":
        twin = Twin(bundle["servo"], record.state[0])
        states = np.vstack([twin.state, *[twin.step(u) for u in record.commands[:-1]]])
        control = {"transitions": len(states) - 1}
    elif mode == "learned":
        policy = factory(bundle["tasks"])(bundle, record.colors, record.image, "rua-sim")
        states, usage = rollout(policy, bundle["servo"], record.state[0])
        control = {"usage": usage, "support": policy.support}
    elif mode in ("cartesian", "ik"):
        control = {"calibration": cal, "servo": bundle["servo"] if mode == "ik" else None}
    else:
        raise ValueError("Unsupported controller")
    if mode in ("recorded", "learned"):
        track = table.tools(cal, states)
        # A rigid proxy cannot compress like a paper cup. Limit pad travel.
        track[:, :, 7] = np.maximum(track[:, :, 7], cfg["pinch_gap_m"])
        np.save(folder / "tools.npy", track, allow_pickle=False)
    save(folder / "scene.json", {"scene": scene, "config": cfg, "mode": mode, "control": control})


def physics(folder):
    py = Path(os.environ.get("NERO_PHYSICS_PYTHON", inspatio_python()))
    if not py.is_file():
        raise ValueError("Set NERO_PHYSICS_PYTHON to Python with MuJoCo, NumPy and SciPy")
    env = mujoco_environment(py)
    env["MUJOCO_GL"] = "egl"
    worker = subprocess.run(
        [str(py), "-m", "tools.sim.nero_physics", str(folder)],
        env=env,
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    if worker.returncode:
        raise RuntimeError(f"{folder.name}: {worker.stderr.strip()[-500:]}")
    result = json.loads((folder / "result.json").read_bytes())
    result["frames_sha256"] = asset_sha256(folder / "frames.json")
    return result


def validate_outcome(case, root, row, exports, cal):
    """Read the final reference only after physics. It must never initialize the policy."""
    colors = case["scene"]["colors"]
    result = case["result"]
    frame = table.head_frame(root, row, exports, last=True)
    post = {}
    if frame is not None:
        visible = table.locate(frame, colors, final=True)
        for color, pixel in visible.items():
            actual = table.project(cal["params"], [pixel])[0]
            predicted = result["final_xy"][colors.index(color)]
            post[color] = {
                "rim_px": pixel,
                "xy_m": actual.tolist(),
                "error_mm": float(np.linalg.norm(actual - predicted) * 1000),
            }
    case["visible_final_cups"] = post
    path = root / row["episode"] / "rice_mass.json"
    if path.exists():
        if path.resolve() != path:
            raise ValueError("Indirect mass reference")
        ref = json.loads(path.read_bytes())
        case["mass_reference_sha256"] = asset_sha256(path)
        case["fraction_error"] = mass_error(ref, colors, result)


def mass_error(ref, colors, result):
    received = ref["received_g"]
    if set(received) != set(colors[1:]):
        raise ValueError("Expected weights for all receiving colors")
    weights = np.array(
        [ref["remaining_g"], *[received[c] for c in colors[1:]], ref["spilled_g"]], dtype=float
    )
    total = float(ref["initial_g"])
    if (
        not np.isfinite(weights).all()
        or not np.isfinite(total)
        or total <= 0
        or min(weights) < 0
        or abs(sum(weights) - total) > 0.02 * total
    ):
        raise ValueError("Inconsistent rice mass measurements")
    estimated = np.array([result["remaining"], *result["received"], result["spilled"]]) / result["grains"]
    return dict(zip([*colors, "spilled"], abs(estimated - weights / total).tolist(), strict=True))


def summary(rows):
    per_episode = {r["episode"]: r.get("grasp_error_mm") or [] for r in rows}
    errors = [v for values in per_episode.values() for v in values]
    final = [m["error_mm"] for r in rows for m in r.get("visible_final_cups", {}).values()]
    masses = [v for r in rows for v in r.get("fraction_error", {}).values()]
    result = {}
    for mode in MODES:
        trials = [r for r in rows if r["mode"] == mode]
        if not trials:
            continue
        valid = [r for r in trials if "result" in r]
        result[mode] = {
            "requested": len(trials),
            "simulated": len(valid),
            "passed": sum(r["result"]["success"] for r in valid),
            "spilled": sum(r["result"]["spilled"] for r in valid),
            "total": sum(r["result"]["grains"] for r in valid),
        }
    return {
        "modes": result,
        "grasp_p95_mm": float(np.percentile(errors, 95)) if errors else None,
        "grasp_count": len(errors),
        "visible_final_count": len(final),
        "visible_final_median_mm": float(np.median(final)) if final else None,
        "visible_final_p95_mm": float(np.percentile(final, 95)) if final else None,
        "weighed_episodes": sum("fraction_error" in r for r in rows),
        "mean_abs_fraction_error": float(np.mean(masses)) if masses else None,
    }


def run(args):
    folder = args.out_dir.resolve()
    if folder.exists() and any(folder.iterdir()):
        raise ValueError("Use a new pour output directory")
    bundle = frozen(Path(os.path.abspath(args.bundle)))
    root = (args.root or dataset_dir({"dataset": "collected_data"}) / "nero_collect_data/replay").resolve()
    cfg = json.loads(CONFIG.read_bytes())
    inventory = data.inventory(root)
    if args.fold == "fresh":
        data.independent(inventory, bundle["split"])
        rows = inventory
        exports = {}
    else:
        if data.partition(inventory, bundle["recipe"]) != bundle["split"]:
            raise ValueError("Nero inventory changed")
        rows = bundle["split"][args.fold]
        exports = bundle["recipe"]["simplified_head_exports"]
    folder.mkdir(exist_ok=True, parents=True)
    if args.refit:
        if args.fold == "fresh":
            raise ValueError("Cannot calibrate on fresh data")
        cal = table.calibrate(root, bundle, cfg["cup_height_m"])
    else:
        cal = json.loads(CAMERA.read_bytes())
    if cal["training"] != digest(bundle["training"]) or cal["cup_height_m"] != cfg["cup_height_m"]:
        raise ValueError("Use --refit with the training collection")
    if args.episode:
        rows = [r for r in rows if r["episode"] == args.episode]
        if not rows:
            raise ValueError("Episode outside requested fold")
    modes = MODES if args.mode == "compare" else [args.mode]
    cases = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        pending = []
        for row in rows:
            try:
                r, scene, evidence = build_inputs(bundle, root, row, exports, cal)
                xy = np.asarray(scene["xy"])
                if (
                    np.min(np.linalg.norm(xy[:, None] - xy, axis=-1) + np.eye(len(xy)))
                    < 2 * cfg["cup_radius_m"]
                ):
                    raise ValueError("Overlapping initial cups")
            except ValueError as exc:
                if str(exc) not in (
                    "Ambiguous cup layout",
                    "Too few visible cup rims",
                    "Overlapping initial cups",
                ):
                    raise
                for mode in modes:
                    cases.append({"episode": row["episode"], "mode": mode, "error": str(exc)})
                continue
            for mode in modes:
                index = len(cases)
                path = folder / f"case_{index:03d}"
                prepare(path, bundle, cal, cfg, scene, r, mode)
                pending.append((index, pool.submit(physics, path)))
                cases.append({**evidence, "mode": mode, "scene": scene})
        for index, job in pending:
            cases[index]["result"] = job.result()
            if cases[index]["mode"] == "recorded":
                row = next(r for r in rows if r["episode"] == cases[index]["episode"])
                validate_outcome(cases[index], root, row, exports, cal)
            print("completed", index, cases[index]["episode"], cases[index]["mode"], flush=True)
    files = [
        "wmllm/env/nero_pour.py",
        "wmllm/env/nero_ik.py",
        "wmllm/env/nero_twin.py",
        "configs/real2sim/robots/nero_dual.urdf",
        "tools/sim/nero_table.py",
        "tools/sim/nero_physics.py",
        "tools/sim/nero_pour.py",
        "wmllm/agent/rua/nero_transfer.py",
    ]
    model = {
        "config": cfg,
        "calibration": cal,
        "bundle": digest(bundle),
        "code": {name: asset_sha256(ROOT / name) for name in files},
    }
    report = {
        "version": digest(model),
        "model": model,
        "fold": args.fold,
        "cases": cases,
        "summary": summary(cases),
        "scope": "Simulation only. Mass accuracy requires independent rice_mass.json measurements.",
    }
    save(folder / "calibration.json", cal)
    save(folder / "pour.json", report)
    with zipfile.ZipFile(folder / "nero.zip", "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file in [folder / "pour.json", folder / "calibration.json", *sorted(folder.glob("case_*/*"))]:
            archive.write(file, file.relative_to(folder))
        for name in files:
            archive.write(ROOT / name, name)
    title = f"Nero · 倒米物理仿真 · {args.fold} · {args.mode} · {len(rows)} 条"
    save(
        folder / "replay.json",
        {
            "mode": "pour",
            "label": title,
            "report": digest(report),
            "version": report["version"],
            "archive": asset_sha256(folder / "nero.zip"),
        },
    )
    return report["summary"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument(
        "--refit", action="store_true", help="Refit geometry using the pinned training sources"
    )
    parser.add_argument("--mode", choices=[*MODES, "compare"], default="compare")
    parser.add_argument("--fold", choices=["dev", "test", "fresh"], default="dev")
    parser.add_argument("--episode", help="Raw episode ID. Default is the complete selected fold.")
    parser.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = parser.parse_args(argv)
    if args.fold == "fresh" and not args.root:
        parser.error("fresh needs a separate --root")
    print(json.dumps(run(args), indent=2))


if __name__ == "__main__":
    main()
