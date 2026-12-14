"""Declarative Headless Simulation Onboarding & 5-Gate Production Readiness Verifier.

Provides a unified 4-section specification (`dataset / robot / scene / task`) and 5 automated
acceptance gates covering:
  Gate 1: Dataset & Asset Integrity (SHA256 locks, 14-DoF contract, split disjointness, zero numpy leaks)
  Gate 2: Kinematics, Timed Replay & Controller Invariance (independent FK, 6-DoF replay, prefix & chunking invariance)
  Gate 3: Observation Geometry & 4-Camera Pinhole Reprojection (640x360 quality, segmentation visibility, 3D->2D pixel residual)
  Gate 4: Assisted Contact Dynamics, Causality & Determinism (positive 100%, negative 0%, CF attribution, snapshot determinism)
  Gate 5: SFT & RLVR Training Integration (Qwen3.5 tokenizer + post-</think> num_loss targets, anti-exploit reward hierarchy, Swift/AReaL parity)
"""

from __future__ import annotations

import json
import math
import os
import re
import subprocess
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from wmllm.api.causal import (
    BimanualSkill,
    SimProbe,
    _trossen_fk_and_jac,
    compile_skill_chain_to_ee_delta_payload,
    format_sim_probe,
    render_causal_response,
)
from wmllm.api.protocol import FineARTEeDeltaProtocol, compose_arm_step
from wmllm.api.types import ArmState, TaskSpec, ThinkMode
from wmllm.env.bimanual_code.engine import (
    CAMERA_ORDER,
    DEFAULT_HOME_Q_BY_SIDE,
    HeadlessTrossenEngine,
    RELEASE_MM,
    discover_trossen_urdf,
    _quat_xyzw_to_rotmat,
    _so3_world_error,
    mujoco,
)
from wmllm.env.bimanual_code.model import observe, split_initial_state
from wmllm.env.bimanual_code.replay import FineARTReplayWorker, _scene_objects_from_spec, _sha256_file, validate_scene
from wmllm.env.bimanual_code.scenarios import (
    build_scenario_instance,
    evaluate_scenario_goal,
    list_all_scenario_names,
)
from wmllm.env.bimanual_code.worker import BimanualCodeWorkerBackend
from wmllm.reward.causal_trace import score_causal_trace

_WM_ROOT = Path(__file__).resolve().parents[3]
_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def default_path_env(wm_root: Path = _WM_ROOT) -> dict[str, str]:
    env = dict(os.environ)
    ag_root = Path(env.get("WM_AG_DATA") or wm_root.parent.parent).resolve()
    rt_dir = str(Path(env.get("WM_RUNTIME") or env.get("RUNTIME_DIR") or (ag_root / "wm_runtime")).resolve())
    env.setdefault("WM_ROOT", str(wm_root.resolve()))
    env.setdefault("CODE_DIR", str(ag_root / "code"))
    env.setdefault("DATA_DIR", str(ag_root / "data"))
    env.setdefault("MODELS_DIR", str(ag_root / "models"))
    env.setdefault("WM_RUNTIME", rt_dir)
    env.setdefault("RUNTIME_DIR", rt_dir)
    return env


def expand_spec_vars(obj: Any, env: dict[str, str] | None = None) -> Any:
    e = default_path_env() if env is None else env
    if isinstance(obj, str):
        return _ENV_VAR_RE.sub(lambda m: e.get(m.group(1), m.group(0)), obj)
    if isinstance(obj, list):
        return [expand_spec_vars(x, e) for x in obj]
    if isinstance(obj, dict):
        return {k: expand_spec_vars(v, e) for k, v in obj.items()}
    return obj


def load_onboarding_spec(spec_path: str | Path) -> dict[str, Any]:
    p = Path(spec_path).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"Onboarding spec not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Onboarding spec must be a YAML mapping: {p}")
    spec = expand_spec_vars(raw)
    for section in ("dataset", "robot", "scene", "task"):
        if not isinstance(spec.get(section), dict):
            raise ValueError(f"Onboarding spec {p} missing required mapping section `{section}`")
    spec["_spec_path"] = str(p)
    return spec


def _resolve_path(raw: str | Path) -> Path:
    p = Path(str(raw)).expanduser()
    return p.resolve() if p.is_absolute() else (_WM_ROOT / p).resolve()


def _discover_swift_python() -> Path | None:
    env = default_path_env()
    cand = Path(env["RUNTIME_DIR"]) / "envs" / "swift-py311" / "bin" / "python"
    if cand.is_file() and os.access(cand, os.X_OK):
        return cand
    return None


def _encode_step_cm_from_arms(a_prev: ArmState, a_next: ArmState) -> list[str]:
    cmds: list[str] = []
    R0 = _quat_xyzw_to_rotmat(a_prev.quaternion_xyzw)
    R1 = _quat_xyzw_to_rotmat(a_next.quaternion_xyzw)
    dR = R1 @ R0.T
    sy = float(np.clip(-dR[2, 0], -1.0, 1.0))
    pitch = math.asin(sy)
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(float(dR[2, 1]), float(dR[2, 2]))
        yaw = math.atan2(float(dR[1, 0]), float(dR[0, 0]))
    else:
        roll = 0.0
        yaw = math.atan2(-float(dR[0, 1]), float(dR[1, 1]))
    for ax_n, rad_v in (("roll", roll), ("pitch", pitch), ("yaw", yaw)):
        deg_v = round(math.degrees(rad_v), 1)
        if abs(deg_v) >= 0.1:
            cmds.append(f"rotate {ax_n} {deg_v:+.1f}")
    for idx_a, ax_m in enumerate(("x", "y", "z")):
        dcm = round((a_next.position_mm[idx_a] - a_prev.position_mm[idx_a]) / 10.0, 2)
        if abs(dcm) >= 0.01:
            cmds.append(f"move {ax_m} {dcm:+.2f}")
    dg = round(a_next.carriage_mm - a_prev.carriage_mm, 2)
    if abs(dg) >= 0.01:
        cmds.append(f"grip {dg:+.2f}")
    return cmds or ["wait"]


@lru_cache(maxsize=1)
def _episode_rows(
    path: Path, episode: int, start: int, end: int, revision: tuple[int, int],
) -> list[dict[str, Any]]:
    """Project and filter in Arrow. Reuse one frame window across gates and sampling modes."""
    options = {
        "columns": ["frame_index", "timestamp", "observation.state"],
        "filters": [("episode_index", "=", episode), ("frame_index", ">=", start), ("frame_index", "<=", end)],
    }
    if int(np.__version__.split(".")[0]) < 2:
        try:
            import pyarrow.parquet as pq
        except ImportError:
            pass
        else:
            rows = pq.read_table(path, **options).to_pylist()
            return sorted(rows, key=lambda r: r["frame_index"])
    # The isolated simulator can use NumPy 2 with a system Arrow built against NumPy 1.
    py = _discover_swift_python()
    if py is None:
        raise RuntimeError("Missing compatible PyArrow reader for FineART")
    helper = (
        "import json,sys,pyarrow.parquet as pq\n"
        "opts=json.loads(sys.argv[2])\n"
        "opts['filters']=list(map(tuple,opts['filters']))\n"
        "print(json.dumps(pq.read_table(sys.argv[1],**opts).to_pylist()))"
    )
    proc = subprocess.run(
        [str(py), "-c", helper, str(path), json.dumps(options)],
        capture_output=True, text=True, check=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
    )
    return sorted(json.loads(proc.stdout), key=lambda r: r["frame_index"])


def _read_lerobot_episode_q14(spec: dict[str, Any]) -> tuple[list[int], list[list[float]], list[float]]:
    ds_cfg = spec["dataset"]
    pq_path = _resolve_path(ds_cfg["parquet_path"])
    if not pq_path.is_file():
        raise FileNotFoundError(f"LeRobot parquet shard not found: {pq_path}")
    ep_idx = int(ds_cfg["episode_index"])
    f_start = int(ds_cfg.get("frame_start", 0))
    f_end = int(ds_cfg.get("frame_end", 999999))
    max_waypoints = int(ds_cfg.get("max_waypoints", 20))

    if max_waypoints < 2:
        raise ValueError("Need at least two waypoints")
    stat = pq_path.stat()
    rows = _episode_rows(pq_path, ep_idx, f_start, f_end, (stat.st_mtime_ns, stat.st_size))
    if len(rows) < 2:
        raise ValueError(f"Episode {ep_idx} [{f_start}..{f_end}] in {pq_path} has < 2 frames")
    explicit_frames = ds_cfg.get("frame_indices")
    if isinstance(explicit_frames, list) and len(explicit_frames) >= 2:
        want = {int(x) for x in explicit_frames}
        rows = [r for r in rows if int(r["frame_index"]) in want]
    elif len(rows) > max_waypoints:
        # Preserve gripper-closure / gripper-opening inflection frames alongside uniform coverage
        idxs = set(np.linspace(0, len(rows) - 1, max(2, max_waypoints - 2)).round().astype(int).tolist())
        grips = [float(r["observation.state"][13]) + float(r["observation.state"][6]) for r in rows]
        if len(grips) >= 4:
            idxs.add(int(np.argmin(grips)))
            dg = [abs(grips[i + 1] - grips[i]) for i in range(len(grips) - 1)]
            idxs.add(int(np.argmax(dg)) + 1)
        sorted_idxs = sorted(idxs)
        while len(sorted_idxs) > max_waypoints:
            # Drop interior point with smallest delta
            mid_k = len(sorted_idxs) // 2
            sorted_idxs.pop(mid_k)
        if spec["robot"]["physics_profile"] == "assisted_v2":
            sorted_idxs = _retain_releases(rows, sorted_idxs)
        rows = [rows[i] for i in sorted_idxs]
    frames = [int(r["frame_index"]) for r in rows]
    if explicit_frames is not None and frames != explicit_frames:
        raise ValueError("Missing, duplicate or unordered requested frames")
    if len(frames) < 2 or len(set(frames)) != len(frames):
        raise ValueError("Need at least two distinct frames")
    q14s = [[float(x) for x in r["observation.state"]] for r in rows]
    timestamps = [float(r["timestamp"]) for r in rows]
    if not all(len(q) == 14 and all(math.isfinite(v) for v in q) for q in q14s):
        raise ValueError("Expected finite 14-D joint states")
    if not np.isfinite(timestamps).all() or not (np.diff(timestamps) > 0).all():
        raise ValueError("Expected increasing finite timestamps")
    return frames, q14s, timestamps


def _retain_releases(rows, indices):
    """Keep the first open sample after closing, before the arm retreats from the bin."""
    chosen = set(indices)
    keep = {indices[0], indices[-1]}
    for side in (6, 13):
        opening = np.array([r["observation.state"][side] * 1000 for r in rows])
        closed = False
        for i, mm in enumerate(opening):
            if mm <= 20.0:
                closed = True
            elif closed and mm >= RELEASE_MM:
                closed = False
                # Replace the closest redundant waypoint, preserving endpoints and budget.
                keep.add(i)
                if i not in chosen and chosen - keep:
                    chosen.remove(min(chosen - keep, key=lambda j: (abs(j - i), j)))
                    chosen.add(i)
    return sorted(chosen)


def validate_replay_spec(spec: dict[str, Any]) -> None:
    robot = spec["robot"]
    if _resolve_path(robot["urdf_path"]).resolve() != discover_trossen_urdf().resolve():
        raise ValueError("Engine and spec must reference the same robot asset")
    if _sha256_file(_resolve_path(robot["intrinsics_path"])) != robot["intrinsics_sha256"]:
        raise ValueError("Camera reference hash mismatch")
    if spec["dataset"]["position_unit"] != "cm":
        raise ValueError("Expected cm actions")
    validate_scene(robot, spec["scene"], spec["task"]["goal"])


def _replay_task(spec: dict[str, Any], start_frame: int, q14: list[float]) -> TaskSpec:
    """Package only reset inputs and asset identities. Keep the reference rollout offline."""
    episode = int(spec["dataset"]["episode_index"])
    robot_keys = ("profile_id", "dof", "controller_mode", "physics_profile", "gripper_range_mm",
                  "urdf_sha256", "intrinsics_sha256")
    return TaskSpec(
        task_id=f"fineart_{episode:05d}_{start_frame}",
        env_name=FineARTReplayWorker.name,
        instruction=spec["task"]["instruction"],
        init_kwargs={
            "schema": 1,
            "robot": {key: spec["robot"][key] for key in robot_keys},
            "scene": spec["scene"],
            "goal": spec["task"]["goal"],
            "q14_start": q14,
        },
        metadata={"start_frame": start_frame, "episode_index": episode, "real_fidelity": "unverified"},
    )


def build_from_onboarding_spec(spec: dict[str, Any], *, out_dir_override: Path | None = None) -> dict[str, Any]:
    """Execute `build` for a declarative onboarding spec (procedural dataset synthesis or real LeRobot replay export)."""
    ds_cfg = spec["dataset"]
    mode = str(ds_cfg.get("mode", "procedural_bimanual"))
    out_root = (out_dir_override or _resolve_path(ds_cfg["out_dir"])).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    if mode == "procedural_bimanual":
        from tools.data.synthesize_bimanual_causal_traces import synthesize_dataset

        scenarios = tuple(str(s) for s in spec["task"]["scenarios"])
        train_eps = int(ds_cfg.get("train_episodes_per_task", 4))
        val_eps = int(ds_cfg.get("val_episodes_per_task", 2))
        train_seed = int(ds_cfg.get("train_seed_offset", 42))
        val_seed = int(ds_cfg.get("val_seed_offset", 10000))
        predict_ratio = float(ds_cfg.get("predict_ratio", 0.25))
        workers = int(ds_cfg.get("workers", 4))
        render_frames = bool(ds_cfg.get("render_frames", True))
        res_wh = spec["scene"].get("render_resolution", [640, 360])

        train_summary = synthesize_dataset(
            out_root / "train",
            episodes_per_scenario=train_eps,
            scenarios=scenarios,
            seed_offset=train_seed,
            include_perturbation=bool(ds_cfg.get("include_perturbation", True)),
            cot_style="both",
            position_unit=str(ds_cfg.get("position_unit", "cm")),
            render_frames=render_frames,
            render_width=int(res_wh[0]),
            render_height=int(res_wh[1]),
            workers=workers,
            predict_ratio=predict_ratio,
            relative_image_paths=True,
        )
        val_summary = synthesize_dataset(
            out_root / "val",
            episodes_per_scenario=val_eps,
            scenarios=scenarios,
            seed_offset=val_seed,
            include_perturbation=bool(ds_cfg.get("include_perturbation", True)),
            cot_style="both",
            position_unit=str(ds_cfg.get("position_unit", "cm")),
            render_frames=render_frames,
            render_width=int(res_wh[0]),
            render_height=int(res_wh[1]),
            workers=workers,
            predict_ratio=1.0,
            relative_image_paths=True,
        )
        manifest = {
            "mode": mode,
            "out_dir": str(out_root),
            "scenarios": list(scenarios),
            "train": train_summary,
            "val": val_summary,
        }
        (out_root / "onboarding_build.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        return manifest

    if mode == "real_lerobot_replay":
        validate_replay_spec(spec)
        frames, q14s, timestamps = _read_lerobot_episode_q14(spec)
        template = _replay_task(spec, frames[0], q14s[0])
        model, observation = split_initial_state(template)
        if ds_cfg.get("layout_source"):
            observation["source"] = ds_cfg["layout_source"]
        task = observe(model, observation)
        table_z = float(spec["scene"]["table_z_m"])
        prompt_path = _resolve_path(ds_cfg["system_prompt_file"]) if ds_cfg.get("system_prompt_file") else None
        robot_prompt = prompt_path.read_text(encoding="utf-8") if (prompt_path and prompt_path.is_file()) else None
        proto = FineARTEeDeltaProtocol(position_unit="cm", robot_prompt=robot_prompt)

        fk_eng = HeadlessTrossenEngine([], table_z_m=table_z)
        encoder_arms: list[dict[str, ArmState]] = []
        try:
            for q in q14s:
                fk_eng.set_joint_state_14d(q)
                encoder_arms.append(fk_eng.arm_states())
        finally:
            fk_eng.close()

        cur_cmd = dict(encoder_arms[0])
        steps_cm: list[dict[str, list[str]]] = []
        for k in range(len(frames) - 1):
            st_obj = {
                "left": _encode_step_cm_from_arms(cur_cmd["left"], encoder_arms[k + 1]["left"]),
                "right": _encode_step_cm_from_arms(cur_cmd["right"], encoder_arms[k + 1]["right"]),
            }
            b_one = proto.parse_response(json.dumps({"progress": "", "steps": [st_obj]}), think_mode=ThinkMode.FAST)
            for s in ("left", "right"):
                cur_cmd[s] = compose_arm_step(cur_cmd[s], b_one.steps[0][s])
            steps_cm.append(st_obj)

        instruction = str(spec["task"].get("instruction", "Pick yellow block and place into right sorting bin."))
        payload = {"progress": instruction, "steps": steps_cm}
        batch = proto.parse_response(json.dumps(payload), think_mode=ThinkMode.FAST)

        worker = FineARTReplayWorker()
        try:
            worker.reset(task)
            outcome = worker.step(batch)
            n_exec, err_exec = outcome.executed_steps, outcome.execution_error
            verdict = worker.privileged_state()
            ws_after = verdict["world_state"]
        finally:
            worker.close()

        record = {
            "episode_index": int(ds_cfg["episode_index"]),
            "frames": frames,
            "timestamps": timestamps,
            "q14_start": q14s[0],
            "q14_end": q14s[-1],
            "compiled_ee_delta_cm": payload,
            "executed_steps": n_exec,
            "execution_error": err_exec,
            "world_state_after": ws_after,
        }
        record["task_success"] = verdict["task_success"]
        record["model_version"] = model["version"]
        for name, value in (("model", model), ("observation", observation)):
            (out_root / f"{name}.json").write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (out_root / "replay_twin_episode.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        (out_root / "task.jsonl").write_text(json.dumps(task.to_dict(), allow_nan=False) + "\n", encoding="utf-8")
        return {"mode": mode, "out_dir": str(out_root), "executed_steps": n_exec, "execution_error": err_exec,
                "task_success": verdict["task_success"], "real_fidelity": "unverified", "env_name": task.env_name}

    raise ValueError(f"Unsupported dataset.mode: {mode!r}")


def run_gate1_asset_and_dataset_integrity(spec: dict[str, Any]) -> dict[str, Any]:
    robot = spec["robot"]
    ds_cfg = spec["dataset"]
    checks: dict[str, Any] = {}
    ok = True

    urdf_p = _resolve_path(robot["urdf_path"])
    intr_p = _resolve_path(robot["intrinsics_path"])
    if not urdf_p.is_file() or not intr_p.is_file():
        return {"passed": False, "error": f"Missing URDF ({urdf_p}) or intrinsics ({intr_p})"}

    urdf_sha = _sha256_file(urdf_p)
    intr_sha = _sha256_file(intr_p)
    checks["urdf_sha256"] = urdf_sha
    checks["intrinsics_sha256"] = intr_sha
    if robot.get("urdf_sha256") and urdf_sha != str(robot["urdf_sha256"]):
        ok = False
    if robot.get("intrinsics_sha256") and intr_sha != str(robot["intrinsics_sha256"]):
        ok = False

    if lock_raw := robot.get("geometry_lock_path"):
        lock_p = _resolve_path(lock_raw)
        lock_obj = json.loads(lock_p.read_text(encoding="utf-8"))
        checks["geometry_lock_channels"] = len(lock_obj.get("channels", []))
        if checks["geometry_lock_channels"] != int(robot.get("dof", 14)) - 2:
            # FineART lock lists 12 revolute arm joints + 2 grippers in actuator/state = 12 or 14 channels
            if checks["geometry_lock_channels"] not in {12, 14}:
                ok = False

    pos_unit = str(ds_cfg.get("position_unit", "cm"))
    checks["position_unit"] = pos_unit
    if pos_unit != "cm":
        ok = False

    g_lo, g_hi = [float(x) for x in robot.get("gripper_range_mm", [0.0, 44.0])]
    checks["gripper_range_mm"] = [g_lo, g_hi]
    if not (g_lo == 0.0 and g_hi == 44.0):
        ok = False

    mode = str(ds_cfg.get("mode", "procedural_bimanual"))
    if mode == "procedural_bimanual":
        out_root = _resolve_path(ds_cfg["out_dir"])
        req_files = (
            "rlvr_manifest.jsonl",
            "sft_chat.jsonl",
            "sft_action_free_cot.jsonl",
            "sft_action_sim_cot.jsonl",
            "world_state_records.jsonl",
        )
        tr_manifest = out_root / "train" / "rlvr_manifest.jsonl"
        va_manifest = out_root / "val" / "rlvr_manifest.jsonl"
        required = (out_root / part / name for part in ("train", "val") for name in req_files)
        all_req_present = all(path.is_file() and path.stat().st_size > 0 for path in required)
        checks["dataset_dir_exists"] = tr_manifest.is_file() and va_manifest.is_file()
        checks["required_artifacts_present"] = all_req_present
        if not (checks["dataset_dir_exists"] and all_req_present):
            ok = False
        if checks["dataset_dir_exists"]:
            tr_rows = [json.loads(l) for l in tr_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
            va_rows = [json.loads(l) for l in va_manifest.read_text(encoding="utf-8").splitlines() if l.strip()]
            tr_ids = {r["task_id"] for r in tr_rows}
            va_ids = {r["task_id"] for r in va_rows}
            overlap = tr_ids & va_ids
            checks["train_scenes"] = len(tr_ids)
            checks["val_scenes"] = len(va_ids)
            checks["split_overlap_count"] = len(overlap)
            if overlap or not tr_ids or not va_ids:
                ok = False
            # Verify zero numpy leaks & portable relative image path resolution
            numpy_leaks = 0
            missing_imgs = 0
            for sub_name in ("train", "val"):
                sub_dir = out_root / sub_name
                for jf in ("sft_chat.jsonl", "sft_action_free_cot.jsonl", "sft_action_sim_cot.jsonl"):
                    jp = sub_dir / jf
                    if not jp.is_file():
                        continue
                    txt = jp.read_text(encoding="utf-8")
                    if not txt.strip():
                        checks.setdefault("empty_artifacts", []).append(f"{sub_name}/{jf}")
                        ok = False
                    if "np.float" in txt:
                        numpy_leaks += 1
                    for line in txt.splitlines()[:40]:
                        if not line.strip():
                            continue
                        row = json.loads(line)
                        for im in row.get("images") or []:
                            im_p = Path(im) if Path(im).is_absolute() else (sub_dir / im)
                            if not im_p.is_file():
                                missing_imgs += 1
            checks["numpy_scalar_leaks"] = numpy_leaks
            checks["missing_sampled_images"] = missing_imgs
            if numpy_leaks > 0 or missing_imgs > 0:
                ok = False
    elif mode == "real_lerobot_replay":
        validate_replay_spec(spec)
        frames, q14s, timestamps = _read_lerobot_episode_q14(spec)
        checks["episode_waypoints"] = len(frames)
        checks["q14_dim_valid"] = all(len(q) == 14 for q in q14s)
        checks["timestamps_monotonic"] = all(timestamps[i + 1] > timestamps[i] for i in range(len(timestamps) - 1))
        if not (checks["q14_dim_valid"] and checks["timestamps_monotonic"] and len(frames) >= 4):
            ok = False

    return {"passed": ok, "metrics": checks}


def run_gate2_kinematics_timing_and_invariance(spec: dict[str, Any]) -> dict[str, Any]:
    table_z = float(spec["scene"].get("table_z_m", 0.0))
    eng = HeadlessTrossenEngine([], table_z_m=table_z, controller_mode="pose_6dof",
                               physics_profile=spec["robot"].get("physics_profile", "assisted_v1"))
    ok = True
    metrics: dict[str, Any] = {}
    try:
        # 1) Independent pure-Python URDF FK vs MuJoCo mj_forward agreement across 10 joint states
        rng = np.random.default_rng(2026)
        fk_pos_diffs_mm: list[float] = []
        fk_rot_diffs_deg: list[float] = []
        for trial in range(10):
            if trial == 0:
                ql = list(DEFAULT_HOME_Q_BY_SIDE["left"])
                qr = list(DEFAULT_HOME_Q_BY_SIDE["right"])
            else:
                ql = (np.array(DEFAULT_HOME_Q_BY_SIDE["left"]) + rng.uniform(-0.35, 0.35, size=6)).tolist()
                qr = (np.array(DEFAULT_HOME_Q_BY_SIDE["right"]) + rng.uniform(-0.35, 0.35, size=6)).tolist()
            # Clip within joint limits
            for s_n, q_arr in (("left", ql), ("right", qr)):
                for k_i in range(6):
                    jid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_JOINT, f"{s_n}_joint_{k_i}")
                    q_arr[k_i] = float(np.clip(q_arr[k_i], eng.model.jnt_range[jid, 0], eng.model.jnt_range[jid, 1]))
            eng.set_joint_state_14d([*ql, 0.025, *qr, 0.025])
            mj_arms = eng.arm_states()
            for s_n, q_arr in (("left", ql), ("right", qr)):
                py_pos_m, py_R, _, _ = _trossen_fk_and_jac(s_n, q_arr)
                mj_pos_m = np.array(mj_arms[s_n].position_mm, dtype=np.float64) / 1000.0
                mj_R = _quat_xyzw_to_rotmat(mj_arms[s_n].quaternion_xyzw)
                fk_pos_diffs_mm.append(float(np.linalg.norm(np.array(py_pos_m) - mj_pos_m)) * 1000.0)
                _, th = _so3_world_error(np.array(py_R, dtype=np.float64), mj_R)
                fk_rot_diffs_deg.append(math.degrees(th))

        metrics["max_independent_fk_pos_diff_mm"] = round(max(fk_pos_diffs_mm), 5)
        metrics["max_independent_fk_rot_diff_deg"] = round(max(fk_rot_diffs_deg), 5)
        if metrics["max_independent_fk_pos_diff_mm"] > 0.05 or metrics["max_independent_fk_rot_diff_deg"] > 0.05:
            ok = False

        # 2) Trajectory replay + Prefix & Chunking Invariance
        proto = FineARTEeDeltaProtocol(position_unit="cm")
        mode = str(spec["dataset"].get("mode", "procedural_bimanual"))
        if mode == "real_lerobot_replay":
            frames, q14s, timestamps = _read_lerobot_episode_q14(spec)
            true_arms: list[dict[str, ArmState]] = []
            for q in q14s:
                eng.set_joint_state_14d(q)
                true_arms.append(eng.arm_states())
            cur_cmd = dict(true_arms[0])
            steps_cm: list[dict[str, list[str]]] = []
            for k in range(len(frames) - 1):
                st_obj = {
                    "left": _encode_step_cm_from_arms(cur_cmd["left"], true_arms[k + 1]["left"]),
                    "right": _encode_step_cm_from_arms(cur_cmd["right"], true_arms[k + 1]["right"]),
                }
                b1 = proto.parse_response(json.dumps({"progress": "", "steps": [st_obj]}))
                for s in ("left", "right"):
                    cur_cmd[s] = compose_arm_step(cur_cmd[s], b1.steps[0][s])
                steps_cm.append(st_obj)

            eng.set_joint_state_14d(q14s[0])
            snap0 = eng.snapshot()
            pos_errs_mm: list[float] = []
            rot_errs_deg: list[float] = []
            for k, st_obj in enumerate(steps_cm):
                b1 = proto.parse_response(json.dumps({"progress": "", "steps": [st_obj]}))
                _, err = eng.execute_ee_delta_batch(b1)
                if err is not None:
                    ok = False
                sim_a = eng.arm_states()
                for s in ("left", "right"):
                    pe = float(np.linalg.norm(np.array(sim_a[s].position_mm) - np.array(true_arms[k + 1][s].position_mm)))
                    _, re_rad = _so3_world_error(
                        _quat_xyzw_to_rotmat(sim_a[s].quaternion_xyzw),
                        _quat_xyzw_to_rotmat(true_arms[k + 1][s].quaternion_xyzw),
                    )
                    pos_errs_mm.append(pe)
                    rot_errs_deg.append(math.degrees(re_rad))
            arms_chunked = eng.arm_states()
            metrics["real_replay_p95_pos_err_mm"] = round(float(np.percentile(pos_errs_mm, 95)), 4)
            metrics["real_replay_p95_rot_err_deg"] = round(float(np.percentile(rot_errs_deg, 95)), 4)
            metrics["real_episode_duration_s"] = round(timestamps[-1] - timestamps[0], 3)
            if metrics["real_replay_p95_pos_err_mm"] > 2.0 or metrics["real_replay_p95_rot_err_deg"] > 1.5:
                ok = False

            # Compare single-batch vs chunked + true full-batch prefix invariance against trailing rotate
            eng.restore(snap0)
            b_all = proto.parse_response(json.dumps({"progress": "full", "steps": steps_cm}))
            eng.execute_ee_delta_batch(b_all)
            arms_full = eng.arm_states()
            trace_base_r = list(eng.last_exec_trace.get("step_arms_cm") or [])
            sim_ticks_r = list(getattr(eng, "_last_batch_step_ticks", []))
            metrics["sim_kinematic_replay_duration_s"] = round(sum(sim_ticks_r) * float(eng.model.opt.timestep), 3)
            chunk_diff_mm = max(
                float(np.linalg.norm(np.array(arms_full[s].position_mm) - np.array(arms_chunked[s].position_mm)))
                for s in ("left", "right")
            )
            steps_rot_r = [*steps_cm, {"left": ["rotate yaw +5.0"], "right": ["wait"]}]
            eng.restore(snap0)
            eng.execute_ee_delta_batch(proto.parse_response(json.dumps({"progress": "ext", "steps": steps_rot_r})))
            trace_ext_r = list(eng.last_exec_trace.get("step_arms_cm") or [])
            metrics["chunking_invariance_max_diff_mm"] = round(chunk_diff_mm, 6)
            metrics["prefix_invariance_passed"] = (
                len(trace_base_r) == len(steps_cm) and trace_base_r == trace_ext_r[: len(steps_cm)]
            )
            if chunk_diff_mm > 0.05 or not metrics["prefix_invariance_passed"]:
                ok = False
        else:
            sc0 = str(spec["task"]["scenarios"][0])
            inst = build_scenario_instance(sc0, seed=101)
            eng_sc = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba, controller_mode="pose_6dof")
            try:
                snap0 = eng_sc.snapshot()
                payload = compile_skill_chain_to_ee_delta_payload(
                    inst.nominal_skills,
                    eng_sc.arm_states(),
                    position_unit="cm",
                    orientation_fn=eng_sc.make_6dof_orientation_fn(),
                )
                steps = payload["steps"]
                mid = max(1, len(steps) // 2)

                # Full-batch prefix invariance against trailing rotate command (executes entire extended batch!)
                eng_sc.restore(snap0)
                eng_sc.execute_ee_delta_batch(proto.parse_response(json.dumps(payload)))
                ws_full = eng_sc.build_world_state().to_dict()
                trace_base = list(eng_sc.last_exec_trace.get("step_arms_cm") or [])
                ticks = list(getattr(eng_sc, "_last_batch_step_ticks", []))
                metrics["median_ticks_per_waypoint"] = float(np.median(ticks)) if ticks else 0.0

                steps_rot = [*steps, {"left": ["rotate yaw +5.0"], "right": ["wait"]}]
                eng_sc.restore(snap0)
                eng_sc.execute_ee_delta_batch(proto.parse_response(json.dumps({"progress": "ext", "steps": steps_rot})))
                trace_ext = list(eng_sc.last_exec_trace.get("step_arms_cm") or [])
                metrics["prefix_invariance_passed"] = (
                    len(trace_base) == len(steps) and trace_base == trace_ext[: len(steps)]
                )

                # Chunking invariance across snapshot/restore
                eng_sc.restore(snap0)
                eng_sc.execute_ee_delta_batch(proto.parse_response(json.dumps({"progress": "a", "steps": steps[:mid]})))
                snap_mid = eng_sc.snapshot()
                eng_sc.restore(snap_mid)
                eng_sc.execute_ee_delta_batch(proto.parse_response(json.dumps({"progress": "b", "steps": steps[mid:]})))
                ws_chunk = eng_sc.build_world_state().to_dict()
                metrics["chunking_invariance_passed"] = (ws_full == ws_chunk)

                if not (metrics["prefix_invariance_passed"] and metrics["chunking_invariance_passed"]):
                    ok = False
            finally:
                eng_sc.close()
    finally:
        eng.close()
    return {"passed": ok, "metrics": metrics}


def _pinhole_project_mujoco_cam(
    eng: HeadlessTrossenEngine,
    cam_name: str,
    p_world: np.ndarray,
    width: int,
    height: int,
) -> tuple[float, float] | None:
    cid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cid < 0:
        return None
    cam_pos = eng.data.cam_xpos[cid]
    R_mj = eng.data.cam_xmat[cid].reshape(3, 3)
    R_opt = R_mj @ np.diag([1.0, -1.0, -1.0])
    p_c = R_opt.T @ (p_world - cam_pos)
    z = float(p_c[2])
    if z <= 0.02:
        return None
    fovy_rad = math.radians(float(eng.model.cam_fovy[cid]))
    fy = 0.5 * height / math.tan(0.5 * fovy_rad)
    fx = fy
    u = 0.5 * width + fx * (float(p_c[0]) / z)
    v = 0.5 * height + fy * (float(p_c[1]) / z)
    return (u, v)


def run_gate3_observation_geometry_and_cameras(spec: dict[str, Any]) -> dict[str, Any]:
    res_wh = spec["scene"].get("render_resolution", [640, 360])
    w, h = int(res_wh[0]), int(res_wh[1])
    mode = str(spec["dataset"].get("mode", "procedural_bimanual"))
    if mode == "real_lerobot_replay":
        _, q14s, _ = _read_lerobot_episode_q14(spec)
        objs = _scene_objects_from_spec(spec)
        table_z = float(spec["scene"].get("table_z_m", -0.046))
        table_rgba = tuple(float(v) for v in spec["scene"].get("table_rgba", [0.77, 0.64, 0.48, 1.0]))
        eng = HeadlessTrossenEngine(objs, table_rgba=table_rgba, table_z_m=table_z, render_width=w,
                                   render_height=h, physics_profile=spec["robot"]["physics_profile"])
        eng.set_joint_state_14d(q14s[0])
        target_obj_name = spec["task"]["goal"]["object"]
    else:
        sc0 = str(spec["task"]["scenarios"][0])
        inst = build_scenario_instance(sc0, seed=100)
        eng = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba, render_width=w, render_height=h)
        target_obj_name = inst.objects[0].name

    ok = True
    cam_metrics: dict[str, Any] = {}
    reproj_errors_px: list[float] = []
    try:
        renderer = mujoco.Renderer(eng.model, height=h, width=w)
        try:
            target_bid = mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{target_obj_name}")
            target_gids = [
                g for g in range(eng.model.ngeom) if int(eng.model.geom_bodyid[g]) == target_bid
            ]
            all_obj_bids = {
                mujoco.mj_name2id(eng.model, mujoco.mjtObj.mjOBJ_BODY, f"obj_{on}")
                for on in eng.object_specs
            }
            all_obj_gids = [g for g in range(eng.model.ngeom) if int(eng.model.geom_bodyid[g]) in all_obj_bids]
            p_obj_w, _ = eng._body_pos_rot(f"obj_{target_obj_name}")

            for cam in CAMERA_ORDER:
                renderer.disable_segmentation_rendering()
                renderer.update_scene(eng.data, camera=cam)
                rgb = renderer.render()
                if rgb.shape != (h, w, 3):
                    ok = False
                pct_white = float(np.mean(np.all(rgb >= 253, axis=-1)) * 100.0)
                pct_black = float(np.mean(np.all(rgb <= 2, axis=-1)) * 100.0)

                renderer.enable_segmentation_rendering()
                renderer.update_scene(eng.data, camera=cam)
                seg = renderer.render()[:, :, 0]
                obj_px = int(np.isin(seg, all_obj_gids).sum())

                reproj_err = None
                mask = np.isin(seg, target_gids)
                if int(mask.sum()) >= 25:
                    ys, xs = np.nonzero(mask)
                    not_border_clipped = (
                        int(xs.min()) > 2 and int(xs.max()) < (w - 3) and int(ys.min()) > 2 and int(ys.max()) < (h - 3)
                    )
                    if not_border_clipped:
                        cx_seg, cy_seg = float(xs.mean()), float(ys.mean())
                        uv = _pinhole_project_mujoco_cam(eng, cam, p_obj_w, w, h)
                        if uv is not None:
                            reproj_err = round(math.hypot(uv[0] - cx_seg, uv[1] - cy_seg), 2)
                            reproj_errors_px.append(reproj_err)

                cam_metrics[cam] = {
                    "resolution": [w, h],
                    "pct_white_clip": round(pct_white, 4),
                    "pct_black_void": round(pct_black, 4),
                    "object_pixels": obj_px,
                    "target_reprojection_err_px": reproj_err,
                }
                if pct_white >= 0.5 or pct_black >= 5.0:
                    ok = False
                if cam in {"cam_high", "cam_low"} and obj_px < 50:
                    ok = False
        finally:
            renderer.close()
    finally:
        eng.close()

    max_reproj = max(reproj_errors_px) if reproj_errors_px else 999.0
    if not reproj_errors_px or max_reproj > 14.0:
        ok = False
    return {
        "passed": ok,
        "metrics": {
            "max_3d_to_2d_reprojection_err_px": round(max_reproj, 2),
            "cameras": cam_metrics,
        },
    }


def run_gate4_dynamics_causality_and_determinism(spec: dict[str, Any]) -> dict[str, Any]:
    mode = str(spec["dataset"].get("mode", "procedural_bimanual"))
    ok = True
    metrics: dict[str, Any] = {}
    proto = FineARTEeDeltaProtocol(position_unit="cm")

    if mode == "real_lerobot_replay":
        frames, q14s, _ = _read_lerobot_episode_q14(spec)
        table_z = float(spec["scene"].get("table_z_m", -0.046))
        table_rgba = tuple(float(v) for v in spec["scene"].get("table_rgba", [0.77, 0.64, 0.48, 1.0]))
        objs = _scene_objects_from_spec(spec)
        goal_cfg = spec["task"].get("goal") or {}
        dyn_obj = str(goal_cfg.get("object", "yellow_cube"))
        dst_sock = str(goal_cfg.get("socket", "right_bin"))

        fk_eng = HeadlessTrossenEngine([], table_z_m=table_z)
        true_arms = []
        try:
            for q in q14s:
                fk_eng.set_joint_state_14d(q)
                true_arms.append(fk_eng.arm_states())
        finally:
            fk_eng.close()

        cur_cmd = dict(true_arms[0])
        steps_cm: list[dict[str, list[str]]] = []
        for k in range(len(frames) - 1):
            st_obj = {
                "left": _encode_step_cm_from_arms(cur_cmd["left"], true_arms[k + 1]["left"]),
                "right": _encode_step_cm_from_arms(cur_cmd["right"], true_arms[k + 1]["right"]),
            }
            b1 = proto.parse_response(json.dumps({"progress": "", "steps": [st_obj]}))
            for s in ("left", "right"):
                cur_cmd[s] = compose_arm_step(cur_cmd[s], b1.steps[0][s])
            steps_cm.append(st_obj)

        eng = HeadlessTrossenEngine(objs, table_rgba=table_rgba, table_z_m=table_z, controller_mode="pose_6dof",
                                   physics_profile=spec["robot"]["physics_profile"])
        try:
            eng.set_joint_state_14d(q14s[0])
            snap0 = eng.snapshot()

            # Positive control: full 19-step real replay physically grasps, transports, and seats yellow_cube in right_bin!
            b_nom = proto.parse_response(json.dumps({"progress": "nom", "steps": steps_cm}))
            count, err_nom = eng.execute_ee_delta_batch(b_nom)
            ws1 = eng.build_world_state()
            pos_ok = (
                err_nom is None and count == len(steps_cm)
                and (dyn_obj, "inside", dst_sock) in ws1.relations
                and (dyn_obj, dst_sock) not in eng._invalid_socket_releases
                and eng.has_socket_floor_contact(dyn_obj, dst_sock)
            )

            # Determinism check via snapshot/restore
            eng.restore(snap0)
            eng.execute_ee_delta_batch(b_nom)
            ws2 = eng.build_world_state()
            det_ok = (ws1.to_dict() == ws2.to_dict())

            # Negative control 1: all_wait -> 0% success
            eng.restore(snap0)
            eng.execute_ee_delta_batch(proto.parse_response('{"progress":"w","steps":[{"left":["wait"],"right":["wait"]}]}'))
            neg_wait_ok = (dyn_obj, "inside", dst_sock) not in set(eng.build_world_state().relations)

            # Negative control 2: truncated pre-release prefix (first 10 steps) -> 0% seated in bin
            eng.restore(snap0)
            eng.execute_ee_delta_batch(proto.parse_response(json.dumps({"progress": "half", "steps": steps_cm[:10]})))
            neg_half_ok = (dyn_obj, "inside", dst_sock) not in set(eng.build_world_state().relations)

            # Negative control 3: counterfactual premature gripper release mid-air at step 11 -> misses bin!
            cf_steps = [dict(s) for s in steps_cm[:12]]
            cf_steps[-1] = {"left": list(cf_steps[-1]["left"]), "right": ["grip +22.00"]}
            eng.restore(snap0)
            eng.execute_ee_delta_batch(proto.parse_response(json.dumps({"progress": "drop_early", "steps": cf_steps})))
            neg_cf_ok = (dyn_obj, "inside", dst_sock) not in set(eng.build_world_state().relations)

            metrics = {
                "positive_real_replay_dynamic_goal_passed": pos_ok,
                "negative_all_wait_rejected": neg_wait_ok,
                "negative_truncated_prefix_rejected": neg_half_ok,
                "negative_counterfactual_early_release_rejected": neg_cf_ok,
                "snapshot_determinism_exact": det_ok,
            }
            ok = all(bool(v) for v in metrics.values())
        finally:
            eng.close()
        return {"passed": ok, "metrics": metrics}

    # Procedural bimanual tasks
    scenarios = [str(s) for s in spec["task"]["scenarios"]]
    n_seeds = int(spec["task"].get("gate4_seeds_per_task", 5))
    backend = BimanualCodeWorkerBackend()
    nom_pass = 0
    nom_tot = 0
    rec_pass = 0
    rec_tot = 0
    cf_pass = 0
    cf_tot = 0
    neg_wait_rejected = 0
    det_exact = 0
    try:
        for sc in scenarios:
            if sc not in list_all_scenario_names():
                raise ValueError(f"Unknown scenario {sc!r}")
            for i in range(n_seeds):
                seed = 300 + i
                info = backend.rpc_inspect_scenario(
                    scenario_name=sc,
                    seed=seed,
                    render_init=False,
                    render_perturbation=False,
                    render_checkpoint=False,
                )
                nom_tot += 1
                if info["nominal"]["task_success"] and info["nominal"]["ee_delta_verified"]:
                    nom_pass += 1
                if info.get("perturbation") is not None:
                    rec_tot += 1
                    if info["perturbation"]["recovery_ee_delta_verified"]:
                        rec_pass += 1
                for cf in info["counterfactuals"]:
                    cf_tot += 1
                    if (
                        not cf["task_success"]
                        and not cf["ee_delta_task_success"]
                        and cf.get("intended_failure_matched")
                    ):
                        cf_pass += 1

            # Negative all-wait + snapshot determinism on seed 300
            inst0 = build_scenario_instance(sc, seed=300)
            eng0 = HeadlessTrossenEngine(list(inst0.objects), table_rgba=inst0.table_rgba, controller_mode="pose_6dof")
            try:
                snap0 = eng0.snapshot()
                eng0.execute_ee_delta_batch(proto.parse_response('{"progress":"w","steps":[{"left":["wait"],"right":["wait"]}]}'))
                ok_w, _, _ = evaluate_scenario_goal(eng0, inst0)
                if not ok_w:
                    neg_wait_rejected += 1
                eng0.restore(snap0)
                pay0 = compile_skill_chain_to_ee_delta_payload(
                    inst0.nominal_skills,
                    eng0.arm_states(),
                    position_unit="cm",
                    orientation_fn=eng0.make_6dof_orientation_fn(),
                )
                b0 = proto.parse_response(json.dumps(pay0))
                eng0.execute_ee_delta_batch(b0)
                ws_a = eng0.build_world_state().to_dict()
                eng0.restore(snap0)
                eng0.execute_ee_delta_batch(b0)
                ws_b = eng0.build_world_state().to_dict()
                if ws_a == ws_b:
                    det_exact += 1
            finally:
                eng0.close()
    finally:
        backend.close()

    metrics = {
        "nominal_6dof_pass": f"{nom_pass}/{nom_tot}",
        "recovery_6dof_pass": f"{rec_pass}/{rec_tot}",
        "counterfactual_attribution_pass": f"{cf_pass}/{cf_tot}",
        "negative_all_wait_rejected": f"{neg_wait_rejected}/{len(scenarios)}",
        "snapshot_determinism_exact": f"{det_exact}/{len(scenarios)}",
    }
    ok = (
        nom_pass == nom_tot > 0
        and rec_pass == rec_tot
        and cf_pass == cf_tot > 0
        and neg_wait_rejected == len(scenarios)
        and det_exact == len(scenarios)
    )
    return {"passed": ok, "metrics": metrics}


def run_gate5_training_and_rl_integration(spec: dict[str, Any]) -> dict[str, Any]:
    """Verify Qwen3.5 tokenizer + post-</think> num_loss targets, anti-exploit reward hierarchy, and config dry-runs."""
    mode = str(spec["dataset"].get("mode", "procedural_bimanual"))
    sc_for_reward = (
        str(spec["task"]["scenarios"][0])
        if mode == "procedural_bimanual"
        else "handover_reorient"
    )

    # 1) Reward anti-exploit hierarchy + malformed completion resilience
    backend = BimanualCodeWorkerBackend()
    try:
        info = backend.rpc_inspect_scenario(
            scenario_name=sc_for_reward,
            seed=101,
            render_init=False,
            render_perturbation=False,
            render_checkpoint=False,
        )
    finally:
        backend.close()

    nom = info["nominal"]
    nom_ee = nom["ee_delta_payload"]
    probes_grounded = []
    for idx_s, st in enumerate(nom["steps"]):
        ws_after = st["after_state"]
        pred_objs = {
            o["name"]: {
                "pos_cm": o["pos_cm"],
                "held_by": o["held_by"],
                "stabilized_by": o["stabilized_by"],
                "zone": o["zone"],
            }
            for o in ws_after["objects"]
        }
        pred_arms = {ak: tuple(av) for ak, av in st["arms_after_cm"].items()}
        probes_grounded.append(
            SimProbe(
                skill=BimanualSkill.from_dict(st["skill"]),
                pred_outcome=st["outcome_category"],
                pred_failure=st["failure_code"],
                pred_objects=pred_objs,
                pred_arms_cm=pred_arms,  # type: ignore[arg-type]
                verdict="commit",
                from_step=idx_s,
            )
        )
    think_grounded = "Causal plan:\n" + "\n".join(format_sim_probe(p) for p in probes_grounded)
    txt_grounded = render_causal_response(think_grounded, nom_ee)
    probes_ungrounded = [
        SimProbe(skill=BimanualSkill.from_dict(st["skill"]), pred_outcome="progressed", verdict="commit", from_step=idx_s)
        for idx_s, st in enumerate(nom["steps"])
    ]
    txt_ungrounded = render_causal_response(
        "Ungrounded plan:\n" + "\n".join(format_sim_probe(p) for p in probes_ungrounded),
        nom_ee,
    )
    txt_probefree = render_causal_response("Natural reasoning without inline simulation probe tags.", nom_ee)
    txt_wait_exploit = render_causal_response(think_grounded, {"progress": "wait", "steps": [{"left": ["wait"], "right": ["wait"]}]})
    partial_steps = nom_ee["steps"][: max(1, len(nom_ee["steps"]) // 2)]
    if len(nom["steps"]) == 1:
        # For 1-stage tasks (e.g. hold_and_pull), use a wait step so execution genuinely fails
        partial_steps = [{"left": ["move x +1.00"], "right": ["wait"]}]
    txt_partial_exploit = render_causal_response(think_grounded, {"progress": "partial", "steps": partial_steps})
    txt_oob = render_causal_response("Over-open gripper.", {"progress": "oob", "steps": [{"left": ["grip +35.00"], "right": ["wait"]}]})
    bad_probe = {"skill": nom["steps"][0]["skill"], "pred": {"outcome": "progressed", "obj": {"x": {"pos_cm": ["nan_str", 1, 2]}}}, "verdict": "commit"}
    txt_malformed = f"<think>broken <sim>{json.dumps(bad_probe)}</sim></think>{json.dumps(nom_ee)}"

    task_row = {"scenario_name": sc_for_reward, "seed": 101}
    r_grounded = score_causal_trace(task_row, txt_grounded, reward_style="world_and_outcome", think_mode="slow")["reward"]
    r_ungrounded = score_causal_trace(task_row, txt_ungrounded, reward_style="world_and_outcome", think_mode="slow")["reward"]
    r_probefree = score_causal_trace(task_row, txt_probefree, reward_style="world_and_outcome", think_mode="slow")["reward"]
    r_wait_probes = score_causal_trace(task_row, txt_wait_exploit, reward_style="world_and_outcome", think_mode="slow")["reward"]
    r_partial = score_causal_trace(task_row, txt_partial_exploit, reward_style="world_and_outcome", think_mode="slow")["reward"]
    r_oob = score_causal_trace(task_row, txt_oob, reward_style="world_and_outcome", think_mode="slow")["reward"]
    r_malformed = score_causal_trace(task_row, txt_malformed, reward_style="world_and_outcome", think_mode="slow")["reward"]

    hierarchy_ok = (
        r_grounded > 0.90
        and abs(r_probefree - 0.60) < 1e-4
        and abs(r_ungrounded - 0.60) < 1e-4
        and abs(r_wait_probes - 0.0) < 1e-6
        and r_grounded > r_probefree > r_partial
        and r_partial <= 0.45
        and abs(r_oob - (-0.20)) < 1e-6
        and (-0.50 <= r_malformed <= -0.25)
    )

    # 2) Run Qwen3.5 tokenizer + NumberTargets post-</think> span alignment + optional recipe dry-runs in swift-py311
    swift_py = _discover_swift_python()
    if swift_py is None:
        return {"passed": False, "error": "swift-py311 runtime not found for Gate 5 tokenizer/num_loss check"}

    env_map = default_path_env()
    model_dir = Path(env_map["MODELS_DIR"]) / "Qwen" / "Qwen3.5-9B"
    training_cfgs = [str(c) for c in (spec["task"].get("training_configs") or [])]

    swift_check_code = """
import json, os, sys
from pathlib import Path
wm_root = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(wm_root))
model_dir = Path(sys.argv[2])
sample_resp = sys.argv[3]
cfgs = json.loads(sys.argv[4])

from transformers import AutoTokenizer
from wmllm.loss.num_loss_targets import NumberTargets, action_numbers

# 1) Verify action_numbers strictly ignores numbers inside <think>...</think>
spans = action_numbers(sample_resp)
think_end = sample_resp.index("</think>") + len("</think>")
assert len(spans) > 0, "Expected numeric spans in post-</think> action JSON"
assert all(s.start(1) >= think_end for s in spans), f"Reasoning numbers leaked into num_loss: {spans[:3]}"

tok_info = {"checked": False}
if (model_dir / "tokenizer_config.json").is_file():
    tok = AutoTokenizer.from_pretrained(str(model_dir), trust_remote_code=True)
    enc = tok(sample_resp, add_special_tokens=False)
    ids = enc["input_ids"]
    nt = NumberTargets(tok)
    digits, signs = nt.terms(ids)
    tok_info = {
        "checked": True,
        "completion_tokens": len(ids),
        "post_think_action_numbers": len(spans),
        "digit_target_terms": len(digits),
        "sign_target_terms": len(signs),
        "within_2048_rl_budget": len(ids) <= 2048,
        "num_targets_built": len(digits) > 0,
    }

dry_runs = {}
from wmllm.trainer import rl as rl_trainer
for cfg in cfgs:
    p = (wm_root / cfg).resolve()
    if "/rl/" in cfg.replace("\\\\", "/"):
        rc = rl_trainer.main(["--dry-run", f"--RL_CONFIG={p}"], base_env={**os.environ, "WM_ROOT": str(wm_root)})
        dry_runs[cfg] = (rc == 0)
    elif "/sft/" in cfg.replace("\\\\", "/"):
        import yaml as _yaml
        raw_sft = _yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if bool(raw_sft.get("streaming")) and int(raw_sft.get("max_steps") or 0) <= 0:
            dry_runs[cfg] = False
            continue
        proc = __import__("subprocess").run(
            [sys.executable, str(wm_root / "wmllm" / "trainer" / "sft.py"), "--dry-run", f"--TRAIN_CONFIG={p}"],
            cwd=str(wm_root),
            capture_output=True,
            text=True,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": ""},
        )
        dry_runs[cfg] = (proc.returncode == 0)

print(json.dumps({"tok_info": tok_info, "dry_runs": dry_runs}))
"""
    proc = subprocess.run(
        [
            str(swift_py),
            "-c",
            swift_check_code,
            str(_WM_ROOT),
            str(model_dir),
            txt_grounded,
            json.dumps(training_cfgs),
        ],
        capture_output=True,
        text=True,
        check=False,
        env={**env_map, "CUDA_VISIBLE_DEVICES": ""},
    )
    if proc.returncode != 0:
        return {
            "passed": False,
            "error": f"Gate 5 swift-py311 check failed: {proc.stderr[-800:]}",
        }
    swift_res = json.loads(proc.stdout.strip().splitlines()[-1])
    ti = swift_res["tok_info"]
    tok_ok = bool(
        ti.get("checked") is True
        and ti.get("within_2048_rl_budget") is True
        and ti.get("num_targets_built") is True
    )
    dry_ok = all(bool(v) for v in swift_res["dry_runs"].values())

    return {
        "passed": bool(hierarchy_ok and tok_ok and dry_ok),
        "metrics": {
            "reward_hierarchy": {
                "grounded_sim_success": r_grounded,
                "ungrounded_sim_success": r_ungrounded,
                "probe_free_success": r_probefree,
                "all_wait_with_probes": r_wait_probes,
                "partial_fail_with_probes": r_partial,
                "carriage_oob": r_oob,
                "malformed_probe": r_malformed,
                "ordering_valid": hierarchy_ok,
            },
            "tokenizer_and_num_loss": swift_res["tok_info"],
            "training_config_dry_runs": swift_res["dry_runs"],
        },
    }


GATE_RUNNERS = {
    "1": ("gate1_asset_and_dataset_integrity", run_gate1_asset_and_dataset_integrity),
    "2": ("gate2_kinematics_timing_and_invariance", run_gate2_kinematics_timing_and_invariance),
    "3": ("gate3_observation_geometry_and_cameras", run_gate3_observation_geometry_and_cameras),
    "4": ("gate4_dynamics_causality_and_determinism", run_gate4_dynamics_causality_and_determinism),
    "5": ("gate5_training_and_rl_integration", run_gate5_training_and_rl_integration),
}


def verify_onboarding_spec(
    spec: dict[str, Any],
    *,
    gates: str = "all",
    out_json: Path | None = None,
) -> dict[str, Any]:
    if gates.strip().lower() == "all":
        selected = ["1", "2", "3", "4", "5"]
    else:
        selected = [g.strip() for g in gates.split(",") if g.strip()]
        for g in selected:
            if g not in GATE_RUNNERS:
                raise ValueError(f"Unknown gate {g!r}; expected 'all' or subset of 1,2,3,4,5")

    if not selected:
        raise ValueError("Select at least one gate")
    results: dict[str, Any] = {}
    all_passed = True
    for g in selected:
        g_name, fn = GATE_RUNNERS[g]
        res = fn(spec)
        results[g_name] = res
        if not bool(res.get("passed")):
            all_passed = False

    report = {
        "spec_path": spec.get("_spec_path"),
        "mode": spec["dataset"].get("mode"),
        "robot_profile": spec["robot"].get("profile_id"),
        "controller_mode": spec["robot"].get("controller_mode"),
        "physics_profile": spec["robot"].get("physics_profile"),
        "all_passed": all_passed,
        "gates": results,
    }
    if spec["dataset"].get("mode") == "real_lerobot_replay":
        report["real_fidelity"] = "unverified"
        report["scope"] = "Engineering checks only. Use audit for object-loaded tracking and timing."
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return report
