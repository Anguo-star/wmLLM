#!/usr/bin/env python3
"""Zero-rendering Headless Trossen <-> Real FineART Alignment & Calibration Verifier.

Executes the 4 alignment audits required by `docs/assets/archive/parallel_ab_execution_guide.md` (Section 3.1, Step B1):
1. Protocol, coordinate unit (`cm / deg / mm`), and command decimal formatting parity
   between `FineARTFastDataset(position_unit="cm")` and `bimanual_code` synthesis;
2. Real FineART multi-step 6-DoF SE(3) `ee_delta` replay accuracy in `HeadlessTrossenEngine`
   (3D position error in `mm`, `SO(3)` geodesic angle error in `deg`, gripper carriage error in `mm`,
   and pure-CPU zero-rendering rollout latency in `ms/trajectory`);
3. Single-step displacement (`move_l2_mm`) & gripper delta distribution comparison between real
   FineART trajectories and `bimanual_code` compiled multi-stage chains + 4-scenario / 12-counterfactual gate;
4. Concurrent subprocess JSON-RPC worker stress test (`score_causal_trace` / `BimanualCodeEnv`)
   with valid, out-of-bounds, and kinematically extreme `ee_delta` batches.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import multiprocessing
import os
import re
import signal
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.api.causal import (
    BimanualSkill,
    SimProbe,
    compile_skill_chain_to_ee_delta_payload,
    format_sim_probe,
    render_causal_response,
)
from wmllm.api.protocol import FineARTEeDeltaProtocol, compose_arm_step
from wmllm.api.types import ArmState, CameraFrame, Observation, TaskSpec, ThinkMode
from wmllm.dataset.fineart_fast import CAMERAS, FineARTFastDataset, resolve_fineart_local_path
from wmllm.env.bimanual_code.engine import (
    CAMERA_ORDER,
    HeadlessTrossenEngine,
    _quat_xyzw_to_rotmat,
    _so3_world_error,
    mujoco,
)
from wmllm.env.bimanual_code.scenarios import (
    SCENARIO_NAMES,
    build_recovery_skills_from_world_state,
    build_scenario_instance,
    evaluate_scenario_goal,
)
from wmllm.env.offline_fineart import discover_fineart_robot_prompt
from wmllm.reward.causal_trace import (
    _close_shared_worker,
    _get_shared_worker,
    score_causal_trace,
)


def _iter_jsonl_rows(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSONL rows with stdlib `json` so `fineart-mujoco-py310` stays free of `datasets`/`torch`."""
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            s = line.strip()
            if s:
                yield json.loads(s)

_MOVE_CM_RE = re.compile(r"^move [xyz] [+-]\d+\.\d{2}$")
_ROTATE_DEG_RE = re.compile(r"^rotate (?:roll|pitch|yaw) [+-]\d+\.\d+$")
_GRIP_MM_RE = re.compile(r"^grip [+-]\d+\.\d{2}$")


def _stats(values: list[float]) -> dict[str, float]:
    if not values:
        return {"count": 0, "mean": 0.0, "median": 0.0, "p90": 0.0, "p95": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "median": round(float(np.median(arr)), 4),
        "p90": round(float(np.percentile(arr, 90)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _fast_resolve_shard(recorded: str, anchor_dir: Path) -> Path:
    alt = recorded.replace("/opt/huawei/dataset/", "/opt/huawei/explorer-env/dataset/")
    p_alt = Path(alt)
    if p_alt.is_file():
        return p_alt
    return resolve_fineart_local_path(recorded, anchor_dir)


def _discover_sampled_shards(fineart_path: Path, max_shards: int) -> list[tuple[Path, Path]]:
    """Return up to `max_shards` evenly spaced `(shard_jsonl, system_prompt_txt)` pairs without full-tree stat scans."""
    root = fineart_path.expanduser().resolve()
    entries: list[tuple[str, Path]] = []
    if root.is_file() and root.suffix.lower() == ".jsonl":
        prompt = root.with_name("system_prompt.txt")
        if not prompt.is_file() and len(root.parents) >= 3:
            prompt = root.parents[2] / "system_prompt.txt"
        return [(root, prompt)]
    if root.is_file() and root.name == "index.json":
        manifest = json.loads(root.read_text(encoding="utf-8"))
        for e in manifest.get("files", {}).values():
            if e.get("status") == "data_path_verified" and e.get("rows"):
                entries.append((str(e["jsonl"]), root.parent))
    elif (root / "groups.json").is_file():
        groups_meta = json.loads((root / "groups.json").read_text(encoding="utf-8"))["groups"]
        for g in groups_meta:
            idx_path = root / "runs" / f"group-{g['group']}" / "fast" / "index.json"
            if idx_path.is_file():
                manifest = json.loads(idx_path.read_text(encoding="utf-8"))
                for e in manifest.get("files", {}).values():
                    if e.get("status") == "data_path_verified" and e.get("rows"):
                        entries.append((str(e["jsonl"]), idx_path.parent))
    elif (root / "fast" / "index.json").is_file():
        idx_path = root / "fast" / "index.json"
        manifest = json.loads(idx_path.read_text(encoding="utf-8"))
        for e in manifest.get("files", {}).values():
            if e.get("status") == "data_path_verified" and e.get("rows"):
                entries.append((str(e["jsonl"]), idx_path.parent))
    else:
        for p in sorted(root.rglob("*.jsonl"))[:max_shards]:
            entries.append((str(p), p.parent))

    if not entries:
        raise ValueError(f"No verified FineART shards found under {root}")

    if len(entries) > max_shards:
        picks = np.linspace(0, len(entries) - 1, max_shards, dtype=int).tolist()
        entries = [entries[int(i)] for i in dict.fromkeys(picks)]

    resolved: list[tuple[Path, Path]] = []
    for rec, anchor in entries:
        sp = _fast_resolve_shard(rec, anchor)
        prompt = sp.with_name("system_prompt.txt")
        if not prompt.is_file():
            cand = anchor / "system_prompt.txt"
            prompt = cand if cand.is_file() else prompt
        resolved.append((sp, prompt))
    return resolved


def _check_command_syntax_cm(commands: list[str]) -> list[str]:
    bad: list[str] = []
    for cmd in commands:
        if cmd == "wait":
            continue
        if cmd.startswith("move "):
            if not _MOVE_CM_RE.match(cmd):
                bad.append(cmd)
        elif cmd.startswith("rotate "):
            if not _ROTATE_DEG_RE.match(cmd):
                bad.append(cmd)
        elif cmd.startswith("grip "):
            if not _GRIP_MM_RE.match(cmd):
                bad.append(cmd)
        else:
            bad.append(cmd)
    return bad


def _proc_rss_mb(pid: int | None = None) -> float:
    target = f"/proc/{pid}/status" if pid is not None else "/proc/self/status"
    try:
        for line in Path(target).read_text(encoding="utf-8").splitlines():
            if line.startswith("VmRSS:"):
                kb = float(line.split()[1])
                return kb / 1024.0
    except OSError:
        return 0.0
    return 0.0


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return 0


def _build_valid_sim_response_for_scene(scenario_name: str, seed: int) -> str:
    inst = build_scenario_instance(scenario_name, seed=seed)
    eng = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba)
    probes_txt: list[str] = []
    try:
        arms0 = eng.arm_states()
        for idx, sk in enumerate(inst.nominal_skills):
            res = eng.execute_skill(sk)
            arms_after = eng.arm_states()
            pred_objs = {
                o.name: {"zone": o.zone, "held_by": o.held_by, "pos_cm": list(o.pos_cm)}
                for o in res.world_state.objects
                if o.pos_cm is not None
            }
            pred_arms = {
                side: tuple(round(v / 10.0, 1) for v in arms_after[side].position_mm)
                for side in ("left", "right")
            }
            probes_txt.append(
                format_sim_probe(
                    SimProbe(
                        skill=sk,
                        pred_outcome="progressed",
                        pred_failure=None,
                        pred_objects=pred_objs,
                        pred_arms_cm=pred_arms,  # type: ignore[arg-type]
                        verdict="commit",
                        from_step=idx,
                    )
                )
            )
    finally:
        eng.close()
    payload = compile_skill_chain_to_ee_delta_payload(inst.nominal_skills, arms0, position_unit="cm")
    return render_causal_response("Verified rollout:\n" + "\n".join(probes_txt), payload)


def _rpc_stress_worker_batch(worker_idx: int, n_calls: int) -> dict[str, Any]:
    """Run `n_calls` mixed `score_causal_trace` calls (valid `<sim>`, ±OOB, IK unreachable, malformed, SIGKILL recovery)."""
    latencies_ms: list[float] = []
    errors: list[str] = []
    kill_recoveries = 0

    # Pre-build 4 valid `<sim>` responses (1 per scenario) so stress loop measures pure RPC + physics scoring!
    base_seed = 500 + worker_idx * 100
    valid_cache: dict[tuple[str, int], str] = {}
    for s_idx, sc in enumerate(SCENARIO_NAMES):
        sd = base_seed + s_idx
        valid_cache[(sc, sd)] = _build_valid_sim_response_for_scene(sc, sd)

    # Warm up shared worker before capturing steady-state baseline RSS & FD count
    warm_sc = SCENARIO_NAMES[worker_idx % len(SCENARIO_NAMES)]
    warm_sd = base_seed + (worker_idx % len(SCENARIO_NAMES))
    _ = score_causal_trace(
        {"scenario_name": warm_sc, "seed": warm_sd},
        valid_cache[(warm_sc, warm_sd)],
        position_unit="cm",
        reward_style="world_and_outcome",
        think_mode="slow",
    )
    w_backend = _get_shared_worker()
    child_pid_0 = w_backend._proc.pid if getattr(w_backend, "_proc", None) is not None else None
    rss_start_mb = _proc_rss_mb() + (_proc_rss_mb(child_pid_0) if child_pid_0 else 0.0)
    fds_start = _open_fd_count()

    try:
        for i in range(n_calls):
            sc_i = (worker_idx + i) % len(SCENARIO_NAMES)
            sc = SCENARIO_NAMES[sc_i]
            seed = base_seed + sc_i
            spec = TaskSpec(
                task_id=f"stress_{worker_idx}_{i}",
                instruction=f"Stress check {sc}",
                env_name="bimanual_code",
                seed=seed,
                init_kwargs={"scenario_name": sc, "seed": seed, "render_init": False, "render_steps": False},
            )

            # Mid-run forced worker SIGKILL self-healing test!
            did_kill = False
            if n_calls >= 4 and i == (n_calls // 2):
                cur_w = _get_shared_worker()
                proc = getattr(cur_w, "_proc", None)
                if proc is not None and proc.poll() is None:
                    os.kill(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=2.0)
                    did_kill = True

            mode = 0 if did_kill else (i % 5)
            if mode == 0:
                raw_resp = valid_cache[(sc, seed)]
            elif mode == 1:
                raw_resp = render_causal_response(
                    "Over-open gripper beyond 44 mm.",
                    {"progress": "oob_pos", "steps": [{"left": ["grip +35.00"], "right": ["wait"]}]},
                )
            elif mode == 2:
                raw_resp = render_causal_response(
                    "Over-close gripper below 0 mm.",
                    {"progress": "oob_neg", "steps": [{"left": ["grip -40.00"], "right": ["wait"]}]},
                )
            elif mode == 3:
                raw_resp = render_causal_response(
                    "Extreme unreachable workspace jump.",
                    {"progress": "ik_guard", "steps": [{"left": ["move x +28.00", "move y -28.00"], "right": ["wait"]}]},
                )
            else:
                raw_resp = '<think>Truncated malformed <sim>{"skill": {"kind": "grasp"</think>{"progress":'

            t0 = time.perf_counter()
            try:
                scored = score_causal_trace(
                    spec,
                    raw_resp,
                    position_unit="cm",
                    reward_style="world_and_outcome" if mode == 0 else "outcome_only",
                    think_mode="slow" if mode == 0 else "slow_free",
                )
                rew = float(scored["reward"])
                if mode == 0:
                    if not bool(scored["task_success"]) or rew < 0.90:
                        errors.append(f"valid <sim> call {i} under-scored: {scored}")
                    elif did_kill:
                        kill_recoveries += 1
                elif mode in {1, 2}:
                    if abs(rew - (-0.20)) > 1e-6 or scored["tier"] != "carriage_out_of_bounds":
                        errors.append(f"missed ±carriage OOB on call {i} (mode={mode}): {scored}")
                elif mode == 3:
                    if abs(rew - (-0.20)) > 1e-6 or scored["tier"] != "controller_execution_error":
                        errors.append(f"missed IK unreachable penalty on call {i}: {scored}")
                else:
                    if not (-0.50 <= rew <= -0.25) or scored["tier"] != "format_error":
                        errors.append(f"malformed response bad tier on call {i}: {scored}")
            except Exception as exc:  # pragma: no cover
                errors.append(f"exception on call {i} (did_kill={did_kill}): {exc!r}")
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        cur_w_end = _get_shared_worker()
        child_pid_end = cur_w_end._proc.pid if getattr(cur_w_end, "_proc", None) is not None else None
        rss_end_mb = _proc_rss_mb() + (_proc_rss_mb(child_pid_end) if child_pid_end else 0.0)
        fds_before_close = _open_fd_count()
    finally:
        _close_shared_worker()

    fds_after_close = _open_fd_count()
    return {
        "latencies_ms": latencies_ms,
        "errors": errors,
        "kill_recoveries": kill_recoveries,
        "rss_start_mb": round(rss_start_mb, 2),
        "rss_end_mb": round(rss_end_mb, 2),
        "rss_delta_mb": round(rss_end_mb - rss_start_mb, 2),
        "fd_delta_active": fds_before_close - fds_start,
        "fd_delta_after_close": fds_after_close - fds_start,
    }


def _audit_four_camera_visuals(seed: int = 100) -> dict[str, Any]:
    """Render 4-camera 640x360 RGB + geom-ID segmentation across all 4 scenarios (`t=0` and settled perturbation)."""
    per_scene: dict[str, Any] = {}
    all_ok = True
    for sc in SCENARIO_NAMES:
        inst = build_scenario_instance(sc, seed=seed)
        eng = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba, render_width=640, render_height=360)
        try:
            obj_geom_ids: set[int] = set()
            table_geom_ids: set[int] = set()
            for gid in range(eng.model.ngeom):
                gname = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                bname = mujoco.mj_id2name(eng.model, mujoco.mjtObj.mjOBJ_BODY, int(eng.model.geom_bodyid[gid])) or ""
                if bname.startswith("obj_"):
                    obj_geom_ids.add(gid)
                elif gname.startswith("table_"):
                    table_geom_ids.add(gid)

            renderer = mujoco.Renderer(eng.model, height=360, width=640)
            try:
                cams_t0: dict[str, Any] = {}
                for cam in CAMERA_ORDER:
                    renderer.disable_segmentation_rendering()
                    renderer.update_scene(eng.data, camera=cam)
                    rgb = renderer.render()
                    assert rgb.shape == (360, 640, 3)
                    pct_white = float(np.mean(np.all(rgb >= 253, axis=-1)) * 100.0)
                    pct_black = float(np.mean(np.all(rgb <= 2, axis=-1)) * 100.0)

                    renderer.enable_segmentation_rendering()
                    renderer.update_scene(eng.data, camera=cam)
                    seg = renderer.render()
                    geom_map = seg[:, :, 0]
                    obj_px = int(np.isin(geom_map, list(obj_geom_ids)).sum())
                    tbl_px = int(np.isin(geom_map, list(table_geom_ids)).sum())
                    cams_t0[cam] = {
                        "mean_luma": round(float(rgb.mean()), 2),
                        "pct_white_clip": round(pct_white, 4),
                        "pct_black_void": round(pct_black, 4),
                        "object_pixels": obj_px,
                        "table_pixels": tbl_px,
                    }
                    if pct_white >= 0.5 or pct_black >= 2.0 or obj_px < 100 or tbl_px < 1000:
                        all_ok = False

                # Check perturbation settling (no mid-air levitation!)
                for idx, sk in enumerate(inst.nominal_skills):
                    eng.execute_skill(sk)
                    if idx == inst.perturbation_step_idx:
                        eng.inject_object_perturbation_cm(inst.perturbation_obj, inst.perturbation_delta_cm)
                        break
                p_pos_m, _ = eng._body_pos_rot(f"obj_{inst.perturbation_obj}")
                p_spec = eng.object_specs[inst.perturbation_obj]
                expected_rest_z_cm = (eng.table_z_m + p_spec.size_m[2]) * 100.0
                settled_z_cm = round(float(p_pos_m[2] * 100.0), 2)
                settled_on_table = abs(settled_z_cm - expected_rest_z_cm) <= 0.6
                if not settled_on_table:
                    all_ok = False
                per_scene[sc] = {
                    "cameras_t0": cams_t0,
                    "wrist_object_pixels_sum": cams_t0["cam_left_wrist"]["object_pixels"] + cams_t0["cam_right_wrist"]["object_pixels"],
                    "perturbed_object": inst.perturbation_obj,
                    "perturbed_settled_z_cm": settled_z_cm,
                    "expected_table_rest_z_cm": round(expected_rest_z_cm, 2),
                    "settled_on_table": settled_on_table,
                }
            finally:
                renderer.close()
        finally:
            eng.close()
    return {"passed": all_ok, "scenes": per_scene}


def run_alignment_audit(
    *,
    fineart_path: Path | None,
    num_trajectories: int = 120,
    max_shards: int = 24,
    table_z_m: float = -0.060,
    procedural_seeds: int = 5,
    check_visuals: bool = True,
    rpc_workers: int = 8,
    rpc_calls: int = 64,
    max_median_pos_mm: float = 0.50,
    max_p95_pos_mm: float = 1.50,
    max_median_rot_deg: float = 0.30,
    max_p95_rot_deg: float = 1.00,
    max_p95_grip_mm: float = 0.10,
) -> dict[str, Any]:
    """Run full kinematic, protocol, visual, multi-seed nominal/replan/counterfactual, and RPC stress verification."""
    canonical_prompt = discover_fineart_robot_prompt(fallback_canonical=True)
    proto = FineARTEeDeltaProtocol(position_unit="cm", robot_prompt=canonical_prompt)
    canonical_fast_sys = proto.render_system(think_mode=ThinkMode.FAST)

    # 1. Multi-seed procedural 4-scenario + nominal/perturbation pure ee_delta + 12-counterfactual + cm formatting audit
    procedural_step_moves_mm: list[float] = []
    procedural_ticks_per_waypoint: list[float] = []
    procedural_measured_mm_per_tick: list[float] = []
    procedural_measured_speed_m_s: list[float] = []
    procedural_grip_deltas_mm: list[float] = []
    wrist_rot_drifts_deg: list[float] = []
    bad_synth_cmds: list[str] = []
    nominal_ee_passed = 0
    nominal_ee_total = 0
    replan_ee_passed = 0
    replan_ee_total = 0
    cf_branch_all_seeds_ok: dict[tuple[str, str], bool] = {}
    cf_seed_trials_passed = 0
    cf_seed_trials_total = 0

    for sc in SCENARIO_NAMES:
        for s_off in range(max(1, procedural_seeds)):
            seed_val = 100 + s_off
            inst = build_scenario_instance(sc, seed=seed_val)
            eng_sc = HeadlessTrossenEngine(list(inst.objects), table_rgba=inst.table_rgba)
            try:
                assert (eng_sc.render_width, eng_sc.render_height) == (640, 360)
                assert CAMERA_ORDER == tuple(k for k, _ in CAMERAS)
                obs_check = eng_sc.observation(render=False)
                assert obs_check.control is None, "HeadlessTrossenEngine.observation() must omit fictional CONTROL"
                snap0 = eng_sc.snapshot()
                arms0 = eng_sc.arm_states()

                # (a) Nominal skill rollout + mid-episode perturbation pure ee_delta replan check
                for idx_sk, sk in enumerate(inst.nominal_skills):
                    eng_sc.execute_skill(sk)
                    if idx_sk == inst.perturbation_step_idx:
                        snap_mid = eng_sc.snapshot()
                        eng_sc.inject_object_perturbation_cm(inst.perturbation_obj, inst.perturbation_delta_cm)
                        p_state = eng_sc.build_world_state().to_dict()
                        p_arms = eng_sc.arm_states()
                        rec_skills = build_recovery_skills_from_world_state(inst, p_state)
                        rec_payload = compile_skill_chain_to_ee_delta_payload(rec_skills, p_arms, position_unit="cm")
                        rec_batch = proto.parse_response(json.dumps(rec_payload), think_mode=ThinkMode.FAST)
                        _, rec_err = eng_sc.execute_ee_delta_batch(rec_batch)
                        rec_ok, _, _ = evaluate_scenario_goal(eng_sc, inst)
                        replan_ee_total += 1
                        if rec_err is None and rec_ok:
                            replan_ee_passed += 1
                        eng_sc.restore(snap_mid)

                ok_sk, prog_sk, _ = evaluate_scenario_goal(eng_sc, inst)
                if not ok_sk:
                    raise AssertionError(f"Procedural skill rollout failed on {sc} seed={seed_val} (prog={prog_sk})")

                # (b) Nominal pure ee_delta rollout from t=0
                eng_sc.restore(snap0)
                payload = compile_skill_chain_to_ee_delta_payload(inst.nominal_skills, arms0, position_unit="cm")
                for step_obj in payload["steps"]:
                    for side in ("left", "right"):
                        cmds = list(step_obj[side])
                        bad_synth_cmds.extend(_check_command_syntax_cm(cmds))
                batch = proto.parse_response(json.dumps(payload), think_mode=ThinkMode.FAST)
                wp_moves_mm: list[list[float]] = []
                for st in batch.steps:
                    st_m: list[float] = []
                    for side in ("left", "right"):
                        dx = sum(c.value for c in st.get(side, ()) if c.kind == "move" and c.axis == "x")
                        dy = sum(c.value for c in st.get(side, ()) if c.kind == "move" and c.axis == "y")
                        dz = sum(c.value for c in st.get(side, ()) if c.kind == "move" and c.axis == "z")
                        dg = sum(c.value for c in st.get(side, ()) if c.kind == "grip")
                        move_mm = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if move_mm > 0.0:
                            procedural_step_moves_mm.append(move_mm)
                            st_m.append(move_mm)
                        if abs(dg) > 0.0:
                            procedural_grip_deltas_mm.append(abs(dg))
                    wp_moves_mm.append(st_m)
                _, err_ee = eng_sc.execute_ee_delta_batch(batch)
                dt_s = float(eng_sc.model.opt.timestep)
                step_ticks = list(getattr(eng_sc, "_last_batch_step_ticks", []))
                for wp_idx, st_m in enumerate(wp_moves_mm):
                    wp_t = float(step_ticks[wp_idx]) if wp_idx < len(step_ticks) else 140.0
                    procedural_ticks_per_waypoint.append(wp_t)
                    for m_mm in st_m:
                        procedural_measured_mm_per_tick.append(m_mm / wp_t)
                        procedural_measured_speed_m_s.append(m_mm / (wp_t * dt_s * 1000.0))
                ok_ee, prog_ee, _ = evaluate_scenario_goal(eng_sc, inst)
                nominal_ee_total += 1
                if err_ee is None and ok_ee:
                    nominal_ee_passed += 1
                else:
                    raise AssertionError(f"Pure ee_delta rollout failed on {sc} seed={seed_val}: err={err_ee}, prog={prog_ee}")

                arms_end = eng_sc.arm_states()
                for side in ("left", "right"):
                    _, th_drift = _so3_world_error(
                        _quat_xyzw_to_rotmat(arms0[side].quaternion_xyzw),
                        _quat_xyzw_to_rotmat(arms_end[side].quaternion_xyzw),
                    )
                    wrist_rot_drifts_deg.append(math.degrees(th_drift))

                # (c) Counterfactual gate: BOTH skill rollout AND compiled pure ee_delta must fail!
                for cf in inst.counterfactual_branches:
                    key = (sc, cf.branch_id)
                    cf_branch_all_seeds_ok.setdefault(key, True)
                    cf_seed_trials_total += 1

                    eng_sc.restore(snap0)
                    codes = []
                    for sk in cf.skills:
                        r = eng_sc.execute_skill(sk)
                        if r.failure_code:
                            codes.append(r.failure_code)
                    ok_cf_skill, _, _ = evaluate_scenario_goal(eng_sc, inst)

                    eng_sc.restore(snap0)
                    cf_payload = compile_skill_chain_to_ee_delta_payload(cf.skills, arms0, position_unit="cm")
                    cf_batch = proto.parse_response(json.dumps(cf_payload), think_mode=ThinkMode.FAST)
                    eng_sc.execute_ee_delta_batch(cf_batch)
                    ok_cf_ee, _, _ = evaluate_scenario_goal(eng_sc, inst)

                    trial_ok = (not ok_cf_skill) and (cf.expected_failure_code in codes) and (not ok_cf_ee)
                    if trial_ok:
                        cf_seed_trials_passed += 1
                    else:
                        cf_branch_all_seeds_ok[key] = False
                assert eng_sc._renderer is None, "Zero-rendering invariant violated during procedural rollouts"
            finally:
                eng_sc.close()

    cf_total = len(cf_branch_all_seeds_ok)
    cf_passed = sum(1 for ok in cf_branch_all_seeds_ok.values() if ok)

    visual_report: dict[str, Any] = {"skipped": True, "passed": True}
    if check_visuals:
        visual_report = {"skipped": False, **_audit_four_camera_visuals(seed=100)}

    # 2. Real FineART 6-DoF multi-step trajectory replay (0 camera rendering)
    real_replay_report: dict[str, Any] = {"skipped": True}
    proc_step_stats = _stats(procedural_step_moves_mm)
    gates_passed = (
        len(bad_synth_cmds) == 0
        and canonical_prompt is not None
        and cf_passed == cf_total == 12
        and cf_seed_trials_passed == cf_seed_trials_total
        and nominal_ee_passed == nominal_ee_total
        and replan_ee_passed == replan_ee_total
        and proc_step_stats["max"] <= 135.0
        and bool(visual_report["passed"])
    )

    if fineart_path is not None:
        if not fineart_path.expanduser().exists():
            raise FileNotFoundError(f"--fineart-path does not exist: {fineart_path}")
        shard_pairs = _discover_sampled_shards(fineart_path, max_shards=max_shards)
        per_shard = max(1, (num_trajectories + len(shard_pairs) - 1) // len(shard_pairs))

        sampled_records: list[tuple[str, dict[str, Any], dict[str, Any]]] = []
        prompt_cache: dict[Path, FineARTFastDataset] = {}
        for sp, prompt_file in shard_pairs:
            if prompt_file not in prompt_cache:
                robot_prompt = prompt_file.read_text(encoding="utf-8")
                prompt_cache[prompt_file] = FineARTFastDataset(
                    [],
                    robot_prompt,
                    allow_null_progress=True,
                    position_unit="cm",
                )
            renderer = prompt_cache[prompt_file]
            picked_in_shard = 0
            for row_idx, raw_row in enumerate(_iter_jsonl_rows(sp)):
                if row_idx % 7 != 0:
                    continue
                sampled_records.append((sp.parent.name, raw_row, renderer.render(raw_row)))
                picked_in_shard += 1
                if picked_in_shard >= per_shard or len(sampled_records) >= num_trajectories:
                    break
            if len(sampled_records) >= num_trajectories:
                break

        eng = HeadlessTrossenEngine([], table_z_m=table_z_m)
        init_ik_pos_mm: list[float] = []
        init_ik_rot_deg: list[float] = []
        end_pos_mm: list[float] = []
        end_rot_deg: list[float] = []
        end_grip_mm: list[float] = []
        real_step_moves_mm: list[float] = []
        real_grip_deltas_mm: list[float] = []
        real_chunk_lengths: list[float] = []
        real_ee_z_mm: list[float] = []
        real_ee_x_mm: list[float] = []
        traj_latencies_ms: list[float] = []
        bad_real_cmds: list[str] = []
        exec_failures: list[str] = []
        tasks_covered: set[str] = set()
        sys_prompt_exact_matches = 0
        user_no_control_matches = 0
        user_prompt_byte_exact_matches = 0

        try:
            for rec_i, (task_tag, raw_row, rendered) in enumerate(sampled_records):
                tasks_covered.add(task_tag)
                if rendered["messages"][0]["content"] == canonical_fast_sys:
                    sys_prompt_exact_matches += 1
                user_rendered = rendered["messages"][1]["content"]
                if "\nCONTROL\n" not in user_rendered:
                    user_no_control_matches += 1
                assert user_rendered.count("<image>") == 4
                assert " cm, quaternion (x, y, z, w) " in user_rendered and "gripper carriage " in user_rendered

                raw_user = raw_row["messages"][-2]["content"]
                raw_payload = json.loads(raw_user.split("\n", len(CAMERAS))[-1])
                arms_0 = {
                    side: ArmState(
                        position_mm=tuple(float(v) for v in raw_payload["state"][side]["position_mm"]),
                        quaternion_xyzw=tuple(float(v) for v in raw_payload["state"][side]["quaternion_xyzw"]),
                        carriage_mm=float(raw_payload["state"][side]["carriage_mm"]),
                    )
                    for side in ("left", "right")
                }
                ref_task = TaskSpec(
                    task_id=f"fineart_{rec_i}",
                    instruction=str(raw_payload["task"]),
                    env_name="bimanual_code",
                    seed=rec_i,
                )
                ref_obs = Observation(
                    step_index=0,
                    frames=tuple(CameraFrame(camera=c, path=f"{c}.jpg") for c in CAMERA_ORDER),
                    arms=arms_0,
                    control=None,
                )
                if user_rendered == proto.render_user(ref_task, ref_obs, turn=1):
                    user_prompt_byte_exact_matches += 1

                ans_txt = rendered["messages"][2]["content"]
                ans_obj = json.loads(ans_txt)
                for st_obj in ans_obj["steps"]:
                    for side in ("left", "right"):
                        bad_real_cmds.extend(_check_command_syntax_cm(list(st_obj[side])))

                batch = proto.parse_response(ans_txt, think_mode=ThinkMode.FAST)
                real_chunk_lengths.append(float(len(batch.steps)))
                for side in ("left", "right"):
                    real_ee_x_mm.append(float(arms_0[side].position_mm[0]))
                    real_ee_z_mm.append(float(arms_0[side].position_mm[2]))
                gt_arms = dict(arms_0)
                for st in batch.steps:
                    for side in ("left", "right"):
                        cmds = st.get(side, ())
                        gt_arms[side] = compose_arm_step(gt_arms[side], cmds)
                        dx = sum(c.value for c in cmds if c.kind == "move" and c.axis == "x")
                        dy = sum(c.value for c in cmds if c.kind == "move" and c.axis == "y")
                        dz = sum(c.value for c in cmds if c.kind == "move" and c.axis == "z")
                        dg = sum(c.value for c in cmds if c.kind == "grip")
                        m_mm = math.sqrt(dx * dx + dy * dy + dz * dz)
                        if m_mm > 0.0:
                            real_step_moves_mm.append(m_mm)
                        if abs(dg) > 0.0:
                            real_grip_deltas_mm.append(abs(dg))

                t0 = time.perf_counter()
                ik_res = eng.set_arm_states(arms_0, track_orientation=True)
                n_exec, err = eng.execute_ee_delta_batch(batch)
                traj_latencies_ms.append((time.perf_counter() - t0) * 1000.0)

                for side in ("left", "right"):
                    init_ik_pos_mm.append(float(ik_res[side]["pos_err_mm"]))
                    init_ik_rot_deg.append(float(ik_res[side]["rot_err_deg"]))

                if err is not None or n_exec != len(batch.steps):
                    exec_failures.append(f"rec={rec_i} ({task_tag}): err={err}, executed={n_exec}/{len(batch.steps)}")
                    continue

                sim_arms = eng.arm_states()
                for side in ("left", "right"):
                    p_err = float(
                        np.linalg.norm(np.array(sim_arms[side].position_mm) - np.array(gt_arms[side].position_mm))
                    )
                    _, r_rad = _so3_world_error(
                        _quat_xyzw_to_rotmat(sim_arms[side].quaternion_xyzw),
                        _quat_xyzw_to_rotmat(gt_arms[side].quaternion_xyzw),
                    )
                    g_err = abs(
                        sim_arms[side].carriage_mm - round(float(np.clip(gt_arms[side].carriage_mm, 0.0, 44.0)), 2)
                    )
                    end_pos_mm.append(p_err)
                    end_rot_deg.append(math.degrees(r_rad))
                    end_grip_mm.append(g_err)

            assert eng._renderer is None, "Zero-rendering invariant violated during real-data replay"
        finally:
            eng.close()

        pos_s = _stats(end_pos_mm)
        rot_s = _stats(end_rot_deg)
        grip_s = _stats(end_grip_mm)
        real_gates = {
            "non_empty_endpoints": len(end_pos_mm) > 0,
            "zero_exec_failures": len(exec_failures) == 0,
            "zero_bad_cm_commands": len(bad_real_cmds) == 0,
            "system_prompt_byte_parity": sys_prompt_exact_matches == len(sampled_records),
            "user_prompt_no_control_parity": user_no_control_matches == len(sampled_records),
            "user_prompt_byte_parity": user_prompt_byte_exact_matches == len(sampled_records),
            "median_pos_mm_ok": pos_s["median"] <= max_median_pos_mm,
            "p95_pos_mm_ok": pos_s["p95"] <= max_p95_pos_mm,
            "median_rot_deg_ok": rot_s["median"] <= max_median_rot_deg,
            "p95_rot_deg_ok": rot_s["p95"] <= max_p95_rot_deg,
            "p95_grip_mm_ok": grip_s["p95"] <= max_p95_grip_mm,
        }
        gates_passed = gates_passed and all(real_gates.values())
        real_replay_report = {
            "skipped": False,
            "num_trajectories": len(sampled_records),
            "num_arm_endpoints": len(end_pos_mm),
            "num_tasks_sampled": len(tasks_covered),
            "system_prompt_exact_matches": sys_prompt_exact_matches,
            "user_prompt_no_control_matches": user_no_control_matches,
            "user_prompt_byte_exact_matches": user_prompt_byte_exact_matches,
            "init_6dof_ik_pos_err_mm": _stats(init_ik_pos_mm),
            "init_6dof_ik_rot_err_deg": _stats(init_ik_rot_deg),
            "endpoint_pos_err_mm": pos_s,
            "servo_vs_commanded_se3_endpoint_pos_err_mm": pos_s,
            "endpoint_rot_err_deg": rot_s,
            "endpoint_grip_err_mm": grip_s,
            "rollout_latency_ms": _stats(traj_latencies_ms),
            "real_single_step_move_l2_mm": _stats(real_step_moves_mm),
            "real_30hz_speed_m_per_s": _stats([m * 30.0 / 1000.0 for m in real_step_moves_mm]),
            "real_single_step_grip_delta_mm": _stats(real_grip_deltas_mm),
            "real_chunk_step_count": _stats(real_chunk_lengths),
            "real_ee_x_mm": _stats(real_ee_x_mm),
            "real_ee_z_mm": _stats(real_ee_z_mm),
            "exec_failures": exec_failures,
            "gates": real_gates,
        }

    # 3. Concurrent multi-process `score_causal_trace` RPC worker stress test
    rpc_report: dict[str, Any] = {"skipped": True}
    if rpc_calls > 0 and rpc_workers > 0:
        base_calls = rpc_calls // rpc_workers
        rem_calls = rpc_calls % rpc_workers
        worker_quotas = [base_calls + (1 if w < rem_calls else 0) for w in range(rpc_workers)]
        worker_quotas = [q for q in worker_quotas if q > 0]
        all_rpc_lat: list[float] = []
        all_rpc_err: list[str] = []
        rss_deltas_mb: list[float] = []
        fd_deltas_after_close: list[int] = []
        kill_recoveries_total = 0
        t_rpc0 = time.perf_counter()
        mp_ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=len(worker_quotas), mp_context=mp_ctx) as pool:
            futs = [pool.submit(_rpc_stress_worker_batch, w, q) for w, q in enumerate(worker_quotas)]
            for fut in concurrent.futures.as_completed(futs):
                res = fut.result()
                all_rpc_lat.extend(res["latencies_ms"])
                all_rpc_err.extend(res["errors"])
                rss_deltas_mb.append(float(res["rss_delta_mb"]))
                fd_deltas_after_close.append(int(res["fd_delta_after_close"]))
                kill_recoveries_total += int(res["kill_recoveries"])
        wall_s = time.perf_counter() - t_rpc0
        max_rss_growth_mb = max(rss_deltas_mb) if rss_deltas_mb else 0.0
        max_fd_leak = max(fd_deltas_after_close) if fd_deltas_after_close else 0
        expected_kills = sum(1 for q in worker_quotas if q >= 4)
        rpc_ok = (
            len(all_rpc_err) == 0
            and max_rss_growth_mb < 64.0
            and max_fd_leak <= 2
            and kill_recoveries_total == expected_kills
        )
        gates_passed = gates_passed and rpc_ok
        rpc_report = {
            "skipped": False,
            "workers": len(worker_quotas),
            "total_calls": len(all_rpc_lat),
            "wall_seconds": round(wall_s, 3),
            "throughput_calls_per_sec": round(len(all_rpc_lat) / max(1e-6, wall_s), 2),
            "call_latency_ms": _stats(all_rpc_lat),
            "sigkill_recoveries": kill_recoveries_total,
            "expected_sigkill_recoveries": expected_kills,
            "worker_rss_delta_mb": _stats(rss_deltas_mb),
            "max_fd_delta_after_close": max_fd_leak,
            "errors": all_rpc_err,
            "passed": rpc_ok,
        }

    return {
        "passed": gates_passed,
        "protocol_and_procedural": {
            "camera_order": list(CAMERA_ORDER),
            "default_render_resolution": [640, 360],
            "position_unit": "cm",
            "canonical_system_prompt_chars": len(canonical_fast_sys),
            "bad_synthesized_cm_commands": bad_synth_cmds,
            "nominal_ee_delta_passed": nominal_ee_passed,
            "nominal_ee_delta_total": nominal_ee_total,
            "perturbation_replan_ee_delta_passed": replan_ee_passed,
            "perturbation_replan_ee_delta_total": replan_ee_total,
            "counterfactuals_passed": cf_passed,
            "counterfactuals_total": cf_total,
            "counterfactual_seed_trials_passed": cf_seed_trials_passed,
            "counterfactual_seed_trials_total": cf_seed_trials_total,
            "procedural_single_step_move_l2_mm": proc_step_stats,
            "procedural_measured_ticks_per_waypoint": _stats(procedural_ticks_per_waypoint),
            "procedural_physics_dt_s": 0.002,
            "procedural_per_physics_tick_move_mm": _stats(procedural_measured_mm_per_tick),
            "procedural_waypoint_avg_speed_m_per_s": _stats(procedural_measured_speed_m_s),
            "procedural_single_step_grip_delta_mm": _stats(procedural_grip_deltas_mm),
            "procedural_wrist_rot_drift_deg": _stats(wrist_rot_drifts_deg),
        },
        "four_camera_visual_audit": visual_report,
        "real_fineart_6dof_replay": real_replay_report,
        "rpc_concurrency_stress": rpc_report,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fineart-path",
        type=Path,
        default=None,
        help="Path to FineART groups dir, index.json, or .jsonl shard for real-trajectory 6-DoF replay",
    )
    ap.add_argument("--num-trajectories", type=int, default=120)
    ap.add_argument("--max-shards", type=int, default=24)
    ap.add_argument("--table-z-m", type=float, default=-0.060)
    ap.add_argument("--procedural-seeds", type=int, default=5)
    ap.add_argument("--no-visual-audit", action="store_true")
    ap.add_argument("--rpc-workers", type=int, default=8)
    ap.add_argument("--rpc-calls", type=int, default=64)
    ap.add_argument("--out-json", type=Path, default=None, help="Optional output path for alignment_report.json")
    args = ap.parse_args(argv)

    report = run_alignment_audit(
        fineart_path=args.fineart_path,
        num_trajectories=args.num_trajectories,
        max_shards=args.max_shards,
        table_z_m=args.table_z_m,
        procedural_seeds=args.procedural_seeds,
        check_visuals=not args.no_visual_audit,
        rpc_workers=args.rpc_workers,
        rpc_calls=args.rpc_calls,
    )
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
