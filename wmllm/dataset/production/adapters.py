"""Read source evidence and execute simulations; never invent missing labels."""

from __future__ import annotations

import copy
import io
import math
from pathlib import Path

from .contract import DataError, ROOT, digest, encode, file_digest, inside, loads, read_rows, record, validate
from .store import atomic_json


def _jsonl(path, rows):
    with Path(path).open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(encode(row) + "\n")


def _image(root, data):
    from PIL import Image

    with Image.open(io.BytesIO(data)) as image:
        image.load()
        if image.format not in ("JPEG", "PNG") or getattr(image, "n_frames", 1) != 1 or image.mode != "RGB" or image.width < 16 or image.height < 16:
            raise DataError("invalid_rgb_image")
        suffix = ".png" if image.format == "PNG" else ".jpg"
    import hashlib

    name = "images/" + hashlib.sha256(data).hexdigest() + suffix
    path = root / name
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        path.write_bytes(data)
    return name


def decode_frame(path, timestamp, tolerance, root, *, expected_size=None):
    """Nearest decoded presentation timestamp, not an estimated frame number."""
    import av

    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        if stream.time_base is None:
            raise DataError("video_missing_timebase")
        container.seek(max(0, int((timestamp - 1) / stream.time_base)), stream=stream, backward=True)
        best, distance = None, math.inf
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            error = abs(frame.time - timestamp)
            if error < distance:
                best, distance = frame, error
            if frame.time > timestamp + tolerance:
                break
        if best is None or distance > tolerance:
            raise DataError(f"video_pts_mismatch:{timestamp}:{distance}")
        image = best.to_image().convert("RGB")
        if expected_size and list(image.size) != expected_size:
            raise DataError("video_resolution_mismatch")
        data = io.BytesIO()
        image.save(data, format="JPEG", quality=95)
        return _image(root, data.getvalue()), float(best.time), distance


def encode_motion(arms_sequence, *, max_steps=4, position_mm=2.0, rotation_deg=1.5, carriage_mm=0.5):
    """Adapt knots to SE(3) and carriage errors; verify the actual rounded codec."""
    import numpy as np
    from scipy.spatial.transform import Rotation, Slerp
    from wmllm.api.protocol import FineARTEeDeltaProtocol, compose_arm_step

    if len(arms_sequence) < 2 or type(max_steps) is not int or not 1 <= max_steps <= 4:
        raise DataError("invalid_motion_window")
    names = tuple(arms_sequence[0])
    for state in arms_sequence:
        if tuple(state) != names:
            raise DataError("changing_effector_set")
        for arm in state.values():
            values = [*arm.position_mm, *arm.quaternion_xyzw, arm.carriage_mm]
            if any(v is None or not math.isfinite(v) for v in values) or not 0 <= arm.carriage_mm <= 44:
                raise DataError("invalid_fineart_pose_or_carriage")
    tolerances = np.array([position_mm, rotation_deg, carriage_mm])
    if not np.isfinite(tolerances).all() or min(tolerances) <= 0:
        raise DataError("invalid_encoding_tolerances")
    knots = [0, len(arms_sequence) - 1]

    def interpolation_error(a, b, left, right):
        errors = []
        for i in range(a + 1, b):
            t = (i - a) / (b - a)
            for side in names:
                l, r, truth = left[side], right[side], arms_sequence[i][side]
                pos = (1 - t) * np.array(l.position_mm) + t * np.array(r.position_mm)
                rot = Slerp([0, 1], Rotation.from_quat([l.quaternion_xyzw, r.quaternion_xyzw]))([t])[0]
                values = [np.linalg.norm(pos - truth.position_mm),
                          (rot.inv() * Rotation.from_quat(truth.quaternion_xyzw)).magnitude() * 180 / np.pi,
                          abs((1 - t) * l.carriage_mm + t * r.carriage_mm - truth.carriage_mm)]
                errors.append((float(max(np.array(values) / tolerances)), i))
        return max(errors, default=(0, a))

    while True:
        worst = max((interpolation_error(a, b, arms_sequence[a], arms_sequence[b]) for a, b in zip(knots, knots[1:])), default=(0, 0))
        if worst[0] <= 1:
            break
        if len(knots) - 1 >= max_steps:
            raise DataError("motion_compression_exceeds_tolerance")
        knots.append(worst[1])
        knots.sort()
    decoded = copy.deepcopy(arms_sequence[0])
    steps, errors, intervals = [], [], []
    proto = FineARTEeDeltaProtocol(position_unit="cm")
    for a, b in zip(knots, knots[1:]):
        before = decoded.copy()
        step = {}
        for side in names:
            current, target = decoded[side], arms_sequence[b][side]
            rot = Rotation.from_quat(target.quaternion_xyzw) * Rotation.from_quat(current.quaternion_xyzw).inv()
            # At an Euler singularity the equivalent representation is checked by roundtrip below.
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("error")
                try:
                    angles = rot.as_euler("xyz", degrees=True)
                except UserWarning as exc:
                    raise DataError("rotation_singularity") from exc
            commands = []
            for axis, v in zip(("roll", "pitch", "yaw"), angles):
                v = round(float(v), 1)
                if v:
                    commands.append(f"rotate {axis} {v:+.1f}")
            for axis, v in zip("xyz", (np.array(target.position_mm) - current.position_mm) / 10):
                v = round(float(v), 2)
                if v:
                    commands.append(f"move {axis} {v:+.2f}")
            grip = round(target.carriage_mm - current.carriage_mm, 2)
            if grip:
                commands.append(f"grip {grip:+.2f}")
            step[side] = commands or ["wait"]
        batch = proto.parse_response(encode({"progress": None, "steps": [step]}))
        for side in names:
            decoded[side] = compose_arm_step(decoded[side], batch.steps[0][side])
            truth = arms_sequence[b][side]
            error = [float(np.linalg.norm(np.array(decoded[side].position_mm) - truth.position_mm)),
                     float((Rotation.from_quat(decoded[side].quaternion_xyzw).inv() * Rotation.from_quat(truth.quaternion_xyzw)).magnitude() * 180 / np.pi),
                     abs(decoded[side].carriage_mm - truth.carriage_mm)]
            errors.append(error)
            if max(np.array(error) / tolerances) > 1:
                raise DataError("rounded_codec_endpoint_error")
        if interpolation_error(a, b, before, decoded)[0] > 1:
            raise DataError("rounded_codec_path_error")
        steps.append(step)
        intervals.append(b - a)
    return {"progress": None, "steps": steps}, intervals, {"max_endpoint_error_mm_deg_mm": np.max(errors, axis=0).tolist(),
                                                         "path_tolerances_mm_deg_mm": tolerances.tolist(), "knots": knots}


def robot_window(spec, root):
    import numpy as np
    import pyarrow.parquet as pq
    from tools.sim.sample_real2sim import read_window, decode
    from wmllm.env.kinematics import make_model, bind
    from wmllm.env import create_env
    from wmllm.api.types import ActionChunk, ActionSpace

    cfg = loads((ROOT / "configs/real2sim/profiles.json").read_text())
    source = copy.deepcopy(cfg["sources"][spec["profile_source"]])
    state_source = copy.deepcopy(source)
    robot = cfg["robots"][source["robot"]]
    path, window = Path(spec["root"]), spec["window"]
    info = loads((path / "meta/info.json").read_text())
    episode, frame, count = window["episode_id"], window["frame"], spec["window_frames"] + 1
    meta = pq.read_table(path / "meta/episodes", filters=[("episode_index", "=", episode)]).to_pylist()
    if len(meta) != 1:
        raise DataError("missing_or_duplicate_episode")
    meta = meta[0]
    fps = info["fps"]
    if type(fps) not in (int, float) or not math.isfinite(fps) or fps <= 0:
        raise DataError("invalid_fps")
    views = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    if not views:
        raise DataError("no_video_observations")
    for view in views:
        prefix = "videos/" + view + "/"
        seconds = meta[prefix + "to_timestamp"] - meta[prefix + "from_timestamp"]
        if not math.isclose(seconds, meta["length"] / fps, abs_tol=1 / fps + 1e-4):
            raise DataError("state_video_clock_ratio_mismatch")
    if spec["profile_source"] == "fineart":
        source["fields"].append(["action", 14])
    try:
        rows = read_window(path, source, episode, frame, count, info=info)
    except (ValueError, KeyError, FileNotFoundError) as exc:
        raise DataError("unreadable_source_window:" + str(exc)) from exc
    if not np.allclose([r["timestamp"] for r in rows], np.arange(frame, frame + count) / fps, atol=1e-4, rtol=0):
        raise DataError("state_time_grid_mismatch")
    states = [decode(row, state_source, robot) for row in rows]
    worker = create_env("kinematic_replay")
    model = make_model(source["robot"], robot, fps)
    task = bind(model, {"id": "source_window", "profile_id": source["robot"], "arms": states[0]})
    space = ActionSpace.JOINT_POS if "urdf" in robot else ActionSpace.EE_POSE
    try:
        arms = [worker.reset(task).arms]
        for state in states[1:]:
            arms.append(worker.step(ActionChunk.from_arm_targets([state], space=space)).observation.arms)
    finally:
        worker.close()
    fineart = spec["profile_source"] == "fineart"
    if fineart:
        q = np.array([r["observation.state"] for r in rows])
        actions = np.array([r["action"] for r in rows[:-1]])
        if not np.isfinite(q).all() or not np.allclose(actions, q[1:], atol=1e-6, rtol=0):
            raise DataError("fineart_action_semantics_changed")
        requested_count = count
        while True:
            try:
                payload, ticks, errors = encode_motion(arms[:count], **spec.get("encoding", {}))
                break
            except DataError as exc:
                if str(exc) not in ("motion_compression_exceeds_tolerance", "rounded_codec_path_error") or count <= 5:
                    raise
                count = max(5, (count + 1) // 2)
        rows, arms = rows[:count], arms[:count]
        errors.update(requested_source_frames=requested_count, actual_source_frames=count)
        action = {"protocol_id": "ee_delta_mm_deg_v3", "representation": "eef_primitives", "source_semantics": "next_state_target",
                  "command_frame_id": "fineart_trossen_world", "duration_s": (count - 1) / fps,
                  "step_ticks": ticks, "payload": payload, "source_action_ref": None}
    else:
        payload, ticks, errors, action = None, [], {}, None
    media = {}
    for phase, row in (("before", rows[0]), ("after", rows[-1])):
        media[phase] = []
        for view in views:
            prefix = "videos/" + view + "/"
            rel = info["video_path"].format(video_key=view, chunk_index=meta[prefix + "chunk_index"], file_index=meta[prefix + "file_index"])
            origin = meta[prefix + "from_timestamp"]
            requested = origin + row["timestamp"]
            feature = info["features"][view]
            shape = feature.get("shape")
            size = [shape[1], shape[0]] if shape and all(type(n) is int for n in shape[:2]) else None
            image, pts, residual = decode_frame(inside(path, rel), requested, .51 / fps + 1e-4, root, expected_size=size)
            media[phase].append({"view_id": view.removeprefix("observation.images.").removeprefix("observation.image."),
                                 "asset_ref": image, "domain": "real", "frame_index": row["frame_index"],
                                 "time_s": float(row["timestamp"]), "video_pts_s": pts})
    provenance = {"dataset_id": spec["dataset_id"], "revision": spec["source_fingerprint"], "format": "lerobot_v3",
                  "source_unit_type": "episode", "source_unit_id": str(episode), "source_split": encode(info.get("splits", {})),
                  "raw_refs": [str(path / "meta/info.json")], "parent_unit_ids": []}
    profile = {"robot_profile_id": source["robot"], "state_frame_id": "fineart_trossen_world" if fineart else source["robot"] + ":source_frame",
               "eef_reference": "ee_gripper_link" if fineart else "profile:" + source["robot"],
               "source_state_representation": source["layout"], "gripper_semantics": robot["gripper"]}
    kind = "fast_continuation" if fineart else "compare"
    row = record("real:" + digest([spec["dataset_id"], episode, frame, count, spec["source_fingerprint"]]),
                 source=provenance, kind=kind, domain="real", task=meta["tasks"][0], robot=profile,
                 before=media["before"], after=media["after"], action=action)
    row["observations"]["proprio"] = {k: v.to_dict() for k, v in arms[0].items()}
    row["split"].update(name=spec["split"], aliases=[spec["dataset_id"] + ":episode:" + str(episode)])
    row["coverage"]["gates"]["clock_sync"] = "pass"
    row["eligibility"]["reason_codes"] = ["UNREVIEWED_OBJECT_INVENTORY", "NO_VERIFIED_CONTACT_RECONSTRUCTION"]
    row["extensions"] = {"encoding": errors, "source_fps": fps, "entity_inventory_status": "unknown", "target_state": {k: v.to_dict() for k, v in arms[-1].items()},
                         "forward_input_policy": "before_only", "physical_equivalence": "unverified"}
    evidence = {"source_rows": rows, "states": [{k: v.to_dict() for k, v in a.items()} for a in arms],
                "encoding": errors, "source_fingerprint": spec["source_fingerprint"]}
    (root / "evidence").mkdir(exist_ok=True)
    evidence_name = "evidence/" + digest(row["record_id"]) + ".json"
    atomic_json(root / evidence_name, evidence)
    row["labels"]["result_ref"] = evidence_name
    validate(row, assets=root)
    _jsonl(root / "records.jsonl", [row])
    return {"records": 1, "domain": "real", "counterfactual_blocked": 1, "source_episode": episode}


def simulated(spec, root):
    """Use fresh executions. Labels refer to the EE replay, never its skill proxy."""
    from wmllm.dataset.cot.simulate import synthesize_dataset
    from wmllm.api.forks import ForkSegment, TROSSEN_PROFILE
    from wmllm.dataset.cot.forks import write_fork_segments

    native = root / "native"
    summary = synthesize_dataset(native, episodes_per_scenario=1, scenarios=(spec["scenario"],), seed_offset=spec["seed"],
                                 cot_style="both", render_outcomes=True, label_profile="physical_facts_v1", workers=1,
                                 continuation={"recovery_budget": 2, "capture_evidence": True} if spec["scenario"] == "dual_bin_sort" else None)
    rows = list(read_rows(native / "world_state_records.jsonl"))
    if not rows or not summary["physical_replay_gate_passed"]:
        raise DataError("simulation_replay_failed")
    profile = {"robot_profile_id": "fineart_trossen_v1", "state_frame_id": "fineart_trossen_world", "eef_reference": "ee_gripper_link",
               "source_state_representation": "ArmState", "gripper_semantics": "single_carriage_mm_delta"}
    normalized = []
    nominal = next(r for r in rows if r["branch_type"] == "nominal")
    pairs, branch_links = [], {}
    for failed in (r for r in rows if r["branch_type"] == "counterfactual"):
        comparison = failed["scene_id"] + ":ee:" + failed["branch_id"]
        common = dict(fork_group_id=failed["fork_group_id"], comparison_id=comparison,
                      parent_episode_id=failed["scene_id"], stage_id="candidate_execution",
                      execution_source="ee_delta", verification_level="physical", state_hash_profile=TROSSEN_PROFILE)
        for item, role in ((nominal, "nominal"), (failed, "failure")):
            execution = item["ee_delta_execution"]
            branch = comparison + ":" + role
            pairs.append(ForkSegment(**common, branch_id=branch, branch_role=role,
                                     start_state_hash=execution["start_state_hash"], end_state_hash=execution["end_state_hash"],
                                     continuation_success=bool(execution["task_success"]) if role == "nominal" else None))
            branch_links.setdefault(item["branch_id"], (comparison, branch))
    write_fork_segments(root / "prediction_forks.jsonl", pairs)
    for source in rows:
        execution = source.get("ee_delta_execution") or {}
        actual = execution.get("after_state")
        candidate = execution.get("requested_action")
        if not actual or not candidate or not execution.get("images_after"):
            raise DataError("missing_executed_ee_evidence")
        media = {}
        for phase, paths in (("before", source["images_before"]), ("after", execution["images_after"])):
            media[phase] = []
            for path in paths:
                file = inside(native, path)
                name = _image(root, file.read_bytes())
                camera = file.stem.split("_cam_", 1)[-1]
                media[phase].append({"view_id": "cam_" + camera, "asset_ref": name, "domain": "sim",
                                     "frame_index": None, "time_s": None, "video_pts_s": None})
        entities = []
        for item in source["before_state"]["objects"]:
            entities.append({"entity_id": item["name"], "name": item["name"],
                             "role": "target_container" if any(w in item["name"] for w in ("socket", "bin")) else "manipulated",
                             "sim_entity_ids": [item["name"]], "mapping_status": "verified", "appearance": "pass", "geometry": "pass", "pose": "pass"})
        entities.append({"entity_id": "table", "name": "simulator support table", "role": "support", "sim_entity_ids": ["table"],
                         "mapping_status": "verified", "appearance": "pass", "geometry": "pass", "pose": "pass"})
        provenance = {"dataset_id": "wmllm/bimanual_code", "revision": spec["code_revision"], "format": "executed_mujoco",
                      "source_unit_type": "episode", "source_unit_id": source["scene_id"], "source_split": None,
                      "raw_refs": ["native/world_state_records.jsonl"], "parent_unit_ids": []}
        action = {"protocol_id": "ee_delta_mm_deg_v3", "representation": "eef_primitives", "source_semantics": "recorded_command",
                  "command_frame_id": "fineart_trossen_world", "duration_s": None, "step_ticks": [], "payload": candidate, "source_action_ref": None}
        row = record("sim:" + digest([source["sample_id"], spec["code_revision"]]), source=provenance,
                     kind="counterfactual_predict", domain="sim", task=source["task"], robot=profile,
                     before=media["before"], after=media["after"], action=action, entities=entities,
                     required=[e["entity_id"] for e in entities], gates=dict.fromkeys(("identity_mapping", "context_coverage", "nominal_replay", "clock_sync", "physical_model"), "pass"),
                     simulation={"scene_ref": spec["scenario"], "scene_revision": spec["code_revision"], "engine_ref": "bimanual_code",
                                 "physics_profile": "assisted_simulation", "snapshot_available": True, "real_alignment": "not_claimed"})
        row["observations"]["proprio"] = source["arms_before"]
        row["fork"] = {"contract_version": "fork_v1", "fork_group_id": source["fork_group_id"],
                       "comparison_id": branch_links[source["branch_id"]][0],
                       "branch_id": branch_links[source["branch_id"]][1], "segments_ref": "prediction_forks.jsonl"}
        geometry = [source["scenario_name"], sorted((x["name"], *x["pos_cm"]) for x in source["before_state"]["objects"])]
        row["split"].update(name=spec["split"], aliases=["sim-layout:" + digest(geometry), "wmllm:scene:" + source["scene_id"]])
        row["extensions"] = {"measured_after_state": actual, "task_success": execution["task_success"], "execution_error": execution.get("error"),
                             "executed_steps": execution.get("executed_steps"), "horizon": "until_candidate_completion_or_execution_error",
                             "legacy_skill_label": source.get("transition"), "forward_input_policy": "before_and_candidate_only",
                             "branch_type": source["branch_type"], "layout_geometry": geometry}
        (root / "evidence").mkdir(exist_ok=True)
        evidence_name = "evidence/" + digest(row["record_id"]) + ".json"
        atomic_json(root / evidence_name, {"ee_delta_execution": execution, "before_state": source["before_state"], "candidate_action": candidate,
                                         "warning": "Legacy skill outcome is not used as an EE execution label."})
        row["labels"]["result_ref"] = evidence_name
        row["labels"]["world_state_ref"] = evidence_name
        # The continuation sidecar covers A/F/B/R/C comparisons, not every legacy prediction branch.
        # Do not attach its unrelated branch IDs to these records.
        validate(row, assets=root)
        normalized.append(row)
    normalized.extend(_sim_action_windows(spec, root, native, rows, normalized[0]))
    if spec["scenario"] == "dual_bin_sort":
        normalized.extend(_recoveries(root, native, normalized[0]))
    _jsonl(root / "records.jsonl", normalized)
    return {"records": len(normalized), "domain": "sim", "native_summary": summary,
            "label_contract": "measured_ee_delta_after_state", "real_equivalence_claimed": False}


def _saved_observation(root, observation):
    import base64

    frames = []
    for item in observation.frames:
        if not item.image_base64:
            raise DataError("missing_simulated_camera")
        frames.append({"view_id": item.camera, "asset_ref": _image(root, base64.b64decode(item.image_base64, validate=True)),
                       "domain": "sim", "frame_index": observation.step_index, "time_s": None, "video_pts_s": None})
    if len(frames) != 4:
        raise DataError("incomplete_simulated_views")
    return frames


def _sim_action_windows(spec, root, native, sources, template):
    from wmllm.api.types import TaskSpec
    from wmllm.api.protocol import FineARTEeDeltaProtocol
    from wmllm.env import create_env

    nominal = next(r for r in sources if r["branch_type"] == "nominal")
    steps = nominal["ee_delta_execution"]["requested_action"]["steps"]
    task_data = next(read_rows(native / "rlvr_manifest.jsonl"))
    # causal_trace_eval deliberately evaluates each reply from s0 for single-turn RL.
    # A recorded multi-turn rollout must keep one live execution environment instead.
    task_data["init_kwargs"].update(render_init=True, render_steps=True, render_width=640, render_height=360, causal_trace_eval=False)
    task = TaskSpec.from_dict(task_data)
    env = create_env("bimanual_code")
    protocol = FineARTEeDeltaProtocol(position_unit="cm")
    result = []
    try:
        obs = env.reset(task)
        before = _saved_observation(root, obs)
        for index in range(0, len(steps), 4):
            payload = {"progress": None, "steps": steps[index:index + 4]}
            arms = {k: v.to_dict() for k, v in obs.arms.items()}
            outcome = env.step(protocol.parse_response(encode(payload)))
            if outcome.execution_error or outcome.executed_steps != len(payload["steps"]):
                raise DataError("nominal_chunk_replay_changed:" + str(outcome.execution_error))
            obs = outcome.observation
            after = _saved_observation(root, obs)
            row = copy.deepcopy(template)
            row.update(record_id="sim-action:" + digest([template["source"]["source_unit_id"], index, spec["code_revision"]]),
                       sample_type="fast_continuation", cot_style="none", fork=None)
            row["hierarchy"]["decision_id"] = row["record_id"]
            row["observations"].update(before=before, after=after, proprio=arms)
            row["action"]["payload"] = payload
            row["extensions"] = {"measured_after_state": env.privileged_state().get("world_state"),
                                 "task_success": bool(outcome.success), "execution_error": None,
                                 "executed_steps": outcome.executed_steps, "horizon": "next_command_block",
                                 "reasoning_source": "rule_based_public_command_summary",
                                 "forward_input_policy": "before_only", "chunk_start": index}
            evidence = "evidence/" + digest(row["record_id"]) + ".json"
            atomic_json(root / evidence, {"before_arms": arms, "executed_action": payload,
                                        "after_arms": {k: v.to_dict() for k, v in obs.arms.items()},
                                        "measured_after_state": row["extensions"]["measured_after_state"],
                                        "task_success": bool(outcome.success)})
            row["labels"].update(result_ref=evidence, world_state_ref=evidence)
            row["eligibility"]["allowed_supervision"] = ["fast_continuation", "slow_start_plan"]
            validate(row, assets=root)
            result.append(row)
            if index == 0:
                for style in ("free", "sim"):
                    slow = copy.deepcopy(row)
                    slow.update(record_id=row["record_id"] + ":" + style, sample_type="slow_start_plan", cot_style=style)
                    slow["hierarchy"]["decision_id"] = slow["record_id"]
                    validate(slow, assets=root)
                    result.append(slow)
            before = after
            if outcome.terminated:
                break
        if not outcome.success:
            raise DataError("chunked_nominal_did_not_complete")
    finally:
        env.close()
    return result


def _recoveries(root, native, template):
    import base64

    from wmllm.dataset.cot.forks import read_fork_segments

    path = next((native / "continuation").glob("*.json"))
    report = loads(path.read_text())
    segments = read_fork_segments(native / "fork_segments.jsonl")
    result = []
    for comparison in report["comparisons"]:
        frames = comparison.get("rendered_evidence", {})
        payloads = comparison.get("recovery_payloads", [])
        if not frames:
            continue  # skill-interface groups have no EEF imitation target.
        c_id = comparison["comparison_id"]
        group = {s.branch_role: s for s in segments if s.comparison_id == c_id}
        f, repair, continuation = group["failure"], group["recovery"], group["recovered_continue"]
        if frames["failure"]["state_hash"] != repair.recovery_from_hash or frames["recovery"]["state_hash"] != continuation.start_state_hash:
            raise DataError("recovery_evidence_state_mismatch")
        media = {}
        for phase, role in (("before", "failure"), ("after", "recovery")):
            state = frames[role]
            media[phase] = [{"view_id": image["camera"], "asset_ref": _image(root, base64.b64decode(image["data_b64"], validate=True)),
                             "domain": "sim", "frame_index": None, "time_s": state["time_s"], "video_pts_s": None}
                            for image in state["frames"]]
        # Several separately grounded commands cannot be merged as if they shared one measured origin.
        usable = len(payloads) == 1 and 1 <= len(payloads[0]["steps"]) <= 4 and repair.stage_goal_met is True and continuation.continuation_success is True
        row = copy.deepcopy(template)
        row.update(record_id="sim-recovery:" + digest(c_id), sample_type="slow_perturbation_replan" if usable else "compare", cot_style="free" if usable else "none")
        row["hierarchy"].update(decision_id=row["record_id"], stage_id=repair.stage_id)
        row["observations"].update(before=media["before"], after=media["after"], proprio=frames["failure"]["arms"])
        row["action"].update(payload=payloads[0] if len(payloads) == 1 else {"separately_grounded_commands": payloads},
                              representation="eef_primitives" if len(payloads) == 1 else "source_native",
                              duration_s=frames["recovery"]["time_s"] - frames["failure"]["time_s"])
        row["fork"] = {"contract_version": "fork_v1", "fork_group_id": repair.fork_group_id,
                       "comparison_id": repair.comparison_id, "branch_id": repair.branch_id, "segments_ref": "native/fork_segments.jsonl"}
        evidence = "evidence/" + digest(row["record_id"]) + ".json"
        atomic_json(root / evidence, {"segments": [s.to_dict() for s in group.values()], "physical_facts": comparison["physical_facts"],
                                    "failure_state_hash": f.end_state_hash, "recovery_from_hash": repair.recovery_from_hash,
                                    "recovery_payloads": payloads})
        row["labels"].update(result_ref=evidence, failure_record_ref=evidence, recovery_result_ref=evidence, physical_facts_ref=evidence)
        row["extensions"] = {"measured_after_state": frames["recovery"]["world_state"], "task_success": continuation.continuation_success,
                             "execution_error": repair.failure_code, "horizon": "executed_recovery_segment",
                             "paired_direct_success": group["continue"].continuation_success,
                             "recovery_budget": repair.recovery_budget, "budget_used": repair.budget_used,
                             "imitation_eligible": usable, "reasoning_source": "rule_based_public_command_summary",
                             "imitation_blocked_reason": None if usable else "multi_command_or_long_or_unsuccessful_recovery"}
        row["eligibility"]["allowed_supervision"] = [row["sample_type"]]
        validate(row, assets=root)
        result.append(row)
    return result


def import_records(spec, root):
    """Format adapters can feed this contract; media remain inside their declared root."""
    rows = []
    source_root = Path(spec["asset_root"])
    if file_digest(spec["manifest"]) != spec["source_fingerprint"]:
        raise DataError("normalized_manifest_changed")
    def selected():
        with Path(spec["manifest"]).open("rb") as stream:
            stream.seek(spec.get("byte_offset", 0))
            n = 0
            while n < spec.get("count", 256):
                line = stream.readline(16 * 1024 * 1024 + 1)
                if not line:
                    raise DataError("truncated_import_shard")
                if len(line) > 16 * 1024 * 1024:
                    raise DataError("oversized_import_row")
                if line.strip():
                    yield loads(line)
                    n += 1
    for raw in selected():
        validate(raw, assets=source_root)
        row = copy.deepcopy(raw)
        if row["review"]["status"] == "approved" or row["training_export_allowed"]:
            raise DataError("imported_approval_requires_a_bound_review_manifest")
        for phase in ("before", "after"):
            for frame in row["observations"][phase]:
                frame["asset_ref"] = _image(root, inside(source_root, frame["asset_ref"]).read_bytes())
        if any(row["labels"].get(k) for k in ("result_ref", "world_state_ref", "physical_facts_ref", "failure_record_ref", "recovery_result_ref", "loss_mask_ref", "approved_target_ref")) or row.get("fork"):
            raise DataError("import_requires_self_contained_evidence_adapter")
        row["split"]["name"] = spec["split"]
        validate(row, assets=root)
        rows.append(row)
    if not rows:
        raise DataError("empty_import")
    _jsonl(root / "records.jsonl", rows)
    return {"records": len(rows), "domain": "imported"}


def invalid_input(spec, root):
    raise DataError(spec["reason"] + ":" + spec["location"])


ADAPTERS = {"robot_window": robot_window, "simulated": simulated, "normalized": import_records, "invalid_input": invalid_input}
