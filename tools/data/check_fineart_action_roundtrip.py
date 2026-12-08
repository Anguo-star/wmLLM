#!/usr/bin/env python3
"""Read exported JSONL back and compare decoded targets with original FineART rows."""

import argparse
import hashlib
import json
from itertools import zip_longest
from pathlib import Path

import cv2
import numpy as np
from convert_fineart_actions import (
    ARMS,
    FineARTSourceReader,
    apply_arm_commands,
    load_fk,
    rotation_error_deg,
    sample_control,
    sha,
    validate_sample,
    verify_source,
)
from fineart_action_protocol import parse_arm, parse_response, validate_context
from robot_profile import (
    DEFAULT_GEOMETRY_LOCK_PATH,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    PROTOCOL_ID,
    load_profile,
    matches_profile_digest,
    profile_hash,
    profile_identity,
    profile_payload,
    quantize,
)


def pose_from_input(state):
    quaternion = np.asarray(state["quaternion_xyzw"], dtype=float)
    position = np.asarray(state["position_mm"], dtype=float)
    if (
        quaternion.shape != (4,)
        or position.shape != (3,)
        or not np.isfinite(quaternion).all()
        or not np.isfinite(position).all()
    ):
        raise ValueError("Expected finite position and quaternion in input state")
    x, y, z, w = quaternion
    norm = np.linalg.norm([x, y, z, w])
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Invalid input quaternion")
    x, y, z, w = np.array([x, y, z, w]) / norm
    pose = np.eye(4)
    pose[:3, :3] = [
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ]
    pose[:3, 3] = position / 1000
    return pose


def rounding_limits(profile):
    """Endpoint budgets include action rounding and the visible input precision."""
    actions, state = profile["actions"], profile["state_encoding"]
    p = float(state["position_mm"]["quantum"])
    q = float(state["quaternion_xyzw"]["quantum"])
    input_limits = {
        "position_mm": np.sqrt(3) * p / 2 + 1e-9,
        "rotation_deg": float(np.rad2deg(2 * np.arcsin(min(1.0, 2 * q)))) + 1e-9,
    }
    endpoints = {
        "position_mm": np.sqrt(3) * float(actions["move"]["quantum"]) / 2
        + input_limits["position_mm"],
        "rotation_deg": 1.5 * float(actions["rotate"]["quantum"])
        + input_limits["rotation_deg"],
        "carriage_mm": float(actions["grip"]["quantum"]) / 2 + 1e-9,
    }
    return input_limits, endpoints


def check_row(record, sample, knots, fk, mapping, profile=DEFAULT_PROFILE, reader=None):
    input_limits, _ = rounding_limits(profile)
    user = json.loads(record["messages"][-2]["content"].split("\n", 4)[4])
    response = parse_response(record["messages"][-1]["content"], profile)
    validate_context(response, user, profile)
    states = validate_sample(sample, knots)
    verify_source(sample, knots[-1], mapping, reader=reader)
    if (
        user.get("control") != sample_control(sample, knots)
        or len(response["steps"]) != len(knots)
        or ("decision" in sample and sample["decision"]["knots"] != knots)
        or user["task"] != sample["task"]
        or record["images"] != [item["path"] for item in sample["current_images"]]
    ):
        raise ValueError("Input/schedule differs from source")
    label = sample.get("active_subtask")
    if response["progress"] != (label["content"] if label else None):
        raise ValueError("Progress differs from the causal source label")
    metrics = {key: 0.0 for key in ("position_mm", "rotation_deg", "carriage_mm")}
    endpoint = metrics.copy()
    signs = {"opening": 0, "closing": 0}
    for arm in ARMS:
        index = mapping["order"].index(f"{arm}_gripper_finger")
        current = pose_from_input(user["state"][arm])
        carriage = user["state"][arm]["carriage_mm"]
        source_pose = fk.frame_pose(
            fk.q_from_state(states[0]), mapping["end_effector_links"][arm]
        ).copy()
        if (
            np.linalg.norm(current[:3, 3] - source_pose[:3, 3]) * 1000
            > input_limits["position_mm"]
            or rotation_error_deg(current[:3, :3] @ source_pose[:3, :3].T)
            > input_limits["rotation_deg"]
            or carriage
            != float(
                quantize(float(states[0, index] * 1000), profile["actions"]["grip"])
            )
        ):
            raise ValueError("Current state differs from source beyond input precision")
        start = 0
        for step, end in zip(response["steps"], knots):
            target, target_carriage = apply_arm_commands(
                current, carriage, step[arm], profile, arm
            )
            for kind, _, value in parse_arm(step[arm], profile, arm):
                if kind == "grip":
                    signs["opening" if value > 0 else "closing"] += 1
            vector = cv2.Rodrigues(target[:3, :3] @ current[:3, :3].T)[0].reshape(3)
            for tick in range(start + 1, end + 1):
                alpha = (tick - start) / (end - start)
                position = (1 - alpha) * current[:3, 3] + alpha * target[:3, 3]
                orient = cv2.Rodrigues(alpha * vector)[0] @ current[:3, :3]
                source_pose = fk.frame_pose(
                    fk.q_from_state(states[tick]), mapping["end_effector_links"][arm]
                ).copy()
                errors = {
                    "position_mm": float(
                        np.linalg.norm(position - source_pose[:3, 3]) * 1000
                    ),
                    "rotation_deg": rotation_error_deg(orient @ source_pose[:3, :3].T),
                    "carriage_mm": abs(
                        (1 - alpha) * carriage
                        + alpha * target_carriage
                        - float(states[tick, index] * 1000)
                    ),
                }
                for key, value in errors.items():
                    metrics[key] = max(metrics[key], value)
                    if tick == end:
                        endpoint[key] = max(endpoint[key], value)
            # Use the official mapping to verify both symmetric carriage assignments.
            joint_target = states[end].copy()
            joint_target[index] = target_carriage / 1000
            q = fk.q_from_state(joint_target)
            for q_index in fk.q_targets[index]:
                if abs(float(q[q_index]) - target_carriage / 1000) > 1e-12:
                    raise ValueError("Mirrored carriage assignment differs")
            current, carriage, start = target, target_carriage, end
    return {"path_max": metrics, "endpoint_max": endpoint, "grip_commands": signs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exports", type=Path, nargs="+", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--geometry-lock",
        type=Path,
        default=DEFAULT_GEOMETRY_LOCK_PATH,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    profile = load_profile(args.robot_profile)
    fk, mapping = load_fk(args.assets, args.geometry_lock)
    report = {
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "source_manifest_sha256": sha(args.manifest),
        "checker_sha256": sha(Path(__file__)),
        "exports": [],
        "scope": (
            "Serialized input + action -> numeric targets -> original rows/FK; "
            "not IK or hardware replay"
        ),
    }
    _, rounding = rounding_limits(profile)
    encoded_profile = profile_payload(profile)
    for directory in args.exports:
        summary = json.loads((directory / "summary.json").read_text())
        if not matches_profile_digest(encoded_profile, summary["robot_profile_sha256"]):
            raise ValueError("Export profile differs from checker profile")
        limits = summary["review_limits_not_robot_safety_limits"]
        passed, failures = 0, []
        max_errors = {
            section: dict.fromkeys(limits, 0.0)
            for section in ("path_max", "endpoint_max")
        }
        grip_commands = dict.fromkeys(("opening", "closing"), 0)
        reader = FineARTSourceReader(mapping)
        with (
            args.manifest.open() as source,
            (directory / "audit.jsonl").open() as audit_stream,
            (directory / "candidates.jsonl").open() as exported,
        ):
            source_row = 0
            audits = (
                audit
                for audit in map(json.loads, audit_stream)
                if audit["export_line"] is not None
            )
            for line_number, (raw, audit) in enumerate(
                zip_longest(exported, audits), 1
            ):
                try:
                    if (
                        raw is None
                        or audit is None
                        or audit["export_line"] != line_number
                    ):
                        raise ValueError("Missing or out-of-order audit record")
                    if audit["manifest_line"] <= source_row:
                        raise ValueError("Audit manifest lines must be increasing")
                    while source_row < audit["manifest_line"]:
                        row = next(source)
                        source_row += 1
                    sample = json.loads(row)
                    if audit["sample_id"] != sample["sample_id"]:
                        raise ValueError("Audit sample ID differs from source")
                    line = raw.rstrip("\n")
                    record = json.loads(line)
                    if "post_action_observations" in record:
                        record.pop("post_action_observations")
                        line = json.dumps(record, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
                    if (
                        hashlib.sha256(line.encode()).hexdigest()
                        != audit["record_sha256"]
                    ):
                        raise ValueError("JSONL record differs from audit hash")
                    check = check_row(
                        record,
                        sample,
                        audit["knots"],
                        fk,
                        mapping,
                        profile,
                        reader,
                    )
                    for key in limits:
                        if (
                            check["path_max"][key] > limits[key]
                            or check["endpoint_max"][key] > rounding[key]
                        ):
                            raise ValueError(
                                f"Decoded {key} exceeds path or rounding limit: {check}"
                            )
                    for section, values in max_errors.items():
                        for key in values:
                            values[key] = max(values[key], check[section][key])
                    for sign in grip_commands:
                        grip_commands[sign] += check["grip_commands"][sign]
                    passed += 1
                except (
                    ValueError,
                    KeyError,
                    TypeError,
                    OSError,
                    StopIteration,
                ) as error:
                    failures.append({"line": line_number, "error": str(error)})
        if not passed:
            failures.append(
                {"line": None, "error": "Missing or empty exported records"}
            )
        result = {
            "directory": str(directory),
            "jsonl_sha256": sha(directory / "candidates.jsonl"),
            "passed": passed,
            "failures": failures,
            "endpoint_rounding_limits": rounding,
            "max_errors": max_errors if passed else {},
            "grip_commands": grip_commands,
        }
        report["exports"].append(result)
        print(json.dumps(result), flush=True)
    report["status"] = (
        "passed" if all(not r["failures"] for r in report["exports"]) else "failed"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    if report["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
