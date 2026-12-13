#!/usr/bin/env python3
"""Convert one prepared FineART window to an auditable EEF action candidate.

This pipeline stage consumes build_fineart_pilot.py samples. It does not select
windows, decode videos, label reasoning, train models or execute a robot.
"""

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
from fineart_action_protocol import (
    decode_carriage,
    format_command,
    parse_arm,
    serialize_response,
)
from robot_profile import (
    DEFAULT_GEOMETRY_LOCK_PATH,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    PROTOCOL_ID,
    gripper_spec,
    load_profile,
    profile_hash,
    profile_identity,
    quantize,
)

ARMS = ("left", "right")
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
STATUS = "offline_candidate_not_training_or_controller_ready"


def system_prompt(profile=DEFAULT_PROFILE, *, variable_steps=False):
    """Keep the model's robot instructions and codec settings from one profile."""

    def compact(value):
        return json.dumps(value, separators=(",", ":"))

    if variable_steps:
        schedule = (
            "Return the ordered motion steps supported by the current observation. "
            "End the batch when a new observation is needed before choosing "
            "the next motion."
        )
    else:
        schedule = (
            "Return one step per control.step_ticks entry; "
            "one tick is 1/control.source_fps s."
        )
    return (
        f"Protocol: {PROTOCOL_ID}\nRobot profile: {profile['profile_id']}\n"
        "You control the FineART Trossen dual-arm robot: 6 revolute joints and "
        "a symmetric gripper per arm.\n"
        + "Frame: "
        + compact(profile["frame"])
        + "\n"
        + "Effectors: "
        + compact(profile["effectors"])
        + "\n"
        + "Action encoding: "
        + compact(profile["actions"])
        + "\n"
        + "State encoding: "
        + compact(profile["state_encoding"])
        + "\n"
        + """Mode FAST: no reasoning text. Return JSON:
{"progress":text_or_null,"steps":[{"left":[commands],"right":[commands]}]}.
move x/y/z: relative world-axis translation in mm. rotate roll/pitch/yaw:
world x/y/z degrees through the EE reference point. Apply rotations in written
order, then translations. grip changes the declared gripper coordinate in mm:
positive opens, negative closes; mirror both carriages, not full jaw aperture.
Command order: roll/pitch/yaw/x/y/z/grip. Signed decimals follow Action encoding.
Values must be multiples of the declared quantum. Rounding is ties-to-even.
Omit zero deltas; ["wait"] is only for an entirely unchanged arm. No clipping.
Both arms and grippers move simultaneously within each ordered step.
"""
        + schedule
        + """
Relative commands start from the previous decoded target (first: current state).
State is position_mm, quaternion_xyzw and carriage_mm from recorded data/FK.
Encoding precision is not verified hardware accuracy. Use current observations,
task and available past evidence. progress is intent, not proof of success.
Missing execution history is unknown."""
    )


def validate_fineart_profile(profile, mapping, fk):
    if (
        profile["source_adapter"] != "fineart_trossen"
        or tuple(profile["effectors"]) != ARMS
    ):
        raise ValueError("This source converter requires a FineART robot profile")
    for arm in ARMS:
        effector = profile["effectors"][arm]
        g = effector["gripper"]
        if (
            effector["reference_frame"] != mapping["end_effector_links"][arm]
            or g["coordinate"] != "single_carriage_displacement"
            or g["state_field"] != "carriage_mm"
            or not g["mirrored"]
        ):
            raise ValueError("Profile disagrees with the FineART source mapping")
        channel = mapping["order"].index(f"{arm}_gripper_finger")
        for index in fk.q_targets[channel]:
            if (
                g["range_mm"][0] < fk.model.lowerPositionLimit[index] * 1000
                or g["range_mm"][1] > fk.model.upperPositionLimit[index] * 1000
            ):
                raise ValueError("Profile gripper range exceeds the pinned URDF")


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def validate_knots(knots, available: int) -> None:
    if (
        not knots
        or any(type(k) is not int or k <= 0 for k in knots)
        or any(a >= b for a, b in zip(knots, knots[1:]))
        or knots[-1] > available
    ):
        raise ValueError(
            "Knots must be strictly increasing positive target counts within the window"
        )


def validate_sample(sample: dict, knots: list[int]) -> np.ndarray:
    """Return q0 followed by targets; reject malformed or noncausal metadata."""
    chunk = sample["action_target"]
    validate_knots(knots, len(chunk["values"]))
    horizon = knots[-1]
    q0 = np.asarray(sample["observation_state"], dtype=float)
    targets = np.asarray(chunk["values"][:horizon], dtype=float)
    if q0.shape != (14,) or targets.shape != (horizon, 14):
        raise ValueError("Expected 14-D state and targets")
    states = np.vstack([q0, targets])
    if not np.isfinite(states).all():
        raise ValueError("Non-finite joint values")
    frames = chunk["source_frame_indices"][:horizon]
    if frames != list(range(sample["frame_index"], sample["frame_index"] + horizon)):
        raise ValueError("Missing or unordered action source frames")
    fps, timestamp = float(chunk["fps"]), float(sample["timestamp"])
    if not np.isfinite([fps, timestamp]).all() or fps <= 0:
        raise ValueError("Invalid sampling rate or timestamp")
    times = np.asarray(chunk["source_timestamps"][:horizon], dtype=float)
    if times.shape != (horizon,) or not np.allclose(
        times, timestamp + np.arange(horizon) / fps, rtol=0, atol=1e-4
    ):
        raise ValueError("Action timestamps do not match the window")
    label = sample.get("active_subtask")
    if label and (
        not np.isfinite(label["timestamp"]) or label["timestamp"] > timestamp
    ):
        raise ValueError("Future subtask label is not allowed")
    images = sample["current_images"]
    if [x["camera"].split(".")[-1] for x in images] != list(CAMERAS):
        raise ValueError("Unexpected camera order")
    if any(
        not np.isfinite(x["decoded_pts"])
        or not np.isfinite(x.get("video_origin_seconds", 0))
        or abs(x["decoded_pts"] - x.get("video_origin_seconds", 0) - timestamp) > 1e-4
        for x in images
    ):
        raise ValueError("Image timestamps do not match current observation")
    return states


def rotation(axis: int, degrees: float) -> np.ndarray:
    vector = np.zeros(3)
    vector[axis] = np.deg2rad(degrees)
    return cv2.Rodrigues(vector)[0]


def rotation_error_deg(matrix: np.ndarray) -> float:
    return float(np.rad2deg(np.arccos(np.clip((np.trace(matrix) - 1) / 2, -1, 1))))


def pose_commands(
    current: np.ndarray, target: np.ndarray, profile=DEFAULT_PROFILE
) -> list[str]:
    """Encode R_target R_current^T = Rz(yaw) Ry(pitch) Rx(roll), then translate."""
    relative = target[:3, :3] @ current[:3, :3].T
    pitch = np.arcsin(np.clip(-relative[2, 0], -1, 1))
    if abs(np.cos(pitch)) < 1e-7:
        raise ValueError(
            "XYZ Euler singularity; choose a different segment or rotation codec"
        )
    roll = np.arctan2(relative[2, 1], relative[2, 2])
    yaw = np.arctan2(relative[1, 0], relative[0, 0])
    values = [
        ("rotate", axis, value)
        for axis, value in zip(("roll", "pitch", "yaw"), np.rad2deg([roll, pitch, yaw]))
    ]
    values += [
        ("move", axis, value)
        for axis, value in zip("xyz", (target[:3, 3] - current[:3, 3]) * 1000)
    ]
    commands = [
        format_command(kind, axis, float(value), profile)
        for kind, axis, value in values
    ]
    return [command for command in commands if command] or ["wait"]


def apply_arm_commands(
    current: np.ndarray,
    carriage_mm: float,
    commands: list[str],
    profile=DEFAULT_PROFILE,
    effector=None,
) -> tuple[np.ndarray, float]:
    """Decode pose and carriage together; never ignore a gripper command or clip."""
    carriage_mm = decode_carriage(carriage_mm, commands, profile, effector)
    result = current.copy()
    for kind, axis, value in parse_arm(commands, profile, effector):
        if kind == "move":
            result["xyz".index(axis), 3] += value / 1000
        elif kind == "rotate":
            result[:3, :3] = (
                rotation(("roll", "pitch", "yaw").index(axis), value) @ result[:3, :3]
            )
    return result, carriage_mm


def apply_commands(
    current: np.ndarray, commands: list[str], profile=DEFAULT_PROFILE
) -> np.ndarray:
    """Pose-only compatibility helper; reject rather than discard grip commands."""
    if any(kind == "grip" for kind, _, _ in parse_arm(commands, profile)):
        raise ValueError("Use apply_arm_commands for pose + gripper commands")
    return apply_arm_commands(current, 0.0, commands, profile)[0]


def encode_segments(
    poses: dict,
    knots: list[int],
    carriage_mm: dict | None = None,
    profile=DEFAULT_PROFILE,
    *,
    pose_filter=None,
) -> dict:
    """Encode chosen knots and measure source-time interpolation error per arm."""
    arrays = {arm: np.asarray(poses[arm], dtype=float) for arm in ARMS}
    count = len(arrays["left"])
    validate_knots(knots, count - 1)
    for array in arrays.values():
        if array.shape != (count, 4, 4) or not np.isfinite(array).all():
            raise ValueError("Expected finite per-arm homogeneous pose sequences")
        if (
            not np.allclose(array[:, 3, :], [0, 0, 0, 1])
            or not np.allclose(
                array[:, :3, :3] @ array[:, :3, :3].transpose(0, 2, 1),
                np.eye(3),
                atol=1e-7,
            )
            or not np.allclose(np.linalg.det(array[:, :3, :3]), 1, atol=1e-7)
        ):
            raise ValueError("Invalid rigid pose")
    carriages = {
        arm: np.zeros(count)
        if carriage_mm is None
        else np.asarray(carriage_mm[arm], dtype=float)
        for arm in ARMS
    }
    for arm, values in carriages.items():
        lower, upper = gripper_spec(profile, arm)["range_mm"]
        if (
            values.shape != (count,)
            or not np.isfinite(values).all()
            or np.any((values < lower) | (values > upper))
        ):
            raise ValueError(
                "Source carriage is outside the profile range; no clipping"
            )
    grip_encoding = profile["actions"]["grip"]
    decoded_carriages = {
        arm: float(quantize(float(carriages[arm][0]), grip_encoding)) for arm in ARMS
    }
    decoded = {arm: arrays[arm][0].copy() for arm in ARMS}
    errors = {
        arm: {
            key: []
            for key in (
                "position_mm",
                "rotation_deg",
                "endpoint_position_mm",
                "endpoint_rotation_deg",
                "carriage_mm",
                "endpoint_carriage_mm",
            )
        }
        for arm in ARMS
    }
    steps, derivation, start = [], [], 0
    for end in knots:
        step, evidence = {}, {}
        for arm in ARMS:
            current, target = decoded[arm], arrays[arm][end]
            commands = pose_commands(current, target, profile)
            if pose_filter is not None:
                # Decode only what was sent so the next target includes any omitted motion.
                commands = pose_filter(arm, end, commands)
            carriage_start = decoded_carriages[arm]
            carriage_target = quantize(float(carriages[arm][end]), grip_encoding)
            grip = format_command(
                "grip",
                None,
                carriage_target - quantize(carriage_start, grip_encoding),
                profile,
            )
            if grip:
                commands = [c for c in commands if c != "wait"] + [grip]
            endpoint, carriage_end = apply_arm_commands(
                current, carriage_start, commands, profile, arm
            )
            vector = cv2.Rodrigues(endpoint[:3, :3] @ current[:3, :3].T)[0].reshape(3)
            for tick in range(1, end - start + 1):
                alpha = tick / (end - start)
                position = current[:3, 3] + alpha * (endpoint[:3, 3] - current[:3, 3])
                orient = cv2.Rodrigues(alpha * vector)[0] @ current[:3, :3]
                truth = arrays[arm][start + tick]
                errors[arm]["position_mm"].append(
                    float(1000 * np.linalg.norm(position - truth[:3, 3]))
                )
                errors[arm]["rotation_deg"].append(
                    rotation_error_deg(orient @ truth[:3, :3].T)
                )
                errors[arm]["carriage_mm"].append(
                    abs(
                        carriage_start
                        + alpha * (carriage_end - carriage_start)
                        - float(carriages[arm][start + tick])
                    )
                )
            for key in ("position_mm", "rotation_deg", "carriage_mm"):
                errors[arm]["endpoint_" + key].append(errors[arm][key][-1])
            evidence[arm] = {
                "decoded_start_xyz_mm": (current[:3, 3] * 1000).tolist(),
                "source_target_xyz_mm": (target[:3, 3] * 1000).tolist(),
                "unrounded_delta_mm": (
                    (target[:3, 3] - current[:3, 3]) * 1000
                ).tolist(),
                "source_start_carriage_mm": float(carriages[arm][start]),
                "decoded_start_carriage_mm": carriage_start,
                "source_target_carriage_mm": float(carriages[arm][end]),
                "decoded_target_carriage_mm": carriage_end,
                "unrounded_carriage_delta_mm": float(carriages[arm][end])
                - carriage_start,
                "commands": commands,
            }
            step[arm], decoded[arm] = commands, endpoint
            decoded_carriages[arm] = carriage_end
        steps.append(step)
        derivation.append(
            {"start_target_count": start, "end_target_count": end, "arms": evidence}
        )
        start = end
    return {
        "steps": steps,
        "derivation": derivation,
        "errors_by_arm": {
            arm: {"max_" + k: max(v) for k, v in values.items()}
            for arm, values in errors.items()
        },
    }


def load_fk(assets: Path, lock_path: Path):
    """Load the hash-pinned official implementation, with all joint names checked."""
    lock = json.loads(lock_path.read_text())
    for item in lock["files"]:
        if sha(assets / item["path"]) != item["sha256"]:
            raise ValueError(f"Geometry asset hash mismatch: {item['path']}")
    mapping = json.loads((assets / "joint_mapping.json").read_text())
    spec = importlib.util.spec_from_file_location(
        "fineart_official_fk", assets / "examples/compute_ee_poses.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fk = module.FineArtFK(assets)
    if any(
        not fk.model.existJointName(name)
        for name in [*mapping["mapping"].values(), *mapping["mirror_joints"]]
    ):
        raise ValueError("Unresolved URDF joint")
    if any(
        not fk.model.existFrame(name) for name in mapping["end_effector_links"].values()
    ):
        raise ValueError("Unresolved end-effector frame")
    return fk, mapping


class FineARTSourceReader:
    """Cache the current Parquet file and slice only the active episode window."""

    def __init__(self, mapping):
        self.mapping = mapping
        self.path = None

    def window(self, sample, horizon):
        import pyarrow.parquet as pq

        path = Path(sample["source"]["data_path"])
        if path != self.path:
            dataset = path.parents[2]
            info = json.loads((dataset / "meta/info.json").read_text())
            for name in ("observation.state", "action"):
                if info["features"][name]["names"] != self.mapping["order"]:
                    raise ValueError(
                        "Dataset channel order disagrees with the robot mapping"
                    )
            marker = (
                dataset
                / ".cache/huggingface/download"
                / (str(path.relative_to(dataset)) + ".metadata")
            )
            revision = marker.read_text().splitlines()[0]
            table = pq.read_table(
                path,
                columns=[
                    "episode_index",
                    "frame_index",
                    "timestamp",
                    "observation.state",
                    "action",
                    "language_persistent",
                ],
            )
            ids = table["episode_index"].to_numpy()
            if np.any(ids[1:] < ids[:-1]):
                table = table.sort_by("episode_index")
                ids = table["episode_index"].to_numpy()
            self.table, self.ids = table, ids
            self.fps, self.revision = info["fps"], revision
            self.path, self.episode = path, None
        if self.fps != sample["action_target"]["fps"]:
            raise ValueError("Sampling rate differs from dataset metadata")
        if self.revision != sample["source"]["revision"]:
            raise ValueError("Dataset revision mismatch")
        episode = sample["episode_index"]
        if self.episode != episode:
            start = int(np.searchsorted(self.ids, episode))
            end = int(np.searchsorted(self.ids, episode, side="right"))
            self.recorded_episode = self.table.slice(start, end - start).sort_by(
                "frame_index"
            )
            self.frames = self.recorded_episode["frame_index"].to_numpy()
            self.episode = episode
        start = int(np.searchsorted(self.frames, sample["frame_index"]))
        return self.recorded_episode.slice(start, horizon).to_pylist()


def verify_source(sample: dict, horizon: int, mapping: dict, *, reader=None) -> dict:
    """Verify the prepared window against its local Parquet and image bytes."""
    rows = (reader if reader is not None else FineARTSourceReader(mapping)).window(
        sample, horizon
    )
    frame = sample["frame_index"]
    if [r["frame_index"] for r in rows] != list(range(frame, frame + horizon)):
        raise ValueError("Source window is incomplete")
    if (
        not np.array_equal(rows[0]["observation.state"], sample["observation_state"])
        or not np.array_equal(
            [r["action"] for r in rows], sample["action_target"]["values"][:horizon]
        )
        or not np.allclose(
            [r["timestamp"] for r in rows],
            sample["action_target"]["source_timestamps"][:horizon],
            rtol=0,
            atol=1e-4,
        )
    ):
        raise ValueError("Prepared state/actions/times differ from source")
    labels = [
        x
        for x in rows[0]["language_persistent"]
        if x.get("style") == "subtask"
        and x.get("content")
        and x["timestamp"] <= sample["timestamp"]
    ]
    active = max(labels, key=lambda x: x["timestamp"]) if labels else None
    if active != sample.get("active_subtask"):
        raise ValueError("Active subtask is not the causal source label")
    for item in sample["current_images"]:
        if sha(Path(item["path"])) != item["sha256"]:
            raise ValueError("Current image hash mismatch")
    return {
        "parquet_path": sample["source"]["data_path"],
        "parquet_hash_verified": False,
        "selected_rows_match": True,
        "causal_label_matches": True,
        "image_hashes_match": True,
    }


def sample_control(sample, knots):
    if "decision" in sample:
        # Read historical capped event batches as well as current uncapped batches.
        if "max_steps" in sample["decision"]:
            return {"max_steps": sample["decision"]["max_steps"]}
        return None
    return {
        "source_fps": sample["action_target"]["fps"],
        "step_ticks": np.diff([0, *knots]).tolist(),
    }


def convert_sample(
    sample: dict, fk, mapping: dict, knots: list[int], profile=DEFAULT_PROFILE
) -> tuple[dict, dict]:
    """Reusable numerical stage; CLI additionally verifies local source files."""
    import pinocchio as pin

    validate_fineart_profile(profile, mapping, fk)
    if sample["action_target"]["fps"] != profile["timing"]["source_fps"]:
        raise ValueError("Source fps disagrees with robot profile")
    states = validate_sample(sample, knots)
    poses = {
        arm: [
            fk.frame_pose(
                fk.q_from_state(row), mapping["end_effector_links"][arm]
            ).copy()
            for row in states
        ]
        for arm in ARMS
    }
    carriage_indices = {
        arm: mapping["order"].index(f"{arm}_gripper_finger") for arm in ARMS
    }
    encoded = encode_segments(
        poses,
        knots,
        {arm: states[:, index] * 1000 for arm, index in carriage_indices.items()},
        profile,
    )
    label = sample.get("active_subtask")
    response = {
        "progress": label["content"] if label else None,
        "steps": encoded["steps"],
    }
    control = sample_control(sample, knots)
    user = {
        "action_profile": profile_identity(profile),
        "task": sample["task"],
        "current_images": {
            camera: f"<IMAGE_{i + 1}>" for i, camera in enumerate(CAMERAS)
        },
        "state": {
            arm: {
                "position_mm": [
                    float(quantize(float(x), profile["state_encoding"]["position_mm"]))
                    for x in poses[arm][0][:3, 3] * 1000
                ],
                "quaternion_xyzw": [
                    float(
                        quantize(float(x), profile["state_encoding"]["quaternion_xyzw"])
                    )
                    for x in pin.Quaternion(poses[arm][0][:3, :3]).coeffs()
                ],
                "carriage_mm": float(
                    quantize(float(states[0, index] * 1000), profile["actions"]["grip"])
                ),
            }
            for arm, index in carriage_indices.items()
        },
        **({"control": control} if control is not None else {}),
        "history": {
            "availability": "no_verified_attempt_log",
            "recent_attempts": [],
            "older_summary": None,
        },
    }
    example = {
        "status": STATUS,
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "system": system_prompt(profile, variable_steps="decision" in sample),
        "user": user,
        "assistant": response,
        "image_paths": [item["path"] for item in sample["current_images"]],
    }
    audit = {
        "status": STATUS,
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "sample_id": sample["sample_id"],
        "knots": knots,
        "source": sample["source"],
        "observation_frame": sample["frame_index"],
        "target_source_frames": sample["action_target"]["source_frame_indices"][
            : knots[-1]
        ],
        "source_window_seconds": knots[-1] / sample["action_target"]["fps"],
        "gripper_policy": (
            "relative single-carriage delta in mm; mirrored equally; "
            "no normalization or clipping"
        ),
        "interpolation_assumption": (
            "linear world translation + shortest-arc SO(3) + linear carriage, "
            "at source target times; not controller replay"
        ),
        "not_verified": [
            "semantic event boundaries",
            "IK/joint path/collisions",
            "execution duration",
            "contact/task outcome",
            "inference latency",
        ],
        "errors_by_arm": encoded["errors_by_arm"],
        "derivation": encoded["derivation"],
    }
    if "decision" in sample:
        audit["decision"] = sample["decision"]
    return example, audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample",
        required=True,
        type=Path,
        help="Prepared sample.json from build_fineart_pilot.py",
    )
    parser.add_argument(
        "--assets",
        required=True,
        type=Path,
        help="Official FineART robot asset directory",
    )
    parser.add_argument(
        "--geometry-lock",
        type=Path,
        default=DEFAULT_GEOMETRY_LOCK_PATH,
    )
    parser.add_argument(
        "--knots",
        type=int,
        nargs="+",
        default=[6],
        help="Segment endpoints as target counts, e.g. 3 6",
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="New output directory; existing output is never overwritten",
    )
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    profile = load_profile(args.robot_profile)
    sample = json.loads(args.sample.read_text())
    validate_sample(sample, args.knots)
    fk, mapping = load_fk(args.assets, args.geometry_lock)
    verification = verify_source(sample, args.knots[-1], mapping)
    example, audit = convert_sample(sample, fk, mapping, args.knots, profile)
    assistant = serialize_response(example["assistant"], profile)
    audit["provenance"] = {
        "converter_sha256": sha(Path(__file__)),
        "sample_sha256": sha(args.sample),
        "geometry_lock_sha256": sha(args.geometry_lock),
        "source_verification": verification,
        "assistant_sha256": hashlib.sha256(assistant.encode()).hexdigest(),
    }
    args.out.mkdir(parents=True, exist_ok=False)
    for name, value in [("example.json", example), ("audit.json", audit)]:
        (args.out / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        )
    (args.out / "assistant.json").write_text(assistant + "\n")
    print(
        json.dumps(
            {
                "sample": sample["sample_id"],
                "out": str(args.out),
                "steps": len(args.knots),
                "right_delta_mm": audit["derivation"][0]["arms"]["right"][
                    "unrounded_delta_mm"
                ],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
