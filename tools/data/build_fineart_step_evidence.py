#!/usr/bin/env python3
"""Extract recorded before/after evidence for each FineART action segment.

This is an offline review bundle, not training input or proof of robot execution.
Use the same knots as the action converter. No semantic labels are invented.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from convert_fineart_actions import convert_sample, load_fk, sha, verify_source
from robot_profile import DEFAULT_GEOMETRY_LOCK_PATH


def decode_image(video, target, tolerance, destination, video_python):
    """Reuse the existing video environment when FK and PyAV live separately."""
    code = """
import json, sys, av
sys.path.insert(0, sys.argv[1])
from build_fineart_pilot import nearest_frame
with av.open(sys.argv[2]) as container:
    frame, error = nearest_frame(container, float(sys.argv[3]), float(sys.argv[4]))
    frame.to_image().save(sys.argv[5], quality=92)
    print(json.dumps([frame.time, error]))
"""
    result = subprocess.run(
        [
            str(video_python),
            "-c",
            code,
            str(Path(__file__).parent),
            str(video),
            str(target),
            str(tolerance),
            str(destination),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(result.stdout)


def boundary_frames(start, knots):
    if not knots or any(type(k) is not int for k in knots):
        raise ValueError("Knots must be nonempty integer target counts")
    if knots[0] <= 0 or knots != sorted(set(knots)):
        raise ValueError("Knots must be positive and strictly increasing")
    return [start, *(start + k for k in knots)]


def recorded_state(row, fk, mapping):
    state = np.asarray(row["observation.state"], dtype=float)
    if state.shape != (14,) or not np.isfinite(state).all():
        raise ValueError("Invalid recorded state")
    result = {
        "frame_index": row["frame_index"],
        "timestamp_s": row["timestamp"],
        "raw_joint_state": state.tolist(),
        "effectors": {},
    }
    for arm, link in mapping["end_effector_links"].items():
        pose = fk.frame_pose(fk.q_from_state(state), link).copy()
        index = mapping["order"].index(f"{arm}_gripper_finger")
        result["effectors"][arm] = {
            "position_mm": (pose[:3, 3] * 1000).tolist(),
            "carriage_mm": float(state[index] * 1000),
        }
    return result


def build(sample, assets, lock, knots, out, video_python=sys.executable):
    frames = boundary_frames(sample["frame_index"], knots)
    fk, mapping = load_fk(assets, lock)
    verify_source(sample, knots[-1], mapping)
    example, audit = convert_sample(sample, fk, mapping, knots)
    rows = pq.read_table(
        sample["source"]["data_path"],
        filters=[
            ("episode_index", "=", sample["episode_index"]),
            ("frame_index", ">=", frames[0]),
            ("frame_index", "<=", frames[-1]),
        ],
    ).to_pylist()
    rows.sort(key=lambda row: row["frame_index"])
    if [row["frame_index"] for row in rows] != list(range(frames[0], frames[-1] + 1)):
        raise ValueError("Missing recorded boundary or interior state")
    fps = sample["action_target"]["fps"]
    if not np.allclose(
        np.diff([r["timestamp"] for r in rows]), 1 / fps, atol=2e-5, rtol=0
    ):
        raise ValueError("Recorded observation clock disagrees with source fps")
    out.mkdir(parents=True, exist_ok=False)
    (out / "images").mkdir()
    observations = {}
    for frame in frames:
        row = rows[frame - frames[0]]
        observation = recorded_state(row, fk, mapping)
        observation["images"] = []
        for source in sample["current_images"]:
            video = Path(source["video_path"])
            before = video.stat()
            target = source["video_origin_seconds"] + row["timestamp"]
            name = source["camera"].rsplit(".", 1)[-1]
            destination = out / "images" / f"f{frame:06d}_{name}.jpg"
            actual_pts, error = decode_image(
                video, target, 0.51 / fps, destination, video_python
            )
            after = video.stat()
            if (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                raise ValueError("Source video changed during extraction")
            observation["images"].append(
                {
                    "camera": source["camera"],
                    "file": str(destination.relative_to(out)),
                    "video_path": str(video),
                    "requested_pts_s": target,
                    "decoded_pts_s": actual_pts,
                    "alignment_error_s": error,
                    "sha256": sha(destination),
                }
            )
        observations[frame] = observation
    records = []
    for i, (start, end) in enumerate(zip(frames, frames[1:])):
        pairs = list(
            zip(
                rows[start - frames[0] : end - frames[0]],
                rows[start - frames[0] + 1 : end - frames[0] + 1],
            )
        )
        identical = all(
            np.array_equal(a["action"], b["observation.state"]) for a, b in pairs
        )
        records.append(
            {
                "schema_version": "fineart_step_evidence_v1",
                "sample_id": sample["sample_id"],
                "step_index": i,
                "source": sample["source"],
                "source_fps": fps,
                "action_frame_range_inclusive": [start, end - 1],
                "duration_ticks": end - start,
                "converted_commands": example["assistant"]["steps"][i],
                "before": observations[start],
                "after": observations[end],
                "recorded_action_equals_next_state": identical,
                "geometry_reference": audit["derivation"][i],
                "semantic_facts": [],
                "semantic_annotation_status": "not_annotated",
                "verification": {
                    "video_state_alignment": "passed",
                    "semantic_outcome": "unknown",
                    "controller_replay": "not_run",
                    "independent_sensor_gt": "unverified",
                },
            }
        )
    with (out / "transitions.jsonl").open("w") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    summary = {
        "status": "recorded_evidence_extracted",
        "sample_id": sample["sample_id"],
        "knots": knots,
        "boundary_frames": frames,
        "steps": len(records),
        "decoded_images": len(frames) * len(sample["current_images"]),
        "all_action_equals_next_state": all(
            r["recorded_action_equals_next_state"] for r in records
        ),
        "max_video_alignment_error_s": max(
            v["alignment_error_s"] for o in observations.values() for v in o["images"]
        ),
        "script_sha256": sha(Path(__file__)),
        "geometry_lock_sha256": sha(lock),
        "scope": (
            "Recorded demonstration only; equality is not independent "
            "physical outcome verification."
        ),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--geometry-lock",
        type=Path,
        default=DEFAULT_GEOMETRY_LOCK_PATH,
    )
    parser.add_argument("--knots", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--video-python", type=Path, default=Path(sys.executable))
    args = parser.parse_args()
    print(
        json.dumps(
            build(
                json.loads(args.sample.read_text()),
                args.assets,
                args.geometry_lock,
                args.knots,
                args.out,
                args.video_python,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
