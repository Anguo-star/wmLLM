#!/usr/bin/env python3
"""Batch-export prepared FineART windows as review-only Swift FAST JSONL."""

import argparse
import hashlib
import json
import math
import os
from array import array
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from convert_fineart_actions import (
    FineARTSourceReader,
    convert_sample,
    load_fk,
    sha,
    system_prompt,
    validate_sample,
    verify_source,
)
from fineart_action_protocol import parse_response, serialize_response, validate_context
from robot_profile import (
    DEFAULT_GEOMETRY_LOCK_PATH,
    DEFAULT_PROFILE,
    DEFAULT_PROFILE_PATH,
    PROTOCOL_ID,
    load_profile,
    profile_hash,
    profile_identity,
)


def swift_record(example: dict, profile=DEFAULT_PROFILE) -> dict:
    """Only current input and final assistant supervision enter the training shape."""
    payload = {
        key: value for key, value in example["user"].items() if key != "current_images"
    }
    images = example["image_paths"]
    cameras = list(example["user"]["current_images"])
    if len(cameras) != 4 or len(images) != 4:
        raise ValueError("Exactly four current images are required")
    user = "\n".join(f"{camera}: <image>" for camera in cameras)
    user += "\n" + json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    assistant = serialize_response(example["assistant"], profile)
    validate_context(parse_response(assistant, profile), payload, profile)
    if parse_response(assistant, profile) != example["assistant"]:
        raise ValueError("Action round-trip changed the response")
    if user.count("<image>") != 4 or "<think>" in assistant or "</think>" in assistant:
        raise ValueError("Unexpected template tokens in sample")
    return {
        "messages": [
            {"role": "system", "content": example["system"]},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        ],
        "images": images,
    }


def quality_metrics(audit: dict) -> dict:
    return {
        "position_mm": max(
            v["max_position_mm"] for v in audit["errors_by_arm"].values()
        ),
        "rotation_deg": max(
            v["max_rotation_deg"] for v in audit["errors_by_arm"].values()
        ),
        "carriage_mm": max(
            v["max_carriage_mm"] for v in audit["errors_by_arm"].values()
        ),
    }


def quality_reasons(metrics: dict, limits: dict) -> list[str]:
    return [
        f"{key}={value:.6g} exceeds {limits[key]:.6g}"
        for key, value in metrics.items()
        if not math.isfinite(value) or value > limits[key]
    ]


def write_row(file, row: dict) -> None:
    file.write(
        json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        + "\n"
    )


def export_batch(
    manifest: Path,
    out: Path,
    fk,
    mapping: dict,
    knots: list[int] | None,
    limits: dict,
    limit: int = 0,
    profile=DEFAULT_PROFILE,
    system_file: Path | None = None,
    *,
    resume: bool = False,
) -> dict:
    """Quarantine invalid rows; publish data files only after processing finishes."""
    if limit < 0 or any(not math.isfinite(x) or x <= 0 for x in limits.values()):
        raise ValueError("Invalid limit or quality thresholds")
    if resume and (out / "pipeline_complete.json").exists():
        raise FileExistsError(f"Output is already verified: {out}")
    out.mkdir(parents=True, exist_ok=resume)
    shared_system = (
        None if knots is not None else system_prompt(profile, variable_steps=True)
    )
    if shared_system is not None:
        prompt_path = out / "system_prompt.txt"
        for configured_prompt in (
            system_file,
            prompt_path if prompt_path.exists() else None,
        ):
            if (
                configured_prompt is not None
                and configured_prompt.read_text(encoding="utf-8") != shared_system
            ):
                raise ValueError(
                    "Shared system file differs from the configured prompt"
                )
        if not prompt_path.exists():
            if system_file is None:
                prompt_path.write_text(shared_system, encoding="utf-8")
            else:
                prompt_path.symlink_to(os.path.relpath(system_file, out))
    seen, episodes = set(), set()
    counts = Counter(
        {
            key: 0
            for key in (
                "examined",
                "source_verified",
                "protocol_roundtrip_passed",
                "exported",
                "quality_rejected",
                "invalid",
            )
        }
    )
    tasks = {}
    measured = {key: array("d") for key in limits}
    source_reader = FineARTSourceReader(mapping)
    with (
        (out / "candidates.jsonl.partial").open("w") as accepted,
        (out / "audit.jsonl.partial").open("w") as audits,
        (out / "rejected.jsonl.partial").open("w") as rejected,
        manifest.open() as source,
    ):
        for line_number, line in enumerate(source, 1):
            if limit and counts["examined"] >= limit:
                break
            counts["examined"] += 1
            sample, stage = {}, "source_validation"
            task = None
            try:
                sample = json.loads(line)
                identity = (sample["episode_index"], sample["frame_index"])
                if identity in seen:
                    raise ValueError("Duplicate episode/frame in manifest")
                seen.add(identity)
                episodes.add(sample["episode_index"])
                task = tasks.setdefault(sample["task"], Counter())
                task["examined"] += 1
                if (knots is None) != ("decision" in sample):
                    raise ValueError(
                        "Event and fixed-window manifests require different modes"
                    )
                row_knots = sample["decision"]["knots"] if knots is None else knots
                validate_sample(sample, row_knots)
                verification = verify_source(
                    sample, row_knots[-1], mapping, reader=source_reader
                )
                for item in sample["current_images"]:
                    image = cv2.imread(item["path"])
                    if image is None or image.shape[:2] != (360, 640):
                        raise ValueError("Current image does not decode to 640x360")
                counts["source_verified"] += 1
                stage = "conversion"
                example, audit = convert_sample(sample, fk, mapping, row_knots, profile)
                stage = "protocol_validation"
                record = swift_record(example, profile)
                if shared_system is not None:
                    if record["messages"][0]["content"] != shared_system:
                        raise ValueError("Inconsistent system prompt in event batch")
                    del record["messages"][0]
                metrics = quality_metrics(audit)
                reasons = quality_reasons(metrics, limits)
                for key, values in measured.items():
                    values.append(metrics[key])
                counts["protocol_roundtrip_passed"] += 1
                audit.update(
                    {
                        "manifest_line": line_number,
                        "task": sample["task"],
                        "source_verification": verification,
                        "metrics": metrics,
                        "quality_reasons": reasons,
                        "export_line": None,
                    }
                )
                if reasons:
                    counts["quality_rejected"] += 1
                    task["quality_rejected"] += 1
                    write_row(
                        rejected,
                        {
                            "sample_id": sample["sample_id"],
                            "stage": "quality",
                            "manifest_line": line_number,
                            "reasons": reasons,
                        },
                    )
                else:
                    counts["exported"] += 1
                    task["exported"] += 1
                    audit["export_line"] = counts["exported"]
                    audit["record_sha256"] = hashlib.sha256(
                        json.dumps(
                            record,
                            ensure_ascii=False,
                            separators=(",", ":"),
                            allow_nan=False,
                        ).encode()
                    ).hexdigest()
                    write_row(accepted, record)
                write_row(audits, audit)
            except (ValueError, TypeError, KeyError, OSError) as error:
                counts["invalid"] += 1
                if task is not None:
                    task["invalid"] += 1
                write_row(
                    rejected,
                    {
                        "sample_id": sample.get("sample_id")
                        if isinstance(sample, dict)
                        else None,
                        "manifest_line": line_number,
                        "stage": stage,
                        "reasons": [str(error)],
                    },
                )
    for name in ("candidates.jsonl", "audit.jsonl", "rejected.jsonl"):
        (out / (name + ".partial")).rename(out / name)
    distributions = (
        {
            key: {
                label: float(np.percentile(values, q))
                for label, q in [("median", 50), ("p95", 95), ("max", 100)]
            }
            for key, values in measured.items()
        }
        if counts["protocol_roundtrip_passed"]
        else {}
    )
    return {
        "status": "review_only_not_training_release",
        "protocol_id": PROTOCOL_ID,
        "action_profile": profile_identity(profile),
        "robot_profile_sha256": profile_hash(profile),
        "counts": dict(counts),
        "task_count": len(tasks),
        "episode_count": len(episodes),
        "by_task": {key: dict(value) for key, value in tasks.items()},
        "knots": knots,
        "review_limits_not_robot_safety_limits": limits,
        "metrics_all_converted": distributions,
        "manifest_sha256": sha(manifest),
        "files_sha256": {
            name: sha(out / name)
            for name in (
                "candidates.jsonl",
                "audit.jsonl",
                "rejected.jsonl",
                *(["system_prompt.txt"] if shared_system is not None else []),
            )
        },
        "source_code_sha256": {
            name: sha(Path(__file__).with_name(name))
            for name in (
                "export_fineart_fast_jsonl.py",
                "convert_fineart_actions.py",
                "fineart_action_protocol.py",
                "robot_profile.py",
            )
        },
        "split": "pilot_review_only; no train/eval split assigned",
        "not_verified": [
            "physical gripper execution",
            "IK/collisions/control replay",
            "task success",
            "9B inference latency",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument(
        "--geometry-lock",
        type=Path,
        default=DEFAULT_GEOMETRY_LOCK_PATH,
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--resume", action="store_true", help="Reuse an unfinished output directory"
    )
    parser.add_argument("--system-file", type=Path)
    segmentation = parser.add_mutually_exclusive_group()
    segmentation.add_argument("--knots", type=int, nargs="+", default=[6])
    segmentation.add_argument("--manifest-knots", action="store_true")
    parser.add_argument(
        "--limit", type=int, default=0, help="0 processes the prepared manifest"
    )
    parser.add_argument("--max-position-mm", type=float, required=True)
    parser.add_argument("--max-rotation-deg", type=float, required=True)
    parser.add_argument("--max-carriage-mm", type=float, required=True)
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    profile = load_profile(args.robot_profile)
    fk, mapping = load_fk(args.assets, args.geometry_lock)
    limits = {
        "position_mm": args.max_position_mm,
        "rotation_deg": args.max_rotation_deg,
        "carriage_mm": args.max_carriage_mm,
    }
    summary = export_batch(
        args.manifest,
        args.out,
        fk,
        mapping,
        None if args.manifest_knots else args.knots,
        limits,
        args.limit,
        profile,
        args.system_file,
        resume=args.resume,
    )
    summary["geometry_lock_sha256"] = sha(args.geometry_lock)
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
