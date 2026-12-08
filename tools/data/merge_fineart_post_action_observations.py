#!/usr/bin/env python3
"""Attach recorded action-end observations to the existing FineART FAST JSONL."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import lru_cache
import hashlib
from itertools import zip_longest
import json
import math
import os
from pathlib import Path
from shutil import copyfile


FIELD = "post_action_observations"
CAMERAS = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
METADATA = ("summary.json", "pipeline_complete.json")


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()


def digest(path):
    checksum = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_bytes(json_bytes(value) + b"\n")
    partial.replace(path)


def lines(path):
    with path.open("rb", buffering=1024 * 1024) as stream:
        yield from stream


def under(path, component):
    parts = Path(path).parts
    return Path(*parts[parts.index(component):])


@lru_cache(maxsize=48)
def filenames(directory):
    try:
        return set(os.listdir(directory))
    except FileNotFoundError:
        return set()


def jpeg_path(value, root, target, original):
    path = Path(value)
    if path.is_absolute() or ".." in path.parts or path.suffix.lower() != ".jpg":
        raise ValueError(f"Invalid JPEG path: {value}")
    expected = "runs" if root == "dataset" else "images" if root == "evidence" else None
    if not path.parts or path.parts[0] != expected:
        raise ValueError(f"Unexpected image root: {root}, {value}")
    if root == "evidence":
        path = Path("annotation_evidence") / path
    names = filenames(target / path.parent)
    if path.name not in names:
        if root != "dataset" or not (original / path).is_file():
            raise ValueError(f"Missing JPEG: {path}")
        # A previous rsync may have stopped inside an existing episode directory.
        destination = target / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        partial = destination.with_suffix(f".jpg.{os.getpid()}.partial")
        copyfile(original / path, partial)
        partial.replace(destination)
        names.add(path.name)
    return str(path)


def merge_record(line, audit, source, target, original):
    if hashlib.sha256(line).hexdigest() != audit["record_sha256"]:
        raise ValueError("Original training row does not match its audit")
    record = json.loads(line)
    if set(record) != {"messages", "images"} or line[-1:] != b"}":
        raise ValueError("Unexpected original FAST record shape")
    if source["sample_id"] != audit["sample_id"]:
        raise ValueError("Evidence sample ID does not match its audit")
    answer = json.loads(record["messages"][-1]["content"])
    steps = source["steps"]
    if (not steps or [s["action"] for s in steps] != answer["steps"]
            or source["subtask"] != answer["progress"]):
        raise ValueError("Evidence actions or subtask do not match the original")
    if len(record["images"]) != len(CAMERAS):
        raise ValueError("Expected four decision images")
    for path in record["images"]:
        jpeg_path(under(path, "runs"), "dataset", target, original)

    previous = steps[0]["before"]
    start = audit["observation_frame"]
    if previous["frame_index"] != start:
        raise ValueError("Initial observation does not match the audit")
    observations = []
    for index, (step, knot) in enumerate(zip(steps, audit["knots"], strict=True)):
        after = step["after"]
        frame, time = after["frame_index"], after["timestamp_s"]
        if (step["step_index"] != index or step["before"] != previous or frame != start + knot
                or frame <= previous["frame_index"] or not math.isfinite(time)
                or time <= previous["timestamp_s"]):
            raise ValueError(f"Invalid after-action boundary for step {index}")
        views = {im["camera"].rsplit(".", 1)[-1]: im for im in after["images"]}
        if len(after["images"]) != len(CAMERAS) or set(views) != set(CAMERAS):
            raise ValueError("Expected four after-action camera views")
        images = [jpeg_path(views[camera]["path"], views[camera]["root"], target, original)
                  for camera in CAMERAS]
        observations.append({"frame_index": frame, "timestamp_s": time, "images": images})
        previous = after
    value = {"sample_id": source["sample_id"], "steps": observations}
    # Preserve the original training object byte-for-byte before appending the new field.
    return line[:-1] + b',"' + FIELD.encode() + b'":' + json_bytes(value) + b"}\n"


@dataclass(frozen=True)
class Job:
    source: Path
    target: Path
    source_root: Path
    target_root: Path
    stage: Path
    evidence: Path
    rows: int


def expected_jobs(source, target):
    evidence = target / "annotation_evidence"
    staging = evidence / ".post_action_staging"
    for config in read(source / "groups.json")["groups"]:
        group = source / "runs" / f"group-{config['group']}"
        index = group / "fast/index.json"
        listing = read(index)
        if listing["unfinished"] or len(listing["files"]) != config["files"]:
            raise ValueError(f"Incomplete FAST source index: {index}")
        for meta in listing["files"].values():
            if meta["status"] != "data_path_verified":
                raise ValueError(f"Unverified FAST shard: {meta}")
            if not meta["rows"]:
                continue
            relative = under(meta["jsonl"], "runs")
            if relative.parts[:3] != ("runs", group.name, "fast"):
                raise ValueError(f"Shard outside its indexed group: {relative}")
            key = Path(group.name, *relative.parts[3:-1])
            yield Job(source / relative, target / relative, source, target, staging / key,
                      evidence / "jsonl" / key.with_suffix(".jsonl"), meta["rows"])


def stage_shard(job):
    ready = job.stage / "receipt.json"
    candidate = job.stage / "candidates.jsonl"
    if ready.is_file():
        return read(ready)
    job.stage.mkdir(parents=True, exist_ok=True)
    published_hash = read(job.source.with_name("pipeline_complete.json"))["files_sha256"]["candidates.jsonl"]
    audits = (row for row in map(json.loads, lines(job.source.with_name("audit.jsonl")))
              if row.get("export_line") is not None)
    old_hash, new_hash = hashlib.sha256(), hashlib.sha256()
    partial = candidate.with_suffix(".jsonl.partial")
    count = 0
    with partial.open("wb", buffering=1024 * 1024) as stream:
        for count, (raw, audit, after) in enumerate(
                zip_longest(lines(job.source), audits, map(json.loads, lines(job.evidence))), 1):
            if raw is None or audit is None or after is None or audit["export_line"] != count:
                raise ValueError(f"{job.source}: source and observations do not align at row {count}")
            try:
                merged = merge_record(raw.rstrip(b"\n"), audit, after, job.target_root, job.source_root)
            except (KeyError, ValueError, OSError) as error:
                raise ValueError(f"{job.source}: {audit['sample_id']}: {error}") from error
            old_hash.update(raw)
            new_hash.update(merged)
            stream.write(merged)
    if count != job.rows or old_hash.hexdigest() != published_hash:
        raise ValueError(f"{job.source}: row count or published checksum changed")
    partial.replace(candidate)
    receipt = {"rows": count, "original_sha256": published_hash, "merged_sha256": new_hash.hexdigest()}
    write(ready, receipt)
    return receipt


def check_publish(job, receipt):
    current = digest(job.target)
    original, merged = receipt["original_sha256"], receipt["merged_sha256"]
    stage = job.stage / "candidates.jsonl"
    if current not in {original, merged}:
        raise ValueError(f"Target differs from the original and the staged version: {job.target}")
    if current == original and (not stage.is_file() or digest(stage) != merged):
        raise ValueError(f"Staged JSONL missing or invalid: {stage}")
    for name in METADATA:
        hashes = read(job.target.with_name(name))["files_sha256"]
        if hashes["candidates.jsonl"] not in {original, merged}:
            raise ValueError(f"Unrecognized checksum in {job.target.with_name(name)}")
    return current == merged


def publish(job, receipt, already_merged):
    if not already_merged:
        (job.stage / "candidates.jsonl").replace(job.target)
    for name in METADATA:
        path = job.target.with_name(name)
        metadata = read(path)
        metadata["files_sha256"]["candidates.jsonl"] = receipt["merged_sha256"]
        write(path, metadata)


def check_installed(job, receipt):
    merged = receipt["merged_sha256"]
    return check_publish(job, receipt) and all(
        read(job.target.with_name(name))["files_sha256"]["candidates.jsonl"] == merged
        for name in METADATA
    )


def remove_sidecars(jobs, marker, summary):
    for job in jobs:
        job.evidence.unlink(missing_ok=True)
    write(marker, {**summary, "sidecars_removed": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Original FAST dataset, kept read-only")
    parser.add_argument("target", type=Path, help="Local copy to update in place")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--publish", action="store_true", help="Replace the original JSONL after staging and verification")
    parser.add_argument("--remove-sidecars", action="store_true", help="After publish, remove only the consumed evidence JSONL")
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or args.workers < 1 or (args.remove_sidecars and not args.publish):
        parser.error("Use separate source and target directories, positive workers, and --publish for cleanup")
    evidence = target / "annotation_evidence"
    marker = evidence / "post_action_observations.complete.json"
    jobs = list(expected_jobs(source, target))
    if not jobs or len({job.target for job in jobs}) != len(jobs):
        raise ValueError("Empty or duplicated FAST shard inventory")
    missing = [str(job.evidence) for job in jobs if not job.evidence.is_file()]
    summary = {"shards": len(jobs), "rows": sum(job.rows for job in jobs)}
    if marker.is_file():
        done = read(marker)
        if any(done.get(key) != value for key, value in summary.items()):
            raise ValueError("Completion marker does not match the current source inventory")
        if args.remove_sidecars and not done["sidecars_removed"]:
            remove_sidecars(jobs, marker, done)
        print(marker.read_text())
        return
    if missing:
        raise SystemExit(f"Evidence not complete: {len(missing)} of {len(jobs)} shards missing")

    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        receipts = []
        for i, receipt in enumerate(pool.map(stage_shard, jobs), 1):
            receipts.append(receipt)
            if i % 10 == 0 or i == len(jobs):
                print(f"Staged and checked {i}/{len(jobs)} shards", flush=True)
        if not args.publish:
            return
        checked = list(pool.map(check_publish, jobs, receipts))
        for job, receipt, already_merged in zip(jobs, receipts, checked, strict=True):
            publish(job, receipt, already_merged)
    # Verify every installed shard before removing the intermediate JSONL.
    with ProcessPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        if not all(pool.map(check_installed, jobs, receipts)):
            raise RuntimeError("One or more installed shards failed final verification")
    done = {**summary, "status": "complete", "field": FIELD,
            "camera_order": CAMERAS, "sidecars_removed": False}
    write(marker, done)
    if args.remove_sidecars:
        remove_sidecars(jobs, marker, done)
    print(marker.read_text())


if __name__ == "__main__":
    main()
