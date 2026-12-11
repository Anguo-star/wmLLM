#!/usr/bin/env python3
"""Select FAST decision frames from a queue of local FineART Parquet files."""

import argparse
import hashlib
import json
import multiprocessing
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict, deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import dataclass
from functools import lru_cache
from itertools import islice, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from build_fineart_pilot import active_subtask, file_record

# Initial review thresholds. These describe recorded motion, not contact or success.
RULES = {
    "min_run_frames": 3,
    "grip_mm_s": 2.0,
    "move_mm_s": 15.0,
    "rotate_deg_s": 25.0,
    "turn_deg": 55.0,
    "max_segment_seconds": 0.4,
}
# Leave a margin for rounding of robot state in the serialized input.
FIT_LIMITS = {"position_mm": 2.8, "rotation_deg": 0.9, "carriage_mm": 0.09}
ROOT = Path(__file__).resolve().parents[2]


def runs(values):
    edges = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1, len(values)]
    return pairwise(edges)


def add_transitions(events, values, arm, names):
    previous = False if values.dtype == bool else 0
    for start, end in runs(values):
        value = values[start]
        if end - start >= RULES["min_run_frames"] and value != previous:
            events[int(start)].add(f"{arm}_{names[value]}")
            previous = value


def decision_windows(times, poses, carriages, subtask_times, fps):
    """Cut at transitions and bound long segments, keeping pause frames sparse."""
    events = defaultdict(set, {0: {"episode_start"}, len(times) - 1: {"episode_end"}})
    for timestamp in subtask_times:
        frame = int(np.searchsorted(times, timestamp))
        if frame < len(times):
            events[frame].add("subtask_boundary")
    active = np.zeros(len(times) - 1, dtype=bool)
    width = RULES["min_run_frames"]
    for arm, pose in poses.items():
        positions = 1000 * pose[:, :3, 3]
        velocity = np.diff(positions, axis=0) * fps
        speed = np.linalg.norm(velocity, axis=1)
        rotation = pose[:, :3, :3]
        trace = np.einsum("ijk,ijk->i", rotation[1:], rotation[:-1])
        angle = np.rad2deg(np.arccos(np.clip((trace - 1) / 2, -1, 1)))
        grip = np.diff(carriages[arm]) * fps
        grip_direction = np.where(abs(grip) >= RULES["grip_mm_s"], np.sign(grip), 0)
        moving = speed >= RULES["move_mm_s"]
        rotating = angle * fps >= RULES["rotate_deg_s"]
        add_transitions(
            events,
            grip_direction,
            arm,
            {1: "grip_open", -1: "grip_close", 0: "grip_stop"},
        )
        add_transitions(events, moving, arm, {True: "move_start", False: "pause"})
        add_transitions(
            events, rotating, arm, {True: "rotate_start", False: "rotate_stop"}
        )
        active |= moving | rotating | (grip_direction != 0)

        centers = np.arange(width, len(times) - width)
        before = positions[centers] - positions[centers - width]
        after = positions[centers + width] - positions[centers]
        before_size = np.linalg.norm(before, axis=1)
        after_size = np.linalg.norm(after, axis=1)
        minimum = RULES["move_mm_s"] * width / fps
        denominator = np.maximum(before_size * after_size, 1e-12)
        cosine = (before * after).sum(axis=1) / denominator
        sharp = (
            (before_size >= minimum)
            & (after_size >= minimum)
            & (cosine <= np.cos(np.deg2rad(RULES["turn_deg"])))
        )
        if len(sharp):
            for start, end in runs(sharp):
                if sharp[start]:
                    point = centers[start + int(np.argmin(cosine[start:end]))]
                    events[int(point)].add(f"{arm}_turn")

    boundaries = sorted(events)
    max_ticks = max(1, round(RULES["max_segment_seconds"] * fps))
    for start, end in pairwise(boundaries):
        if active[start:end].any():
            for frame in range(start + max_ticks, end, max_ticks):
                events[frame].add("duration_limit")
    boundaries = sorted(events)
    for index, start in enumerate(boundaries[:-1]):
        if events[start] == {"duration_limit"}:
            continue
        knots = []
        previous = start
        for next_index in range(index + 1, len(boundaries)):
            end = boundaries[next_index]
            if not active[previous:end].any():
                break
            knots.append(end - start)
            previous = end
            if any(
                reason == "subtask_boundary" or "_grip_" in reason
                for reason in events[end]
            ):
                break
        if knots:
            yield (
                start,
                {
                    "knots": knots,
                    "start_reasons": sorted(events[start]),
                    "end_reasons": [sorted(events[start + k]) for k in knots],
                },
            )


def fk_trajectory(joints, fk, mapping):
    poses = {arm: [] for arm in mapping["end_effector_links"]}
    for state in joints:
        q = fk.q_from_state(state)
        for arm, link in mapping["end_effector_links"].items():
            poses[arm].append(fk.frame_pose(q, link).copy())
    return {arm: np.asarray(value) for arm, value in poses.items()}


def joint_carriages(joints, mapping):
    return {
        arm: joints[:, mapping["order"].index(f"{arm}_gripper_finger")] * 1000
        for arm in mapping["end_effector_links"]
    }


def fit_window(decision, poses, carriages, profile):
    """Keep the longest fitting event prefix, or shorten its first segment."""
    from convert_fineart_actions import encode_segments

    original = decision["knots"]

    def fits(knots):
        end = knots[-1] + 1
        try:
            encoded = encode_segments(
                {arm: path[:end] for arm, path in poses.items()},
                knots,
                {arm: path[:end] for arm, path in carriages.items()},
                profile,
            )
        except ValueError:
            return False
        return all(
            errors[f"max_{key}"] <= limit
            for errors in encoded["errors_by_arm"].values()
            for key, limit in FIT_LIMITS.items()
        )

    if fits(original):
        return decision
    # Later steps cannot change the reconstruction of earlier steps.
    low, high = 0, len(original)
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(original[:middle]):
            low = middle
        else:
            high = middle
    if low:
        knots = original[:low]
        reasons = decision["end_reasons"][:low]
    else:
        knots = next(
            ([tick] for tick in range(original[0] - 1, 0, -1) if fits([tick])), None
        )
        if knots is None:
            return None
        reasons = [["path_fit_limit"]]
    return {
        **decision,
        "knots": knots,
        "end_reasons": reasons,
        "proposed_knots": original,
    }


def frames_at(container, stream, targets):
    """Match sorted timestamps while reading each video interval once."""
    import av

    frames = None
    for target in targets:
        try:
            if frames is None:
                container.seek(max(0, int(target / stream.time_base)), stream=stream)
                frames = (
                    frame
                    for frame in container.decode(stream)
                    if frame.time is not None
                )
                earlier, later = None, next(frames, None)
            while later is not None and later.time < target:
                earlier, later = later, next(frames, None)
        except av.FFmpegError as exc:
            frames = None
            yield None, None, str(exc)
            continue
        frame = min(
            (frame for frame in (earlier, later) if frame is not None),
            key=lambda frame: abs(frame.time - target),
            default=None,
        )
        error = abs(frame.time - target) if frame is not None else float("inf")
        if error > 1e-4:
            yield None, error, f"No frame near {target:.6f}; nearest error={error}"
        else:
            yield frame, error, None


def decode_images(jobs):
    """Write the four views of each matched frame in the PyAV environment."""
    import av

    directory = Path(jobs["directory"])
    result = [{"images": []} for _ in jobs["frames"]]
    for camera in jobs["cameras"]:
        pending = [
            (
                frames["index"],
                camera["video_origin_seconds"] + frames["timestamp"],
                decoded,
            )
            for frames, decoded in zip(jobs["frames"], result, strict=True)
            if "error" not in decoded
        ]
        if not pending:
            break
        name = camera["camera"].split(".")[-1]
        with av.open(camera["video_path"]) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            matches = frames_at(container, stream, (target for _, target, _ in pending))
            for (index, target, decoded), (frame, error, issue) in zip(
                pending, matches, strict=True
            ):
                if issue is not None:
                    decoded["error"] = f"{camera['camera']}: {issue}"
                    continue
                path = directory / f"f{index:06d}_{name}.jpg"
                frame.to_image().save(path, quality=92)
                decoded["images"].append(
                    {
                        **camera,
                        "path": str(path),
                        "requested_pts": target,
                        "decoded_pts": frame.time,
                        "error_seconds": error,
                    }
                )
    return result


def regular_frame_times(times, fps, dtype):
    if np.allclose(np.diff(times), 1 / fps, atol=2e-5, rtol=0):
        return True
    # Long float32 recordings can alternate between two rounded frame intervals.
    grid = (np.arange(len(times)) / fps).astype(dtype)
    return np.all(np.diff(times) > 0) and np.array_equal(times, grid)


def prepare_episode(example, table, out, fk, mapping, profile, video_python):
    from convert_fineart_actions import sha

    episode = example["episode_index"]
    source = example["source"]
    fps = example["action_target"]["fps"]
    if "dataset_root" in example:
        root = Path(example["dataset_root"])
        for camera in example["current_images"]:
            file_record(root, Path(camera["video_path"]), source["revision"])
    rows = table.sort_by("frame_index").to_pylist()
    times = np.asarray([r["timestamp"] for r in rows])
    timestamp_dtype = table.schema.field("timestamp").type.to_pandas_dtype()
    if (
        len(rows) < 2
        or len(rows) != example.get("expected_frames", len(rows))
        or not np.isfinite(fps)
        or fps <= 0
        or [r["frame_index"] for r in rows] != list(range(len(rows)))
        or not np.isfinite(times).all()
        or not regular_frame_times(times, fps, timestamp_dtype)
    ):
        raise ValueError(
            "Incomplete episode or timestamps inconsistent with metadata fps"
        )
    states = np.asarray([r["observation.state"] for r in rows])
    actions = np.asarray([r["action"] for r in rows])
    if (
        states.shape != (len(rows), 14)
        or actions.shape != states.shape
        or not np.isfinite(states).all()
        or not np.isfinite(actions).all()
    ):
        raise ValueError("Invalid 14-channel state/action data")
    poses = fk_trajectory(states, fk, mapping)
    carriage = joint_carriages(states, mapping)
    subtasks = {
        v["timestamp"]
        for row in rows
        for v in row["language_persistent"]
        if v.get("style") == "subtask" and v.get("content")
    }
    target_poses = fk_trajectory(actions, fk, mapping)
    target_carriages = joint_carriages(actions, mapping)
    cameras = [
        {key: camera[key] for key in ("camera", "video_path", "video_origin_seconds")}
        for camera in example["current_images"]
    ]
    image_dir = out / "images" / f"ep{episode:05d}"
    jobs = {"cameras": cameras, "directory": str(image_dir), "frames": []}
    batch = []
    fit_failures = []
    for start, proposed in decision_windows(times, poses, carriage, subtasks, fps):
        target_end = start + proposed["knots"][-1]
        window_poses = {
            arm: np.concatenate(
                (path[start : start + 1], target_poses[arm][start:target_end])
            )
            for arm, path in poses.items()
        }
        window_carriages = {
            arm: np.concatenate(
                (path[start : start + 1], target_carriages[arm][start:target_end])
            )
            for arm, path in carriage.items()
        }
        decision = fit_window(proposed, window_poses, window_carriages, profile)
        if decision is None:
            fit_failures.append(start)
            continue
        end = start + decision["knots"][-1]
        sample_id = f"ep{episode:05d}_f{start:06d}"
        jobs["frames"].append({"index": start, "timestamp": float(times[start])})
        batch.append(
            {
                "sample_id": sample_id,
                "episode_index": episode,
                "frame_index": start,
                "timestamp": float(times[start]),
                "task": example["task"],
                "source": source,
                "observation_state": states[start].tolist(),
                "active_subtask": active_subtask(
                    rows[start]["language_persistent"], times[start]
                ),
                "decision": decision,
                "action_target": {
                    "fps": fps,
                    "source_frame_indices": list(range(start, end)),
                    "source_timestamps": times[start:end].tolist(),
                    "values": actions[start:end].tolist(),
                },
            }
        )
    stats = {
        "eligible": len(batch) + len(fit_failures),
        "selected": len(batch),
        "fit_trimmed": sum("proposed_knots" in sample["decision"] for sample in batch),
        "fit_dropped": len(fit_failures),
        "fit_dropped_frames": fit_failures,
        "decode_dropped": 0,
    }
    if not batch:
        return batch, stats
    image_dir.mkdir(parents=True, exist_ok=True)
    worker = """import json, sys
sys.path.insert(0, sys.argv[1])
from build_fineart_event_manifest import decode_images
print(json.dumps(decode_images(json.load(sys.stdin))))
"""
    result = subprocess.run(
        [str(video_python), "-c", worker, str(Path(__file__).parent)],
        input=json.dumps(jobs),
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode:
        raise ValueError(
            f"Video decode failed: {result.stderr.strip().splitlines()[-1:]}"
        )
    accepted, decode_failures = [], {}
    for sample, decoded in zip(batch, json.loads(result.stdout), strict=True):
        if "error" in decoded:
            decode_failures[sample["frame_index"]] = decoded["error"]
            continue
        images = decoded["images"]
        for image in images:
            image["sha256"] = sha(Path(image["path"]))
        sample["current_images"] = images
        accepted.append(sample)
    stats.update(
        selected=len(accepted),
        decode_dropped=len(decode_failures),
        decode_errors=decode_failures,
    )
    return accepted, stats


def episode_catalog(root):
    """Locate the Parquet and synchronized video intervals from LeRobot metadata."""
    root = root.resolve()
    info = json.loads((root / "meta/info.json").read_text())
    marker = root / ".cache/huggingface/download/meta/info.json.metadata"
    revision = marker.read_text().splitlines()[0]
    cameras = [
        key for key, spec in info["features"].items() if spec["dtype"] == "video"
    ]
    fields = ["episode_index", "length", "tasks", "data/chunk_index", "data/file_index"]
    for camera in cameras:
        fields += [
            f"videos/{camera}/{name}"
            for name in ("chunk_index", "file_index", "from_timestamp")
        ]
    catalog = {}
    for path in sorted((root / "meta/episodes").glob("*/*.parquet")):
        for row in pq.read_table(path, columns=fields).to_pylist():
            episode = row["episode_index"]
            if episode in catalog:
                raise ValueError(f"Duplicate episode in source metadata: {episode}")
            data = info["data_path"].format(
                chunk_index=row["data/chunk_index"], file_index=row["data/file_index"]
            )
            views = []
            for camera in cameras:
                prefix = f"videos/{camera}"
                video = info["video_path"].format(
                    video_key=camera,
                    chunk_index=row[f"{prefix}/chunk_index"],
                    file_index=row[f"{prefix}/file_index"],
                )
                views.append(
                    {
                        "camera": camera,
                        "video_path": str(root / video),
                        "video_origin_seconds": float(row[f"{prefix}/from_timestamp"]),
                    }
                )
            catalog[episode] = {
                "episode_index": episode,
                "task": row["tasks"][0],
                "dataset_root": str(root),
                "expected_frames": row["length"],
                "current_images": views,
                "source": {"revision": revision, "data_path": str(root / data)},
                "action_target": {"fps": info["fps"]},
            }
    return catalog


@lru_cache(maxsize=1)
def geometry(assets, profile_path):
    from convert_fineart_actions import load_fk, validate_fineart_profile
    from robot_profile import DEFAULT_GEOMETRY_LOCK_PATH, load_profile

    fk, mapping = load_fk(assets, DEFAULT_GEOMETRY_LOCK_PATH)
    profile = load_profile(profile_path)
    validate_fineart_profile(profile, mapping, fk)
    return fk, mapping, profile


def init_worker():
    import cv2

    cv2.setNumThreads(1)
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def write_json(path, data):
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def file_state_dir(root, path):
    return root / hashlib.sha256(path.encode()).hexdigest()[:20]


def load_file(path, sources):
    source = sources[0]
    if "dataset_root" in source:
        file_record(
            Path(source["dataset_root"]), Path(path), source["source"]["revision"]
        )
    table = pq.read_table(
        path,
        filters=[("episode_index", "in", [s["episode_index"] for s in sources])],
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
    return table.sort_by("episode_index") if np.any(ids[1:] < ids[:-1]) else table


def stage_file(path, sources, work_dir):
    """Read Parquet once and save one memory-mappable Arrow batch per episode."""
    try:
        table = load_file(path, sources)
    except (ValueError, FileNotFoundError) as error:
        return str(error)

    ids = table["episode_index"].to_numpy()
    with pa.ipc.new_file(str(work_dir / "episodes.arrow"), table.schema) as writer:
        for source in sources:
            episode = source["episode_index"]
            start = int(np.searchsorted(ids, episode))
            end = int(np.searchsorted(ids, episode, side="right"))
            batches = table.slice(start, end - start).combine_chunks().to_batches()
            batch = (
                batches[0] if batches else pa.RecordBatch.from_pylist([], table.schema)
            )
            writer.write_batch(batch)
    return None


def sample_episode(
    source, batch_index, out, work_dir, assets, profile_path, video_python
):
    episode = source["episode_index"]
    robot = geometry(assets, profile_path)
    with pa.memory_map(str(work_dir / "episodes.arrow")) as staged:
        batch = pa.ipc.open_file(staged).get_batch(batch_index)
        table = pa.Table.from_batches([batch])
        try:
            samples, stats = prepare_episode(source, table, out, *robot, video_python)
        except (ValueError, FileNotFoundError) as error:
            write_json(work_dir / f"{episode}.json", {"error": str(error)})
            return

    tags = Counter()
    with (work_dir / f"{episode}.jsonl").open("w") as manifest:
        for sample in samples:
            tags.update(sample["decision"]["start_reasons"])
            manifest.write(json.dumps(sample, allow_nan=False) + "\n")
    write_json(work_dir / f"{episode}.json", {"counts": stats, "start_reasons": tags})


def write_file_manifest(path, sources, state_dir, work_dir, source_error):
    """Merge completed episode fragments in source order and checkpoint the file."""
    state_dir.mkdir(parents=True, exist_ok=True)
    counts, tags, rejected = {}, Counter(), {}
    manifest_partial = state_dir / "manifest.jsonl.partial"
    with manifest_partial.open("w") as manifest:
        for source in sources:
            episode = source["episode_index"]
            if source_error is not None:
                rejected[episode] = source_error
                continue
            result = json.loads((work_dir / f"{episode}.json").read_text())
            if "error" in result:
                rejected[episode] = result["error"]
                continue
            counts[episode] = result["counts"]
            tags.update(result["start_reasons"])
            with (work_dir / f"{episode}.jsonl").open() as fragment:
                shutil.copyfileobj(fragment, manifest)
    manifest_partial.replace(state_dir / "manifest.jsonl")
    result = {
        "source_file": path,
        "episodes": counts,
        "start_reasons": tags,
        "rejected": rejected,
    }
    write_json(state_dir / "sampled.json", result)


def fast_directory(out, path):
    source = Path(path)
    return out.parent / "fast" / source.parent.name / source.stem


def run_validation_stages(manifest, destination, settings, log):
    assets, video_python, profile_path, model, prompt = settings
    env = {
        **os.environ,
        "WM_GEOMETRY_PYTHON": sys.executable,
        "WM_SWIFT_PYTHON": str(video_python),
        "WM_ROBOT_PROFILE": str(profile_path),
        "WM_FAST_ALLOW_EMPTY": "1",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "ARROW_IO_THREADS": "1",
    }
    result = subprocess.run(
        [
            "bash",
            str(ROOT / "tools/data/run_fineart_fast_pipeline.sh"),
            str(manifest),
            str(assets),
            str(model),
            str(destination),
            "--resume",
            "--manifest-knots",
            "--system-file",
            str(prompt),
            "--max-position-mm",
            "3",
            "--max-rotation-deg",
            "1",
            "--max-carriage-mm",
            "0.1",
        ],
        stdout=log,
        stderr=subprocess.STDOUT,
        check=False,
        env=env,
    )
    return result.returncode


@dataclass
class FileJob:
    path: str
    sources: list
    out: Path
    state_dir: Path
    settings: tuple
    work_dir: Path
    episodes_left: int


def episode_tasks(job):
    assets, video_python, profile_path, _, _ = job.settings
    for index, source in enumerate(job.sources):
        yield (
            sample_episode,
            (
                source,
                index,
                job.out,
                job.work_dir,
                assets,
                profile_path,
                video_python,
            ),
        )


def finish_file(job, source_error):
    if not (job.state_dir / "sampled.json").is_file():
        write_file_manifest(
            job.path, job.sources, job.state_dir, job.work_dir, source_error
        )
    destination = fast_directory(job.out, job.path)
    log_path = job.state_dir / "pipeline.log"
    with log_path.open("a") as log:
        code = run_validation_stages(
            job.state_dir / "manifest.jsonl", destination, job.settings, log
        )
    return job.path, code, log_path


def run_files(jobs, workers):
    """Schedule Parquet reads, episodes, and final validation in one process pool."""
    ready = deque()

    def queue_task(job, action, *args):
        ready.append((job, iter(((action, args),))))

    def start_file(file_data):
        path, sources, out, state_dir, settings = file_data
        work_dir = Path(scratch) / state_dir.name
        work_dir.mkdir()
        job = FileJob(path, sources, out, state_dir, settings, work_dir, len(sources))
        if (state_dir / "sampled.json").is_file():
            queue_task(job, finish_file, job, None)
        else:
            queue_task(job, stage_file, path, sources, work_dir)

    with (
        TemporaryDirectory(prefix="fineart-episodes-") as scratch,
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_worker,
        ) as pool,
    ):
        for file_data in islice(jobs, workers):
            start_file(file_data)
        pending = {}
        while ready or pending:
            while ready and len(pending) < workers:
                job, tasks = ready.popleft()
                task = next(tasks, None)
                if task is not None:
                    action, args = task
                    pending[pool.submit(action, *args)] = job, action
                    ready.append((job, tasks))
            if not pending:
                break
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                job, action = pending.pop(future)
                result = future.result()
                if action is stage_file:
                    if result is None:
                        ready.append((job, episode_tasks(job)))
                    else:
                        queue_task(job, finish_file, job, result)
                elif action is sample_episode:
                    job.episodes_left -= 1
                    if job.episodes_left == 0:
                        queue_task(job, finish_file, job, None)
                else:
                    shutil.rmtree(job.work_dir)
                    yield result
                    file_data = next(jobs, None)
                    if file_data is not None:
                        start_file(file_data)


def main():
    from convert_fineart_actions import sha, system_prompt
    from robot_profile import (
        DEFAULT_GEOMETRY_LOCK_PATH,
        DEFAULT_PROFILE_PATH,
        load_profile,
        matches_profile_digest,
    )

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--pilot-manifest", type=Path)
    source.add_argument("--dataset-root", type=Path)
    parser.add_argument("--parquet-list", type=Path)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--video-python", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--episodes", nargs="+", type=int)
    parser.add_argument(
        "--workers", type=int, default=160, help="Total process pool capacity"
    )
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--robot-profile", type=Path, default=DEFAULT_PROFILE_PATH)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("Require at least one worker")
    if args.parquet_list and not args.dataset_root:
        parser.error("A Parquet list requires --dataset-root")
    if args.dataset_root:
        by_episode = episode_catalog(args.dataset_root)
        if args.parquet_list:
            root = args.dataset_root.resolve()
            listed = [
                str(root / line) for line in args.parquet_list.read_text().splitlines()
            ]
            selected = set(listed)
            known = {record["source"]["data_path"] for record in by_episode.values()}
            if not selected or len(listed) != len(selected) or selected - known:
                parser.error(
                    "The Parquet list must contain distinct files in the catalog"
                )
            by_episode = {
                episode: record
                for episode, record in by_episode.items()
                if record["source"]["data_path"] in selected
            }
    else:
        by_episode = {}
        with args.pilot_manifest.open() as stream:
            for value in map(json.loads, stream):
                by_episode.setdefault(
                    value["episode_index"],
                    {
                        "episode_index": value["episode_index"],
                        "task": value["task"],
                        "source": value["source"],
                        "action_target": {"fps": value["action_target"]["fps"]},
                        "current_images": [
                            {
                                key: camera[key]
                                for key in (
                                    "camera",
                                    "video_path",
                                    "video_origin_seconds",
                                )
                            }
                            for camera in value["current_images"]
                        ],
                    },
                )
    episodes = args.episodes or sorted(by_episode)
    if len(set(episodes)) != len(episodes) or set(episodes) - by_episode.keys():
        parser.error("Supply distinct episode IDs present in the source catalog")
    if not episodes:
        parser.error("The input contains no episodes")
    files = defaultdict(list)
    for episode in sorted(episodes):
        record = by_episode[episode]
        files[record["source"]["data_path"]].append(record)
    paths = sorted(files)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    file_state = out / "files"
    if len({fast_directory(out, path) for path in paths}) != len(paths):
        raise SystemExit("Parquet files must have distinct chunk and file names")
    prompt = out.parent / "fast/system_prompt.txt"
    prompt_text = system_prompt(load_profile(args.robot_profile), variable_steps=True)
    queue_file = out / "file_queue.json"
    queue = {
        "sampling_version": 1,
        "rules": RULES,
        "fit_limits": FIT_LIMITS,
        "sampler_sha256": sha(Path(__file__)),
        "system_sha256": hashlib.sha256(prompt_text.encode()).hexdigest(),
        "template_model": str(args.model.resolve()),
        "template_config_sha256": sha(args.model / "config.json"),
        "profile_sha256": sha(args.robot_profile),
        "geometry_lock_sha256": sha(DEFAULT_GEOMETRY_LOCK_PATH),
        "files": [{"path": path, "episodes": files[path]} for path in paths],
    }
    if queue_file.is_file():
        saved = json.loads(queue_file.read_text())
        saved.setdefault("sampling_version", 1)
        # Scheduling changes can resume a batch if the actual recipe is identical.
        saved["sampler_sha256"] = queue["sampler_sha256"]
        if saved.get("profile_sha256") != queue["profile_sha256"] and matches_profile_digest(
            args.robot_profile.read_bytes(), saved.get("profile_sha256")
        ):
            saved["profile_sha256"] = queue["profile_sha256"]
        if queue != saved:
            raise SystemExit(
                "Input queue or processing settings differ from the saved batch"
            )
    else:
        if (out / "manifest.jsonl").exists():
            raise SystemExit(
                "This batch predates file checkpoints; use a new output directory"
            )
        write_json(queue_file, queue)
    prompt.parent.mkdir(parents=True, exist_ok=True)
    if prompt.is_file():
        if prompt.read_text(encoding="utf-8") != prompt_text:
            raise SystemExit(
                "The batch system prompt does not match the current configuration"
            )
    else:
        prompt.write_text(prompt_text, encoding="utf-8")
    pending = [
        path
        for path in paths
        if not (fast_directory(out, path) / "pipeline_complete.json").is_file()
    ]
    workers = min(args.workers, sum(len(files[path]) for path in pending))
    print(
        f"Queued {len(pending)} of {len(paths)} Parquet files with {workers} shared worker(s)",
        flush=True,
    )
    failed = {}
    if pending:
        settings = (
            args.assets,
            args.video_python,
            args.robot_profile,
            args.model,
            prompt,
        )
        jobs = (
            (path, files[path], out, file_state_dir(file_state, path), settings)
            for path in pending
        )
        for path, code, log in run_files(jobs, workers):
            if code:
                failed[path] = str(log)
                print(f"{path}: validation failed; see {log}", flush=True)
            else:
                print(
                    f"{path}: {fast_directory(out, path) / 'candidates.jsonl'}",
                    flush=True,
                )
    outputs = {}
    for path in paths:
        destination = fast_directory(out, path)
        marker = destination / "pipeline_complete.json"
        if marker.is_file():
            summary = json.loads(marker.read_text())
            outputs[path] = {
                "jsonl": str(destination / "candidates.jsonl"),
                "status": summary["status"],
                "rows": summary["exported"],
            }
    write_json(out.parent / "fast/index.json", {"files": outputs, "unfinished": failed})
    if failed:
        raise SystemExit(f"{len(failed)} Parquet files are unfinished; use --resume")


if __name__ == "__main__":
    main()
