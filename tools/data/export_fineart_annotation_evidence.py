#!/usr/bin/env python3
"""Export before/action/after review evidence from existing FineART FAST rows.

Image paths are relative to either the input dataset or the evidence output, as
specified by each image's root field. These records contain no outcome labels.
Re-running skips shards whose JSONL was completely and atomically published.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, replace
from itertools import groupby, islice, zip_longest
import json
import os
from pathlib import Path

import av

from build_fineart_event_manifest import frames_at


def rows(path):
    with path.open(encoding="utf-8", buffering=1024 * 1024) as stream:
        for line in stream:
            yield json.loads(line)


def relative_from(path, directory):
    parts = Path(path).parts
    return Path(*parts[parts.index(directory):])


@dataclass(frozen=True)
class Shard:
    dataset: Path
    video_root: Path
    output: Path
    group: str
    manifest: Path
    candidates: Path
    expected: int
    limit: int = 0

    @property
    def name(self):
        return Path(self.group, self.candidates.parent.parent.name, self.candidates.parent.name)


def discover(dataset, video_root, output, groups):
    for group in groups:
        base = dataset / "runs" / group
        with (base / "fast/index.json").open(encoding="utf-8") as stream:
            index = json.load(stream)
        if index["unfinished"] or not index["files"]:
            raise ValueError(f"{group} has an incomplete FAST index")
        manifests = {}
        for path in (base / "events/files").glob("*/manifest.jsonl"):
            first = next(rows(path), None)
            if first is not None:
                manifests[relative_from(first["source"]["data_path"], "data").parts[-2:]] = path
        for source, record in sorted(index["files"].items()):
            if record["status"] != "data_path_verified":
                raise ValueError(f"Incomplete FAST shard: {source}")
            relative = relative_from(source, "data").parts[-2:]
            candidates = base / relative_from(record["jsonl"], "fast")
            if record["rows"]:
                yield Shard(dataset, video_root, output, group, manifests[relative],
                            candidates, record["rows"])


def accepted_rows(shard):
    manifest = enumerate(rows(shard.manifest), 1)
    audits = (r for r in rows(shard.candidates.with_name("audit.jsonl"))
              if r.get("export_line") is not None)
    for export_line, (audit, candidate) in enumerate(
            zip_longest(audits, rows(shard.candidates)), 1):
        if audit is None or candidate is None or audit["export_line"] != export_line:
            raise ValueError("FAST candidates and audit rows do not align")
        for line, sample in manifest:
            if line >= audit["manifest_line"]:
                break
        else:
            raise ValueError("Audit points beyond the event manifest")
        if (line != audit["manifest_line"] or sample["sample_id"] != audit["sample_id"]
                or sample["decision"]["knots"] != audit["knots"]):
            raise ValueError("FAST audit does not match the event sample")
        answer = next(m["content"] for m in candidate["messages"] if m["role"] == "assistant")
        yield sample, json.loads(answer)


def boundary_times(sample):
    """Targets cover [start, end); the after observation is at end, not end-1."""
    start = sample["frame_index"]
    target = sample["action_target"]
    knots = sample["decision"]["knots"]
    times = target["source_timestamps"]
    if not knots:
        raise ValueError("Missing event boundaries")
    horizon = knots[-1]
    if (knots[0] <= 0 or knots != sorted(set(knots))
            or len(times) != horizon
            or target["source_frame_indices"] != list(range(start, start + horizon))):
        raise ValueError("Invalid event boundaries")
    return {start + n: times[n] if n < horizon else times[-1] + 1 / target["fps"]
            for n in [0, *knots]}


def observation(frame, time, images):
    return {"frame_index": frame, "timestamp_s": time, "images": images}


def export_episode(shard, episode, items):
    observations, existing, videos, plans = {}, {}, {}, []
    for sample, answer in items:
        times = boundary_times(sample)
        if len(times) != len(answer["steps"]) + 1:
            raise ValueError(f'Action count differs from boundaries: {sample["sample_id"]}')
        views = sample["current_images"]
        if len({image["camera"] for image in views}) != 4:
            raise ValueError(f'Expected four camera views: {sample["sample_id"]}')
        for image in views:
            camera = image["camera"]
            source = (image["video_path"], image["video_origin_seconds"])
            if videos.setdefault(camera, source) != source:
                raise ValueError(f"Video changes within episode {episode}: {camera}")
            existing[sample["frame_index"], camera] = image
        for frame, time in times.items():
            if abs(observations.setdefault(frame, time) - time) > 1e-4:
                raise ValueError(f"Inconsistent timestamps in episode {episode}, frame {frame}")
        plans.append((sample, answer, list(times)))

    images = {frame: [] for frame in observations}
    directory_entries = {}
    for camera, (video_path, origin) in videos.items():
        pending = []
        for frame, time in sorted(observations.items()):
            prior = existing.get((frame, camera))
            if prior is not None:
                path = relative_from(prior["path"], "runs")
                if path.parent not in directory_entries:
                    try:
                        directory_entries[path.parent] = set(os.listdir(shard.dataset / path.parent))
                    except FileNotFoundError:
                        directory_entries[path.parent] = set()
                if (path.name in directory_entries[path.parent]
                        and abs(prior["decoded_pts"] - origin - time) <= 1e-4):
                    images[frame].append({"camera": camera, "root": "dataset", "path": str(path),
                                          "decoded_pts_s": prior["decoded_pts"]})
                    continue
            pending.append((frame, origin + time))
        if not pending:
            continue
        video = shard.video_root / relative_from(video_path, "videos")
        directory = Path("images") / shard.name / f"ep{episode:05d}"
        (shard.output / directory).mkdir(parents=True, exist_ok=True)
        camera_name = camera.rsplit(".", 1)[-1]
        with av.open(str(video)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            matches = frames_at(container, stream, (ts for _, ts in pending))
            for (frame, _), (decoded, _, issue) in zip(pending, matches, strict=True):
                if issue is not None:
                    raise ValueError(f"{video.name}, episode {episode}, frame {frame}: {issue}")
                path = directory / f"f{frame:06d}_{camera_name}.jpg"
                destination = shard.output / path
                pending_image = destination.with_suffix(".jpg.partial")
                decoded.to_image().save(pending_image, format="JPEG", quality=92)
                pending_image.replace(destination)
                images[frame].append({"camera": camera, "root": "evidence", "path": str(path),
                                      "decoded_pts_s": decoded.time})

    for sample, answer, frames in plans:
        steps = [
            {
                "step_index": i,
                "action": action,
                "before": observation(before, observations[before], images[before]),
                "after": observation(after, observations[after], images[after]),
            }
            for i, (action, before, after) in enumerate(
                zip(answer["steps"], frames[:-1], frames[1:], strict=True))
        ]
        yield {"sample_id": sample["sample_id"], "episode_index": episode,
               "task": sample["task"], "subtask": answer["progress"], "steps": steps}


def resume_rows(partial, source):
    """Keep whole rows from a terminated process and continue at the next source sample."""
    count, end = 0, 0
    with partial.open("r+b", buffering=1024 * 1024) as stream:
        for line in stream:
            if not line.endswith(b"\n"):
                break
            evidence = json.loads(line)
            pair = next(source, None)
            if pair is None:
                raise ValueError(f"Partial JSONL exceeds the source: {partial}")
            sample, answer = pair
            if (evidence["sample_id"] != sample["sample_id"]
                    or evidence["subtask"] != answer["progress"]
                    or [step["action"] for step in evidence["steps"]] != answer["steps"]):
                raise ValueError(f"Partial JSONL does not match source row {count + 1}: {partial}")
            count += 1
            end += len(line)
        stream.truncate(end)
    return count


def export_shard(shard):
    destination = shard.output / "jsonl" / shard.name.with_suffix(
        ".preview.jsonl" if shard.limit else ".jsonl")
    expected = min(shard.expected, shard.limit) if shard.limit else shard.expected
    if destination.is_file() and not shard.limit:
        return expected
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    source = accepted_rows(shard)
    if shard.limit:
        source = islice(source, shard.limit)
    resume = not shard.limit and partial.is_file()
    count = resume_rows(partial, source) if resume else 0
    if count > expected:
        raise ValueError(f"Partial JSONL exceeds {expected} rows: {partial}")
    if count:
        print(f"{shard.name}: resumed {count:,}/{expected:,} rows", flush=True)
    with partial.open("a" if resume else "w", encoding="utf-8", buffering=1024 * 1024) as stream:
        for episode, items in groupby(source, key=lambda pair: pair[0]["episode_index"]):
            for record in export_episode(shard, episode, items):
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False,
                                        separators=(",", ":")) + "\n")
                count += 1
                if count % 20000 == 0:
                    print(f"{shard.name}: {count:,}/{expected:,} rows", flush=True)
    if count != expected:
        raise ValueError(f"Expected {expected} FAST rows, exported {count}")
    partial.replace(destination)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="fineart_file_groups_7 directory")
    parser.add_argument("--video-root", type=Path, help="raw lerobot/FineART directory")
    parser.add_argument("--output-dir", type=Path, help="default: DATASET/annotation_evidence")
    parser.add_argument("--group", type=int, action="append", help="repeat for multiple groups")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit", type=int, help="preview N samples from the first nonempty shard")
    args = parser.parse_args()
    if args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--workers and --limit must be positive")
    dataset = args.dataset.resolve()
    output = (args.output_dir or dataset / "annotation_evidence").resolve()
    video_root = (args.video_root or dataset.parents[2] / "lerobot/FineART").resolve()
    groups = sorted({f"group-{i}" for i in args.group} if args.group else
                    {p.stem for p in dataset.glob("group-*.txt")})
    if not groups or not (video_root / "videos").is_dir():
        parser.error("No group lists or no videos directory under --video-root")
    shards = list(discover(dataset, video_root, output, groups))
    if not shards:
        parser.error("No exported FAST samples found")
    if args.limit:
        result = export_shard(replace(shards[0], limit=args.limit))
        print(f"Preview: {result} rows in {output}", flush=True)
        return
    total, failed = 0, 0
    print(f"Queued {len(shards)} shards, {sum(s.expected for s in shards):,} FAST rows", flush=True)
    with ProcessPoolExecutor(max_workers=min(args.workers, len(shards))) as pool:
        futures = {pool.submit(export_shard, shard): shard.name for shard in shards}
        for i, future in enumerate(as_completed(futures), 1):
            name = futures[future]
            try:
                total += future.result()
                print(f"[{i}/{len(shards)}] {name} OK | {total:,} rows ready", flush=True)
            except Exception as exc:
                failed += 1
                print(f"[{i}/{len(shards)}] {name} FAILED: {exc}", flush=True)
    print(f"{total:,} rows ready, {failed} failed shards in {output}", flush=True)
    raise SystemExit(bool(failed))


if __name__ == "__main__":
    main()
