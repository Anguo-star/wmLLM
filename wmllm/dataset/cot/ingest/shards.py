"""Parquet and Lance work items and importable multiprocessing workers."""

from __future__ import annotations

import contextlib
import itertools
import json
import math
import os
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wmllm.dataset.cot.ingest.kinematics import regular_frame_times
from wmllm.dataset.cot.ingest.profiles import normalize_task_text, public_group_id
from wmllm.dataset.cot.ingest.readers import extract_parquet_table_arrays
from wmllm.dataset.cot.ingest.segments import (
    sample_stationary_hold_segments,
    segment_episode_motion,
)
from wmllm.dataset.cot.lerobot_v21 import process_episode


def init_worker_env() -> None:
    """Pin numerical/Arrow/Lance threads to 1 inside every worker process to prevent 128x176 thread storms."""
    for var in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "LANCE_CPU_THREADS",
        "RAYON_NUM_THREADS",
    ):
        os.environ[var] = "1"
    with contextlib.suppress(Exception):
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)


def build_parquet_work_items(
    source_id: str,
    source_cfg: dict[str, Any],
    data_dir: Path,
    fineart_excluded: set[int],
    *,
    max_shards_per_source: int | None = None,
    episodes_filter: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyarrow.parquet as pq

    root = data_dir / source_cfg["dataset"]
    info = json.loads((root / "meta/info.json").read_bytes())
    fps = float(info["fps"])
    views = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    ep_files = sorted((root / "meta/episodes").rglob("*.parquet"))
    base_cols = [
        "episode_index",
        "tasks",
        "length",
        "data/chunk_index",
        "data/file_index",
        "dataset_from_index",
        "dataset_to_index",
    ]
    video_cols = [
        f"videos/{v}/{k}"
        for v in views
        for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ]
    schema_names = set(pq.read_schema(ep_files[0]).names)
    read_cols = [c for c in base_cols + video_cols if c in schema_names]

    all_eps: list[dict[str, Any]] = []
    for ef in ep_files:
        all_eps.extend(pq.read_table(ef, columns=read_cols).to_pylist())

    wanted_ep_set = {int(x) for x in episodes_filter} if episodes_filter else None
    excluded_hist = 0
    quarantined_meta: list[dict[str, Any]] = []
    by_start_shard: dict[tuple[int, int], list[dict[str, Any]]] = defaultdict(list)

    for meta in all_eps:
        ep = int(meta["episode_index"])
        if wanted_ep_set is not None and ep not in wanted_ep_set:
            continue
        if source_id == "fineart" and ep in fineart_excluded:
            excluded_hist += 1
            continue
        length = int(meta["length"])
        raw_tasks = meta.get("tasks")
        clean_task = normalize_task_text(raw_tasks)
        if clean_task is None:
            q_tag = source_cfg.get(
                "unlabeled_quarantine_tag", "empty_or_placeholder_task"
            )
            quarantined_meta.append(
                {
                    "source": source_id,
                    "episode_id": ep,
                    "length": length,
                    "reason": q_tag,
                    "raw_tasks": raw_tasks,
                }
            )
            continue

        # Check video-state duration consistency (`abs_tol = 1/fps + 1e-3` except FineART 1ms check matching `real.py`)
        tol = 0.001 if source_id == "fineart" else (1.0 / fps + 1e-3)
        clock_bad = False
        videos_loc: dict[str, dict[str, Any]] = {}
        for v in views:
            p_from = f"videos/{v}/from_timestamp"
            p_to = f"videos/{v}/to_timestamp"
            p_c = f"videos/{v}/chunk_index"
            p_f = f"videos/{v}/file_index"
            if p_from in meta and p_to in meta:
                dur = float(meta[p_to]) - float(meta[p_from])
                if not math.isclose(dur, length / fps, abs_tol=tol):
                    clock_bad = True
                    break
                rel_vid = info["video_path"].format(
                    video_key=v,
                    chunk_index=int(meta[p_c]),
                    file_index=int(meta[p_f]),
                )
                videos_loc[v] = {
                    "path": rel_vid,
                    "from_timestamp": round(float(meta[p_from]), 6),
                    "to_timestamp": round(float(meta[p_to]), 6),
                }
        if clock_bad:
            quarantined_meta.append(
                {
                    "source": source_id,
                    "episode_id": ep,
                    "length": length,
                    "reason": "state_video_clock_mismatch",
                    "task": clean_task,
                }
            )
            continue

        key = (int(meta["data/chunk_index"]), int(meta["data/file_index"]))
        by_start_shard[key].append(
            {
                "episode_id": ep,
                "task": clean_task,
                "length": length,
                "chunk_index": key[0],
                "file_index": key[1],
                "videos": videos_loc,
            }
        )

    shard_keys = sorted(by_start_shard)
    if max_shards_per_source is not None:
        shard_keys = shard_keys[:max_shards_per_source]

    max_eps_per_task = 512
    tasks: list[dict[str, Any]] = []
    for chunk_idx, file_idx in shard_keys:
        ordered_eps = sorted(
            by_start_shard[(chunk_idx, file_idx)],
            key=lambda x: x["episode_id"],
        )
        total_in_shard = len(ordered_eps)
        for sub_idx, offset in enumerate(range(0, total_in_shard, max_eps_per_task)):
            sub_eps = ordered_eps[offset : offset + max_eps_per_task]
            tasks.append(
                {
                    "kind": "parquet_shard",
                    "source_id": source_id,
                    "root": str(root),
                    "fps": fps,
                    "data_path_template": info.get(
                        "data_path",
                        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
                    ),
                    "chunks_size": int(info.get("chunks_size", 1000)),
                    "chunk_index": chunk_idx,
                    "file_index": file_idx,
                    "sub_index": sub_idx,
                    "use_episode_filter": bool(wanted_ep_set)
                    or (total_in_shard > max_eps_per_task),
                    "episodes": sub_eps,
                    "source_cfg": source_cfg,
                }
            )

    pre_stats = {
        "source": source_id,
        "format": "parquet",
        "fps": fps,
        "raw_episodes": len(all_eps),
        "historical_excluded": excluded_hist,
        "meta_quarantined": len(quarantined_meta),
        "scheduled_shards": len(tasks),
        "scheduled_episodes": sum(len(t["episodes"]) for t in tasks),
        "quarantined_records": quarantined_meta,
    }
    return tasks, pre_stats


def build_hy_lance_work_items(
    source_id: str,
    source_cfg: dict[str, Any],
    data_dir: Path,
    hy_excluded: set[tuple[str, int]],
    *,
    tables_override: list[str] | None = None,
    max_shards_per_source: int | None = None,
    episodes_filter: Sequence[int] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import lance
    import pyarrow.parquet as pq

    base_root = data_dir / source_cfg["dataset"]
    tables = tables_override or list(source_cfg.get("tables") or ())
    tasks: list[dict[str, Any]] = []
    raw_total = 0
    hist_excl_total = 0
    table_meta_map: dict[str, dict[int, int]] = {}

    wanted_ep_set = {int(x) for x in episodes_filter} if episodes_filter else None
    for tbl in tables:
        tbl_root = base_root / tbl
        lance_dir = tbl_root / f"{tbl}.lance"
        if not lance_dir.is_dir():
            continue
        info = json.loads((tbl_root / "meta/info.json").read_bytes())
        fps = float(info["fps"])
        tasks_pq = pq.read_table(tbl_root / "meta/tasks.parquet").to_pylist()
        task_lookup = {int(r["task_index"]): str(r["task"]) for r in tasks_pq}

        ep_files = sorted((tbl_root / "meta/episodes").rglob("*.parquet"))
        ep_lengths: dict[int, int] = {}
        for ef in ep_files:
            for r in pq.read_table(ef, columns=["episode_index", "length"]).to_pylist():
                ep_lengths[int(r["episode_index"])] = int(r["length"])
        raw_total += len(ep_lengths)
        if wanted_ep_set is not None:
            ep_lengths = {
                ep: length for ep, length in ep_lengths.items() if ep in wanted_ep_set
            }
            if not ep_lengths:
                continue
        excluded_for_tbl = {ep for (t_name, ep) in hy_excluded if t_name == tbl}
        hist_excl_total += len(excluded_for_tbl & ep_lengths.keys())
        table_meta_map[tbl] = {
            ep: length
            for ep, length in ep_lengths.items()
            if ep not in excluded_for_tbl
        }

        ds = lance.dataset(str(lance_dir))
        frags = ds.get_fragments()
        if max_shards_per_source is not None:
            frags = frags[:max_shards_per_source]
        for frag in frags:
            tasks.append(
                {
                    "kind": "lance_fragment",
                    "source_id": source_id,
                    "table": tbl,
                    "lance_dir": str(lance_dir),
                    "fragment_id": int(frag.fragment_id),
                    "fps": fps,
                    "task_lookup": task_lookup,
                    "excluded_episodes": sorted(excluded_for_tbl),
                    "expected_lengths": table_meta_map[tbl],
                }
            )

    pre_stats = {
        "source": source_id,
        "format": "lance_partitioned",
        "tables": tables,
        "raw_episodes": raw_total,
        "historical_excluded": hist_excl_total,
        "scheduled_fragments": len(tasks),
        "expected_clean_episodes_by_table": table_meta_map,
    }
    return tasks, pre_stats


def process_parquet_shard_worker(
    work: dict[str, Any], timing_cfg: dict[str, Any]
) -> dict[str, Any]:
    if work["source_cfg"].get("format") == "lerobot_v21":
        return process_episode(work, timing_cfg)

    import pyarrow as pa
    import pyarrow.parquet as pq

    source_id = work["source_id"]
    root = Path(work["root"])
    fps = float(work["fps"])
    template = work["data_path_template"]
    chunks_size = int(work["chunks_size"])
    chunk_idx = int(work["chunk_index"])
    file_idx = int(work["file_index"])
    sub_idx = int(work.get("sub_index", 0))
    source_cfg = work["source_cfg"]

    is_droid = source_id in ("droid_success", "droid_failure")
    has_subtasks = source_id == "fineart"
    cols = ["episode_index", "frame_index", "timestamp"]
    if is_droid:
        cols.extend(
            [
                "observation.state.cartesian_position",
                "observation.state.gripper_position",
            ]
        )
    else:
        cols.append("observation.state")
    if has_subtasks:
        cols.append("language_events")

    wanted_eps = {int(e["episode_id"]): e for e in work["episodes"]}
    ep_min = min(wanted_eps)
    ep_max = max(wanted_eps)
    pq_filters = (
        [("episode_index", ">=", ep_min), ("episode_index", "<=", ep_max)]
        if work.get("use_episode_filter")
        else None
    )

    shard_path = root / template.format(chunk_index=chunk_idx, file_index=file_idx)
    tbl = pq.read_table(shard_path, columns=cols, filters=pq_filters)
    ts_dtype = (
        np.float32
        if pa.types.is_float32(tbl.schema.field("timestamp").type)
        else np.float64
    )
    ep_arr, fr_arr, ts_arr, st_arr, sub_mask = extract_parquet_table_arrays(
        tbl, is_droid=is_droid, has_subtasks=has_subtasks
    )

    by_ep_chunks: dict[
        int, list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]]
    ] = defaultdict(list)
    if len(ep_arr) > 0:
        cuts = np.r_[0, np.flatnonzero(ep_arr[1:] != ep_arr[:-1]) + 1, len(ep_arr)]
        for a, b in itertools.pairwise(cuts):
            ep = int(ep_arr[a])
            if ep in wanted_eps:
                by_ep_chunks[ep].append(
                    (
                        fr_arr[a:b],
                        ts_arr[a:b],
                        st_arr[a:b],
                        sub_mask[a:b] if sub_mask is not None else None,
                    )
                )

        # Check if the last episode in this slice spills into the next contiguous shard(s)
        tail_ep = int(ep_arr[-1])
        if tail_ep in wanted_eps:
            got_rows = sum(len(c[0]) for c in by_ep_chunks[tail_ep])
            c_i, f_i = chunk_idx, file_idx
            while got_rows < wanted_eps[tail_ep]["length"]:
                f_i += 1
                if f_i >= chunks_size:
                    c_i, f_i = c_i + 1, 0
                nxt_path = root / template.format(chunk_index=c_i, file_index=f_i)
                if not nxt_path.is_file():
                    break
                extra_tbl = pq.read_table(
                    nxt_path,
                    columns=cols,
                    filters=[("episode_index", "=", tail_ep)],
                )
                if len(extra_tbl) == 0:
                    break
                _, e_fr, e_ts, e_st, e_sub = extract_parquet_table_arrays(
                    extra_tbl, is_droid=is_droid, has_subtasks=has_subtasks
                )
                by_ep_chunks[tail_ep].append((e_fr, e_ts, e_st, e_sub))
                got_rows += len(e_fr)

    episodes_out: list[dict[str, Any]] = []
    windows_out: list[dict[str, Any]] = []
    segments_out: list[dict[str, Any]] = []
    frames_out: list[dict[str, Any]] = []
    holds_out: list[dict[str, Any]] = []
    quarantine_out: list[dict[str, Any]] = []
    hold_ratio = float(timing_cfg.get("default_hold_sample_ratio", 0.05))

    for ep_id in sorted(wanted_eps):
        meta = wanted_eps[ep_id]
        expected_len = meta["length"]
        chunks = by_ep_chunks.get(ep_id)
        if not chunks:
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "expected_length": expected_len,
                    "actual_length": 0,
                    "reason": "incomplete_or_short_episode",
                }
            )
            continue
        frame_indices = (
            chunks[0][0] if len(chunks) == 1 else np.concatenate([c[0] for c in chunks])
        )
        times = (
            chunks[0][1] if len(chunks) == 1 else np.concatenate([c[1] for c in chunks])
        )
        states = (
            chunks[0][2]
            if len(chunks) == 1
            else np.concatenate([c[2] for c in chunks], axis=0)
        )
        ep_sub_mask = (
            None
            if not has_subtasks
            else chunks[0][3]
            if len(chunks) == 1
            else np.concatenate([c[3] for c in chunks if c[3] is not None])
        )
        if len(frame_indices) > 1 and not np.all(
            frame_indices[1:] >= frame_indices[:-1]
        ):
            order = np.argsort(frame_indices, kind="mergesort")
            frame_indices = frame_indices[order]
            times = times[order]
            states = states[order]
            if ep_sub_mask is not None:
                ep_sub_mask = ep_sub_mask[order]

        if len(frame_indices) != expected_len or len(frame_indices) < 2:
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "expected_length": expected_len,
                    "actual_length": len(frame_indices),
                    "reason": "incomplete_or_short_episode",
                }
            )
            continue
        if not np.array_equal(frame_indices, np.arange(expected_len, dtype=np.int64)):
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "reason": "non_contiguous_frame_index",
                }
            )
            continue
        if not regular_frame_times(times, fps, start_frame=0, dtype=ts_dtype):
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "reason": "irregular_timestamp_grid",
                }
            )
            continue

        if not np.isfinite(states).all():
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "reason": "non_finite_state_vector",
                }
            )
            continue

        subtask_frames: set[int] = (
            {int(i) for i in np.flatnonzero(ep_sub_mask)}
            if ep_sub_mask is not None
            else set()
        )

        try:
            seg_res = segment_episode_motion(
                source_id,
                states,
                times,
                fps=fps,
                source_cfg=source_cfg,
                timing_cfg=timing_cfg,
                subtask_boundary_frames=subtask_frames,
            )
        except ValueError as exc:
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "reason": str(exc),
                }
            )
            continue

        if not seg_res["segments"]:
            quarantine_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "reason": "all_stationary_no_motion",
                }
            )
            continue

        group_id = public_group_id(source_id, None, ep_id, states[0].tolist())
        ep_record = {
            "source": source_id,
            "robot": source_cfg["robot"],
            "episode_id": ep_id,
            "group": group_id,
            "task": meta["task"],
            "fps": fps,
            "length": expected_len,
            "duration_s": round(float(times[-1] - times[0]), 4),
            "shard": {"chunk_index": chunk_idx, "file_index": file_idx},
            "videos": meta["videos"],
            "other_ranges": seg_res["other_ranges"],
            "stats": seg_res["stats"],
            "split": "review",
        }
        episodes_out.append(ep_record)
        holds_out.extend(
            sample_stationary_hold_segments(
                ep_record, seg_res["segments"], hold_ratio=hold_ratio
            )
        )

        for w in seg_res["windows"]:
            windows_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "group": group_id,
                    "task": meta["task"],
                    "fps": fps,
                    **w,
                }
            )

        for seg in seg_res["segments"]:
            segments_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "group": group_id,
                    "task": meta["task"],
                    "fps": fps,
                    **seg,
                }
            )
            frames_out.append(
                {
                    "source": source_id,
                    "episode_id": ep_id,
                    "group": group_id,
                    "action_index": seg["action_index"],
                    "frame": seg["start_frame"],
                    "end_frame": seg["action_end_frame"],
                    "confirmed_frame": seg["confirmed_frame"],
                    "settle_check_until_frame": seg["settle_check_until_frame"],
                    "fps": fps,
                    "process_frames": seg["process_frames"],
                    "pre_state_lookback_frames": seg["pre_state_lookback_frames"],
                    "causal_lookback_frames": seg["causal_lookback_frames"],
                    "risk_tier": seg["risk_tier"],
                    "videos": {
                        v: {
                            "path": vinfo["path"],
                            "pts_seconds": [
                                round(vinfo["from_timestamp"] + f / fps, 6)
                                for f in seg["process_frames"]
                            ],
                        }
                        for v, vinfo in meta["videos"].items()
                    },
                    "media_status": "pending",
                    "split": "review",
                }
            )

    return {
        "kind": "parquet_result",
        "source_id": source_id,
        "sort_key": (chunk_idx, file_idx, sub_idx),
        "episodes": episodes_out,
        "windows": windows_out,
        "segments": segments_out,
        "frames": frames_out,
        "holds": holds_out,
        "quarantine": quarantine_out,
    }


def scan_lance_fragment_worker(work: dict[str, Any]) -> dict[str, Any]:
    """Read numeric columns + physical fragment row positions from one HY-UMI Lance fragment (never touching binary JPEG columns)."""
    import lance

    ds = lance.dataset(work["lance_dir"])
    frag = ds.get_fragment(int(work["fragment_id"]))
    tbl = frag.to_table(
        columns=[
            "episode_index",
            "frame_index",
            "timestamp",
            "task_index",
            "observation_state",
        ]
    )
    ep_arr = tbl["episode_index"].to_numpy(zero_copy_only=False)
    fr_arr = tbl["frame_index"].to_numpy(zero_copy_only=False)
    ts_arr = tbl["timestamp"].to_numpy(zero_copy_only=False)
    tk_arr = tbl["task_index"].to_numpy(zero_copy_only=False)
    # Fast flatten -> reshape `(N, 16)` on FixedSizeListArray without per-row Python dict construction!
    st_col = tbl["observation_state"].combine_chunks()
    st_arr = st_col.values.to_numpy(zero_copy_only=False).reshape(len(tbl), 16)

    excluded = set(work["excluded_episodes"])
    runs: list[dict[str, Any]] = []
    if len(ep_arr) == 0:
        return {
            "table": work["table"],
            "fragment_id": work["fragment_id"],
            "runs": runs,
        }

    change_idx = np.r_[0, np.flatnonzero(ep_arr[1:] != ep_arr[:-1]) + 1, len(ep_arr)]
    for a, b in itertools.pairwise(change_idx):
        ep_id = int(ep_arr[a])
        if ep_id in excluded:
            continue
        runs.append(
            {
                "episode_id": ep_id,
                "fragment_id": int(work["fragment_id"]),
                "phys_row_start": int(a),
                "phys_row_end": int(b),
                "frames": fr_arr[a:b].astype(np.int32, copy=True),
                "timestamps": ts_arr[a:b].astype(np.float32, copy=True),
                "tasks": tk_arr[a:b].astype(np.int32, copy=True),
                "states": st_arr[a:b].astype(np.float32, copy=True),
            }
        )
    return {
        "table": work["table"],
        "fragment_id": int(work["fragment_id"]),
        "runs": runs,
    }


def segment_hy_episode_batch_worker(
    work: dict[str, Any], timing_cfg: dict[str, Any]
) -> dict[str, Any]:
    """Segment assembled full HY-UMI episodes (including episodes that crossed Lance fragment boundaries)."""
    source_id = work["source_id"]
    tbl_name = work["table"]
    fps = float(work["fps"])
    task_lookup: dict[int, str] = work["task_lookup"]
    source_cfg = work["source_cfg"]

    episodes_out: list[dict[str, Any]] = []
    windows_out: list[dict[str, Any]] = []
    segments_out: list[dict[str, Any]] = []
    frames_out: list[dict[str, Any]] = []
    holds_out: list[dict[str, Any]] = []
    quarantine_out: list[dict[str, Any]] = []
    hold_ratio = float(timing_cfg.get("default_hold_sample_ratio", 0.05))

    for item in work["episodes"]:
        ep_id = int(item["episode_id"])
        expected_len = int(item["expected_length"])
        runs = sorted(
            item["runs"], key=lambda r: int(r["frames"][0]) if len(r["frames"]) else -1
        )
        frames = np.concatenate([r["frames"] for r in runs])
        times = np.concatenate([r["timestamps"] for r in runs]).astype(np.float64)
        tasks = np.concatenate([r["tasks"] for r in runs])
        states = np.concatenate([r["states"] for r in runs], axis=0).astype(np.float64)

        frag_spans = [
            {
                "fragment_id": r["fragment_id"],
                "phys_row_start": r["phys_row_start"],
                "phys_row_end": r["phys_row_end"],
                "frame_start": int(r["frames"][0]),
                "frame_end": int(r["frames"][-1]),
            }
            for r in runs
            if len(r["frames"]) > 0
        ]

        if len(frames) != expected_len or len(frames) < 7:
            quarantine_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "expected_length": expected_len,
                    "actual_length": len(frames),
                    "reason": "missing_or_truncated_lance_episode",
                }
            )
            continue

        if not np.array_equal(frames, np.arange(expected_len, dtype=frames.dtype)):
            quarantine_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "reason": "non_contiguous_frame_index",
                }
            )
            continue

        # Follow `tools/data/hy_umi.py`: split/trim `__UNKNOWN__` frames, invalid quaternions, gripper out-of-range, or `dt > 0.05s`
        reshaped = states.reshape(expected_len, 2, 8)
        q_norm = np.linalg.norm(reshaped[:, :, 3:7], axis=-1)
        g_raw = reshaped[:, :, 7]
        task_valid = np.array(
            [
                normalize_task_text(task_lookup.get(int(t), "")) is not None
                for t in tasks
            ],
            dtype=bool,
        )
        valid_row = (
            np.isfinite(states).all(axis=1)
            & np.isfinite(times)
            & task_valid
            & (np.abs(q_norm - 1.0) < 0.03).all(axis=1)
            & ((g_raw >= -1.0) & (g_raw <= 91.0)).all(axis=1)
        )
        dt = np.diff(times)
        linked = (
            valid_row[1:]
            & valid_row[:-1]
            & (dt > 0.0)
            & (dt <= 0.055)
            & (
                np.linalg.norm(np.diff(reshaped[:, :, 0:3], axis=0), axis=-1) < 0.08
            ).all(axis=1)
        )
        cuts = np.r_[0, np.flatnonzero(~linked) + 1, expected_len]
        valid_spans = [
            (int(lo), int(hi))
            for lo, hi in itertools.pairwise(cuts)
            if hi - lo >= 7 and bool(valid_row[lo])
        ]
        if not valid_spans:
            quarantine_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "reason": "no_valid_hy_subspan",
                }
            )
            continue

        # Pick all clean valid spans (usually `[0, expected_len)` or `[2, expected_len)` when frame 0-1 had `__UNKNOWN__`)
        ep_segments: list[dict[str, Any]] = []
        ep_windows: list[dict[str, Any]] = []
        ep_other_ranges: list[dict[str, Any]] = []
        prev_end = 0
        subtask_changes = {
            int(i)
            for i in range(1, expected_len)
            if tasks[i] != tasks[i - 1] and valid_row[i] and valid_row[i - 1]
        }

        for sp_lo, sp_hi in valid_spans:
            if sp_lo > prev_end:
                ep_other_ranges.append(
                    {
                        "start_frame": prev_end,
                        "end_frame": sp_lo,
                        "duration_s": round(
                            float(
                                times[min(sp_lo, expected_len - 1)] - times[prev_end]
                            ),
                            4,
                        ),
                        "kind": "invalid_or_unknown_trimmed",
                    }
                )
            local_cuts = {c - sp_lo for c in subtask_changes if sp_lo < c < sp_hi - 1}
            sub_res = segment_episode_motion(
                source_id,
                states[sp_lo:sp_hi],
                times[sp_lo:sp_hi],
                fps=fps,
                source_cfg=source_cfg,
                timing_cfg=timing_cfg,
                subtask_boundary_frames=local_cuts,
            )
            act_offset = len(ep_segments)
            win_offset = len(ep_windows)
            for r in sub_res["other_ranges"]:
                ep_other_ranges.append(
                    {
                        **r,
                        "start_frame": r["start_frame"] + sp_lo,
                        "end_frame": r["end_frame"] + sp_lo,
                    }
                )
            for s in sub_res["segments"]:
                shifted_knots: dict[str, Any] = {}
                for arm_k, arm_v in (s.get("trajectory_knots") or {}).items():
                    if isinstance(arm_v, dict):
                        shifted_knots[arm_k] = {
                            **arm_v,
                            "legs": [
                                {
                                    **leg,
                                    "from_frame": int(leg["from_frame"]) + sp_lo,
                                    "to_frame": int(leg["to_frame"]) + sp_lo,
                                }
                                for leg in (arm_v.get("legs") or ())
                            ],
                        }
                shifted_flags = [
                    {**fl, "split_frame": int(fl["split_frame"]) + sp_lo}
                    for fl in (s.get("overmerge_flags") or ())
                ]
                ep_segments.append(
                    {
                        **s,
                        "action_index": s["action_index"] + act_offset,
                        "start_frame": s["start_frame"] + sp_lo,
                        "action_end_frame": s["action_end_frame"] + sp_lo,
                        "confirmed_frame": s["confirmed_frame"] + sp_lo,
                        "settle_check_until_frame": s.get(
                            "settle_check_until_frame", s["confirmed_frame"]
                        )
                        + sp_lo,
                        "process_frames": [f + sp_lo for f in s["process_frames"]],
                        "pre_state_lookback_frames": [
                            f + sp_lo for f in s.get("pre_state_lookback_frames", ())
                        ],
                        "causal_lookback_frames": [
                            f + sp_lo for f in s["causal_lookback_frames"]
                        ],
                        "trajectory_knots": shifted_knots,
                        "overmerge_flags": shifted_flags,
                    }
                )
            for w in sub_res["windows"]:
                ep_windows.append(
                    {
                        **w,
                        "window_index": w["window_index"] + win_offset,
                        "start_frame": w["start_frame"] + sp_lo,
                        "end_frame": w["end_frame"] + sp_lo,
                        "confirmed_frame": w["confirmed_frame"] + sp_lo,
                        "soft_end_frame": w["soft_end_frame"] + sp_lo,
                        "action_indices": [
                            idx + act_offset for idx in w["action_indices"]
                        ],
                    }
                )
            prev_end = sp_hi - 1

        if prev_end < expected_len - 1:
            ep_other_ranges.append(
                {
                    "start_frame": prev_end,
                    "end_frame": expected_len - 1,
                    "duration_s": round(float(times[-1] - times[prev_end]), 4),
                    "kind": "invalid_or_unknown_trimmed",
                }
            )

        if not ep_segments:
            quarantine_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "reason": "all_stationary_no_motion",
                }
            )
            continue

        distinct_tasks: list[str] = []
        valid_task_by_frame: dict[int, str] = {}
        last_seen_valid_task = ""
        for lo, hi in valid_spans:
            for f_i in range(lo, hi):
                t_str = normalize_task_text(task_lookup.get(int(tasks[f_i]), ""))
                if t_str:
                    last_seen_valid_task = t_str
                    if t_str not in distinct_tasks:
                        distinct_tasks.append(t_str)
                if last_seen_valid_task:
                    valid_task_by_frame[f_i] = last_seen_valid_task
        ep_task = " -> ".join(distinct_tasks)
        fallback_first_task = distinct_tasks[0] if distinct_tasks else ""
        group_id = public_group_id(
            source_id, tbl_name, ep_id, states[valid_spans[0][0]].tolist()
        )

        def _causal_task_at(
            frame_no: int,
            t_map: dict[int, str] = valid_task_by_frame,
            fb: str = fallback_first_task,
        ) -> tuple[str, list[str]]:
            cur_t = t_map.get(frame_no)
            if not cur_t:
                prior_keys = [k for k in t_map if k <= frame_no]
                cur_t = t_map[max(prior_keys)] if prior_keys else fb
            seen_prior: list[str] = []
            for k in sorted(t_map):
                if k > frame_no:
                    break
                tv = t_map[k]
                if tv and tv not in seen_prior:
                    seen_prior.append(tv)
            return cur_t, seen_prior

        def _locate_physical_row(
            frame_no: int, spans: list[dict[str, Any]] = frag_spans
        ) -> dict[str, int]:
            for sp in spans:
                if sp["frame_start"] <= frame_no <= sp["frame_end"]:
                    return {
                        "fragment_id": sp["fragment_id"],
                        "physical_row": sp["phys_row_start"]
                        + (frame_no - sp["frame_start"]),
                    }
            raise RuntimeError(f"Frame {frame_no} missing from physical spans")

        idle_frames = sum(r["end_frame"] - r["start_frame"] for r in ep_other_ranges)
        ep_rec = {
            "source": source_id,
            "table": tbl_name,
            "robot": source_cfg["robot"],
            "episode_id": ep_id,
            "group": group_id,
            "task": fallback_first_task,
            "episode_full_task": ep_task,
            "fps": fps,
            "length": expected_len,
            "duration_s": round(float(times[-1] - times[0]), 4),
            "lance_fragments": frag_spans,
            "other_ranges": ep_other_ranges,
            "stats": {
                "total_frames": expected_len,
                "active_step_frames": (expected_len - 1) - idle_frames,
                "idle_step_frames": idle_frames,
                "idle_ratio": round(idle_frames / max(1, expected_len - 1), 4),
                "num_segments": len(ep_segments),
                "num_windows": len(ep_windows),
            },
            "split": "review",
        }
        episodes_out.append(ep_rec)
        for h_item in sample_stationary_hold_segments(
            ep_rec, ep_segments, hold_ratio=hold_ratio
        ):
            h_cur_t, _ = _causal_task_at(int(h_item["start_frame"]))
            holds_out.append({**h_item, "table": tbl_name, "task": h_cur_t})

        for w in ep_windows:
            w_cur_t, w_prior_t = _causal_task_at(int(w["end_frame"]))
            windows_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "group": group_id,
                    "task": w_cur_t,
                    "causal_tasks_in_window": w_prior_t,
                    "fps": fps,
                    **w,
                }
            )
        for seg in ep_segments:
            seg_cur_t, seg_prior_t = _causal_task_at(int(seg["start_frame"]))
            segments_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "group": group_id,
                    "task": seg_cur_t,
                    "causal_prior_tasks": seg_prior_t,
                    "fps": fps,
                    **seg,
                }
            )
            frames_out.append(
                {
                    "source": source_id,
                    "table": tbl_name,
                    "episode_id": ep_id,
                    "group": group_id,
                    "action_index": seg["action_index"],
                    "frame": seg["start_frame"],
                    "end_frame": seg["action_end_frame"],
                    "confirmed_frame": seg["confirmed_frame"],
                    "settle_check_until_frame": seg["settle_check_until_frame"],
                    "fps": fps,
                    "process_frames": seg["process_frames"],
                    "pre_state_lookback_frames": seg.get(
                        "pre_state_lookback_frames", []
                    ),
                    "causal_lookback_frames": seg["causal_lookback_frames"],
                    "risk_tier": seg["risk_tier"],
                    "lance_locators": {
                        str(f): _locate_physical_row(f)
                        for f in sorted(
                            {
                                *seg["process_frames"],
                                *seg["causal_lookback_frames"],
                                seg["confirmed_frame"],
                            }
                        )
                    },
                    "media_status": "pending",
                    "split": "review",
                }
            )

    return {
        "table": tbl_name,
        "batch_index": work["batch_index"],
        "episodes": episodes_out,
        "windows": windows_out,
        "segments": segments_out,
        "frames": frames_out,
        "holds": holds_out,
        "quarantine": quarantine_out,
    }
