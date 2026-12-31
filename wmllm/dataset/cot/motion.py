"""Cross-embodiment 0-token motion segmentation, stationary stripping, soft-cut windowing, and F3 keyframe indexing.

Generalizes `ljx/cot-data`'s hard-won 30 Hz FineART rules (`cot-granularity-and-semantics.md`,
`pause_policy.py`, `long-video-windowing.md`, `evidence_sampling.py`, `physical_state.py`) to
arbitrary robot embodiments and frame rates (5 Hz Bridge, 15 Hz DROID, 20 Hz RoboCasa, 30 Hz
FineART & HY-UMI), and executes deterministic shard/fragment-level batch preprocessing across
100..160 worker processes without oversubscribing BLAS/Arrow/Lance threads.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from .core import codec, contracts
from .ingest import kinematics, media, profiles, readers, segments, shards, spans
from .lerobot_v21 import work_items

# Public motion API and existing worker entry points.
ROOT = profiles.ROOT
canonical_json = codec.canonical_json
file_sha256 = codec.file_sha256
sha256_hex = codec.sha256_hex
_write_jsonl = codec.write_jsonl
write_sha256sums = codec.write_sha256sums
FINEART_APERTURE_GRADES = contracts.FINEART_APERTURE_GRADES
FINEART_APERTURE_LIMITS_MM = contracts.FINEART_APERTURE_LIMITS_MM
classify_fineart_aperture_grade = contracts.classify_fineart_aperture_grade
classify_fineart_opening_state = contracts.classify_fineart_opening_state
geodesic_quat_deltas_rad = kinematics.geodesic_quat_deltas_rad
regular_frame_times = kinematics.regular_frame_times
rpy_to_quat_xyzw = kinematics.rpy_to_quat_xyzw
_extract_prominent_gripper_pivots = kinematics.extract_prominent_gripper_pivots
_load_fineart_urdf_chains = kinematics.load_fineart_urdf_chains
detect_visual_passive_settle_detail = media.detect_visual_passive_settle_detail
detect_visual_passive_settle_frame = media.detect_visual_passive_settle_frame
inspect_rgb_frame_bytes = media.inspect_rgb_frame_bytes
render_multiview_composite_bytes = media.render_multiview_composite_bytes
short_camera_label = media.short_camera_label
_verify_media_item_worker = media.verify_media_item_worker
DEFAULT_CONFIG = profiles.DEFAULT_CONFIG
load_config_mapping = profiles.load_config_mapping
validate_worker_count = profiles.validate_worker_count
guard_droid_prompt = profiles.guard_droid_prompt
normalize_task_text = profiles.normalize_task_text
load_episode_full_trajectory = readers.load_episode_full_trajectory
load_historical_exclusions = readers.load_historical_exclusions
build_episode_output_rows = segments.build_episode_output_rows
extract_episode_planning_cues = segments.extract_episode_planning_cues
sample_stationary_hold_segments = segments.sample_stationary_hold_segments
_build_hy_lance_work_items = shards.build_hy_lance_work_items
_build_parquet_work_items = shards.build_parquet_work_items
_init_worker_env = shards.init_worker_env
_process_parquet_shard_worker = shards.process_parquet_shard_worker
_scan_lance_fragment_worker = shards.scan_lance_fragment_worker
_segment_hy_episode_batch_worker = shards.segment_hy_episode_batch_worker
check_span_overmerge = spans.check_span_overmerge
compute_span_trajectory_knots = spans.compute_span_trajectory_knots
span_is_stationary = spans.span_is_stationary
_rolling_path_sum = spans.rolling_path_sum
_summarize_kinematic_span = spans.summarize_kinematic_span


# Keep the URDF loader replaceable at the public entry points. Workers use
# the same implementations with the default loader in their own processes.
def compute_fineart_eef_mm(states_14d: np.ndarray) -> np.ndarray | None:
    return kinematics.compute_fineart_eef_mm(
        states_14d, load_chains=_load_fineart_urdf_chains
    )


def extract_embodiment_kinematics(
    source_id: str, states: np.ndarray, timestamps: np.ndarray, *, fps: float
) -> dict[str, Any]:
    return kinematics.extract_embodiment_kinematics(
        source_id, states, timestamps, fps=fps, load_chains=_load_fineart_urdf_chains
    )


def compile_episode_segments(
    source_id: str,
    states: np.ndarray,
    timestamps: np.ndarray,
    active_spans: Sequence[tuple[int, int] | tuple[int, int, str] | dict[str, Any]],
    other_ranges: Sequence[dict[str, Any]],
    *,
    fps: float,
    source_cfg: dict[str, Any],
    timing_cfg: dict[str, Any],
    sampling_cfg: dict[str, Any] | None = None,
    subtask_boundary_frames: set[int] | None = None,
    adaptive_middle_frames: bool = False,
    kin: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return segments.compile_episode_segments(
        source_id, states, timestamps, active_spans, other_ranges,
        fps=fps, source_cfg=source_cfg, timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg, subtask_boundary_frames=subtask_boundary_frames,
        adaptive_middle_frames=adaptive_middle_frames, kin=kin,
        load_chains=_load_fineart_urdf_chains,
    )


def segment_episode_motion(
    source_id: str,
    states: np.ndarray,
    timestamps: np.ndarray,
    *,
    fps: float,
    source_cfg: dict[str, Any],
    timing_cfg: dict[str, Any],
    subtask_boundary_frames: set[int] | None = None,
) -> dict[str, Any]:
    return segments.segment_episode_motion(
        source_id, states, timestamps, fps=fps, source_cfg=source_cfg,
        timing_cfg=timing_cfg, subtask_boundary_frames=subtask_boundary_frames,
        load_chains=_load_fineart_urdf_chains,
    )


def run_batch_motion_pipeline(
    out_dir: str | Path,
    *,
    config_path: str | Path = DEFAULT_CONFIG,
    data_dir: str | Path | None = None,
    workers: int = 128,
    sources_filter: list[str] | None = None,
    hy_tables_override: list[str] | None = None,
    episodes_filter: Sequence[int] | None = None,
    include_historical: bool = False,
    max_shards_per_source: int | None = None,
    media_sample_per_source: int = 16,
    allow_small_workers_for_tests: bool = False,
) -> dict[str, Any]:
    """Execute the deterministic 100..160-worker pure-Python cross-embodiment motion & hygiene pipeline into a new directory."""
    from wmllm.real2sim import dataset_dir

    out = Path(out_dir).resolve()
    if out.exists():
        raise FileExistsError(
            f"Output directory already exists (refusing overwrite): {out}"
        )

    cfg = load_config_mapping(config_path)
    w_cfg = cfg.get("workers") or {}
    bounded_subset = bool(episodes_filter) or max_shards_per_source is not None
    workers = validate_worker_count(
        workers,
        min_workers=int(w_cfg.get("min_production", 100)),
        max_workers=int(w_cfg.get("max_production", 160)),
        allow_small_for_tests=(allow_small_workers_for_tests or bounded_subset),
    )
    timing_cfg = cfg["timing"]
    hygiene_cfg = cfg.get("media_hygiene") or {}
    resolved_data_dir = (
        Path(data_dir).resolve()
        if data_dir is not None
        else Path(dataset_dir({"dataset": ""})).resolve()
    )

    t0 = time.perf_counter()
    exclusions = (
        {
            "fineart_excluded": set(),
            "fineart_audit_counts": {},
            "hy_excluded": set(),
            "hy_audit_counts": {},
        }
        if include_historical
        else load_historical_exclusions(resolved_data_dir)
    )
    configured_sources: dict[str, Any] = cfg["sources"]
    selected_sources = (
        [s for s in sources_filter if s in configured_sources]
        if sources_filter
        else list(configured_sources)
    )
    if sources_filter and set(sources_filter) - set(configured_sources):
        unknown = sorted(set(sources_filter) - set(configured_sources))
        raise ValueError(
            f"Unknown sources {unknown}; available: {list(configured_sources)}"
        )

    parquet_tasks: list[dict[str, Any]] = []
    lance_tasks: list[dict[str, Any]] = []
    pre_stats_by_source: dict[str, dict[str, Any]] = {}

    for src_id in selected_sources:
        scfg = configured_sources[src_id]
        if scfg["format"] == "parquet":
            t_list, p_stat = _build_parquet_work_items(
                src_id,
                scfg,
                resolved_data_dir,
                exclusions["fineart_excluded"],
                max_shards_per_source=max_shards_per_source,
                episodes_filter=episodes_filter,
            )
            parquet_tasks.extend(t_list)
            pre_stats_by_source[src_id] = p_stat
        elif scfg["format"] == "lerobot_v21":
            items = work_items(src_id, scfg, resolved_data_dir, episodes_filter, max_shards_per_source)
            parquet_tasks.extend(items)
            pre_stats_by_source[src_id] = {"raw_episodes": len(items), "historical_excluded": 0}
        elif scfg["format"] == "lance_partitioned":
            t_list, p_stat = _build_hy_lance_work_items(
                src_id,
                scfg,
                resolved_data_dir,
                exclusions["hy_excluded"],
                tables_override=hy_tables_override,
                max_shards_per_source=max_shards_per_source,
                episodes_filter=episodes_filter,
            )
            lance_tasks.extend(t_list)
            pre_stats_by_source[src_id] = p_stat
        else:
            raise ValueError(f"Unsupported source format: {scfg['format']!r}")

    out.mkdir(parents=True)
    ctx = mp.get_context("spawn")
    parquet_results_by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    hy_results: list[dict[str, Any]] = []

    with ctx.Pool(processes=workers, initializer=_init_worker_env) as pool:
        # 1) Fan out all Parquet shard tasks across the 128-worker pool
        pq_async = [
            pool.apply_async(_process_parquet_shard_worker, (task, timing_cfg))
            for task in parquet_tasks
        ]
        # 2) Fan out all HY-UMI Lance fragment scans concurrently across the same 128-worker pool
        lance_async = [
            pool.apply_async(_scan_lance_fragment_worker, (task,))
            for task in lance_tasks
        ]

        for ar in pq_async:
            res = ar.get()
            parquet_results_by_source[res["source_id"]].append(res)

        if lance_async:
            runs_by_table_ep: dict[str, dict[int, list[dict[str, Any]]]] = defaultdict(
                lambda: defaultdict(list)
            )
            for ar in lance_async:
                f_res = ar.get()
                tbl_name = f_res["table"]
                for run in f_res["runs"]:
                    runs_by_table_ep[tbl_name][int(run["episode_id"])].append(run)

            # Assemble cross-fragment HY episodes and dispatch segmentation batches across the 128 workers
            hy_scfg = configured_sources["hy_umi"]
            hy_pstat = pre_stats_by_source["hy_umi"]
            expected_by_tbl: dict[str, dict[int, int]] = hy_pstat[
                "expected_clean_episodes_by_table"
            ]
            hy_seg_batches: list[dict[str, Any]] = []
            hy_missing_quarantine: list[dict[str, Any]] = []
            batch_size = 64

            # Reuse task_lookup per table from `lance_tasks`
            lookup_by_tbl: dict[str, tuple[float, dict[int, str]]] = {}
            for lt in lance_tasks:
                lookup_by_tbl.setdefault(lt["table"], (lt["fps"], lt["task_lookup"]))

            batch_serial = 0
            for tbl_name in sorted(expected_by_tbl):
                exp_map = expected_by_tbl[tbl_name]
                observed_map = runs_by_table_ep.get(tbl_name, {})
                fps_tbl, t_lookup = lookup_by_tbl.get(tbl_name, (30.0, {}))
                assembled_list: list[dict[str, Any]] = []
                for ep_id in sorted(exp_map):
                    if ep_id not in observed_map:
                        if max_shards_per_source is None:
                            hy_missing_quarantine.append(
                                {
                                    "source": "hy_umi",
                                    "table": tbl_name,
                                    "episode_id": ep_id,
                                    "expected_length": exp_map[ep_id],
                                    "actual_length": 0,
                                    "reason": "missing_lance_episode_gap",
                                }
                            )
                        continue
                    assembled_list.append(
                        {
                            "episode_id": ep_id,
                            "expected_length": exp_map[ep_id],
                            "runs": observed_map[ep_id],
                        }
                    )
                for b_start in range(0, len(assembled_list), batch_size):
                    hy_seg_batches.append(
                        {
                            "source_id": "hy_umi",
                            "table": tbl_name,
                            "batch_index": batch_serial,
                            "fps": fps_tbl,
                            "task_lookup": t_lookup,
                            "source_cfg": hy_scfg,
                            "episodes": assembled_list[b_start : b_start + batch_size],
                        }
                    )
                    batch_serial += 1

            hy_seg_async = [
                pool.apply_async(_segment_hy_episode_batch_worker, (b, timing_cfg))
                for b in hy_seg_batches
            ]
            for ar in hy_seg_async:
                hy_results.append(ar.get())
            hy_pstat["missing_quarantine"] = hy_missing_quarantine

        # 3) Write deterministic sorted per-source outputs & collect stratified sample for per-view visual hygiene check
        source_summaries: dict[str, Any] = {}
        media_jobs: list[tuple[dict[str, Any], str]] = []

        for src_id in selected_sources:
            src_dir = out / src_id
            src_dir.mkdir()
            scfg = configured_sources[src_id]
            pstat = pre_stats_by_source[src_id]

            if scfg["format"] in ("parquet", "lerobot_v21"):
                ordered = sorted(
                    parquet_results_by_source.get(src_id, ()),
                    key=lambda r: r["sort_key"],
                )
                episodes = [x for r in ordered for x in r["episodes"]]
                windows = [x for r in ordered for x in r["windows"]]
                segments = [x for r in ordered for x in r["segments"]]
                frames = [x for r in ordered for x in r["frames"]]
                holds = [x for r in ordered for x in r["holds"]]
                quarantine = list(pstat.get("quarantined_records") or ()) + [
                    x for r in ordered for x in r["quarantine"]
                ]
                episodes.sort(key=lambda x: x["episode_id"])
                windows.sort(key=lambda x: (x["episode_id"], x["window_index"]))
                segments.sort(key=lambda x: (x["episode_id"], x["action_index"]))
                frames.sort(key=lambda x: (x["episode_id"], x["action_index"]))
                holds.sort(
                    key=lambda x: (
                        x["episode_id"],
                        int(x["start_frame"]),
                        str(x["hold_kind"]),
                    )
                )
                quarantine.sort(key=lambda x: (x["episode_id"], x["reason"]))
            else:
                ordered_hy = sorted(
                    hy_results, key=lambda r: (r["table"], r["batch_index"])
                )
                episodes = [x for r in ordered_hy for x in r["episodes"]]
                windows = [x for r in ordered_hy for x in r["windows"]]
                segments = [x for r in ordered_hy for x in r["segments"]]
                frames = [x for r in ordered_hy for x in r["frames"]]
                holds = [x for r in ordered_hy for x in r["holds"]]
                quarantine = list(pstat.get("missing_quarantine") or ()) + [
                    x for r in ordered_hy for x in r["quarantine"]
                ]

            if media_sample_per_source > 0 and frames:
                step = max(1, len(frames) // media_sample_per_source)
                sampled = frames[::step][:media_sample_per_source]
                for f_item in sampled:
                    media_jobs.append((f_item, scfg["dataset"]))

            _write_jsonl(src_dir / "episodes.jsonl", episodes)
            _write_jsonl(src_dir / "windows.jsonl", windows)
            _write_jsonl(src_dir / "segments.jsonl", segments)
            _write_jsonl(src_dir / "frames.jsonl", frames)
            _write_jsonl(src_dir / "holds.jsonl", holds)
            _write_jsonl(src_dir / "quarantine.jsonl", quarantine)

            total_step_frames = sum(
                e["stats"]["active_step_frames"] + e["stats"]["idle_step_frames"]
                for e in episodes
            )
            idle_step_frames = sum(e["stats"]["idle_step_frames"] for e in episodes)
            q_reasons = Counter(q["reason"] for q in quarantine)
            src_summary = {
                "source": src_id,
                "dataset": scfg["dataset"],
                "robot": scfg["robot"],
                "raw_episodes": pstat["raw_episodes"],
                "historical_excluded": pstat["historical_excluded"],
                "eligible_episodes": len(episodes),
                "quarantined_episodes": len(quarantine),
                "quarantine_reasons": dict(sorted(q_reasons.items())),
                "windows": len(windows),
                "segments": len(segments),
                "f3_frame_packets": len(frames),
                "hold_segments": len(holds),
                "total_step_frames": total_step_frames,
                "idle_stripped_step_frames": idle_step_frames,
                "idle_stripped_ratio": round(
                    idle_step_frames / max(1, total_step_frames), 4
                ),
            }
            (src_dir / "summary.json").write_text(
                json.dumps(src_summary, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            write_sha256sums(src_dir)
            source_summaries[src_id] = src_summary

        # 4) Run 128-worker per-view visual hygiene check on stratified multi-source sample
        media_results: list[dict[str, Any]] = []
        if media_jobs:
            m_async = [
                pool.apply_async(
                    _verify_media_item_worker,
                    (f_item, str(resolved_data_dir), ds_rel, hygiene_cfg),
                )
                for f_item, ds_rel in media_jobs
            ]
            for ar in m_async:
                media_results.append(ar.get())

    media_results.sort(
        key=lambda r: (r["source"], str(r["group"]), int(r["action_index"]))
    )
    _write_jsonl(out / "media_hygiene_sample.jsonl", media_results)

    wall_s = round(time.perf_counter() - t0, 3)
    media_status_counts = Counter(r["media_status"] for r in media_results)
    dropped_views_by_src: dict[str, dict[str, int]] = defaultdict(Counter)
    for r in media_results:
        for dv in r["dropped_views"]:
            dropped_views_by_src[r["source"]][dv] += 1

    manifest = {
        "version": cfg.get("version", "cot_motion_v1"),
        "config_path": str(Path(config_path).resolve()),
        "data_dir": str(resolved_data_dir),
        "workers": workers,
        "sources": selected_sources,
        "episodes_filter": sorted({int(x) for x in episodes_filter})
        if episodes_filter
        else None,
        "include_historical": bool(include_historical),
        "historical_exclusions": {
            "fineart_total_excluded_parents": len(exclusions["fineart_excluded"]),
            "fineart_by_index": exclusions["fineart_audit_counts"],
            "hy_umi_total_excluded_parents": len(exclusions["hy_excluded"]),
            "hy_umi_by_index": exclusions["hy_audit_counts"],
        },
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    overall_summary = {
        "version": manifest["version"],
        "workers": workers,
        "wall_clock_seconds": wall_s,
        "totals": {
            "raw_episodes": sum(s["raw_episodes"] for s in source_summaries.values()),
            "historical_excluded": sum(
                s["historical_excluded"] for s in source_summaries.values()
            ),
            "eligible_episodes": sum(
                s["eligible_episodes"] for s in source_summaries.values()
            ),
            "quarantined_episodes": sum(
                s["quarantined_episodes"] for s in source_summaries.values()
            ),
            "windows": sum(s["windows"] for s in source_summaries.values()),
            "segments": sum(s["segments"] for s in source_summaries.values()),
            "f3_frame_packets": sum(
                s["f3_frame_packets"] for s in source_summaries.values()
            ),
            "hold_segments": sum(s["hold_segments"] for s in source_summaries.values()),
            "total_step_frames": sum(
                s["total_step_frames"] for s in source_summaries.values()
            ),
            "idle_stripped_step_frames": sum(
                s["idle_stripped_step_frames"] for s in source_summaries.values()
            ),
        },
        "media_hygiene_sample": {
            "checked_packets": len(media_results),
            "status_counts": dict(sorted(media_status_counts.items())),
            "dropped_views_by_source": {
                k: dict(sorted(v.items()))
                for k, v in sorted(dropped_views_by_src.items())
            },
        },
        "by_source": source_summaries,
    }
    (out / "summary.json").write_text(
        json.dumps(overall_summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    write_sha256sums(out)
    return overall_summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--workers",
        type=int,
        default=128,
        help="Worker process count (production enforced within 100..160)",
    )
    parser.add_argument(
        "--sources",
        nargs="+",
        help="Optional subset of configured sources to index",
    )
    parser.add_argument(
        "--hy-tables",
        nargs="+",
        help="Optional explicit HY-UMI tables list (e.g. for incremental table_016 indexing)",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        help="Optional explicit episode ID subset to index",
    )
    parser.add_argument(
        "--include-historical",
        action="store_true",
        help="Include episodes from frozen historical batches (e.g. for benchmark reproduction)",
    )
    parser.add_argument(
        "--max-shards-per-source",
        type=int,
        help="Optional shard cap for quick dry-run validation",
    )
    parser.add_argument(
        "--media-sample-per-source",
        type=int,
        default=16,
        help="Number of stratified F3 packets per source to verify decoded per-view quality",
    )
    args = parser.parse_args(argv)
    summary = run_batch_motion_pipeline(
        args.out,
        config_path=args.config,
        data_dir=args.data_dir,
        workers=args.workers,
        sources_filter=args.sources,
        hy_tables_override=args.hy_tables,
        episodes_filter=args.episodes,
        include_historical=args.include_historical,
        max_shards_per_source=args.max_shards_per_source,
        media_sample_per_source=args.media_sample_per_source,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
