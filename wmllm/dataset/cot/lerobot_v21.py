"""Measured trajectories for the RoboInter and ViFailback LeRobot v2.1 releases.

The root for RoboInter is the directory containing the unpacked data and videos
chunks. ViFailback uses the original v2.1 tree. Episode IDs are local to a source.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from wmllm.dataset.cot.core.codec import iter_jsonl, resolve_within_roots
from wmllm.dataset.cot.ingest.profiles import normalize_task_text, strip_annotations
from wmllm.dataset.cot.ingest.segments import (
    build_episode_output_rows,
    segment_episode_motion,
)

ROBOTS = {
    "ri_droid": ("franka_robotiq", ("arm",), "opening_0_1"),
    "ri_rh20t": ("rh20t", ("arm",), "binary_open"),
    "vifailback": ("aloha_joint_only", ("left", "right"), "raw_qpos"),
    "vifailback_right": ("aloha_joint_only", ("right",), "raw_qpos"),
}


def source_config(source: str, dataset: str) -> dict:
    robot, arms, unit = ROBOTS[source]
    cartesian = source.startswith("ri_")
    if cartesian:
        thresholds = {
            "arm_start_speed": 0.02,
            "arm_stop_speed": 0.01,
            "rot_start_speed": 0.1,
            "rot_stop_speed": 0.05,
            "stationary_arm_excursion": 0.005,
            "stationary_grip_excursion": 0.02,
            "stationary_rot_excursion": 0.12,
            "reversal_cos_threshold": -0.35,
            "gripper_event_delta": 0.5 if source == "ri_rh20t" else 0.08,
        }
    else:
        thresholds = {
            "arm_start_speed": 0.08,
            "arm_stop_speed": 0.04,
            "rot_start_speed": 0.12,
            "rot_stop_speed": 0.06,
            "stationary_arm_excursion": 0.014,
            "stationary_grip_excursion": 0.0015,
            "stationary_rot_excursion": 0.15,
            "reversal_cos_threshold": -0.35,
            "gripper_event_delta": 0.004,
        }
    return {
        "format": "lerobot_v21",
        "dataset": dataset,
        "robot": robot,
        "arms": list(arms),
        "bimanual": len(arms) == 2,
        "has_mobile_base": False,
        "calibrated_aperture": False,
        "aperture_unit": unit,
        "thresholds": thresholds,
        "fixed_cameras": [
            "observation.images." + ("primary" if cartesian else "cam_high")
        ],
        "wrist_cameras": (
            ["observation.images.wrist"]
            if cartesian
            else [f"observation.images.cam_{arm}_wrist" for arm in arms]
        ),
    }


def _legacy_metadata(root, wanted):
    index = root / "meta/episodes.jsonl"
    if index.exists():
        yield from iter_jsonl(resolve_within_roots(index, [root]))
        return
    # Some unpacked v2.1 trees have just the per-episode files.
    import pyarrow.parquet as pq

    for path in sorted((root / "data").glob("chunk-*/episode_*.parquet")):
        ep = int(path.stem.removeprefix("episode_"))
        if not wanted or ep in wanted:
            yield {
                "episode_index": ep,
                "length": pq.read_metadata(resolve_within_roots(path, [root])).num_rows,
            }


def video_locations(info, index, cameras):
    template = info.get(
        "video_path",
        "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
    )
    return {
        camera: {
            "path": template.format(
                episode_chunk=index // info.get("chunks_size", 1000),
                episode_index=index,
                video_key=camera,
            ),
            "from_timestamp": 0,
        }
        for camera in cameras
    }


def native_episodes(source, config, root, wanted):
    """Use the native metadata alone, without a separate selection manifest."""
    info = json.loads(
        resolve_within_roots(root / "meta/info.json", [root]).read_bytes()
    )
    for row in _legacy_metadata(root, wanted):
        index = row["episode_index"]
        if wanted and index not in wanted:
            continue
        yield {
            "source": source,
            "group": f"{source}:{index}",
            "dataset": config["dataset"],
            "episode_id": index,
            "length": row["length"],
            "fps": float(info["fps"]),
            "task": normalize_task_text(row.get("tasks")) or "",
            "videos": video_locations(
                info, index, config["fixed_cameras"] + config["wrist_cameras"]
            ),
        }


def load_trajectory(episode: dict, config: dict, data_dir: Path) -> dict:
    """Re-read the raw state stream. Never use instructions or labels as measurements."""
    import pyarrow.parquet as pq

    src = episode["source"]
    index = int(episode["episode_id"])
    fps = float(episode["fps"])
    n = int(episode["length"])
    if tuple(config["arms"]) != ROBOTS[src][1] or index < 0 or n < 2:
        raise ValueError("Invalid episode or arm configuration")
    root = Path(data_dir).resolve()
    dataset = resolve_within_roots(config["dataset"], [root])
    meta = resolve_within_roots(dataset / "meta/info.json", [dataset])
    info = json.loads(meta.read_bytes()) if meta.is_file() else {}
    template = info.get(
        "data_path",
        "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
    )
    path = resolve_within_roots(
        template.format(
            episode_chunk=index // info.get("chunks_size", 1000), episode_index=index
        ),
        [dataset],
    )
    cols = ["episode_index", "frame_index", "timestamp"]
    if src.startswith("ri_"):
        cols += [
            "state",
            "other_information.observation_gripper_open_state",
            "annotation.time_clip",
        ]
        if src == "ri_droid":
            cols.append("other_information.observation_gripper_position")
    else:
        cols += ["observation.state", "observation.velocity", "action"]
    raw = pq.ParquetFile(path).read(columns=cols, use_threads=False).to_pydict()
    ts = np.asarray(raw["timestamp"], dtype=np.float64)
    if (
        not np.isfinite(fps)
        or fps <= 0
        or len(ts) != n
        or set(raw["episode_index"]) != {index}
        or not np.array_equal(raw["frame_index"], np.arange(n))
        or not np.allclose(ts, np.arange(n) / fps, atol=1e-4, rtol=0)
    ):
        raise ValueError("Inconsistent episode, sample count, frame index or timestamp")

    cuts = set()
    if src.startswith("ri_"):
        states = np.asarray(raw["state"], dtype=np.float64)
        binary = np.asarray(
            raw["other_information.observation_gripper_open_state"]
        ).reshape(-1)
        if (
            states.shape != (n, 7)
            or not np.array_equal(states[:, 6], binary)
            or not np.isin(binary, [0, 1]).all()
        ):
            raise ValueError("Invalid RoboInter gripper opening state")
        if src == "ri_droid":
            closed = np.asarray(
                raw["other_information.observation_gripper_position"], dtype=np.float64
            ).reshape(-1)
            if closed.shape != (n,) or not np.all((closed >= -0.02) & (closed <= 1.02)):
                raise ValueError("Invalid DROID gripper position")
            states[:, 6] = 1.0 - np.clip(closed, 0.0, 1.0)
        clips = raw.get("annotation.time_clip")
        for lo, hi in json.loads(clips[0]) if clips and clips[0] else ():
            if not (type(lo) is int and type(hi) is int and 0 <= lo <= hi < n):
                raise ValueError("Invalid RoboInter clip")
            if 0 < lo < n - 1:
                cuts.add(lo)
    else:
        states = np.asarray(raw["observation.state"], dtype=np.float64)
        if states.shape != (n, 14):
            raise ValueError("Invalid ViFailback state shape")
        left_missing = not states[:, :7].any()
        if left_missing != (src == "vifailback_right") or not states[:, 7:].any():
            raise ValueError(
                "ViFailback observed arms do not match the selected source"
            )
        if left_missing:
            for col in ("observation.velocity", "action"):
                values = np.asarray(raw[col], dtype=np.float64)
                if values.shape != (n, 14) or values[:, :7].any():
                    raise ValueError(
                        "Missing left state with active or incomplete left signal"
                    )
            states = states[:, 7:]

    if not np.isfinite(states).all():
        raise ValueError("Non-finite trajectory")
    return {
        "states": states,
        "timestamps": ts,
        "subtask_boundary_frames": cuts,
        "valid_spans": [(0, n)],
        "causal_task_fn": None,
        "lance_locator_fn": None,
    }


def work_items(source, config, data_dir, episodes_filter, limit):
    """Accept a runtime index or discover native v2.1 files directly."""
    wanted = set(episodes_filter or ())
    selected = {}
    root = resolve_within_roots(config["dataset"], [Path(data_dir)])
    rows = (
        iter_jsonl(config["episodes_jsonl"])
        if config.get("episodes_jsonl")
        else native_episodes(source, config, root, wanted)
    )
    for row in rows:
        ep = strip_annotations(row)
        index = ep["episode_id"]
        if ep["source"] != source or type(index) is not int or index < 0:
            raise ValueError(f"Inconsistent {source} index at episode {index!r}")
        if wanted and index not in wanted:
            continue
        if index in selected:
            raise ValueError(f"Duplicate {source} episode {index}")
        selected[index] = {
            "source_id": source,
            "source_cfg": config,
            "root": data_dir,
            "episode": ep,
        }
    return [selected[i] for i in sorted(selected)[:limit]]


def process_episode(work, timing_cfg):
    """Adapt a single v2.1 file to the native deterministic motion worker."""
    ep = work["episode"]
    source, cfg = work["source_id"], work["source_cfg"]
    output = {
        "source_id": source,
        "sort_key": ep["episode_id"],
        "quarantine": [],
        "episodes": [],
        "windows": [],
        "segments": [],
        "frames": [],
        "holds": [],
    }
    try:
        traj = load_trajectory(ep, cfg, work["root"])
        motion = segment_episode_motion(
            source,
            traj["states"],
            traj["timestamps"],
            fps=ep["fps"],
            source_cfg=cfg,
            timing_cfg=timing_cfg,
            subtask_boundary_frames=traj["subtask_boundary_frames"],
        )
        row, windows, segments, frames, holds = build_episode_output_rows(
            ep,
            motion,
            hold_ratio=float(timing_cfg.get("default_hold_sample_ratio", 0.05)),
        )
        output.update(
            episodes=[row],
            windows=windows,
            segments=segments,
            frames=frames,
            holds=holds,
        )
    except (OSError, ValueError, KeyError) as exc:
        output["quarantine"].append(
            {
                "source": source,
                "episode_id": ep["episode_id"],
                "reason": "invalid_lerobot_episode",
                "detail": str(exc),
            }
        )
    return output
