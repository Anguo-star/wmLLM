"""Historical exclusions and full-rate trajectory readers."""

from __future__ import annotations

import glob
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from wmllm.dataset.cot.core.codec import resolve_within_roots
from wmllm.dataset.cot.core.contracts import EpisodeSourcePacket, require
from wmllm.dataset.cot.ingest.kinematics import (
    extract_embodiment_kinematics,
    regular_frame_times,
)
from wmllm.dataset.cot.ingest.profiles import (
    episode_profile,
    normalize_task_text,
    strip_annotations,
)
from wmllm.dataset.cot.lerobot_v21 import (
    ROBOTS,
    load_trajectory,
    source_config,
    video_locations,
)

_FINEART_AUDIT_INDEXES: tuple[str, ...] = (
    "aligned",
    "transitions",
    "events",
    "arm_frame",
    "recovery",
    "closed_loop",
    "semantic",
)
_HY_AUDIT_DIRS: tuple[str, ...] = (
    "hy_umi",
    "hy_umi_aligned",
    "hy_umi_events",
    "hy_umi_history",
    "hy_umi_transitions",
)
_EP_NUM_RE = re.compile(r"^(?:ep)?(\d+)$", re.IGNORECASE)


def load_historical_exclusions(data_dir: Path) -> dict[str, Any]:
    """Load all frozen FineART and HY-UMI historical train/validation/holdout parent sets."""
    fa_excluded: set[int] = set()
    fa_counts: dict[str, int] = {}

    for idx_name in _FINEART_AUDIT_INDEXES:
        for split in ("train", "validation"):
            p = (
                data_dir
                / "processed/llm_wm"
                / f"fineart_{idx_name}"
                / "audit"
                / f"{split}.jsonl"
            )
            if p.is_file():
                with p.open("rb") as stream:
                    eps = {
                        int(json.loads(line)["episode"])
                        for line in stream
                        if line.strip()
                    }
                fa_counts[f"fineart_{idx_name}/{split}"] = len(eps)
                fa_excluded.update(eps)

    fg7_pattern = str(
        data_dir
        / "processed/llm_wm/fineart_file_groups_7/runs/group-*/events/files/*/sampled.json"
    )
    fg7_eps: set[int] = set()
    for sp in sorted(glob.glob(fg7_pattern)):
        obj = json.loads(Path(sp).read_bytes())
        for ep_str, info in (obj.get("episodes") or {}).items():
            if isinstance(info, dict) and info.get("selected", 0) > 0:
                fg7_eps.add(int(ep_str))
    if fg7_eps:
        fa_counts["fineart_file_groups_7/sampled"] = len(fg7_eps)
        fa_excluded.update(fg7_eps)

    fa_val_test = data_dir / "processed/llm_wm/fineart_fast/test/validation.jsonl"
    if fa_val_test.is_file():
        with fa_val_test.open("rb") as stream:
            val_eps = set()
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                raw_ep = row.get("episode") or row.get("episode_index")
                if isinstance(raw_ep, int):
                    val_eps.add(raw_ep)
                elif isinstance(raw_ep, str) and (
                    m := _EP_NUM_RE.match(raw_ep.strip())
                ):
                    val_eps.add(int(m.group(1)))
            if val_eps:
                fa_counts["fineart_fast/test/validation"] = len(val_eps)
                fa_excluded.update(val_eps)

    prov_path = (
        data_dir
        / "processed/llm_wm/fineart_file_groups_7/recovered-episodes/provenance.json"
    )
    if prov_path.is_file():
        prov = json.loads(prov_path.read_bytes())
        rec_eps: set[int] = set()
        for item in prov.get("episodes") or ():
            raw_ep = item.get("episode")
            if isinstance(raw_ep, int):
                rec_eps.add(raw_ep)
            elif isinstance(raw_ep, str) and (m := _EP_NUM_RE.match(raw_ep.strip())):
                rec_eps.add(int(m.group(1)))
        if rec_eps:
            fa_counts["fineart_file_groups_7/recovered"] = len(rec_eps)
            fa_excluded.update(rec_eps)

    hy_excluded: set[tuple[str, int]] = set()
    hy_counts: dict[str, int] = {}
    for dname in _HY_AUDIT_DIRS:
        for split in ("train", "validation"):
            p = data_dir / "processed/llm_wm" / dname / "audit" / f"{split}.jsonl"
            if p.is_file():
                pairs: set[tuple[str, int]] = set()
                with p.open("rb") as stream:
                    for line in stream:
                        if line.strip():
                            row = json.loads(line)
                            pairs.add((str(row["table"]), int(row["episode"])))
                hy_counts[f"{dname}/{split}"] = len(pairs)
                hy_excluded.update(pairs)
        holdout_p = data_dir / "processed/llm_wm" / dname / "audit" / "holdout.json"
        if holdout_p.is_file():
            h_obj = json.loads(holdout_p.read_bytes())
            h_pairs = {
                (str(tbl), int(ep))
                for tbl, ep_list in h_obj.items()
                if isinstance(ep_list, list)
                for ep in ep_list
            }
            hy_counts[f"{dname}/holdout"] = len(h_pairs)
            hy_excluded.update(h_pairs)

    return {
        "fineart_excluded": fa_excluded,
        "fineart_audit_counts": fa_counts,
        "hy_excluded": hy_excluded,
        "hy_audit_counts": hy_counts,
    }


def _arrow_list_col_to_2d(col: Any, width: int) -> np.ndarray:
    n = len(col)
    if n == 0:
        return np.zeros((0, width), dtype=np.float64)
    combined = col.combine_chunks()
    if combined.null_count == 0 and hasattr(combined, "values"):
        flat = combined.values.to_numpy(zero_copy_only=False)
        if len(flat) == n * width:
            return flat.astype(np.float64, copy=False).reshape(n, width)
    return np.array(combined.to_pylist(), dtype=np.float64)


def extract_parquet_table_arrays(
    tbl: Any, *, is_droid: bool, has_subtasks: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    import pyarrow.compute as pc

    n = len(tbl)
    if n == 0:
        width = 7 if is_droid else 0
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.float64),
            np.zeros((0, width), dtype=np.float64),
            np.zeros(0, dtype=bool) if has_subtasks else None,
        )
    ep_arr = (
        tbl["episode_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    )
    fr_arr = (
        tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64, copy=False)
    )
    ts_arr = (
        tbl["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64, copy=False)
    )
    if is_droid:
        cart = _arrow_list_col_to_2d(tbl["observation.state.cartesian_position"], 6)
        grip = (
            tbl["observation.state.gripper_position"]
            .to_numpy(zero_copy_only=False)
            .astype(np.float64, copy=False)
            .reshape(n, 1)
        )
        st_arr = np.hstack([cart, grip])
    else:
        st_col = tbl["observation.state"]
        first_val = st_col[0].as_py()
        width = len(first_val) if isinstance(first_val, list) else 1
        st_arr = _arrow_list_col_to_2d(st_col, width)

    subtask_mask: np.ndarray | None = None
    if has_subtasks:
        lengths = pc.fill_null(pc.list_value_length(tbl["language_events"]), 0)
        subtask_mask = np.asarray(
            lengths.to_numpy(zero_copy_only=False) > 0, dtype=bool
        )
    return ep_arr, fr_arr, ts_arr, st_arr, subtask_mask


def load_episode_full_trajectory(
    ep_record: dict[str, Any],
    *,
    source_cfg: dict[str, Any],
    data_dir: Path,
) -> dict[str, Any]:
    """Load exact full-rate `(states, timestamps, subtask_boundary_frames, valid_spans)` for one Parquet, HY-UMI Lance, or synthetic episode."""
    source_id = str(ep_record["source"])
    ep_id = int(ep_record["episode_id"])
    expected_len = int(ep_record["length"])

    if source_id in ("ri_droid", "ri_rh20t", "vifailback", "vifailback_right"):
        return load_trajectory(ep_record, source_cfg, data_dir)

    if "states" in ep_record and "timestamps" in ep_record:
        st_arr = np.asarray(ep_record["states"], dtype=np.float64)
        ts_arr = np.asarray(ep_record["timestamps"], dtype=np.float64)
        sub_cuts = {int(x) for x in (ep_record.get("subtask_boundary_frames") or ())}
        return {
            "states": st_arr,
            "timestamps": ts_arr,
            "subtask_boundary_frames": sub_cuts,
            "valid_spans": [(0, len(st_arr))],
            "causal_task_fn": None,
            "lance_locator_fn": None,
        }

    if ep_record.get("lance_fragments"):
        import lance
        import pyarrow.parquet as pq

        tbl_name = str(ep_record["table"])
        tbl_root = Path(data_dir) / source_cfg["dataset"] / tbl_name
        lance_dir = tbl_root / f"{tbl_name}.lance"
        tasks_pq = pq.read_table(tbl_root / "meta/tasks.parquet").to_pylist()
        task_lookup = {int(r["task_index"]): str(r["task"]) for r in tasks_pq}
        ds = lance.dataset(str(lance_dir))

        frag_spans = sorted(
            ep_record["lance_fragments"], key=lambda s: int(s["frame_start"])
        )
        fr_chunks: list[np.ndarray] = []
        ts_chunks: list[np.ndarray] = []
        tk_chunks: list[np.ndarray] = []
        st_chunks: list[np.ndarray] = []
        for sp in frag_spans:
            frag = ds.get_fragment(int(sp["fragment_id"]))
            row_indices = list(
                range(int(sp["phys_row_start"]), int(sp["phys_row_end"]))
            )
            tbl = frag.take(
                row_indices,
                columns=[
                    "episode_index",
                    "frame_index",
                    "timestamp",
                    "task_index",
                    "observation_state",
                ],
            )
            fr_chunks.append(
                tbl["frame_index"].to_numpy(zero_copy_only=False).astype(np.int64)
            )
            ts_chunks.append(
                tbl["timestamp"].to_numpy(zero_copy_only=False).astype(np.float64)
            )
            tk_chunks.append(
                tbl["task_index"].to_numpy(zero_copy_only=False).astype(np.int64)
            )
            st_col = tbl["observation_state"].combine_chunks()
            st_chunks.append(
                st_col.values.to_numpy(zero_copy_only=False)
                .reshape(len(tbl), 16)
                .astype(np.float64)
            )

        frames = np.concatenate(fr_chunks)
        times = np.concatenate(ts_chunks)
        tasks = np.concatenate(tk_chunks)
        states = np.concatenate(st_chunks, axis=0)
        if len(frames) != expected_len or not np.array_equal(
            frames, np.arange(expected_len, dtype=np.int64)
        ):
            raise ValueError(
                f"HY-UMI episode {ep_id} length/frame mismatch: got {len(frames)}, expected {expected_len}"
            )
        invalid_ranges = [
            (int(r["start_frame"]), int(r["end_frame"]))
            for r in (ep_record.get("other_ranges") or ())
            if r.get("kind") == "invalid_or_unknown_trimmed"
        ]
        valid_spans: list[tuple[int, int]] = []
        cur = 0
        for rs, re_f in sorted(invalid_ranges):
            if rs > cur:
                valid_spans.append((cur, rs + 1 if rs > 0 else 0))
            cur = re_f
        if not invalid_ranges:
            valid_spans = [(0, expected_len)]
        elif cur < expected_len - 1:
            valid_spans.append((cur, expected_len))

        subtask_changes = {
            int(i) for i in range(1, expected_len) if tasks[i] != tasks[i - 1]
        }
        valid_task_by_frame: dict[int, str] = {}
        distinct_tasks: list[str] = []
        last_t = ""
        for lo, hi in valid_spans:
            for f_i in range(lo, hi):
                t_str = normalize_task_text(task_lookup.get(int(tasks[f_i]), ""))
                if t_str:
                    last_t = t_str
                    if t_str not in distinct_tasks:
                        distinct_tasks.append(t_str)
                if last_t:
                    valid_task_by_frame[f_i] = last_t
        fb_task = (
            distinct_tasks[0] if distinct_tasks else str(ep_record.get("task") or "")
        )

        def _causal_task_fn(frame_no: int) -> tuple[str, list[str]]:
            cur_t = valid_task_by_frame.get(frame_no)
            if not cur_t:
                prior_k = [k for k in valid_task_by_frame if k <= frame_no]
                cur_t = valid_task_by_frame[max(prior_k)] if prior_k else fb_task
            seen_p: list[str] = []
            for k in sorted(valid_task_by_frame):
                if k > frame_no:
                    break
                tv = valid_task_by_frame[k]
                if tv and tv not in seen_p:
                    seen_p.append(tv)
            return cur_t, seen_p

        def _lance_loc_fn(frame_no: int) -> dict[str, int]:
            for sp in frag_spans:
                if int(sp["frame_start"]) <= frame_no <= int(sp["frame_end"]):
                    return {
                        "fragment_id": int(sp["fragment_id"]),
                        "physical_row": int(sp["phys_row_start"])
                        + (frame_no - int(sp["frame_start"])),
                    }
            raise RuntimeError(f"Frame {frame_no} missing from lance_fragments")

        return {
            "states": states,
            "timestamps": times,
            "subtask_boundary_frames": subtask_changes,
            "valid_spans": valid_spans,
            "causal_task_fn": _causal_task_fn,
            "lance_locator_fn": _lance_loc_fn,
        }

    import pyarrow.parquet as pq

    root = Path(data_dir) / source_cfg["dataset"]
    info_path = root / "meta/info.json"
    info = (
        json.loads(info_path.read_bytes())
        if info_path.is_file()
        else {
            "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
            "chunks_size": 1000,
        }
    )
    template = info.get(
        "data_path",
        "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    )
    chunks_size = int(info.get("chunks_size", 1000))
    shard = ep_record.get("shard") or {}
    c_i = int(shard.get("chunk_index", 0))
    f_i = int(shard.get("file_index", 0))

    is_droid = source_id in ("droid_success", "droid_failure")
    shard_path = root / template.format(chunk_index=c_i, file_index=f_i)
    schema_names = set(pq.read_schema(shard_path).names)
    has_subtasks = "language_events" in schema_names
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

    fr_parts: list[np.ndarray] = []
    ts_parts: list[np.ndarray] = []
    st_parts: list[np.ndarray] = []
    sub_parts: list[np.ndarray] = []
    got_rows = 0
    while True:
        cur_p = root / template.format(chunk_index=c_i, file_index=f_i)
        if not cur_p.is_file():
            break
        tbl = pq.read_table(
            cur_p, columns=cols, filters=[("episode_index", "=", ep_id)]
        )
        if len(tbl) == 0:
            if got_rows > 0:
                break
        else:
            _, e_fr, e_ts, e_st, e_sub = extract_parquet_table_arrays(
                tbl, is_droid=is_droid, has_subtasks=has_subtasks
            )
            fr_parts.append(e_fr)
            ts_parts.append(e_ts)
            st_parts.append(e_st)
            if e_sub is not None:
                sub_parts.append(e_sub)
            got_rows += len(e_fr)
        if got_rows >= expected_len:
            break
        f_i += 1
        if f_i >= chunks_size:
            c_i, f_i = c_i + 1, 0

    if not fr_parts:
        raise ValueError(f"Episode {ep_id} not found in Parquet shard {shard_path}")
    fr_arr = fr_parts[0] if len(fr_parts) == 1 else np.concatenate(fr_parts)
    ts_arr = ts_parts[0] if len(ts_parts) == 1 else np.concatenate(ts_parts)
    st_arr = st_parts[0] if len(st_parts) == 1 else np.concatenate(st_parts, axis=0)
    sub_arr = (
        None
        if not sub_parts
        else (sub_parts[0] if len(sub_parts) == 1 else np.concatenate(sub_parts))
    )
    if len(fr_arr) > 1 and not np.all(fr_arr[1:] >= fr_arr[:-1]):
        order = np.argsort(fr_arr, kind="mergesort")
        fr_arr = fr_arr[order]
        ts_arr = ts_arr[order]
        st_arr = st_arr[order]
        if sub_arr is not None:
            sub_arr = sub_arr[order]
    if len(fr_arr) != expected_len or not np.array_equal(
        fr_arr, np.arange(expected_len, dtype=np.int64)
    ):
        raise ValueError(
            f"Parquet episode {ep_id} non-contiguous or wrong length: got {len(fr_arr)}, expected {expected_len}"
        )
    subtask_frames = (
        {int(i) for i in np.flatnonzero(sub_arr)} if sub_arr is not None else set()
    )
    return {
        "states": st_arr,
        "timestamps": ts_arr,
        "subtask_boundary_frames": subtask_frames,
        "valid_spans": [(0, expected_len)],
        "causal_task_fn": None,
        "lance_locator_fn": None,
    }


def _source_tables(record, profile, root):
    """Project only telemetry columns, preserving physical row alignment across shards."""
    ep = record["episode_id"]

    def columns(names):
        wanted = {
            "episode_index",
            "frame_index",
            "timestamp",
            "observation.state",
            "observation_state",
            "observation.velocity",
            "observation.state.cartesian_position",
            "observation.state.gripper_position",
            "state",
            "action",
            "events",
            "language_events",
            "task_index",
            "other_information.observation_gripper_position",
            "other_information.observation_gripper_open_state",
        }
        return sorted(
            set(names) & wanted | {k for k in names if k.startswith("action.")}
        )

    if record.get("lance_fragments"):
        import lance

        name = record["table"]
        require(
            name and Path(name).name == name and name not in (".", ".."),
            "Invalid table name",
        )
        path = resolve_within_roots(root / name / f"{name}.lance", [root])
        ds = lance.dataset(str(path))
        projection = columns(ds.schema.names)
        for part in sorted(record["lance_fragments"], key=lambda s: s["frame_start"]):
            frag = ds.get_fragment(part["fragment_id"])
            indices = list(range(part["phys_row_start"], part["phys_row_end"]))
            require(
                frag is not None and indices and min(indices) >= 0,
                "Invalid Lance fragment",
            )
            rows = frag.take(indices, columns=projection).to_pylist()
            require(
                [r["frame_index"] for r in rows]
                == list(range(part["frame_start"], part["frame_end"] + 1)),
                "Wrong Lance fragment rows",
            )
            yield rows
        return

    import pyarrow.parquet as pq

    meta = resolve_within_roots(root / "meta/info.json", [root])
    info = json.loads(meta.read_bytes()) if meta.exists() else {}
    size = info.get("chunks_size", 1000)
    legacy = profile.embodiment["format"] == "lerobot_v21"
    template = info.get(
        "data_path",
        "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        if legacy
        else "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
    )
    shard = record.get("shard") or record
    metadata = root / "meta/episodes"
    if (
        "{file_index" in template
        and not {"data/file_index", "file_index"}.intersection(shard)
        and metadata.is_dir()
    ):
        matches = []
        for location in sorted(metadata.rglob("*.parquet")):
            matches.extend(
                pq.read_table(
                    resolve_within_roots(location, [root]),
                    columns=["data/chunk_index", "data/file_index"],
                    filters=[("episode_index", "=", ep)],
                ).to_pylist()
            )
        require(len(matches) == 1, "Missing or ambiguous episode metadata")
        shard = matches[0]
    chunk = shard.get("chunk_index", shard.get("data/chunk_index", 0))
    index = shard.get("file_index", shard.get("data/file_index", 0))
    seen = set()
    total = 0
    while total < record["length"]:
        rel = template.format(
            chunk_index=chunk,
            file_index=index,
            episode_index=ep,
            episode_chunk=ep // size,
        )
        path = resolve_within_roots(root / rel, [root])
        require(path not in seen, "Incomplete episode file")
        seen.add(path)
        rows = pq.read_table(
            path,
            columns=columns(pq.read_schema(path).names),
            filters=[("episode_index", "=", ep)],
        ).to_pylist()
        require(rows, "Episode missing from shard")
        yield rows
        total += len(rows)
        index += 1
        if index >= size or (
            total < record["length"]
            and "{file_index" in template
            and not (
                root / template.format(chunk_index=chunk, file_index=index)
            ).exists()
        ):
            chunk, index = chunk + 1, 0


def _telemetry(record, profile, data_dir):
    root = resolve_within_roots(profile.embodiment["dataset"], [Path(data_dir)])
    rows = sorted(
        (r for table in _source_tables(record, profile, root) for r in table),
        key=lambda r: r["frame_index"],
    )
    require(
        len(rows) == record["length"]
        and all(
            r["frame_index"] == f and r["episode_index"] == record["episode_id"]
            for f, r in enumerate(rows)
        ),
        "Inconsistent source rows",
    )
    states, commands, events = [], [], []
    for f, row in enumerate(rows):
        row = strip_annotations(row)
        if "observation.state.cartesian_position" in row:
            state = [
                *row["observation.state.cartesian_position"],
                float(np.asarray(row["observation.state.gripper_position"]).item()),
            ]
        else:
            state = row.get(
                "observation.state", row.get("observation_state", row.get("state"))
            )
        if profile.source in ("ri_droid", "ri_rh20t"):
            binary = np.asarray(
                row["other_information.observation_gripper_open_state"]
            ).item()
            require(
                binary in (0, 1) and state[-1] == binary,
                "Invalid RoboInter gripper opening state",
            )
        if profile.source == "ri_droid":
            closed = float(
                np.asarray(row["other_information.observation_gripper_position"]).item()
            )
            require(-0.02 <= closed <= 1.02, "Invalid RoboInter gripper position")
            state = [*state[:-1], 1 - min(1, max(0, closed))]
        if profile.source == "vifailback_right":
            require(
                not any(state[:7])
                and all(
                    row.get(k) is None or len(row[k]) == 14 and not any(row[k][:7])
                    for k in ("action", "observation.velocity")
                ),
                "Active omitted arm",
            )
            state = state[7:]
        states.append(state)
        commands.append(
            row.get(
                "action",
                {k: v for k, v in row.items() if k.startswith("action.")} or None,
            )
        )
        for key in ("events", "language_events", "task_index"):
            value = row.get(key)
            if (
                value is not None
                and value != []
                and (
                    not f
                    or key in ("events", "language_events")
                    or value != rows[f - 1].get(key)
                )
            ):
                if key == "events" and isinstance(value, (dict, list)):
                    for event in [value] if isinstance(value, dict) else value:
                        if isinstance(event, dict):
                            require(
                                event.get("frame", f) == f, "Misaligned event frame"
                            )
                            events.append({**event, "frame": f})
                        else:
                            events.append({"frame": f, "kind": key, "value": event})
                else:
                    events.append({"frame": f, "kind": key, "value": value})
    return states, [r["timestamp"] for r in rows], commands, events


def _poses(source, states, times, fps, profile):
    measurements = extract_embodiment_kinematics(source, states, times, fps=fps)
    calibrated = profile.embodiment["calibrated_aperture"]
    if calibrated and measurements["pos_mm"] is None:
        raise ValueError("Calibrated episode requires the configured FK asset")
    poses = []
    for i in range(len(states)):
        pose = {}
        for j, name in enumerate(measurements["arm_names"]):
            opening = float(measurements["grip"][i, j])
            if calibrated:
                arm = {"carriage_mm": round(opening, 4)}
            else:
                arm = {"relative_opening": opening}
            if measurements["pos_mm"] is not None:
                xyz = measurements["pos_mm"][i, j].tolist()
                arm["position_mm"] = [round(x, 4) for x in xyz] if calibrated else xyz
            else:
                arm["joints_rad"] = measurements["joints"][i, j].tolist()
            pose[name] = arm
        if profile.embodiment["has_mobile_base"]:
            pose["mobile_base"] = {
                "position_mm": (measurements["base_pos"][i] * 1000).tolist(),
                "yaw_rad": float(measurements["base_yaw_rad"][i]),
            }
        poses.append(pose)
    return poses


def load_episode_source(record, *, data_dir=None, profile=None) -> EpisodeSourcePacket:
    """Read a motion index record or in-memory arrays. Retain raw commands separately."""
    source = record["source"]
    if profile is None:
        cfg = (
            source_config(source, record.get("dataset", "."))
            if source in ROBOTS
            else None
        )
        profile = episode_profile(source, source_cfg=cfg)
    require(profile.source == source, "Wrong source profile")
    fps = float(record["fps"])
    require(
        np.isfinite(fps)
        and fps > 0
        and type(record["length"]) is int
        and record["length"] > 0,
        "Invalid source clock",
    )
    n = record["length"]
    events = list(record.get("events", ()))
    if "states" in record:
        raw, times = record["states"], record["timestamps"]
        commands = record.get("action", record.get("actions"))
    else:
        raw, times, commands, upstream = _telemetry(record, profile, data_dir)
        events.extend(upstream)
    states = np.asarray(raw, dtype=np.float64)
    times = np.asarray(times, dtype=np.float64)
    # HY-UMI's motion index uses half-open intervals for unusable leading
    # samples. Keep the original clock and Lance row numbers for replay.
    offset = 0
    if source == "hy_umi":
        for span in record.get("other_ranges", ()):
            if span["kind"] == "invalid_or_unknown_trimmed" and span["start_frame"] == 0:
                offset = span["end_frame"]
                require(
                    type(offset) is int and 0 < offset < n and not record.get("subtasks"),
                    "Invalid HY-UMI prefix",
                )
    require(
        states.ndim == 2
        and len(states) == n
        and times.shape == (n,)
        and n > 0
        and np.isfinite(states[offset:]).all()
        and regular_frame_times(times, fps),
        "Invalid measured trajectory",
    )
    if commands is None:
        commands = [None] * n
    require(len(commands) == n, "Wrong command count")
    if offset and np.isfinite(states[:offset]).all():
        # "unknown" may just denote a task transition. Preserve all measured
        # samples (and the original coordinate system) if they are usable.
        try:
            _poses(source, states[:offset], times[:offset], fps, profile)
        except ValueError as exc:
            if str(exc) != "invalid_hy_quaternion_or_gripper_range":
                raise
        else:
            offset = 0
    if offset:
        states, times, commands = states[offset:], times[offset:], commands[offset:]
        require(
            all(type(e["frame"]) is int and 0 <= e["frame"] < n for e in events),
            "Invalid native event",
        )
        events = [
            {**e, "frame": e["frame"] - offset}
            for e in events
            if e["frame"] >= offset
        ]
        n -= offset
    poses = _poses(source, states, times, fps, profile)
    targets = [None] * n
    # Only interpret absolute commands in a known state layout. Delta actions,
    # joint velocities and partially absent channels retain their native encoding.
    if source == "fineart":
        valid = [i for i, x in enumerate(commands) if x is not None]
        if valid:
            for i, pose in zip(
                valid,
                _poses(
                    source,
                    np.asarray([commands[j] for j in valid]),
                    times[valid],
                    fps,
                    profile,
                ),
            ):
                targets[i] = pose
    trajectory = []
    for i, cmd in enumerate(commands):
        trajectory.append(
            {
                "timestamp": float(times[i]),
                "state": poses[i],
                "observation": states[i].tolist(),
                "action": cmd.tolist()
                if isinstance(cmd, np.ndarray)
                else strip_annotations(cmd),
                "target": targets[i],
            }
        )
    return EpisodeSourcePacket(
        profile,
        record["episode_id"],
        fps,
        trajectory,
        [e for e in strip_annotations(events) if e.keys() - {"frame"}],
        normalize_task_text(record.get("task")) or "",
        record.get("revision", ""),
        strip_annotations(record.get("subtasks", ())),
        record.get("table", ""),
        ({"native_frame_offset": offset} if offset else {}) | {
            k: record[k]
            for k in (
                "shard",
                "lance_fragments",
                "chunk_index",
                "file_index",
                "data/chunk_index",
                "data/file_index",
            )
            if k in record
        },
    )


def episode_view_reader(record, packet, data_dir):
    """Return a causal native view provider f -> {camera: encoded image}."""
    from .media import episode_videos
    from .video_cache import VideoReader

    profile = packet.profile
    root = resolve_within_roots(profile.embodiment["dataset"], [Path(data_dir)])
    require(
        packet.episode == record["episode_id"]
        and record["source"] == profile.source
        and packet.table == record.get("table", ""),
        "Wrong video episode",
    )
    if record.get("lance_fragments"):
        import lance

        name = record["table"]
        require(
            name and Path(name).name == name and name not in (".", ".."),
            "Invalid table name",
        )
        ds = lance.dataset(
            str(resolve_within_roots(root / name / f"{name}.lance", [root]))
        )
        cols = {
            cam: cam.replace("observation.images.", "observation_images_")
            for cam in profile.cameras
        }

        def load(f):
            require(type(f) is int and 0 <= f < packet.n, "Frame out of range")
            f += packet.locator.get("native_frame_offset", 0)
            (part,) = [
                p
                for p in record["lance_fragments"]
                if p["frame_start"] <= f <= p["frame_end"]
            ]
            index = part["phys_row_start"] + f - part["frame_start"]
            (row,) = (
                ds.get_fragment(part["fragment_id"])
                .take([index], columns=["episode_index", "frame_index", *cols.values()])
                .to_pylist()
            )
            require(
                row["episode_index"] == packet.episode and row["frame_index"] == f,
                "Wrong Lance media row",
            )
            return {cam: row[col] for cam, col in cols.items()}

        return load
    meta = resolve_within_roots(root / "meta/info.json", [root])
    legacy = profile.embodiment["format"] == "lerobot_v21"
    info = (
        {"fps": packet.fps}
        if legacy and not meta.exists()
        else json.loads(meta.read_bytes())
    )
    require(float(info["fps"]) == packet.fps, "Wrong video fps")
    if legacy or "{episode_index" in info["video_path"]:
        videos = {
            k: {"video": v["path"], "from_timestamp": 0}
            for k, v in video_locations(info, packet.episode, profile.cameras).items()
        }
    else:
        fps, videos = episode_videos(root, packet.episode)
        require(
            fps == packet.fps and all(v["length"] == packet.n for v in videos.values()),
            "Wrong video clock",
        )

    cameras = {
        cam: (
            resolve_within_roots(root / videos[cam]["video"], [root]),
            videos[cam]["from_timestamp"],
            videos[cam].get("to_timestamp", float("inf")),
        )
        for cam in profile.cameras
    }
    return VideoReader(packet, cameras)
