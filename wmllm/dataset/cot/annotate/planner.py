"""Plan episode actions from overview images and measured cues, then compile numeric spans."""

from __future__ import annotations

import base64
import concurrent.futures
import io
import json
import math
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from wmllm.agent.backends import InvokeRequest, ModelInvoker
from wmllm.agent.backends.invoke import (
    DataValidationError,
    InvalidUsageError,
    validate_stdlib_schema,
)
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.annotate.windows import (
    project_and_validate_planned_spans,
    split_planning_windows,
    trim_edge_stationary_from_spans,
    validate_window_inventory,
    validate_window_plan,
)
from wmllm.dataset.cot.core.budget import BudgetedInvokerProxy, TokenBudgetTracker
from wmllm.dataset.cot.core.codec import (
    canonical_json,
    contains_nonfinite_number,
    resolve_within_roots,
    sha256_hex,
    utf8_safe_text,
    write_jsonl,
    write_sha256sums,
)
from wmllm.dataset.cot.core.contracts import BudgetExceededError
from wmllm.dataset.cot.ingest.kinematics import trajectory_kinematics
from wmllm.dataset.cot.ingest.media import (
    inspect_rgb_frame_bytes,
    render_multiview_composite_bytes,
)
from wmllm.dataset.cot.ingest.profiles import guard_droid_prompt
from wmllm.dataset.cot.ingest.readers import load_episode_full_trajectory
from wmllm.dataset.cot.ingest.segments import (
    build_episode_output_rows,
    compile_episode_segments,
    extract_episode_planning_cues,
)

from ..core.request_size import OversizedPlan
from ..core.scheduling import timed_out
from ..core.schema import build_episode_plan_schema
from ..ingest.overview import GRID_RULES, overview_images, overview_layout
from ..ingest.requests import episode_request
from ..ingest.sampling import candidate_cues
from ..ingest.spans import measured_span
from .windows import stitch_episode_windows

GLOBAL_PLAN_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["episode_overview", "actions"],
    "properties": {
        "episode_overview": {"type": "string", "minLength": 4},
        "actions": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "start_frame",
                    "action_end_frame",
                    "rough_phase",
                    "plan_note",
                ],
                "properties": {
                    "start_frame": {"type": "integer", "minimum": 0},
                    "action_end_frame": {"type": "integer", "minimum": 1},
                    "rough_phase": {
                        "type": "string",
                        "enum": [
                            "goal_directed_transition",
                            "physical_interaction",
                        ],
                    },
                    "plan_note": {"type": "string", "minLength": 3},
                },
            },
        },
    },
}


def _inventory_schema() -> dict[str, Any]:
    """Window-local identities for auditing only. Never feed hindsight into a state."""
    return {
        **GLOBAL_PLAN_SCHEMA,
        "required": [*GLOBAL_PLAN_SCHEMA["required"], "inventory"],
        "properties": {
            **GLOBAL_PLAN_SCHEMA["properties"],
            "inventory": {
                "type": "array",
                "items": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["id", "appearance", "first_observed_frame"],
                    "properties": {
                        "id": {"type": "string", "minLength": 1},
                        "appearance": {"type": "string", "minLength": 1},
                        "first_observed_frame": {"type": "integer", "minimum": 0},
                    },
                },
            },
        },
    }


def build_global_plan_system_prompt(embodiment_cfg: dict[str, Any]) -> str:
    """Build cross-embodiment global semantic segmentation instructions without embodiment-hardcoded assumptions."""
    arm_names = embodiment_cfg.get("arms") or (
        ["left", "right"] if embodiment_cfg.get("bimanual", True) else ["arm"]
    )
    arms = ", ".join(arm_names)
    phase_rule = (
        "BIMANUAL COORDINATION: Cut at genuine coordination phase changes (e.g., arm A finishes grasping/stabilizing so arm B begins handover/insertion, or synchronized bimanual lift finishes and transitions to placement)."
        if len(arm_names) == 2 and embodiment_cfg.get("bimanual", True)
        else "SINGLE-ARM PHASES: Cut when the physical sub-goal changes (e.g., opening a drawer ends and reaching inside begins). Keep small corrections within the same continuous attempt together."
    )
    calibrated = bool(embodiment_cfg.get("calibrated_aperture", False))
    grip_unit = str(
        embodiment_cfg.get("aperture_unit")
        or ("carriage_mm" if calibrated else "normalized_opening")
    )
    return (
        f"You perform whole-episode semantic action boundary planning for robot arms [{arms}] (gripper unit: `{grip_unit}`).\n"
        "Goal: Partition every active motion macro-interval `[macro_start, macro_end]` into contiguous, complete physical sub-goal actions `[start_frame, action_end_frame]`.\n"
        "Granularity rules:\n"
        "1. COMPLETE SEMANTIC SUB-GOALS: Do NOT chop a continuous approach, reach, or workspace transport into sub-second micro-fragments. Keep one coherent motion intent together:\n"
        "   - `reach / align to target` (or `reach + grasp + immediate micro-lift verify` when uninterrupted),\n"
        "   - `close jaws to grasp & lift clear of support`,\n"
        "   - `transport & align over destination`,\n"
        "   - `lower / insert + open jaws to release + clear fingertips`,\n"
        "   - `retract / return arm to neutral`.\n"
        "2. NEVER OVER-MERGE DISTINCT INTERACTIONS: Never swallow `grasp + full workspace transport + release` into a single span. Never merge actions across two different target objects.\n"
        "3. PRESERVE FAILED ATTEMPTS & RETRIES: If an arm closes on an object/air, slips or misses, reopens, and retries, keep the failed attempt and the retry as SEPARATE actions cut at the reversal/reopen boundary.\n"
        f"4. {phase_rule}\n"
        "5. EXACT COVERAGE: Within each `[macro_start, macro_end]`, actions must be contiguous (`next.start_frame == prev.action_end_frame`), start at `macro_start`, and end at `macro_end` with `start_frame < action_end_frame`."
    )


def select_episode_overview_frames(
    timestamps: np.ndarray,
    other_ranges: Sequence[dict[str, Any]],
    *,
    fps: float,
    window_range: tuple[int, int] | None = None,
    overview_interval_s: float = 1.0,
    max_overview_frames: int = 144,
    required_frames: Sequence[int] = (),
) -> list[int]:
    """Select `~1 Hz` overview frames across `[w_lo, w_hi]`, preserving active boundaries while thinning long stationary idle."""
    n = len(timestamps)
    if n == 0:
        return []
    w_lo, w_hi = (
        (0, n - 1)
        if window_range is None
        else (max(0, int(window_range[0])), min(n - 1, int(window_range[1])))
    )
    if w_hi <= w_lo:
        return [w_lo]

    stride = max(1, round(float(overview_interval_s) * fps))
    other_clipped = sorted(
        (
            max(w_lo, int(r["start_frame"])),
            min(w_hi, int(r["end_frame"])),
            str(r.get("kind") or "stationary_idle"),
        )
        for r in other_ranges
        if int(r["end_frame"]) > w_lo and int(r["start_frame"]) < w_hi
    )
    # Additional observations can fall in a stationary interval. Never forward
    # their label or source annotation to the planner.
    if any(type(f) is not int or not 0 <= f < n for f in required_frames):
        raise ValueError("Invalid additional planning observation")
    required = {f for f in required_frames if w_lo <= f <= w_hi}
    if max_overview_frames == 0:
        return sorted(set(range(w_lo, w_hi + 1, stride)) | required | {w_lo, w_hi})
    if required and len(required | {w_lo, w_hi}) > max_overview_frames:
        raise ValueError("Additional observations exceed the overview budget")
    must_keep = {w_lo, w_hi} | required
    picks = must_keep.copy()

    cur = w_lo
    for rs, re_f, kind in other_clipped:
        if rs > cur:
            must_keep.add(cur)
            must_keep.add(rs)
            picks.update(range(cur, rs + 1, stride))
            picks.add(rs)
        if kind == "stationary_idle":
            picks.add(rs)
            picks.add(re_f)
        cur = max(cur, re_f)
    if cur < w_hi:
        must_keep.add(cur)
        must_keep.add(w_hi)
        picks.update(range(cur, w_hi + 1, stride))
        picks.add(w_hi)

    ordered = sorted(f for f in picks if w_lo <= f <= w_hi)
    if len(ordered) <= max_overview_frames:
        return ordered

    pinned = sorted(f for f in must_keep if w_lo <= f <= w_hi)
    if len(pinned) >= max_overview_frames:
        if required:
            hard = required | {w_lo, w_hi}
            rest = sorted(set(pinned) - hard)
            idx = np.linspace(0, len(rest) - 1, num=max_overview_frames - len(hard), dtype=int)
            return sorted(hard | {rest[int(i)] for i in idx})
        idx_arr = np.linspace(0, len(pinned) - 1, num=max_overview_frames, dtype=int)
        return sorted({pinned[int(i)] for i in idx_arr})

    remaining_budget = max_overview_frames - len(pinned)
    pool = [f for f in ordered if f not in must_keep]
    idx_arr = np.linspace(0, len(pool) - 1, num=remaining_budget, dtype=int)
    return sorted({*pinned, *(pool[int(i)] for i in idx_arr)})


def decode_episode_overview_views(
    ep_record: dict[str, Any],
    frame_indices: Sequence[int],
    *,
    embodiment_cfg: dict[str, Any],
    data_dir: Path,
    base_dir: Path | None = None,
    near_black_rgb_max: int = 10,
) -> dict[int, dict[str, bytes]]:
    """Decode requested overview frames in 1 linear pass per camera across local images, HY-UMI Lance, or LeRobot MP4."""
    steps = sorted({int(f) for f in frame_indices if int(f) >= 0})
    if not steps:
        return {}
    allowed_roots = [Path(data_dir).resolve()]
    if base_dir is not None:
        allowed_roots.append(Path(base_dir).resolve())

    fps = float(ep_record.get("fps", 30.0))
    views_by_step: dict[int, dict[str, bytes]] = defaultdict(dict)

    if isinstance(ep_record.get("images_by_step"), dict):
        root_b = (base_dir or data_dir).resolve()
        img_map = ep_record["images_by_step"]
        for s_f in steps:
            v_map = img_map.get(str(s_f)) or img_map.get(s_f) or {}
            for cam, rel_img in sorted(v_map.items()):
                img_p = resolve_within_roots(
                    rel_img, allowed_roots, default_base=root_b
                )
                if not img_p.is_file():
                    continue
                raw = img_p.read_bytes()
                if inspect_rgb_frame_bytes(raw, near_black_rgb_max=near_black_rgb_max)[
                    "valid"
                ]:
                    views_by_step[s_f][str(cam)] = raw
        return dict(views_by_step)

    if ep_record.get("lance_fragments"):
        import lance

        tbl_name = str(ep_record["table"])
        ds_dir = resolve_within_roots(
            Path(embodiment_cfg["dataset"]) / tbl_name / f"{tbl_name}.lance",
            allowed_roots,
            default_base=Path(data_dir).resolve(),
        )
        ds = lance.dataset(str(ds_dir))
        cams = [
            *(embodiment_cfg.get("fixed_cameras") or ()),
            *(embodiment_cfg.get("wrist_cameras") or ()),
        ]
        img_cols = [
            c.replace("observation.images.", "observation_images_") for c in cams
        ]
        frag_spans = list(ep_record["lance_fragments"])
        by_frag: dict[int, list[tuple[int, int]]] = defaultdict(list)
        for s_f in steps:
            for sp in frag_spans:
                if int(sp["frame_start"]) <= s_f <= int(sp["frame_end"]):
                    phys = int(sp["phys_row_start"]) + (s_f - int(sp["frame_start"]))
                    by_frag[int(sp["fragment_id"])].append((s_f, phys))
                    break
        for frag_id, pairs in sorted(by_frag.items()):
            frag = ds.get_fragment(frag_id)
            phys_rows = [p for _, p in pairs]
            taken = frag.take(phys_rows, columns=["frame_index", *img_cols]).to_pylist()
            for (s_f, _), row in zip(pairs, taken, strict=True):
                if int(row["frame_index"]) != s_f:
                    continue
                for col in img_cols:
                    raw = bytes(row[col])
                    if inspect_rgb_frame_bytes(
                        raw, near_black_rgb_max=near_black_rgb_max
                    )["valid"]:
                        cam_name = col.replace(
                            "observation_images_", "observation.images."
                        )
                        views_by_step[s_f][cam_name] = raw
        return dict(views_by_step)

    import av

    ds_root = resolve_within_roots(
        embodiment_cfg["dataset"],
        allowed_roots,
        default_base=Path(data_dir).resolve(),
    )
    tol = max(1.0 / fps + 0.02, 0.05)
    videos_meta = ep_record.get("videos") or {}
    for cam_name in sorted(videos_meta):
        vinfo = videos_meta[cam_name]
        rel_v = vinfo["path"]
        from_ts = float(vinfo.get("from_timestamp", 0.0))
        vfile = resolve_within_roots(rel_v, [ds_root], default_base=ds_root)
        if not vfile.is_file():
            continue
        targets = [(s_f, round(from_ts + s_f / fps, 6)) for s_f in steps]
        min_t = targets[0][1]
        max_t = targets[-1][1]
        with av.open(str(vfile)) as container:
            stream = container.streams.video[0]
            stream.codec_context.thread_count = 1
            if stream.time_base is not None:
                container.seek(
                    max(0, int((min_t - 1.0) / float(stream.time_base))),
                    stream=stream,
                    backward=True,
                )
            # Linear pointer sweep across sorted `targets` so we don't keep hundreds of full decoded VideoFrames in RAM!
            t_idx = 0
            best_for_cur: tuple[float, Any] | None = None
            for fr in container.decode(stream):
                if fr.time is None:
                    continue
                ft = float(fr.time)
                if ft < min_t - tol:
                    continue
                while t_idx < len(targets) and ft > targets[t_idx][1] + 1e-4:
                    if best_for_cur is not None:
                        s_done, tgt_done = targets[t_idx]
                        if (tgt_done - best_for_cur[0]) <= tol:
                            buf = io.BytesIO()
                            best_for_cur[1].to_image().convert("RGB").save(
                                buf, format="JPEG", quality=85
                            )
                            raw = buf.getvalue()
                            if inspect_rgb_frame_bytes(
                                raw, near_black_rgb_max=near_black_rgb_max
                            )["valid"]:
                                views_by_step[s_done][cam_name] = raw
                    t_idx += 1
                    if (
                        t_idx < len(targets)
                        and best_for_cur is not None
                        and (
                            best_for_cur[0] > targets[t_idx][1] + 1e-4
                            or (targets[t_idx][1] - best_for_cur[0]) > tol
                        )
                    ):
                        best_for_cur = None
                if t_idx >= len(targets):
                    break
                if ft <= targets[t_idx][1] + 1e-4 and (targets[t_idx][1] - ft) <= tol:
                    best_for_cur = (ft, fr)
                if ft > max_t + tol:
                    break
            while t_idx < len(targets):
                if best_for_cur is not None:
                    s_done, tgt_done = targets[t_idx]
                    if (
                        best_for_cur[0] <= tgt_done + 1e-4
                        and (tgt_done - best_for_cur[0]) <= tol
                    ):
                        buf = io.BytesIO()
                        best_for_cur[1].to_image().convert("RGB").save(
                            buf, format="JPEG", quality=85
                        )
                        raw = buf.getvalue()
                        if inspect_rgb_frame_bytes(
                            raw, near_black_rgb_max=near_black_rgb_max
                        )["valid"]:
                            views_by_step[s_done][cam_name] = raw
                t_idx += 1
    return dict(views_by_step)


def build_overview_contact_sheets(
    views_by_step: dict[int, dict[str, bytes]],
    timestamps: np.ndarray,
    *,
    camera_order: Sequence[str],
    grid_cols: int = 3,
    grid_rows: int = 3,
    tile_cell_width: int = 320,
    tile_cell_height: int = 180,
    jpeg_quality: int = 82,
) -> tuple[list[CameraFrame], list[str]]:
    """Pack multi-view timestamp tiles into `3x3` overview contact-sheet `CameraFrame`s."""
    from PIL import Image

    valid_steps = [f for f in sorted(views_by_step) if views_by_step[f]]
    if not valid_steps:
        return [], []

    tiles: list[tuple[int, Any]] = []
    for s_f in valid_steps:
        t_rel = (
            float(timestamps[s_f] - timestamps[0]) if s_f < len(timestamps) else None
        )
        raw_tile, _, _, _ = render_multiview_composite_bytes(
            views_by_step[s_f],
            camera_order=camera_order,
            frame_no=s_f,
            timestamp_s=t_rel,
            max_cell_width=tile_cell_width,
            max_cell_height=tile_cell_height,
            jpeg_quality=85,
        )
        tiles.append((s_f, Image.open(io.BytesIO(raw_tile)).convert("RGB")))

    per_page = max(1, int(grid_cols) * int(grid_rows))
    pad = 6
    sheets: list[CameraFrame] = []
    tags: list[str] = []

    for page_idx, offset in enumerate(range(0, len(tiles), per_page)):
        chunk = tiles[offset : offset + per_page]
        tile_w = max(im.width for _, im in chunk)
        tile_h = max(im.height for _, im in chunk)
        used_rows = math.ceil(len(chunk) / float(grid_cols))
        used_cols = min(grid_cols, len(chunk))
        sheet_w = used_cols * tile_w + (used_cols + 1) * pad
        sheet_h = used_rows * tile_h + (used_rows + 1) * pad
        sheet = Image.new("RGB", (sheet_w, sheet_h), (10, 12, 16))
        for local_i, (_f_no, tile_im) in enumerate(chunk):
            r_i, c_i = divmod(local_i, grid_cols)
            x0 = pad + c_i * (tile_w + pad) + (tile_w - tile_im.width) // 2
            y0 = pad + r_i * (tile_h + pad) + (tile_h - tile_im.height) // 2
            sheet.paste(tile_im, (x0, y0))
        buf = io.BytesIO()
        sheet.save(buf, format="JPEG", quality=jpeg_quality)
        raw_sheet = buf.getvalue()
        f_list = [f_no for f_no, _ in chunk]
        cam_id = f"overview_grid_{page_idx:02d}"
        sheets.append(
            CameraFrame(
                camera=cam_id,
                image_base64=base64.b64encode(raw_sheet).decode("ascii"),
                mime_type="image/jpeg",
                width=sheet_w,
                height=sheet_h,
            )
        )
        tags.append(
            f"[grid={page_idx} frames={','.join(str(x) for x in f_list)}] <image>"
        )
    return sheets, tags


def plan_episode_semantic_segments(
    ep_record: dict[str, Any],
    *,
    planner: ModelInvoker,
    source_cfg: dict[str, Any],
    timing_cfg: dict[str, Any],
    planning_cfg: dict[str, Any] | None = None,
    sampling_cfg: dict[str, Any] | None = None,
    data_dir: Path,
    base_dir: Path | None = None,
    max_plan_window_s: float | None = None,
    near_black_rgb_max: int = 10,
    budget_tracker: TokenBudgetTracker | None = None,
) -> dict[str, Any]:
    """Execute global semantic planning for one episode and recompile full-rate spoiler-free segments & packets."""
    source_id = str(ep_record["source"])
    fps = float(ep_record["fps"])
    eff_plan_cfg = planning_cfg or {}
    overview_interval_s = float(eff_plan_cfg.get("overview_interval_s", 1.0))
    max_win_s = float(
        max_plan_window_s
        if max_plan_window_s is not None
        else eff_plan_cfg.get("max_single_plan_duration_s", 180.0)
    )
    max_ov_frames = int(eff_plan_cfg.get("max_overview_frames", 144))
    meas_interval_s = float(eff_plan_cfg.get("measurement_interval_s", 0.4))
    max_unsplit_s = float(eff_plan_cfg.get("max_unsplit_span_s", 18.0))
    grid_cols = int(eff_plan_cfg.get("grid_cols", 3))
    grid_rows = int(eff_plan_cfg.get("grid_rows", 3))
    tile_w = int(eff_plan_cfg.get("tile_cell_width", 320))
    tile_h = int(eff_plan_cfg.get("tile_cell_height", 180))

    traj = load_episode_full_trajectory(
        ep_record, source_cfg=source_cfg, data_dir=data_dir
    )
    states: np.ndarray = traj["states"]
    timestamps: np.ndarray = traj["timestamps"]
    subtask_frames: set[int] = traj["subtask_boundary_frames"]
    n_frames = len(states)
    other_ranges = list(ep_record.get("other_ranges") or ())

    # A camera boot frame can be black while state samples already exist.
    # Only trim one unobservable opening step, explicitly retaining its timeline.
    # Never relabel a later image as evidence at t=0.
    if (
        eff_plan_cfg.get("check_opening_frame", False)
        and n_frames > 2
        and not any(int(r["start_frame"]) <= 1 for r in other_ranges)
    ):
        opening = decode_episode_overview_views(
            ep_record,
            [0, 1],
            embodiment_cfg=source_cfg,
            data_dir=data_dir,
            base_dir=base_dir,
            near_black_rgb_max=near_black_rgb_max,
        )
        if not opening.get(0) and opening.get(1):
            other_ranges.insert(
                0,
                {
                    "start_frame": 0,
                    "end_frame": 1,
                    "duration_s": float(timestamps[1] - timestamps[0]),
                    "kind": "unobservable_opening",
                },
            )

    kin = trajectory_kinematics(source_id, traj, fps=fps)
    valid_from = kin.get("valid_from", 0)
    if valid_from:
        subtask_frames = {f for f in subtask_frames if f > valid_from}
    full_cues = extract_episode_planning_cues(
        source_id,
        kin,
        other_ranges,
        timestamps=timestamps,
        fps=fps,
        source_cfg=source_cfg,
        subtask_boundary_frames=subtask_frames,
        measurement_interval_s=meas_interval_s,
    )
    active_macro_spans = [
        (int(pair[0]), int(pair[1])) for pair in full_cues["active_macro_spans"]
    ]
    if not active_macro_spans:
        raise ValueError(
            f"Episode {ep_record.get('episode_id')} has no active motion spans"
        )

    plan_windows = split_planning_windows(
        n_frames,
        timestamps,
        other_ranges,
        kin=kin,
        fps=fps,
        max_window_s=max_win_s,
        subtask_boundary_frames=subtask_frames,
    )
    win_ov_frames: dict[int, list[int]] = {}
    all_ov_needed: set[int] = set()
    for w_meta in plan_windows:
        ov_f = select_episode_overview_frames(
            timestamps,
            other_ranges,
            fps=fps,
            window_range=(max(valid_from, w_meta["query_start"]), w_meta["query_end"]),
            overview_interval_s=overview_interval_s,
            max_overview_frames=max_ov_frames,
            required_frames=ep_record.get("extra_observation_frames") or (),
        )
        win_ov_frames[w_meta["window_index"]] = ov_f
        all_ov_needed.update(ov_f)

    decoded_views = decode_episode_overview_views(
        ep_record,
        sorted(all_ov_needed),
        embodiment_cfg=source_cfg,
        data_dir=data_dir,
        base_dir=base_dir,
        near_black_rgb_max=near_black_rgb_max,
    )
    if not decoded_views:
        raise ValueError(
            f"No valid overview camera frames decoded for episode {ep_record.get('episode_id')}"
        )

    camera_order = [
        *(source_cfg.get("fixed_cameras") or ()),
        *(source_cfg.get("wrist_cameras") or ()),
    ]
    sys_prompt = build_global_plan_system_prompt(source_cfg)
    if source_id in ("vifailback", "vifailback_right"):
        sys_prompt += (
            "\nSpeeds are joint-space rad/s. Grippers use raw encoder units. "
            "Use visual evidence for Cartesian directions and contact. A requested arm "
            "can differ from the moving arm. Missing arm telemetry is not evidence of stillness."
        )
    use_inventory = eff_plan_cfg.get("include_inventory", False)
    schema = _inventory_schema() if use_inventory else GLOBAL_PLAN_SCHEMA
    if use_inventory:
        sys_prompt += (
            "\n6. List task objects with stable descriptive snake_case IDs, visible appearance "
            "and the earliest supplied tile frame in which you see each. Refer to those IDs "
            "in brief plan_note fields. Omit unseen objects. Do not predict outcomes. "
            "Separate meaningful reaching, grasping, carrying and placing phases. "
            "Use trajectory timing for contact boundaries. Cues are suggestions, not mandatory cuts."
        )
    effective_tracker = (
        budget_tracker if budget_tracker is not None else TokenBudgetTracker(None)
    )
    pre_in = effective_tracker.input_tokens
    pre_out = effective_tracker.output_tokens
    pre_tot = effective_tracker.total_tokens
    pre_calls = effective_tracker.calls
    pre_unmetered = effective_tracker.unmetered_calls
    inv: Any = BudgetedInvokerProxy(planner, effective_tracker)

    raw_actions_by_window: list[tuple[dict[str, int], list[dict[str, Any]]]] = []
    window_audit_notes: list[dict[str, Any]] = []
    total_contact_sheets = 0

    for w_meta in plan_windows:
        w_idx = w_meta["window_index"]
        q_lo = w_meta["query_start"]
        q_hi = w_meta["query_end"]
        w_views = {
            f: decoded_views[f] for f in win_ov_frames[w_idx] if decoded_views.get(f)
        }
        sheets, sheet_tags = build_overview_contact_sheets(
            w_views,
            timestamps,
            camera_order=camera_order,
            grid_cols=grid_cols,
            grid_rows=grid_rows,
            tile_cell_width=tile_w,
            tile_cell_height=tile_h,
        )
        if not sheets:
            raise ValueError(
                f"Planning window {w_idx} [{q_lo}, {q_hi}] produced 0 valid contact sheets"
            )
        total_contact_sheets += len(sheets)

        win_cues = (
            full_cues
            if len(plan_windows) == 1
            else extract_episode_planning_cues(
                source_id,
                kin,
                other_ranges,
                timestamps=timestamps,
                fps=fps,
                source_cfg=source_cfg,
                subtask_boundary_frames=subtask_frames,
                window_range=(q_lo, q_hi),
                measurement_interval_s=meas_interval_s,
            )
        )
        prompt_ctx = {
            "task": ep_record.get("episode_full_task") or ep_record.get("task"),
            "fps": fps,
            "episode_total_frames": n_frames,
            "planning_window_frames": [q_lo, q_hi],
            "active_macro_spans": win_cues["active_macro_spans"],
            "stationary_or_trimmed_ranges": [
                {
                    "start_frame": int(r["start_frame"]),
                    "end_frame": int(r["end_frame"]),
                    "kind": r.get("kind", "stationary_idle"),
                }
                for r in other_ranges
                if int(r["end_frame"]) > q_lo and int(r["start_frame"]) < q_hi
            ],
            "candidate_kinematic_cues": win_cues["candidate_cues"],
            "trajectory_table": win_cues["trajectory_table"],
        }
        guard_droid_prompt(source_id, prompt_ctx, sheet_tags)
        user_msg = (
            "\n".join(sheet_tags)
            + "\n\nSegment the active motion macro-intervals in `planning_window_frames` into complete semantic physical actions:\n"
            + canonical_json(prompt_ctx)
        )
        res = inv.invoke(
            InvokeRequest(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_msg},
                ],
                frames=tuple(sheets),
                schema=schema,
                schema_name="global_episode_plan_v1",
            )
        )
        if contains_nonfinite_number(res.data):
            raise ValueError("Global planning payload contains non-finite float")
        try:
            validate_stdlib_schema(res.data, schema, root=schema)
        except DataValidationError as exc:
            raise ValueError(
                f"Global planning response failed JSON Schema at {list(exc.path)}: {exc.detail}"
            ) from exc

        assert isinstance(res.data, dict)
        shown_window_frames = sorted(w_views)
        validate_window_inventory(res.data, shown_window_frames)
        if eff_plan_cfg.get("validate_window_coverage", False):
            validate_window_plan(
                res.data, win_cues["active_macro_spans"], shown_window_frames
            )
        win_actions = list(res.data["actions"])
        raw_actions_by_window.append((w_meta, win_actions))
        window_audit_notes.append(
            {
                "window_index": w_idx,
                "query_frames": [q_lo, q_hi],
                "nominal_frames": [w_meta["nominal_start"], w_meta["nominal_end"]],
                "contact_sheets": len(sheets),
                "overview_frames": len(w_views),
                "episode_overview": res.data["episode_overview"],
                "inventory": res.data.get("inventory", []),
                "overview_frame_ids": sorted(w_views),
                "raw_actions": win_actions,
            }
        )

    final_spans, proj_stats = project_and_validate_planned_spans(
        raw_actions_by_window,
        n_frames=n_frames,
        active_macro_spans=active_macro_spans,
        kin=kin,
        fps=fps,
        source_cfg=source_cfg,
        max_unsplit_span_s=max_unsplit_s,
    )
    final_spans, other_ranges, edge_trimmed = trim_edge_stationary_from_spans(
        final_spans,
        other_ranges,
        kin=kin,
        timestamps=timestamps,
        fps=fps,
        source_cfg=source_cfg,
        timing_cfg=timing_cfg,
    )
    proj_stats["edge_stationary_trimmed"] = edge_trimmed
    seg_res = compile_episode_segments(
        source_id,
        states,
        timestamps,
        final_spans,
        other_ranges,
        fps=fps,
        source_cfg=source_cfg,
        timing_cfg=timing_cfg,
        sampling_cfg=sampling_cfg,
        subtask_boundary_frames=subtask_frames,
        adaptive_middle_frames=True,
        kin=kin,
    )
    proj_stats["final_segment_count"] = len(seg_res["segments"])
    hold_ratio = float(timing_cfg.get("default_hold_sample_ratio", 0.05))
    updated_ep, windows_rows, segments_rows, frames_rows, holds_rows = (
        build_episode_output_rows(
            ep_record,
            seg_res,
            hold_ratio=hold_ratio,
            causal_task_fn=traj["causal_task_fn"],
            lance_locator_fn=traj["lance_locator_fn"],
        )
    )

    # Strict programmatic causal firewall check: explicit allowlists + recursive forbidden-key scan so ZERO planning prose enters downstream packets!
    forbidden_plan_keys = {
        "episode_overview",
        "inventory",
        "first_observed_frame",
        "plan_note",
        "planning_notes",
        "rough_phase",
        "raw_actions",
        "windows_detail",
    }
    allowed_frame_keys = {
        "source",
        "table",
        "episode_id",
        "group",
        "action_index",
        "frame",
        "end_frame",
        "confirmed_frame",
        "settle_check_until_frame",
        "fps",
        "process_frames",
        "pre_state_lookback_frames",
        "causal_lookback_frames",
        "risk_tier",
        "media_status",
        "split",
        "lance_locators",
        "images_by_step",
        "videos",
    }
    allowed_segment_keys = {
        "source",
        "table",
        "episode_id",
        "group",
        "task",
        "causal_prior_tasks",
        "fps",
        "start_frame",
        "action_end_frame",
        "confirmed_frame",
        "settle_check_until_frame",
        "action_index",
        "duration_s",
        "cut_reason",
        "phase",
        "gripper_action",
        "dominant_arm",
        "bimanual_active",
        "stationary_partner_present",
        "exact_cartesian_mm",
        "position_unit",
        "arm_path",
        "base_path",
        "grip_start",
        "grip_end",
        "grip_delta",
        "grip_range",
        "grip_min",
        "grip_max",
        "base_delta_xy_yaw",
        "base_yaw_rad", "base_xy_m", "base_path_m",
        "eef_start_mm",
        "eef_end_mm",
        "z_delta",
        "z_delta_unit",
        "z_delta_is_proxy",
        "z_delta_mm",
        "z_max_rise_mm",
        "z_max_drop_mm",
        "joint_delta_rad",
        "trajectory_knots",
        "overmerge_flags",
        "attempt_flag",
        "aperture_grade_before",
        "aperture_grade_after",
        "process_frames",
        "pre_state_lookback_frames",
        "causal_lookback_frames",
        "risk_tier",
        "merged_micro_motion",
    }

    def _scan_no_forbidden_keys(node: Any) -> None:
        if isinstance(node, dict):
            leaked_k = forbidden_plan_keys & {str(k) for k in node}
            if leaked_k:
                raise RuntimeError(
                    f"Causal firewall violation: planning keys {sorted(leaked_k)} leaked into downstream packets"
                )
            for v_sub in node.values():
                _scan_no_forbidden_keys(v_sub)
        elif isinstance(node, (list, tuple)):
            for item_sub in node:
                _scan_no_forbidden_keys(item_sub)

    for f_chk in frames_rows:
        extra_f = set(f_chk) - allowed_frame_keys
        if extra_f:
            raise RuntimeError(
                f"Causal firewall violation: unexpected frame packet keys {sorted(extra_f)}"
            )
    for s_chk in segments_rows:
        extra_s = set(s_chk) - allowed_segment_keys
        if extra_s:
            raise RuntimeError(
                f"Causal firewall violation: unexpected segment keys {sorted(extra_s)}"
            )
    for row_chk in (
        updated_ep,
        *segments_rows,
        *frames_rows,
        *windows_rows,
        *holds_rows,
    ):
        _scan_no_forbidden_keys(row_chk)

    tot_in = effective_tracker.input_tokens - pre_in
    tot_out = effective_tracker.output_tokens - pre_out
    tot_tok = effective_tracker.total_tokens - pre_tot
    calls_used = effective_tracker.calls - pre_calls
    audit_record = {
        "source": source_id,
        "episode_id": ep_record["episode_id"],
        "group": ep_record["group"],
        "status": "planned",
        "planning_windows": len(plan_windows),
        "unobservable_ranges": [
            r for r in other_ranges if r.get("kind") == "unobservable_opening"
        ],
        "contact_sheets": total_contact_sheets,
        "overview_timestamps": len(decoded_views),
        "calls": calls_used,
        "input_tokens": tot_in,
        "output_tokens": tot_out,
        "unattributed_tokens": max(0, tot_tok - tot_in - tot_out),
        "total_tokens": tot_tok,
        "usage_metered": (
            calls_used > 0 and effective_tracker.unmetered_calls == pre_unmetered
        ),
        "old_micro_segments": (ep_record.get("stats") or {}).get("num_segments"),
        "planned_semantic_segments": len(segments_rows),
        **proj_stats,
        "windows_detail": window_audit_notes,
    }
    return {
        "episode": updated_ep,
        "windows": windows_rows,
        "segments": segments_rows,
        "frames": frames_rows,
        "holds": holds_rows,
        "audit": audit_record,
    }


def _rebase_local_images(planned, base: Path, data_dir: Path, target: Path) -> None:
    """Keep packet-local image maps usable when frames.jsonl moves to the plan directory."""
    mapping = planned["episode"].get("images_by_step")
    if not isinstance(mapping, dict):
        return
    roots = [base.resolve(), data_dir.resolve()]
    paths = {}
    for by_camera in mapping.values():
        for name, value in by_camera.items():
            if value not in paths:
                original = resolve_within_roots(value, roots, default_base=base)
                if original.is_relative_to(roots[1]):
                    paths[value] = str(original)
                else:
                    # Local fixtures outside data_dir are inaccessible to the next stage.
                    # Preserve their bytes in the new allowed root, once per unique image.
                    from PIL import Image

                    raw = original.read_bytes()
                    with Image.open(io.BytesIO(raw)) as image:
                        suffix = {"JPEG": ".jpg", "PNG": ".png", "WEBP": ".webp"}[
                            image.format
                        ]
                        image.verify()
                    dest = target / "images" / (sha256_hex(raw) + suffix)
                    dest.parent.mkdir(exist_ok=True)
                    if not dest.is_file():
                        dest.write_bytes(raw)
                    paths[value] = str(dest.relative_to(target))
            by_camera[name] = paths[value]
    for packet in planned["frames"]:
        packet["images_by_step"] = mapping


def run_batch_global_planning(
    episodes_jsonl: Path,
    out_dir: Path,
    *,
    source: str,
    planner: ModelInvoker,
    motion_cfg: dict[str, Any],
    data_dir: Path,
    episodes_filter: Sequence[int] | None = None,
    limit: int | None = None,
    max_plan_window_s: float | None = None,
    max_total_tokens: int | None = None,
    workers: int = 1,
    planner_factory: Callable[[], ModelInvoker] | None = None,
    plan_metadata: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run batch global semantic planning over `episodes.jsonl` and emit recompiled `<out>/<source>/*.jsonl`."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    if source not in motion_cfg["sources"]:
        raise ValueError(f"Unknown source {source!r}")

    source_cfg = motion_cfg["sources"][source]
    timing_cfg = motion_cfg["timing"]
    planning_cfg = motion_cfg.get("planning") or {}
    sampling_cfg = motion_cfg.get("evidence_sampling") or {}
    hygiene_cfg = motion_cfg.get("media_hygiene") or {}
    near_black = int(hygiene_cfg.get("near_black_rgb_max", 10))

    wanted_eps = {int(x) for x in episodes_filter} if episodes_filter else None
    ep_rows: list[dict[str, Any]] = []
    with episodes_jsonl.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if str(row.get("source")) != source:
                continue
            if wanted_eps is not None and int(row["episode_id"]) not in wanted_eps:
                continue
            ep_rows.append(row)
            if limit is not None and len(ep_rows) >= limit:
                break

    selected_ids = {int(row["episode_id"]) for row in ep_rows}
    if len(selected_ids) != len(ep_rows):
        raise ValueError("Duplicate episode selected for global planning")
    if wanted_eps is not None and limit is None and wanted_eps - selected_ids:
        raise ValueError(
            f"Missing requested episodes: {sorted(wanted_eps - selected_ids)}"
        )

    prior_quarantine: list[dict[str, Any]] = []
    sib_q = episodes_jsonl.parent / "quarantine.jsonl"
    if sib_q.is_file():
        with sib_q.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    q_row = json.loads(line)
                    if (
                        wanted_eps is None
                        or int(q_row.get("episode_id", -1)) in wanted_eps
                    ):
                        prior_quarantine.append(q_row)

    out_dir.mkdir(parents=True)
    src_dir = out_dir / source
    src_dir.mkdir(parents=True)
    if plan_metadata is not None:
        (out_dir / "plan_config.json").write_text(
            json.dumps(plan_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    t0 = time.perf_counter()
    tracker = TokenBudgetTracker(max_total_tokens)
    base_dir = episodes_jsonl.parent

    def _plan_one_indexed(
        item: tuple[int, dict[str, Any]],
    ) -> tuple[int, dict[str, Any]]:
        ord_idx, ep_rec = item
        if tracker.stopped or (
            max_total_tokens is not None and tracker.total_tokens >= max_total_tokens
        ):
            tracker.mark_stopped(
                f"consumed_tokens={tracker.total_tokens} >= max_total_tokens={max_total_tokens}"
            )
            return ord_idx, {"kind": "stopped"}

        active_planner = (
            planner_factory()
            if (workers > 1 and planner_factory is not None)
            else planner
        )
        ep_tracker = TokenBudgetTracker(max_total_tokens, parent=tracker)
        try:
            planned = plan_episode_semantic_segments(
                ep_rec,
                planner=active_planner,
                source_cfg=source_cfg,
                timing_cfg=timing_cfg,
                planning_cfg=planning_cfg,
                sampling_cfg=sampling_cfg,
                data_dir=data_dir,
                base_dir=base_dir,
                max_plan_window_s=max_plan_window_s,
                near_black_rgb_max=near_black,
                budget_tracker=ep_tracker,
            )
            _rebase_local_images(planned, base_dir, data_dir, src_dir)
            return ord_idx, {"kind": "ok", "data": planned}
        except BudgetExceededError as exc:
            tracker.mark_stopped(str(exc))
            return ord_idx, {
                "kind": "budget_stopped",
                "audit": {
                    "source": source,
                    "episode_id": ep_rec.get("episode_id"),
                    "group": ep_rec.get("group"),
                    "status": "aborted_budget",
                    "calls": ep_tracker.calls,
                    "input_tokens": ep_tracker.input_tokens,
                    "output_tokens": ep_tracker.output_tokens,
                    "unattributed_tokens": max(
                        0,
                        ep_tracker.total_tokens
                        - ep_tracker.input_tokens
                        - ep_tracker.output_tokens,
                    ),
                    "total_tokens": ep_tracker.total_tokens,
                    "usage_metered": ep_tracker.unmetered_calls == 0,
                    "budget_stop_reason": str(exc),
                },
            }
        except (
            InvalidUsageError,
            ValueError,
            TypeError,
            KeyError,
            RuntimeError,
            OSError,
        ) as exc:
            safe_err = utf8_safe_text(str(exc))
            if isinstance(exc, InvalidUsageError) and max_total_tokens is not None:
                tracker.mark_stopped(safe_err)
            return ord_idx, {
                "kind": "quarantined",
                "quarantine": {
                    "source": source,
                    "episode_id": ep_rec.get("episode_id"),
                    "group": ep_rec.get("group"),
                    "reason": "global_planning_error",
                    "detail": safe_err,
                },
                "audit": {
                    "source": source,
                    "episode_id": ep_rec.get("episode_id"),
                    "group": ep_rec.get("group"),
                    "status": "quarantined_planning_error",
                    "calls": ep_tracker.calls,
                    "input_tokens": ep_tracker.input_tokens,
                    "output_tokens": ep_tracker.output_tokens,
                    "unattributed_tokens": max(
                        0,
                        ep_tracker.total_tokens
                        - ep_tracker.input_tokens
                        - ep_tracker.output_tokens,
                    ),
                    "total_tokens": ep_tracker.total_tokens,
                    "usage_metered": (
                        ep_tracker.calls > 0 and ep_tracker.unmetered_calls == 0
                    )
                    if ep_tracker.calls > 0
                    else True,
                    "error": safe_err,
                },
            }

    indexed_inputs = list(enumerate(ep_rows))
    if workers == 1 or len(indexed_inputs) <= 1:
        raw_results = [_plan_one_indexed(it) for it in indexed_inputs]
    else:
        pool_w = min(workers, len(indexed_inputs))
        with concurrent.futures.ThreadPoolExecutor(max_workers=pool_w) as executor:
            raw_results = list(executor.map(_plan_one_indexed, indexed_inputs))

    raw_results.sort(key=lambda pair: pair[0])

    episodes_out: list[dict[str, Any]] = []
    windows_out: list[dict[str, Any]] = []
    segments_out: list[dict[str, Any]] = []
    frames_out: list[dict[str, Any]] = []
    holds_out: list[dict[str, Any]] = []
    quarantine_out: list[dict[str, Any]] = list(prior_quarantine)
    audits_out: list[dict[str, Any]] = []

    for _, outcome in raw_results:
        kind = outcome["kind"]
        if kind == "ok":
            d = outcome["data"]
            episodes_out.append(d["episode"])
            windows_out.extend(d["windows"])
            segments_out.extend(d["segments"])
            frames_out.extend(d["frames"])
            holds_out.extend(d["holds"])
            audits_out.append(d["audit"])
        elif kind == "quarantined":
            quarantine_out.append(outcome["quarantine"])
            audits_out.append(outcome["audit"])
        elif kind == "budget_stopped" and outcome["audit"]["calls"] > 0:
            audits_out.append(outcome["audit"])

    write_jsonl(src_dir / "episodes.jsonl", episodes_out)
    write_jsonl(src_dir / "windows.jsonl", windows_out)
    write_jsonl(src_dir / "segments.jsonl", segments_out)
    write_jsonl(src_dir / "frames.jsonl", frames_out)
    write_jsonl(src_dir / "holds.jsonl", holds_out)
    write_jsonl(src_dir / "quarantine.jsonl", quarantine_out)
    write_jsonl(src_dir / "planning_audit.jsonl", audits_out)
    write_jsonl(out_dir / "planning_audit.jsonl", audits_out)

    wall_s = round(time.perf_counter() - t0, 3)
    old_seg_sum = sum(
        int(a.get("old_micro_segments") or 0)
        for a in audits_out
        if a.get("status") == "planned"
    )
    overrun_tokens = (
        max(0, tracker.total_tokens - max_total_tokens)
        if max_total_tokens is not None
        else 0
    )
    summary = {
        "source": source,
        "allow_idle_passive_settle": bool(
            (motion_cfg.get("timing") or {}).get("allow_idle_passive_settle", False)
        ),
        "workers": workers,
        "wall_clock_seconds": wall_s,
        "episodes_requested": len(ep_rows),
        "episodes_planned": len(episodes_out),
        "quarantined_episodes": len(quarantine_out),
        "old_kinematic_segments": old_seg_sum,
        "planned_semantic_segments": len(segments_out),
        "f3_frame_packets": len(frames_out),
        "windows": len(windows_out),
        "hold_segments": len(holds_out),
        "total_calls": tracker.calls,
        "unmetered_calls": tracker.unmetered_calls,
        "usage_metered": tracker.unmetered_calls == 0,
        "total_input_tokens": tracker.input_tokens,
        "total_output_tokens": tracker.output_tokens,
        "unattributed_tokens": max(
            0, tracker.total_tokens - tracker.input_tokens - tracker.output_tokens
        ),
        "total_tokens": tracker.total_tokens,
        "budget_stopped": tracker.stopped,
        "budget_stop_reason": tracker.stop_reason,
        "budget_overrun_tokens": overrun_tokens,
    }
    (src_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(src_dir)
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(out_dir)
    return summary


EPISODE_PLAN_RULES = """Plan the complete observed manipulation in English. Cover [lo,hi) exactly once
with ordered semantic actions and genuine idle ranges. Use absolute frame numbers.
Preserve retries, concurrent activity, passive movement and returns to rest. Set confirm to null
unless an outcome is only observable later. Describe each distinct object or support by appearance
and first visible frame in this window. Use stable descriptive snake_case IDs. At the seam give
the frame lo, a continuation flag for the same unfinished action, and explicit aliases from each
reused local ID to the previous canonical ID, including unchanged IDs. No aliases in the first window.
Camera order is row-major. External views on a mobile base cannot establish a static reference."""


def plan_whole_episode(packet, read_views, invoker, model, *, planning_feedback=None, overview=None):
    cfg = packet.profile.config["planning"]
    size = max(1, round(cfg["max_single_plan_duration_s"] * packet.fps))
    windows = []
    previous = {"inventory": [], "spans": []}
    times = [r["timestamp"] for r in packet.trajectory]
    cues = candidate_cues(packet)
    lo, level = 0, 0
    hi = min(packet.n, size)
    schema = build_episode_plan_schema(window=True)
    while lo < packet.n:
        indices = select_episode_overview_frames(
            times,
            (),
            fps=packet.fps,
            window_range=(lo, hi - 1),
            overview_interval_s=cfg["overview_interval_s"],
            max_overview_frames=cfg["max_overview_frames"],
        )
        if lo:
            indices.insert(0, lo - 1)
        context = {
            "lo": lo,
            "hi": hi,
            "n": packet.n,
            "task": packet.task,
            "inventory": previous["inventory"],
            "previous_action": previous["spans"][-1:],
            "measured": measured_span(packet, lo, hi - 1),
            "cues": {str(t): v for t, v in cues.items() if lo <= t < hi},
            "subtasks": [
                v
                for v in packet.subtasks
                if v["start_frame"] < hi and v["end_frame_exclusive"] > lo
            ],
            "event_frames": sorted(
                {v["frame"] for v in packet.events if lo <= v["frame"] < hi}
            ),
        }
        if planning_feedback:
            context["previous_plan_validation_error"] = planning_feedback
        rules, layout, limit = EPISODE_PLAN_RULES, None, None
        legacy = overview and len(windows) < overview["cached_prefix"]
        if overview and not legacy:
            target, limit = overview["target"], overview["limit"]
            layout, estimate = overview_layout(
                packet, indices, read_views, context, schema, rules, target, level
            )
            # Avoid a tiny trailing window when the remainder fits under the ceiling.
            if estimate > target and hi - lo > 1 and (estimate > limit or hi != packet.n):
                hi = lo + max(1, int((hi - lo) * target / estimate * 0.96))
                continue
            if layout:
                context["sheet_frames"] = layout[2]
                rules += GRID_RULES
        can_split = bool(limit and hi - lo > 1 and level < 2)
        try:
            answer = episode_request(
                packet, invoker, model, "episode_plan", rules, context, schema,
                overview_images(packet, indices, read_views, layout),
                token_limit=limit, shrinkable=can_split, cache_only=bool(legacy),
            )
        except OversizedPlan:
            if hi - lo <= 1:
                raise
            hi = lo + (hi - lo) // 2
            continue
        except (TimeoutError, RuntimeError) as exc:
            if not can_split or not timed_out(exc):
                raise
            level += 1
            size = max(1, (hi - lo) // 2)
            hi = lo + size
            continue
        windows.append((lo, hi, answer))
        previous = stitch_episode_windows(packet.n, windows, complete=hi == packet.n)
        lo, hi, level = hi, min(packet.n, hi + size), 0
    return previous
