"""Camera composites, visual settling, locator decoding and media checks."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from wmllm.dataset.cot.core.codec import resolve_within_roots, sha256_hex
from wmllm.dataset.cot.core.contracts import require
from wmllm.dataset.cot.ingest.profiles import source_profiles


def detect_visual_passive_settle_detail(
    fixed_view_frames: dict[int, bytes | np.ndarray],
    *,
    action_end_frame: int,
    max_frame: int,
    mad_threshold: float = 1.5,
    quiet_consecutive: int = 2,
    thumb_size: int = 32,
) -> tuple[int, bool, str]:
    """Evaluate passive fixed-view settling over `[action_end_frame, max_frame]`.

    Returns `(confirmed_frame, settled, status)` where `status` distinguishes:
    - `"settled"`: `quiet_consecutive` adjacent fixed-view pairs fell below `mad_threshold`
    - `"unsettled"`: `>= quiet_consecutive + 1` frames were evaluated and visual motion persisted up to `max_frame`
    - `"insufficient_evidence"`: fewer than `quiet_consecutive + 1` valid frames were available
    """
    from PIL import Image

    ordered = sorted(
        f for f in fixed_view_frames if action_end_frame <= int(f) <= max_frame
    )
    if max_frame <= action_end_frame:
        ok = bool(ordered)
        return (action_end_frame, ok, "settled" if ok else "insufficient_evidence")
    need_quiet = max(1, int(quiet_consecutive))
    if len(ordered) < need_quiet + 1:
        return (
            ordered[-1] if ordered else action_end_frame,
            False,
            "insufficient_evidence",
        )

    def _to_thumb(val: bytes | np.ndarray) -> np.ndarray:
        if isinstance(val, np.ndarray):
            arr = val.astype(np.float32)
            if arr.ndim == 2:
                return arr
            if arr.shape[0] == thumb_size and arr.shape[1] == thumb_size:
                return arr
            im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
        else:
            im = Image.open(io.BytesIO(val)).convert("RGB")
        return np.asarray(
            im.resize((thumb_size, thumb_size), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )

    thumbs = [_to_thumb(fixed_view_frames[f]) for f in ordered]
    quiet_run = 0
    for idx in range(len(ordered) - 1):
        diff = float(np.mean(np.abs(thumbs[idx + 1] - thumbs[idx])))
        if diff >= mad_threshold:
            quiet_run = 0
        else:
            quiet_run += 1
            if quiet_run >= need_quiet:
                # Return the causal evidence-completion frame (`ordered[idx + 1]`), never an earlier frame whose stability depended on future frames!
                return ordered[idx + 1], True, "settled"
    return ordered[-1], False, "unsettled"


def detect_visual_passive_settle_frame(
    fixed_view_frames: dict[int, bytes | np.ndarray],
    *,
    action_end_frame: int,
    max_frame: int,
    mad_threshold: float = 1.5,
    quiet_consecutive: int = 2,
    thumb_size: int = 32,
) -> tuple[int, bool]:
    """Advance `confirmed_frame` across subsequent frames while a released object rolls/settles in fixed views."""
    conf_f, settled, _ = detect_visual_passive_settle_detail(
        fixed_view_frames,
        action_end_frame=action_end_frame,
        max_frame=max_frame,
        mad_threshold=mad_threshold,
        quiet_consecutive=quiet_consecutive,
        thumb_size=thumb_size,
    )
    return conf_f, settled


def short_camera_label(camera_name: str) -> str:
    """Strip LeRobot `observation.images.` prefix for compact non-occluding grid headers."""
    for prefix in ("observation.images.", "observation.image."):
        if camera_name.startswith(prefix):
            return camera_name[len(prefix) :]
    return camera_name


def render_multiview_composite_bytes(
    views_by_cam: dict[str, bytes],
    *,
    camera_order: Sequence[str],
    frame_no: int | None = None,
    timestamp_s: float | None = None,
    max_cell_width: int = 544,
    max_cell_height: int = 306,
    jpeg_quality: int = 88,
) -> tuple[bytes, int, int, list[str]]:
    """Compose multi-view RGB frames at one timestamp preserving aspect ratio, non-overlapping header bars, and explicit MISSING slots."""
    from PIL import Image, ImageDraw

    slots = list(dict.fromkeys([*camera_order, *sorted(views_by_cam)]))
    if not slots:
        raise ValueError("render_multiview_composite_bytes requires >= 1 camera slot")

    decoded: dict[str, Any] = {}
    first_size: tuple[int, int] | None = None
    for cam in slots:
        raw = views_by_cam.get(cam)
        if raw:
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            decoded[cam] = im
            if first_size is None:
                first_size = im.size
    if first_size is None:
        raise ValueError("No valid camera frames supplied to composite renderer")

    ref_w, ref_h = first_size
    scale0 = min(
        1.0,
        float(max_cell_width) / max(1, ref_w),
        float(max_cell_height) / max(1, ref_h),
    )
    scaled0_w = max(1, round(ref_w * scale0))
    scaled0_h = max(1, round(ref_h * scale0))
    cell_box_w = max(120, scaled0_w)
    cell_box_h = max(68, scaled0_h)

    m = len(slots)
    cols = 1 if m <= 1 else (2 if m <= 4 else 3)
    rows = math.ceil(m / float(cols))
    gutter = 4
    top_banner_h = 22 if frame_no is not None else 0
    cell_hdr_h = 20
    cell_tot_h = cell_hdr_h + cell_box_h

    total_w = cols * cell_box_w + (cols + 1) * gutter
    total_h = top_banner_h + rows * cell_tot_h + (rows + 1) * gutter
    canvas = Image.new("RGB", (total_w, total_h), (16, 18, 22))
    draw = ImageDraw.Draw(canvas)

    if top_banner_h > 0:
        draw.rectangle([0, 0, total_w - 1, top_banner_h - 1], fill=(20, 26, 36))
        banner_txt = f"frame={frame_no}"
        if timestamp_s is not None:
            banner_txt += f"  t={timestamp_s:.2f}s"
        draw.text((8, 5), banner_txt, fill=(235, 240, 248))

    slot_tags: list[str] = []
    for idx, cam in enumerate(slots):
        r_i, c_i = divmod(idx, cols)
        x0 = gutter + c_i * (cell_box_w + gutter)
        y0 = top_banner_h + gutter + r_i * (cell_tot_h + gutter)
        short_lbl = short_camera_label(cam)
        im = decoded.get(cam)
        if im is not None:
            draw.rectangle(
                [x0, y0, x0 + cell_box_w - 1, y0 + cell_hdr_h - 1],
                fill=(30, 38, 52),
            )
            draw.text((x0 + 6, y0 + 4), short_lbl[:24], fill=(224, 234, 248))
            draw.rectangle(
                [x0, y0 + cell_hdr_h, x0 + cell_box_w - 1, y0 + cell_tot_h - 1],
                fill=(24, 26, 30),
            )
            sc = min(
                1.0,
                float(cell_box_w) / max(1, im.width),
                float(cell_box_h) / max(1, im.height),
            )
            nw = max(1, round(im.width * sc))
            nh = max(1, round(im.height * sc))
            resized = (
                im
                if (nw == im.width and nh == im.height)
                else im.resize((nw, nh), Image.Resampling.BILINEAR)
            )
            px = x0 + (cell_box_w - nw) // 2
            py = y0 + cell_hdr_h + (cell_box_h - nh) // 2
            canvas.paste(resized, (px, py))
            slot_tags.append(short_lbl)
        else:
            draw.rectangle(
                [x0, y0, x0 + cell_box_w - 1, y0 + cell_hdr_h - 1],
                fill=(78, 30, 30),
            )
            draw.text(
                (x0 + 6, y0 + 4),
                f"{short_lbl[:18]} [MISSING]",
                fill=(252, 210, 210),
            )
            draw.rectangle(
                [x0, y0 + cell_hdr_h, x0 + cell_box_w - 1, y0 + cell_tot_h - 1],
                fill=(38, 36, 40),
            )
            draw.text(
                (
                    x0 + max(8, cell_box_w // 2 - 38),
                    y0 + cell_hdr_h + cell_box_h // 2 - 6,
                ),
                "MISSING VIEW",
                fill=(185, 165, 165),
            )
            slot_tags.append(f"{short_lbl}:missing")

    buf = io.BytesIO()
    canvas.save(buf, format="JPEG", quality=jpeg_quality)
    return buf.getvalue(), total_w, total_h, slot_tags


def inspect_rgb_frame_bytes(
    raw_bytes: bytes,
    *,
    near_black_rgb_max: int = 10,
    min_bytes: int = 128,
    thumb_size: int = 16,
) -> dict[str, Any]:
    """Inspect a single encoded JPEG/PNG frame for 1-byte corruption, near-black sensors, and perceptual thumbnail signature."""
    from PIL import Image

    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) < min_bytes:
        return {
            "valid": False,
            "reason": "corrupt_or_truncated_bytes",
            "byte_length": len(raw_bytes)
            if isinstance(raw_bytes, (bytes, bytearray))
            else 0,
        }
    try:
        with Image.open(io.BytesIO(raw_bytes)) as im:
            im.load()
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w < 16 or h < 16:
                return {"valid": False, "reason": "tiny_image_dimensions"}
            arr = np.asarray(rgb, dtype=np.uint8)
            rgb_max = int(arr.max())
            rgb_mean = round(float(arr.mean()), 2)
            thumb = np.asarray(
                rgb.resize((thumb_size, thumb_size), Image.Resampling.BILINEAR),
                dtype=np.float32,
            )
    except Exception:  # noqa: BLE001
        return {
            "valid": False,
            "reason": "image_decode_failed",
            "byte_length": len(raw_bytes),
        }

    if rgb_max < near_black_rgb_max:
        return {
            "valid": False,
            "reason": "near_black_view",
            "rgb_max": rgb_max,
            "rgb_mean": rgb_mean,
            "sha256": sha256_hex(bytes(raw_bytes)),
        }
    return {
        "valid": True,
        "reason": "ok",
        "rgb_max": rgb_max,
        "rgb_mean": rgb_mean,
        "sha256": sha256_hex(bytes(raw_bytes)),
        "_thumb": thumb,
    }


def verify_media_item_worker(
    item: dict[str, Any],
    data_dir_str: str,
    dataset_rel: str,
    hygiene_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Verify per-timestamp, per-camera visual quality for one indexed `frames.jsonl` record."""
    data_dir = Path(data_dir_str)
    near_black = int(hygiene_cfg.get("near_black_rgb_max", 10))
    min_b = int(hygiene_cfg.get("min_jpeg_bytes", 128))
    thumb_sz = int(hygiene_cfg.get("perceptual_thumb_size", 16))
    mad_thr = float(hygiene_cfg.get("perceptual_mad_threshold", 1.5))

    proc_frames: list[int] = list(item["process_frames"])
    view_reports: dict[str, Any] = {}
    usable_views: list[str] = []

    if "lance_locators" in item:
        import lance

        tbl_name = item["table"]
        lance_dir = data_dir / dataset_rel / tbl_name / f"{tbl_name}.lance"
        ds = lance.dataset(str(lance_dir))
        img_cols = [
            "observation_images_cam_high",
            "observation_images_cam_left_wrist",
            "observation_images_cam_right_wrist",
        ]
        # Read each target physical row from its exact fragment!
        rows_by_f: dict[int, dict[str, Any]] = {}
        for f_no in proc_frames:
            loc = item["lance_locators"][str(f_no)]
            frag = ds.get_fragment(int(loc["fragment_id"]))
            row = frag.take([int(loc["physical_row"])], columns=img_cols).to_pylist()[0]
            rows_by_f[f_no] = row

        for col in img_cols:
            view_name = col.replace("observation_images_", "observation.images.")
            per_t = [
                inspect_rgb_frame_bytes(
                    rows_by_f[f_no][col],
                    near_black_rgb_max=near_black,
                    min_bytes=min_b,
                    thumb_size=thumb_sz,
                )
                for f_no in proc_frames
            ]
            thumbs = [r.pop("_thumb", None) for r in per_t]
            all_valid = all(r["valid"] for r in per_t)
            dup_pairs = 0
            if all_valid and len(thumbs) >= 2:
                for t1, t2, r1, r2 in zip(
                    thumbs, thumbs[1:], per_t, per_t[1:], strict=False
                ):
                    if (
                        r1["sha256"] == r2["sha256"]
                        or float(np.mean(np.abs(t1 - t2))) < mad_thr
                    ):
                        dup_pairs += 1
            if all_valid:
                usable_views.append(view_name)
            view_reports[view_name] = {
                "usable": all_valid,
                "duplicate_adjacent_pairs": dup_pairs,
                "frames": per_t,
            }
    else:
        import av

        root = data_dir / dataset_rel
        fps = float(item["fps"])
        tol = max(1.0 / fps + 0.02, 0.05)
        for view_name, vinfo in sorted((item.get("videos") or {}).items()):
            vpath = root / vinfo["path"]
            targets = [float(x) for x in vinfo["pts_seconds"]]
            per_t = []
            thumbs = []
            if not vpath.is_file():
                view_reports[view_name] = {
                    "usable": False,
                    "reason": "missing_video_file",
                }
                continue
            with av.open(str(vpath)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                if stream.time_base is not None and targets:
                    container.seek(
                        max(0, int((min(targets) - 1.0) / float(stream.time_base))),
                        stream=stream,
                        backward=True,
                    )
                decoded_Pool: list[tuple[float, Any]] = []
                max_t = max(targets) + tol
                for frame in container.decode(stream):
                    if frame.time is None:
                        continue
                    ft = float(frame.time)
                    if ft >= min(targets) - tol:
                        decoded_Pool.append((ft, frame))
                    if ft > max_t:
                        break
                for tgt in targets:
                    if not decoded_Pool:
                        per_t.append({"valid": False, "reason": "pts_decode_empty"})
                        thumbs.append(None)
                        continue
                    best_ft, best_fr = min(
                        decoded_Pool, key=lambda pair: abs(pair[0] - tgt)
                    )
                    if abs(best_ft - tgt) > tol:
                        per_t.append(
                            {
                                "valid": False,
                                "reason": "pts_mismatch",
                                "pts_error_s": round(abs(best_ft - tgt), 6),
                            }
                        )
                        thumbs.append(None)
                        continue
                    buf = io.BytesIO()
                    best_fr.to_image().convert("RGB").save(
                        buf, format="JPEG", quality=90
                    )
                    rep = inspect_rgb_frame_bytes(
                        buf.getvalue(),
                        near_black_rgb_max=near_black,
                        min_bytes=min_b,
                        thumb_size=thumb_sz,
                    )
                    rep["decoded_pts"] = round(best_ft, 6)
                    thumbs.append(rep.pop("_thumb", None))
                    per_t.append(rep)

            all_valid = len(per_t) == len(targets) and all(r["valid"] for r in per_t)
            dup_pairs = 0
            if all_valid and len(thumbs) >= 2:
                for t1, t2, r1, r2 in zip(
                    thumbs, thumbs[1:], per_t, per_t[1:], strict=False
                ):
                    if (
                        r1["sha256"] == r2["sha256"]
                        or float(np.mean(np.abs(t1 - t2))) < mad_thr
                    ):
                        dup_pairs += 1
            if all_valid:
                usable_views.append(view_name)
            view_reports[view_name] = {
                "usable": all_valid,
                "duplicate_adjacent_pairs": dup_pairs,
                "frames": per_t,
            }

    # Multi-view timestamp is usable if >= 1 camera is usable AND not all usable cameras are static duplicates
    any_motion_across_views = any(
        view_reports[v].get("duplicate_adjacent_pairs", 0)
        < max(1, len(proc_frames) - 1)
        for v in usable_views
    )
    status = (
        "verified"
        if usable_views and (len(proc_frames) < 2 or any_motion_across_views)
        else "static_duplicate_all_views"
        if usable_views
        else "no_usable_views"
    )
    return {
        "source": item["source"],
        "episode_id": item["episode_id"],
        "group": item["group"],
        "action_index": item["action_index"],
        "process_frames": proc_frames,
        "media_status": status,
        "usable_views": usable_views,
        "dropped_views": [v for v in view_reports if v not in usable_views],
        "views": view_reports,
    }


def load_episode_video_index(
    dataset_root: Path,
    episode_id: int | None = None,
) -> tuple[float, dict[int, dict[str, dict[str, Any]]]]:
    import pyarrow.parquet as pq

    dataset_root = dataset_root.resolve()
    info = json.loads(resolve_within_roots("meta/info.json", [dataset_root]).read_bytes())
    fps = float(info["fps"])
    views = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
    cols = ["episode_index", "length"] + [
        f"videos/{v}/{k}"
        for v in views
        for k in ("chunk_index", "file_index", "from_timestamp", "to_timestamp")
    ]
    by_ep: dict[int, dict[str, dict[str, Any]]] = {}
    for ef in sorted((dataset_root / "meta/episodes").rglob("*.parquet")):
        ef = resolve_within_roots(ef, [dataset_root])
        filters = (
            [("episode_index", "=", episode_id)] if episode_id is not None else None
        )
        for row in pq.read_table(ef, columns=cols, filters=filters).to_pylist():
            ep = int(row["episode_index"])
            vmap: dict[str, dict[str, Any]] = {}
            for v in views:
                rel = info["video_path"].format(
                    video_key=v,
                    chunk_index=int(row[f"videos/{v}/chunk_index"]),
                    file_index=int(row[f"videos/{v}/file_index"]),
                )
                vmap[v] = {
                    "video": rel,
                    "length": int(row["length"]),
                    "from_timestamp": float(row[f"videos/{v}/from_timestamp"]),
                    "to_timestamp": float(row[f"videos/{v}/to_timestamp"]),
                }
            if ep in by_ep:
                raise ValueError(f"Ambiguous episode metadata for {ep}")
            by_ep[ep] = vmap
    return fps, by_ep


@lru_cache(maxsize=32)
def episode_videos(root: Path, episode_id: int):
    """Resolve a single real episode without materializing the entire corpus."""
    fps, videos = load_episode_video_index(root, episode_id)
    if episode_id not in videos:
        raise ValueError("Missing episode video metadata")
    return fps, videos[episode_id]


def _native_jpeg(frame) -> bytes:
    buf = io.BytesIO()
    frame.to_image().convert("RGB").save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def decode_pts_jpeg(
    video_file: Path, pts_s: float, tolerance_s: float = 0.06, *,
    start_s: float = 0, stop_s: float = float("inf"),
) -> bytes:
    import av

    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if stream.time_base is not None:
            container.seek(
                max(0, int((pts_s - 1.0) / float(stream.time_base))),
                stream=stream,
                backward=True,
            )
        causal_candidates: list[tuple[float, Any]] = []
        for frame in container.decode(stream):
            if frame.time is None:
                continue
            ft = float(frame.time)
            if start_s - 1e-4 <= ft < stop_s and ft <= pts_s + 1e-4 and (pts_s - ft) <= tolerance_s:
                causal_candidates.append((ft, frame))
            if ft > pts_s + tolerance_s:
                break
        if not causal_candidates:
            raise ValueError(
                f"Causal non-future PTS decode mismatch at {pts_s:.4f}s in {video_file.name}"
            )
        _, best_frame = max(causal_candidates, key=lambda pair: pair[0])
        return _native_jpeg(best_frame)


def decode_pts_batch(video_file, timestamps, tolerance_s, *, start_s, stop_s):
    """One FFmpeg seek and forward decode for ordered PTS targets in one camera."""
    import av

    if not timestamps:
        return []
    result = []
    with av.open(str(video_file)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 1
        if stream.time_base is not None:
            container.seek(
                max(0, int((timestamps[0] - 1.0) / float(stream.time_base))),
                stream=stream,
                backward=True,
            )
        frames = (f for f in container.decode(stream) if f.time is not None)
        current = next(frames, None)
        best = encoded = None
        for pts_s in timestamps:
            # Keep the first frame at an equal PTS, matching max() above. A
            # decoder may return frames from the preceding episode after seek.
            while current is not None and current.time <= pts_s + 1e-4:
                if start_s - 1e-4 <= current.time < stop_s and (
                    best is None or current.time > best.time
                ):
                    best, encoded = current, None
                current = next(frames, None)
            if best is None or pts_s - best.time > tolerance_s:
                raise ValueError(
                    f"Causal non-future PTS decode mismatch at {pts_s:.4f}s in {video_file.name}"
                )
            if encoded is None:
                encoded = _native_jpeg(best)
            result.append(encoded)
    return result


def decode_lance_locator_jpeg(item):
    import lance

    from wmllm.real2sim import dataset_dir

    ds_slug = str(item.get("_dataset_id") or "hy_umi").strip().lower()
    ds_spec = source_profiles()[ds_slug]
    tbl = str(item.get("table") or "").strip()
    cam = str(item.get("camera") or "").strip()
    frag_id = item["fragment_id"]
    phys_row = item["physical_row"]
    require(type(frag_id) is type(phys_row) is int and min(frag_id, phys_row) >= 0,
            "invalid Lance physical coordinates")
    require(
        tbl and not Path(tbl).is_absolute() and ".." not in tbl and cam,
        "invalid Lance locator",
    )
    ds_root = Path(dataset_dir({"dataset": ds_spec["dataset"]})).resolve()
    lance_dir = (ds_root / tbl / f"{tbl}.lance").resolve()
    require(
        lance_dir.is_relative_to(ds_root) and lance_dir.is_dir(),
        "missing Lance table directory",
    )
    col = cam.replace("observation.images.", "observation_images_")
    ds = lance.dataset(str(lance_dir))
    frag = ds.get_fragment(frag_id)
    require(frag is not None and phys_row >= 0, "invalid Lance location")
    require(cam in ds_spec["fixed_cameras"] + ds_spec["wrist_cameras"], "unknown Lance camera")
    rows = frag.take([phys_row], columns=["episode_index", "frame_index", col]).to_pylist()
    require(len(rows) == 1 and rows[0].get(col), "empty Lance frame payload")
    require(rows[0]["episode_index"] == item["_episode_id"], "Lance episode_index mismatch")
    if "frame" in item:
        require(int(rows[0]["frame_index"]) == int(item["frame"]), "Lance frame_index mismatch")
    raw = bytes(rows[0][col])
    if raw[:3] != b"\xff\xd8\xff":
        import io

        from PIL import Image

        buf = io.BytesIO()
        Image.open(io.BytesIO(raw)).convert("RGB").save(buf, format="JPEG", quality=88)
        return buf.getvalue()
    return raw
