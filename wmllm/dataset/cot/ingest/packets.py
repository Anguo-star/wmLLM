"""Validate packet identity, join evidence and decode frames by step."""

from __future__ import annotations

import base64
import io
import json
import math
import re
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.core.codec import (
    contains_unpaired_surrogate,
    resolve_within_roots,
    strict_nonneg_int,
    utf8_safe_text,
    validate_clean_utf8_text,
)
from wmllm.dataset.cot.core.contracts import MissingVisualEvidenceError
from wmllm.dataset.cot.ingest.kinematics import trajectory_kinematics
from wmllm.dataset.cot.ingest.media import (
    detect_visual_passive_settle_detail,
    inspect_rgb_frame_bytes,
)
from wmllm.dataset.cot.ingest.readers import load_episode_full_trajectory


def load_motion_evidence(meta, embodiment_cfg, data_dir):
    """Read full-rate measurements separately from the frozen packet and its PTS."""
    trajectory = load_episode_full_trajectory(
        meta, source_cfg=embodiment_cfg, data_dir=data_dir
    )
    return trajectory_kinematics(meta["source"], trajectory, fps=meta["fps"])


def _safe_packet_join_key(row: Any) -> tuple[str, str, int | str, int] | None:
    """Return a hashable `(group, table, episode_id, action_index)` join key if `row` has valid scalar identity fields, else None."""
    if not isinstance(row, dict):
        return None
    grp = row.get("group")
    if grp is not None and not isinstance(grp, str):
        return None
    tbl = row.get("table")
    if tbl is not None and not isinstance(tbl, str):
        return None
    ep = row.get("episode_id")
    if ep is not None and (isinstance(ep, bool) or not isinstance(ep, (int, str))):
        return None
    act = row.get("action_index", 0)
    if isinstance(act, bool) or not isinstance(act, int) or act < 0:
        return None
    grp_s = grp.strip() if isinstance(grp, str) else ""
    tbl_s = tbl.strip() if isinstance(tbl, str) else ""
    ep_v: int | str = ep if ep is not None else ""
    effective_grp = grp_s if grp_s else f"tbl:{tbl_s}"
    return (effective_grp, tbl_s, ep_v, int(act))


def safe_episode_meta_key(row: Any) -> tuple[str, int | str] | None:
    if not isinstance(row, dict):
        return None
    tbl = row.get("table")
    if tbl is not None and not isinstance(tbl, str):
        return None
    ep = row.get("episode_id")
    if ep is None or isinstance(ep, bool) or not isinstance(ep, (int, str)):
        return None
    return (tbl.strip() if isinstance(tbl, str) else "", ep)


def _validate_optional_record_id(raw_id: Any) -> str | None:
    """Validate optional `record_id` as a strict-UTF-8 printable string `<= 256` chars without surrogates, DEL, or zero-width chars."""
    if raw_id is None:
        return None
    return validate_clean_utf8_text(
        raw_id, field_name="record_id", max_len=256, forbid_format_chars=True
    )


def validate_and_resolve_packet_episode_key(
    pkt: Any, *, source: str
) -> tuple[str, str, int | str]:
    """Validate and canonicalize scalar packet identity fields (`source`, `group`, `table`, `episode_id`, `action_index`, `record_id`, `task`) in place."""
    if not isinstance(pkt, dict) or "_malformed_packet" in pkt:
        raise MissingVisualEvidenceError("Packet entry must be a JSON object")
    if contains_unpaired_surrogate(pkt):
        raise MissingVisualEvidenceError(
            "Packet contains unpaired UTF-16 surrogate code point"
        )
    src_raw = pkt.get("source")
    if src_raw is not None:
        if not isinstance(src_raw, str):
            raise MissingVisualEvidenceError(f"Invalid packet source={src_raw!r}")
        if src_raw.strip(" "):
            src_clean = validate_clean_utf8_text(
                src_raw, field_name="source", max_len=128, forbid_format_chars=True
            )
            pkt["source"] = src_clean
        else:
            for ch in src_raw:
                if ch != " ":
                    raise MissingVisualEvidenceError(
                        f"Invalid packet source={utf8_safe_text(src_raw)!r}: contains forbidden control whitespace"
                    )
            pkt["source"] = ""
    src_s = (pkt.get("source") or source or "unknown").strip().lower()

    rid_clean = _validate_optional_record_id(pkt.get("record_id"))
    if rid_clean is not None:
        pkt["record_id"] = rid_clean

    grp_raw = pkt.get("group")
    if grp_raw is not None:
        if not isinstance(grp_raw, str):
            raise MissingVisualEvidenceError(f"Invalid packet group={grp_raw!r}")
        if grp_raw.strip(" "):
            grp_s = validate_clean_utf8_text(
                grp_raw, field_name="group", max_len=256, forbid_format_chars=True
            )
        else:
            for ch in grp_raw:
                if ch != " ":
                    raise MissingVisualEvidenceError(
                        f"Invalid packet group={utf8_safe_text(grp_raw)!r}: contains forbidden control whitespace"
                    )
            grp_s = ""
        pkt["group"] = grp_s
    else:
        grp_s = ""

    tbl_raw = pkt.get("table")
    if tbl_raw is not None:
        if not isinstance(tbl_raw, str):
            raise MissingVisualEvidenceError(f"Invalid packet table={tbl_raw!r}")
        if tbl_raw.strip(" "):
            tbl_s = validate_clean_utf8_text(
                tbl_raw, field_name="table", max_len=256, forbid_format_chars=True
            )
        else:
            for ch in tbl_raw:
                if ch != " ":
                    raise MissingVisualEvidenceError(
                        f"Invalid packet table={utf8_safe_text(tbl_raw)!r}: contains forbidden control whitespace"
                    )
            tbl_s = ""
        pkt["table"] = tbl_s
    else:
        tbl_s = ""

    if "task" in pkt and pkt["task"] is not None:
        pkt["task"] = validate_clean_utf8_text(
            pkt["task"],
            field_name="task",
            max_len=4096,
            forbid_format_chars=False,
            allow_newlines_tabs=True,
        )
    if "causal_task" in pkt and pkt["causal_task"] is not None:
        pkt["causal_task"] = validate_clean_utf8_text(
            pkt["causal_task"],
            field_name="causal_task",
            max_len=4096,
            forbid_format_chars=False,
            allow_newlines_tabs=True,
        )

    ep_raw = pkt.get("episode_id")
    if ep_raw is not None:
        if isinstance(ep_raw, bool) or not isinstance(ep_raw, int) or ep_raw < 0:
            raise MissingVisualEvidenceError(f"Invalid packet episode_id={ep_raw!r}")
    elif not grp_s:
        raise MissingVisualEvidenceError(
            "Packet must provide non-negative integer episode_id or non-empty string group"
        )

    act_raw = pkt.get("action_index", 0)
    strict_nonneg_int(act_raw, "action_index")

    if tbl_s and ep_raw is not None and not grp_s:
        grp_s = f"{src_s}:{tbl_s}:{ep_raw}"
        pkt["group"] = grp_s
    elif ep_raw is not None and not grp_s:
        grp_s = f"{src_s}:{ep_raw}"
        pkt["group"] = grp_s

    return (src_s, tbl_s or grp_s, ep_raw if ep_raw is not None else grp_s)


def json_safe_audit_scalar(val: Any, *, default: Any = None) -> Any:
    if val is None:
        return default
    if not isinstance(val, bool) and isinstance(val, int):
        return val
    if isinstance(val, str):
        return utf8_safe_text(val)
    return utf8_safe_text(repr(val))


def iter_synthesis_packets(
    packets_path: Path,
    *,
    limit: int | None = None,
    max_actions_per_episode: int | None = None,
) -> Iterator[dict[str, Any]]:
    """Stream up to `limit` packets from `segments.jsonl` or `frames.jsonl` in O(limit) memory without loading multi-GiB siblings."""
    if max_actions_per_episode is not None and max_actions_per_episode < 1:
        raise ValueError("max_actions_per_episode must be >= 1")
    if limit is not None and limit <= 0:
        return
    raw_rows: list[Any] = []
    per_ep_counts: dict[tuple[str, str, int | str], int] = defaultdict(int)
    with packets_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            parsed_row = json.loads(line)
            if max_actions_per_episode is not None and isinstance(parsed_row, dict):
                jk = _safe_packet_join_key(parsed_row)
                if jk is not None:
                    ep_cap_k = (jk[0], jk[1], jk[2])
                    if per_ep_counts[ep_cap_k] >= max_actions_per_episode:
                        continue
                    per_ep_counts[ep_cap_k] += 1
            raw_rows.append(parsed_row)
            if limit is not None and len(raw_rows) >= limit:
                break
    if not raw_rows:
        return

    wanted_keys = {jk for r in raw_rows if (jk := _safe_packet_join_key(r)) is not None}
    parent = packets_path.parent
    seg_by_key: dict[tuple[str, str, int | str, int], dict[str, Any]] = {}
    frm_by_key: dict[tuple[str, str, int | str, int], dict[str, Any]] = {}

    if (
        wanted_keys
        and packets_path.name != "segments.jsonl"
        and (parent / "segments.jsonl").is_file()
    ):
        with (parent / "segments.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                s = json.loads(line)
                k = _safe_packet_join_key(s)
                if k is not None and k in wanted_keys:
                    seg_by_key[k] = s
                    if len(seg_by_key) == len(wanted_keys):
                        break

    if (
        wanted_keys
        and packets_path.name != "frames.jsonl"
        and (parent / "frames.jsonl").is_file()
    ):
        with (parent / "frames.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                f = json.loads(line)
                k = _safe_packet_join_key(f)
                if k is not None and k in wanted_keys:
                    frm_by_key[k] = f
                    if len(frm_by_key) == len(wanted_keys):
                        break

    wanted_eps: set[tuple[str, int | str]] = set()
    prelim: list[Any] = []
    for r in raw_rows:
        if not isinstance(r, dict):
            prelim.append(r)
            continue
        key = _safe_packet_join_key(r)
        combined = (
            {**frm_by_key.get(key, {}), **seg_by_key.get(key, {}), **r}
            if key is not None
            else dict(r)
        )
        ek = safe_episode_meta_key(combined)
        if ek is not None:
            wanted_eps.add(ek)
        prelim.append(combined)

    ep_by_key: dict[tuple[str, int | str], dict[str, Any]] = {}
    if (parent / "episodes.jsonl").is_file() and wanted_eps:
        with (parent / "episodes.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                e = json.loads(line)
                ek = safe_episode_meta_key(e)
                if ek is not None and ek in wanted_eps:
                    ep_by_key[ek] = e
                    if len(ep_by_key) == len(wanted_eps):
                        break

    for combined in prelim:
        if not isinstance(combined, dict):
            yield {"_malformed_packet": repr(combined)}
            continue
        if (
            "start_frame" not in combined
            and "frame" in combined
            and not isinstance(combined["frame"], bool)
            and isinstance(combined["frame"], int)
        ):
            combined["start_frame"] = int(combined["frame"])
        if (
            "action_end_frame" not in combined
            and "end_frame" in combined
            and not isinstance(combined["end_frame"], bool)
            and isinstance(combined["end_frame"], int)
        ):
            combined["action_end_frame"] = int(combined["end_frame"])
        ek = safe_episode_meta_key(combined)
        ep_meta = ep_by_key.get(ek) if ek is not None else None
        if ep_meta:
            if not combined.get("task"):
                combined["task"] = ep_meta.get("task", "robotic manipulation")
            if "ep_videos_meta" not in combined and "videos" in ep_meta:
                combined["ep_videos_meta"] = ep_meta["videos"]
            if "lance_fragments" not in combined and "lance_fragments" in ep_meta:
                combined["lance_fragments"] = ep_meta["lance_fragments"]
        combined.setdefault("task", "robotic manipulation")
        yield combined


def load_synthesis_packets(
    packets_path: Path,
    *,
    limit: int | None = None,
    max_actions_per_episode: int | None = None,
) -> list[dict[str, Any]]:
    """Load up to `limit` enriched packets from `segments.jsonl` or `frames.jsonl` using streaming I/O."""
    return list(
        iter_synthesis_packets(
            packets_path,
            limit=limit,
            max_actions_per_episode=max_actions_per_episode,
        )
    )


def decode_packet_frames_by_step(
    packet: dict[str, Any],
    *,
    embodiment_cfg: dict[str, Any],
    data_dir: Path,
    base_dir: Path | None = None,
    near_black_rgb_max: int = 10,
    include_dense_escalation_candidates: bool = False,
) -> tuple[dict[int, list[CameraFrame]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Decode causal timestamps (including cross-action passive visual settle checks) with strict root containment and non-future PTS selection."""
    if not isinstance(packet, dict) or "_malformed_packet" in packet:
        raise MissingVisualEvidenceError("Malformed non-object packet entry")
    allowed_roots = [Path(data_dir).resolve()]
    if base_dir is not None:
        allowed_roots.append(Path(base_dir).resolve())

    start_f = strict_nonneg_int(packet.get("start_frame"), "start_frame")
    end_f = strict_nonneg_int(packet.get("action_end_frame"), "action_end_frame")
    if end_f <= start_f:
        raise MissingVisualEvidenceError(
            f"Invalid packet frame span start_frame={start_f} >= action_end_frame={end_f}"
        )
    orig_conf_f = (
        strict_nonneg_int(packet.get("confirmed_frame"), "confirmed_frame")
        if "confirmed_frame" in packet
        else end_f
    )
    if orig_conf_f < end_f:
        raise MissingVisualEvidenceError(
            f"confirmed_frame={orig_conf_f} < action_end_frame={end_f}"
        )
    raw_fps = packet.get("fps", 30.0)
    if (
        isinstance(raw_fps, bool)
        or not isinstance(raw_fps, (int, float))
        or not math.isfinite(float(raw_fps))
        or float(raw_fps) <= 0.0
    ):
        raise MissingVisualEvidenceError(f"Invalid packet fps={raw_fps!r}")
    fps = float(raw_fps)

    settle_limit = (
        strict_nonneg_int(
            packet.get("settle_check_until_frame"), "settle_check_until_frame"
        )
        if "settle_check_until_frame" in packet
        else orig_conf_f
    )
    explicit_vis = packet.get("visible_until_frame")
    if "visible_until_frame" in packet:
        max_allowed_f = strict_nonneg_int(explicit_vis, "visible_until_frame")
        if max_allowed_f < orig_conf_f:
            raise MissingVisualEvidenceError(
                f"visible_until_frame={max_allowed_f} < confirmed_frame={orig_conf_f}"
            )
    else:
        max_allowed_f = max(orig_conf_f, settle_limit)

    settle_probe_steps: list[int] = []
    effective_settle_max = min(settle_limit, max_allowed_f)
    if effective_settle_max > end_f:
        span_settle = effective_settle_max - end_f
        base_stride = max(1, round(0.3 * fps))
        stride = min(base_stride, max(1, span_settle // 2)) if span_settle >= 2 else 1
        probe = list(range(end_f, effective_settle_max + 1, stride))
        if probe[-1] != effective_settle_max:
            probe.append(effective_settle_max)
        settle_probe_steps = sorted(set(probe))

    dense_steps: list[int] = []
    if include_dense_escalation_candidates and end_f > start_f + 1:
        d_stride = max(1, (end_f - start_f) // 6)
        dense_steps = list(range(start_f, end_f + 1, d_stride))

    raw_pre_lb_dec = packet.get("pre_state_lookback_frames")
    if raw_pre_lb_dec is not None and not isinstance(raw_pre_lb_dec, (list, tuple)):
        raise MissingVisualEvidenceError(
            "pre_state_lookback_frames must be a list of non-negative integers"
        )
    raw_lb = packet.get("causal_lookback_frames")
    if raw_lb is not None and not isinstance(raw_lb, (list, tuple)):
        raise MissingVisualEvidenceError(
            "causal_lookback_frames must be a list of non-negative integers"
        )
    raw_pf = packet.get("process_frames")
    if raw_pf is not None and not isinstance(raw_pf, (list, tuple)):
        raise MissingVisualEvidenceError(
            "process_frames must be a list of non-negative integers"
        )
    validated_pre_lb_dec = [
        strict_nonneg_int(f, "pre_state_lookback_frames")
        for f in (raw_pre_lb_dec or ())
    ]
    validated_lb = [
        strict_nonneg_int(f, "causal_lookback_frames") for f in (raw_lb or ())
    ]
    validated_pf = [
        strict_nonneg_int(f, "process_frames")
        for f in (raw_pf if raw_pf is not None else (start_f, end_f))
    ]

    steps = sorted(
        {
            f
            for f in (
                *validated_pre_lb_dec,
                *validated_lb,
                *validated_pf,
                orig_conf_f,
                *settle_probe_steps,
                *dense_steps,
            )
            if 0 <= f <= max_allowed_f
        }
    )

    frames_by_step: dict[int, list[CameraFrame]] = defaultdict(list)
    raw_bytes_by_cam_step: dict[str, dict[int, bytes]] = defaultdict(dict)
    locators_by_step: dict[int, list[dict[str, Any]]] = defaultdict(list)
    fixed_cams = set(embodiment_cfg.get("fixed_cameras") or ())
    has_wrist_cams = bool(embodiment_cfg.get("wrist_cameras"))

    # Case 1: Explicit local image map `images_by_step: {"10": {"cam": "rel.jpg"}}`
    if isinstance(packet.get("images_by_step"), dict):
        root_b = (base_dir or data_dir).resolve()
        for s_f in steps:
            v_map = (
                packet["images_by_step"].get(str(s_f))
                or packet["images_by_step"].get(s_f)
                or {}
            )
            for cam, rel_img in sorted(v_map.items()):
                img_p = resolve_within_roots(
                    rel_img, allowed_roots, default_base=root_b
                )
                raw = img_p.read_bytes()
                if not inspect_rgb_frame_bytes(
                    raw, near_black_rgb_max=near_black_rgb_max
                )["valid"]:
                    continue
                mime_t = (
                    "image/png"
                    if raw[:8] == b"\x89PNG\r\n\x1a\n"
                    else "image/webp"
                    if (raw[:4] == b"RIFF" and raw[8:12] == b"WEBP")
                    else "image/jpeg"
                )
                cam_s = str(cam)
                frames_by_step[s_f].append(
                    CameraFrame(
                        camera=cam_s,
                        image_base64=base64.b64encode(raw).decode("ascii"),
                        mime_type=mime_t,
                    )
                )
                raw_bytes_by_cam_step[cam_s][s_f] = raw
                locators_by_step[s_f].append(
                    {"frame": s_f, "camera": cam_s, "image": str(rel_img)}
                )

    # Case 2: HY-UMI Lance physical fragment rows
    elif packet.get("lance_locators") or packet.get("lance_fragments"):
        import lance

        expected_ep_id = strict_nonneg_int(
            packet.get("episode_id"), "Lance packet episode_id"
        )
        tbl_name = str(packet.get("table") or "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", tbl_name):
            raise MissingVisualEvidenceError(
                f"Invalid HY-UMI table identifier: {tbl_name!r}"
            )
        grp_val = packet.get("group")
        if isinstance(grp_val, str) and grp_val.strip():
            grp_m = re.fullmatch(r"hy_umi:([^:]+):(\d+)", grp_val.strip())
            if grp_m and (
                grp_m.group(1) != tbl_name or int(grp_m.group(2)) != expected_ep_id
            ):
                raise MissingVisualEvidenceError(
                    f"Lance packet group={grp_val!r} conflicts with table={tbl_name!r} or episode_id={expected_ep_id}"
                )
        ds_dir = resolve_within_roots(
            Path(embodiment_cfg["dataset"]) / tbl_name / f"{tbl_name}.lance",
            allowed_roots,
            default_base=Path(data_dir).resolve(),
        )
        try:
            ds = lance.dataset(str(ds_dir))
        except Exception as exc:
            raise MissingVisualEvidenceError(
                f"Failed to open Lance dataset {ds_dir}: {exc}"
            ) from exc
        img_cols = [
            c.replace("observation.images.", "observation_images_")
            for c in [
                *(embodiment_cfg.get("fixed_cameras") or ()),
                *(embodiment_cfg.get("wrist_cameras") or ()),
            ]
        ]

        schema_names = set(ds.schema.names)
        if "episode_index" not in schema_names or "frame_index" not in schema_names:
            raise MissingVisualEvidenceError(
                f"Lance dataset {ds_dir.name} is missing mandatory identity columns ('episode_index', 'frame_index')"
            )
        missing_img_cols = [c for c in img_cols if c not in schema_names]
        if missing_img_cols:
            raise MissingVisualEvidenceError(
                f"Lance dataset {ds_dir.name} is missing camera columns {missing_img_cols}"
            )
        read_cols = ["episode_index", "frame_index", *img_cols]

        raw_frag_spans = packet.get("lance_fragments")
        if raw_frag_spans is not None and not isinstance(raw_frag_spans, (list, tuple)):
            raise MissingVisualEvidenceError(
                f"Malformed lance_fragments: expected list, got {type(raw_frag_spans).__name__}"
            )

        def _frag_loc_for(f_no: int) -> dict[str, int] | None:
            for sp in raw_frag_spans or ():
                if not isinstance(sp, dict):
                    raise MissingVisualEvidenceError(
                        f"Malformed lance_fragments entry: {sp!r}"
                    )
                f_start = strict_nonneg_int(
                    sp.get("frame_start"), "lance_fragments.frame_start"
                )
                f_end = strict_nonneg_int(
                    sp.get("frame_end"), "lance_fragments.frame_end"
                )
                frag_i = strict_nonneg_int(
                    sp.get("fragment_id"), "lance_fragments.fragment_id"
                )
                p_start = strict_nonneg_int(
                    sp.get("phys_row_start"), "lance_fragments.phys_row_start"
                )
                if f_end < f_start:
                    raise MissingVisualEvidenceError(
                        f"Invalid lance_fragments span frame_end={f_end} < frame_start={f_start}"
                    )
                if f_start <= f_no <= f_end:
                    return {
                        "fragment_id": frag_i,
                        "physical_row": p_start + (f_no - f_start),
                    }
            return None

        raw_locs_map = packet.get("lance_locators")
        if raw_locs_map is not None and not isinstance(raw_locs_map, dict):
            raise MissingVisualEvidenceError(
                f"Malformed lance_locators: expected dict, got {type(raw_locs_map).__name__}"
            )

        def _loc_for(f_no: int) -> dict[str, int] | None:
            locs = raw_locs_map or {}
            frag_loc = _frag_loc_for(f_no)
            has_key = str(f_no) in locs or f_no in locs
            if has_key:
                raw_loc = locs[str(f_no)] if str(f_no) in locs else locs[f_no]
                if not isinstance(raw_loc, dict):
                    raise MissingVisualEvidenceError(
                        f"Malformed Lance locator at frame {f_no}: {raw_loc!r}"
                    )
                cand = {
                    "fragment_id": strict_nonneg_int(
                        raw_loc.get("fragment_id"),
                        f"lance_locators[{f_no}].fragment_id",
                    ),
                    "physical_row": strict_nonneg_int(
                        raw_loc.get("physical_row"),
                        f"lance_locators[{f_no}].physical_row",
                    ),
                }
                if frag_loc is not None and cand != frag_loc:
                    raise MissingVisualEvidenceError(
                        f"Lance locator {cand} conflicts with lance_fragments {frag_loc} at frame {f_no}"
                    )
                return cand
            return frag_loc

        required_lance_steps = {start_f, end_f, orig_conf_f, *validated_pf}
        for s_f in steps:
            loc = _loc_for(s_f)
            if loc is None:
                if s_f not in required_lance_steps:
                    continue
                raise MissingVisualEvidenceError(
                    f"Missing Lance physical locator for frame {s_f}"
                )
            frag_id = loc["fragment_id"]
            phys_row = loc["physical_row"]
            try:
                frag = ds.get_fragment(frag_id)
            except Exception as exc:
                raise MissingVisualEvidenceError(
                    f"Invalid Lance fragment_id={frag_id} at frame {s_f}: {exc}"
                ) from exc
            if frag is None:
                raise MissingVisualEvidenceError(
                    f"Lance fragment_id={frag_id} does not exist in {ds_dir.name}"
                )
            try:
                taken_rows = frag.take([phys_row], columns=read_cols).to_pylist()
            except Exception as exc:
                raise MissingVisualEvidenceError(
                    f"Lance physical_row={phys_row} read failed in fragment_id={frag_id} at frame {s_f}: {exc}"
                ) from exc
            if not taken_rows or not isinstance(taken_rows[0], dict):
                raise MissingVisualEvidenceError(
                    f"Empty Lance row at fragment_id={frag_id}, physical_row={phys_row}"
                )
            row = taken_rows[0]
            actual_fr = strict_nonneg_int(
                row.get("frame_index"),
                f"Lance row (fragment={frag_id}, row={phys_row}) frame_index",
            )
            if actual_fr != int(s_f):
                raise MissingVisualEvidenceError(
                    f"Lance row (fragment={frag_id}, row={phys_row}) has frame_index={actual_fr} != expected frame {s_f}"
                )
            actual_ep = strict_nonneg_int(
                row.get("episode_index"),
                f"Lance row (fragment={frag_id}, row={phys_row}) episode_index",
            )
            if actual_ep != expected_ep_id:
                raise MissingVisualEvidenceError(
                    f"Lance row (fragment={frag_id}, row={phys_row}) has episode_index={actual_ep} != expected episode {expected_ep_id}"
                )
            for col in img_cols:
                raw = row[col]
                if not inspect_rgb_frame_bytes(
                    raw, near_black_rgb_max=near_black_rgb_max
                )["valid"]:
                    continue
                cam_name = col.replace("observation_images_", "observation.images.")
                frames_by_step[s_f].append(
                    CameraFrame(
                        camera=cam_name,
                        image_base64=base64.b64encode(raw).decode("ascii"),
                        mime_type="image/jpeg",
                    )
                )
                raw_bytes_by_cam_step[cam_name][s_f] = bytes(raw)
                locators_by_step[s_f].append(
                    {
                        "frame": s_f,
                        "camera": cam_name,
                        "fragment_id": int(loc["fragment_id"]),
                        "physical_row": int(loc["physical_row"]),
                        "table": tbl_name,
                    }
                )

    # Case 3: LeRobot Parquet + MP4 PTS decoding (`FineART`, `Bridge`, `DROID`, `RoboCasa`)
    else:
        import av

        ds_root = resolve_within_roots(
            embodiment_cfg["dataset"],
            allowed_roots,
            default_base=Path(data_dir).resolve(),
        )
        tol = max(1.0 / fps + 0.02, 0.05)
        ep_vmeta = packet.get("ep_videos_meta") or {}
        pkt_videos = packet.get("videos") or {}
        proc_list = list(packet.get("process_frames") or ())
        view_names = sorted(set(ep_vmeta) | set(pkt_videos))

        for cam_name in view_names:
            if cam_name in ep_vmeta and "from_timestamp" in ep_vmeta[cam_name]:
                rel_v = ep_vmeta[cam_name]["path"]
                from_ts = float(ep_vmeta[cam_name]["from_timestamp"])
            else:
                vinfo = pkt_videos[cam_name]
                rel_v = vinfo["path"]
                if "from_timestamp" in vinfo:
                    from_ts = float(vinfo["from_timestamp"])
                elif proc_list and vinfo.get("pts_seconds"):
                    from_ts = float(vinfo["pts_seconds"][0]) - (int(proc_list[0]) / fps)
                else:
                    from_ts = 0.0

            vfile = resolve_within_roots(rel_v, [ds_root], default_base=ds_root)
            if not vfile.is_file():
                continue
            targets = {s_f: round(from_ts + s_f / fps, 6) for s_f in steps}
            min_t = min(targets.values())
            max_t = max(targets.values())
            with av.open(str(vfile)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_count = 1
                if stream.time_base is not None:
                    container.seek(
                        max(0, int((min_t - 1.0) / float(stream.time_base))),
                        stream=stream,
                        backward=True,
                    )
                pool_frames: list[tuple[float, Any]] = []
                for fr in container.decode(stream):
                    if fr.time is None:
                        continue
                    ft = float(fr.time)
                    if ft >= min_t - tol:
                        pool_frames.append((ft, fr))
                    if ft > max_t + tol:
                        break
                if not pool_frames:
                    continue
                for s_f, tgt_pts in targets.items():
                    # Strict causal non-future frame selection: NEVER select a frame later than `tgt_pts + 1e-4`!
                    causal_candidates = [
                        pair
                        for pair in pool_frames
                        if pair[0] <= tgt_pts + 1e-4 and (tgt_pts - pair[0]) <= tol
                    ]
                    if not causal_candidates:
                        continue
                    best_ft, best_fr = max(causal_candidates, key=lambda pair: pair[0])
                    buf = io.BytesIO()
                    best_fr.to_image().convert("RGB").save(
                        buf, format="JPEG", quality=88
                    )
                    raw = buf.getvalue()
                    if not inspect_rgb_frame_bytes(
                        raw, near_black_rgb_max=near_black_rgb_max
                    )["valid"]:
                        continue
                    frames_by_step[s_f].append(
                        CameraFrame(
                            camera=cam_name,
                            image_base64=base64.b64encode(raw).decode("ascii"),
                            mime_type="image/jpeg",
                        )
                    )
                    raw_bytes_by_cam_step[cam_name][s_f] = raw
                    locators_by_step[s_f].append(
                        {
                            "frame": s_f,
                            "camera": cam_name,
                            "video": rel_v,
                            "pts_s": round(best_ft, 6),
                            "target_pts_s": tgt_pts,
                        }
                    )

    # Execute cross-action passive visual settle check when `effective_settle_max > orig_conf_f` (`EP74` roll, `EP99` bag settle)
    final_conf_f = orig_conf_f
    if effective_settle_max > end_f and settle_probe_steps:
        if fixed_cams:
            check_cams = [c for c in sorted(raw_bytes_by_cam_step) if c in fixed_cams]
        elif not has_wrist_cams:
            check_cams = sorted(raw_bytes_by_cam_step)
        else:
            check_cams = []
        if not check_cams:
            packet["passive_settle_settled"] = False
            packet["passive_settle_status"] = "insufficient_evidence"
        else:
            cam_results = [
                detect_visual_passive_settle_detail(
                    raw_bytes_by_cam_step[c],
                    action_end_frame=end_f,
                    max_frame=effective_settle_max,
                )
                for c in check_cams
            ]
            best_settle_f = max(r[0] for r in cam_results)
            all_settled = all(r[1] for r in cam_results)
            any_insufficient = any(r[2] == "insufficient_evidence" for r in cam_results)
            if best_settle_f > final_conf_f and frames_by_step.get(best_settle_f):
                final_conf_f = best_settle_f
                packet["confirmed_frame"] = final_conf_f
                if explicit_vis is None:
                    packet["visible_until_frame"] = max(
                        int(packet.get("visible_until_frame", final_conf_f)),
                        final_conf_f,
                    )
            packet["passive_settle_settled"] = all_settled
            packet["passive_settle_status"] = (
                "settled"
                if all_settled
                else ("insufficient_evidence" if any_insufficient else "unsettled")
            )

    # Once `final_conf_f` is resolved, strictly cap packet visibility and returned `frames_by_step` to `<= final_conf_f`!
    packet["confirmed_frame"] = final_conf_f
    packet["visible_until_frame"] = final_conf_f
    causal_frames_by_step = {
        k: v for k, v in frames_by_step.items() if int(k) <= final_conf_f
    }
    ev_before = list(locators_by_step.get(start_f, ()))
    ev_after = list(locators_by_step.get(final_conf_f, ()))
    return causal_frames_by_step, ev_before, ev_after
