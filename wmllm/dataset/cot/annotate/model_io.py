"""Pack views and isolate visible evidence for each model call and escalation."""

from __future__ import annotations

import base64
import contextlib
import copy
import re
import shutil
import tempfile
import unicodedata
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from wmllm.agent.backends import InvokeRequest
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.ingest.media import render_multiview_composite_bytes
from wmllm.dataset.cot.records import public
from wmllm.dataset.cot.validation.causality import (
    ACTION_OUTCOME_SPOILER_RE,
    CAMERA_NARRATION_RE,
    STATE_BEFORE_SPOILER_RE,
)
from wmllm.dataset.cot.validation.citations import (
    analyze_frame_citations_with_spans,
    has_non_frame_raw_coord_array,
)


def prepare_isolated_harness_workdir(
    frames_by_step: dict[int, Sequence[Path | CameraFrame]],
    *,
    visible_until_frame: int,
) -> tempfile.TemporaryDirectory[str]:
    """Create a temporary evidence directory containing ONLY frames `<= visible_until_frame` for `harness` mode."""
    tmp = tempfile.TemporaryDirectory(prefix="wmllm_causal_evidence_")
    dest_root = Path(tmp.name)
    for step_f, items in sorted(frames_by_step.items()):
        if int(step_f) > int(visible_until_frame):
            continue
        for idx, item in enumerate(items):
            if isinstance(item, Path):
                shutil.copyfile(item, dest_root / f"f{int(step_f):06d}_{item.name}")
            elif isinstance(item, CameraFrame):
                cam_slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", item.camera or f"cam{idx}")
                out_p = dest_root / f"f{int(step_f):06d}_{cam_slug}.jpg"
                if item.image_base64:
                    out_p.write_bytes(base64.b64decode(item.image_base64))
                elif item.path:
                    shutil.copyfile(Path(item.path), out_p)
    return tmp


def pack_step_views_for_request(
    step_f: int,
    role: str,
    step_views: Sequence[CameraFrame],
    *,
    frame_packing: str = "separate",
    embodiment_cfg: dict[str, Any] | None = None,
    attach_wrist_detail: bool = False,
    active_wrist_cameras: Sequence[str] | None = None,
) -> tuple[list[CameraFrame], list[str]]:
    """Pack decoded per-camera `CameraFrame`s at `step_f` into separate views, 1 composite grid, or hybrid composite + key-frame wrist detail."""
    views_list = list(step_views)
    if not views_list:
        return [], []
    emb = embodiment_cfg or {}
    cam_order = list(
        dict.fromkeys(
            [
                *(emb.get("fixed_cameras") or ()),
                *(emb.get("wrist_cameras") or ()),
            ]
        )
    )
    use_composite = frame_packing in ("composite", "hybrid") and (
        len(cam_order) > 1 or len(views_list) > 1
    )
    if not use_composite:
        return (
            views_list,
            [
                f"[frame={step_f} role={role} view={cf.camera}] <image>"
                for cf in views_list
            ],
        )

    views_by_cam: dict[str, bytes] = {}
    cf_by_cam: dict[str, CameraFrame] = {}
    for cf in views_list:
        cf_by_cam[cf.camera] = cf
        if cf.image_base64:
            views_by_cam[cf.camera] = base64.b64decode(cf.image_base64)
        elif cf.path and Path(cf.path).is_file():
            views_by_cam[cf.camera] = Path(cf.path).read_bytes()
    if not views_by_cam:
        return (
            views_list,
            [
                f"[frame={step_f} role={role} view={cf.camera}] <image>"
                for cf in views_list
            ],
        )

    eff_order = cam_order if cam_order else [cf.camera for cf in views_list]
    raw_comp, comp_w, comp_h, slot_tags = render_multiview_composite_bytes(
        views_by_cam,
        camera_order=eff_order,
        frame_no=step_f,
        max_cell_width=544,
        max_cell_height=306,
        jpeg_quality=88,
    )
    comp_cf = CameraFrame(
        camera="composite:" + ",".join(slot_tags),
        image_base64=base64.b64encode(raw_comp).decode("ascii"),
        mime_type="image/jpeg",
        width=comp_w,
        height=comp_h,
    )
    out_cfs = [comp_cf]
    out_tags = [f"[frame={step_f} role={role} views={','.join(slot_tags)}] <image>"]
    if frame_packing == "hybrid" and attach_wrist_detail:
        wanted_wrists = (
            list(active_wrist_cameras)
            if active_wrist_cameras
            else list(emb.get("wrist_cameras") or ())
        )
        for w_cam in wanted_wrists:
            w_cf = cf_by_cam.get(w_cam)
            if w_cf is not None:
                out_cfs.append(w_cf)
                out_tags.append(
                    f"[frame={step_f} role={role}_wrist_detail view={w_cam}] <image>"
                )
    return out_cfs, out_tags


@contextlib.contextmanager
def scoped_causal_invoker(
    target_invoker: Any,
    frames_by_step: dict[int, Sequence[CameraFrame]] | dict[int, list[CameraFrame]],
    *,
    start_frame: int,
    action_end_frame: int,
    hop_visible_until: int,
    restrict_escalation: bool = False,
    frame_packing: str = "separate",
    embodiment_cfg: dict[str, Any] | None = None,
    prepare_workdir=prepare_isolated_harness_workdir,
) -> Iterator[None]:
    """Bind per-hop isolated `harness` workdir and per-hop `auto` dense-frame escalator strictly `<= hop_visible_until`."""
    if target_invoker is None:
        yield
        return
    inv_mode = str(getattr(target_invoker, "mode", "single_call"))
    tmp_workdir: tempfile.TemporaryDirectory[str] | None = None
    has_workdir = hasattr(target_invoker, "_workdir")
    orig_workdir = getattr(target_invoker, "_workdir", None)

    esc_leg = getattr(target_invoker, "escalation", None)
    has_esc_workdir = esc_leg is not None and hasattr(esc_leg, "_workdir")
    orig_esc_workdir = getattr(esc_leg, "_workdir", None) if has_esc_workdir else None

    has_esc_fn = hasattr(target_invoker, "escalate_request_fn")
    orig_esc_fn = getattr(target_invoker, "escalate_request_fn", None)
    fbs_lists: dict[int, list[CameraFrame]] = {
        int(k): list(v) for k, v in frames_by_step.items()
    }
    try:
        if inv_mode == "harness" and has_workdir:
            tmp_workdir = prepare_workdir(
                fbs_lists, visible_until_frame=hop_visible_until
            )
            target_invoker._workdir = Path(tmp_workdir.name)
        elif inv_mode == "auto":
            if has_esc_workdir and esc_leg is not None:
                tmp_workdir = prepare_workdir(
                    fbs_lists, visible_until_frame=hop_visible_until
                )
                esc_leg._workdir = Path(tmp_workdir.name)
            if has_esc_fn and restrict_escalation:
                # Preserve the validated request exactly, including native wrist
                # details, tags and sampling metadata. Never restore dropped times.
                target_invoker.escalate_request_fn = lambda request, reason: request
            elif has_esc_fn and orig_esc_fn is None:
                target_invoker.escalate_request_fn = (
                    lambda req, rsn, fbs=fbs_lists, sf=start_frame, ef=action_end_frame, vc=hop_visible_until, fp=frame_packing, ec=embodiment_cfg: (
                        build_causal_escalation_request(
                            req,
                            rsn,
                            frames_by_step=fbs,
                            start_frame=sf,
                            action_end_frame=ef,
                            visible_until_frame=vc,
                            frame_packing=fp,
                            embodiment_cfg=ec,
                        )
                    )
                )
        yield
    finally:
        if has_workdir:
            target_invoker._workdir = orig_workdir
        if has_esc_workdir and esc_leg is not None:
            esc_leg._workdir = orig_esc_workdir
        if has_esc_fn:
            target_invoker.escalate_request_fn = orig_esc_fn
        if tmp_workdir is not None:
            tmp_workdir.cleanup()


_LEADING_IMAGE_TAG_LINES_RE = re.compile(r"^(?:\[frame=[^\n]*<image>\s*(?:\n|$))+")
_FALLBACK_ESCALATION_REASON = "visual_ambiguity_within_causal_window"


def sanitize_causal_escalation_reason(
    reason: str,
    *,
    visible_until_frame: int,
    is_pre_state_hop: bool = False,
) -> str:
    """Causally validate model-generated `ambiguity_reason` against `visible_until_frame`, unresolved endpoints, public tags, and anti-spoilers before splicing into escalated requests."""
    raw = str(reason or "").strip()
    if not raw or any(
        unicodedata.category(ch) == "Cc" and ch not in "\t " for ch in raw
    ):
        return _FALLBACK_ESCALATION_REASON
    clean = " ".join(raw.split())
    try:
        clean.encode("utf-8")
        public(clean)
    except (UnicodeEncodeError, ValueError):
        return _FALLBACK_ESCALATION_REASON
    for cand in (clean, clean.replace("_", " ")):
        cited, has_inc, spans = analyze_frame_citations_with_spans(cand)
        if has_inc or any(f > int(visible_until_frame) for f in cited):
            return _FALLBACK_ESCALATION_REASON
        if has_non_frame_raw_coord_array(cand, spans):
            return _FALLBACK_ESCALATION_REASON
        if CAMERA_NARRATION_RE.search(cand):
            return _FALLBACK_ESCALATION_REASON
        if is_pre_state_hop and (
            STATE_BEFORE_SPOILER_RE.search(cand)
            or ACTION_OUTCOME_SPOILER_RE.search(cand)
        ):
            return _FALLBACK_ESCALATION_REASON
    return clean


def build_causal_escalation_request(
    base_request: InvokeRequest,
    reason: str,
    *,
    frames_by_step: dict[int, list[CameraFrame]],
    start_frame: int,
    action_end_frame: int,
    visible_until_frame: int,
    frame_packing: str = "separate",
    embodiment_cfg: dict[str, Any] | None = None,
) -> InvokeRequest:
    """Supply denser intermediate causal frames `<= visible_until_frame` when `auto` mode escalates on visual ambiguity."""
    safe_reason = sanitize_causal_escalation_reason(
        reason,
        visible_until_frame=int(visible_until_frame),
        is_pre_state_hop=(
            int(visible_until_frame) <= int(start_frame)
            or str(base_request.schema_name).startswith("cot_stage1_pre_state")
        ),
    )
    dense_frames: list[CameraFrame] = []
    dense_tags: list[str] = []
    for step_f in sorted(
        f for f in frames_by_step if 0 <= int(f) <= int(visible_until_frame)
    ):
        step_views = frames_by_step[step_f]
        if not step_views:
            continue
        role = (
            "lookback"
            if step_f < start_frame
            else "start"
            if step_f == start_frame
            else "process"
            if step_f < action_end_frame
            else "action_end"
            if step_f == action_end_frame
            else "confirmed"
        )
        p_cfs, p_tgs = pack_step_views_for_request(
            step_f,
            role,
            step_views,
            frame_packing=frame_packing,
            embodiment_cfg=embodiment_cfg,
        )
        dense_frames.extend(p_cfs)
        dense_tags.extend(p_tgs)
    orig_msgs = list(base_request.messages)
    new_msgs = copy.deepcopy(orig_msgs)
    for msg in reversed(new_msgs):
        if msg.get("role") == "user":
            old_user = str(msg.get("content") or "")
            tail = _LEADING_IMAGE_TAG_LINES_RE.sub("", old_user).lstrip("\n")
            msg["content"] = (
                "\n".join(dense_tags)
                + f"\n\n[Escalated dense causal evidence <= frame {visible_until_frame} for reason: {safe_reason}]\n"
                + tail
            )
            break
    return InvokeRequest(
        messages=new_msgs,
        frames=tuple(dense_frames),
        schema=base_request.schema,
        schema_name=base_request.schema_name,
        max_tokens=base_request.max_tokens,
        temperature=base_request.temperature,
    )
