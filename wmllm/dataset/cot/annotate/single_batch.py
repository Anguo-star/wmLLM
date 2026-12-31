"""Schedule action synthesis, spot checks, quarantine and batch export."""

from __future__ import annotations

import base64
import concurrent.futures
import copy
import io
import json
import math
import threading
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from wmllm.agent.backends import InvokeRequest, ModelInvoker
from wmllm.agent.backends.invoke import (
    DataValidationError,
    InvalidUsageError,
    validate_stdlib_schema,
)
from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.annotate.compiler import compile_episode_cot
from wmllm.dataset.cot.annotate.single_action import CausalCotSynthesizer
from wmllm.dataset.cot.core.budget import BudgetedInvokerProxy, TokenBudgetTracker
from wmllm.dataset.cot.core.codec import (
    canonical_json,
    contains_nonfinite_number,
    dump_jsonl_line,
    resolve_within_roots,
    sha256_hex,
    utf8_safe_text,
    write_sha256sums,
)
from wmllm.dataset.cot.core.contracts import (
    OBJECTIVE_STRUCTURAL_ERROR_CODES,
    VALID_GATE_MODES,
    BudgetExceededError,
    MissingVisualEvidenceError,
)
from wmllm.dataset.cot.ingest.packets import (
    decode_packet_frames_by_step,
    json_safe_audit_scalar,
    load_motion_evidence,
    load_synthesis_packets,
    safe_episode_meta_key,
    validate_and_resolve_packet_episode_key,
)
from wmllm.dataset.cot.validation.causality import is_causally_safe_prior_memory_entry

_BLIND_SPOT_CHECK_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["verdict", "observed_summary", "uncertainty_note"],
    "properties": {
        "verdict": {
            "type": "string",
            "enum": ["consistent", "uncertain", "contradicted"],
        },
        "observed_summary": {"type": "string", "minLength": 6},
        "uncertainty_note": {"type": ["string", "null"]},
    },
}


def _validate_spot_check_camera_views(
    views: Sequence[Any], *, boundary_label: str, frame_no: int
) -> list[CameraFrame]:
    """Verify every boundary `CameraFrame` carries a decodable non-near-black RGB payload and return canonicalized `CameraFrame`s."""
    import numpy as np
    from PIL import Image

    if not views:
        raise MissingVisualEvidenceError(
            f"Blind spot-check missing decoded views at {boundary_label} frame={frame_no}"
        )
    validated: list[CameraFrame] = []
    for idx, cf in enumerate(views):
        if not isinstance(cf, CameraFrame):
            raise MissingVisualEvidenceError(
                f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} must be a CameraFrame"
            )
        if not isinstance(cf.camera, str) or not cf.camera.strip():
            raise MissingVisualEvidenceError(
                f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} is missing camera name"
            )
        raw_bytes: bytes | None = None
        if cf.image_base64 is not None:
            if not isinstance(cf.image_base64, str) or not cf.image_base64.strip():
                raise MissingVisualEvidenceError(
                    f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} has empty explicit image_base64 payload"
                )
            try:
                raw_bytes = base64.b64decode(cf.image_base64, validate=True)
            except Exception as exc:
                raise MissingVisualEvidenceError(
                    f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} has invalid base64 payload"
                ) from exc
        elif isinstance(cf.path, str) and cf.path.strip() and Path(cf.path).is_file():
            raw_bytes = Path(cf.path).read_bytes()
        if not raw_bytes:
            raise MissingVisualEvidenceError(
                f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} has empty image payload"
            )
        try:
            with Image.open(io.BytesIO(raw_bytes)) as im:
                im.load()
                fmt = (im.format or "").upper()
                rgb = im.convert("RGB")
                w, h = rgb.size
                if w < 1 or h < 1:
                    raise MissingVisualEvidenceError(
                        f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} has zero dimensions"
                    )
                if int(np.asarray(rgb, dtype=np.uint8).max()) < 10:
                    raise MissingVisualEvidenceError(
                        f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} is near-black"
                    )
        except MissingVisualEvidenceError:
            raise
        except Exception as exc:
            raise MissingVisualEvidenceError(
                f"Blind spot-check {boundary_label}[{idx}] at frame={frame_no} failed RGB image decode"
            ) from exc
        mime_t = (
            "image/png"
            if fmt == "PNG"
            else "image/webp"
            if fmt == "WEBP"
            else (cf.mime_type or "image/jpeg")
        )
        validated.append(
            CameraFrame(
                camera=cf.camera.strip(),
                path=None,
                image_base64=base64.b64encode(raw_bytes).decode("ascii"),
                mime_type=mime_t,
                width=w,
                height=h,
                timestamp_s=cf.timestamp_s,
            )
        )
    return validated


def run_blind_spot_check(
    record: dict[str, Any],
    frames_by_step: dict[int, Sequence[CameraFrame]],
    *,
    reviewer: ModelInvoker,
    budget_tracker: TokenBudgetTracker | None = None,
) -> dict[str, Any]:
    """Independent blind post-hoc spot check seeing ONLY boundary frames (`start_frame` + `confirmed_frame`) without author prose."""
    start_f = int(record["state_before"]["frame"])
    conf_f = int(record["result"]["confirmed_frame"])
    b_views = _validate_spot_check_camera_views(
        list(frames_by_step.get(start_f) or ()),
        boundary_label="start_frame",
        frame_no=start_f,
    )
    a_views = _validate_spot_check_camera_views(
        list(frames_by_step.get(conf_f) or ()),
        boundary_label="confirmed_frame",
        frame_no=conf_f,
    )
    all_frames = [*b_views, *a_views]
    tags = [
        *[f"[frame={start_f} role=before view={cf.camera}] <image>" for cf in b_views],
        *[f"[frame={conf_f} role=after view={cf.camera}] <image>" for cf in a_views],
    ]
    blind_prompt = (
        "\n".join(tags)
        + "\nBlindly describe only what physically changed between `before` and `after` for task "
        + json.dumps(record["task"], ensure_ascii=False)
        + " without assuming unshown motion or intent."
    )
    inv: Any = (
        BudgetedInvokerProxy(reviewer, budget_tracker)
        if budget_tracker is not None
        else reviewer
    )
    res = inv.invoke(
        InvokeRequest(
            messages=[
                {
                    "role": "system",
                    "content": "Independent blind physical spot-checker. Report only camera-supported facts and mark occlusions uncertain.",
                },
                {"role": "user", "content": blind_prompt},
            ],
            frames=tuple(all_frames),
            schema=_BLIND_SPOT_CHECK_SCHEMA,
            schema_name="blind_spot_check_v1",
        )
    )
    if contains_nonfinite_number(res.data):
        raise ValueError(
            "Blind spot-check response violated JSON Schema: contains non-finite float"
        )
    try:
        validate_stdlib_schema(
            res.data, _BLIND_SPOT_CHECK_SCHEMA, root=_BLIND_SPOT_CHECK_SCHEMA
        )
    except DataValidationError as exc:
        raise ValueError(
            f"Blind spot-check response violated JSON Schema at {list(exc.path)}: {exc.detail}"
        ) from None
    blind_obs = res.data
    assert isinstance(blind_obs, dict)
    verdict = str(blind_obs.get("verdict") or "")
    author_outcome = str((record.get("result") or {}).get("outcome") or "")
    author_mem_status = str(
        ((record.get("result") or {}).get("memory_update") or {}).get("memory_status")
        or ""
    )
    discrepancy_reasons: list[str] = []
    if verdict == "contradicted":
        discrepancy_reasons.append(
            f"blind_verdict_contradicted_vs_author_outcome_{author_outcome or 'unknown'}"
        )
    elif (
        verdict == "uncertain"
        and author_outcome == "succeeded"
        and author_mem_status == "confirmed"
    ):
        discrepancy_reasons.append(
            "blind_uncertain_while_author_claimed_confirmed_success"
        )
    elif verdict == "consistent" and author_outcome == "failed":
        discrepancy_reasons.append("blind_consistent_while_author_claimed_failed")

    return {
        "record_id": record["record_id"],
        "action_index": record["action_index"],
        "start_frame": start_f,
        "confirmed_frame": conf_f,
        "author_outcome": author_outcome,
        "author_summary": (record.get("result") or {}).get("summary"),
        "blind_observation": res.data,
        "has_discrepancy": bool(discrepancy_reasons),
        "discrepancy_reasons": discrepancy_reasons,
    }


def run_batch_cot_synthesis(
    packets_path: Path,
    out_dir: Path,
    *,
    source: str,
    synthesizer: CausalCotSynthesizer,
    embodiment_cfg: dict[str, Any],
    data_dir: Path,
    limit: int = 10,
    max_actions_per_episode: int | None = None,
    max_total_tokens: int | None = None,
    max_weighted_credits: float | None = None,
    require_exact_usage_bound: bool = False,
    spot_check_rate: float = 0.0,
    spot_check_reviewer: ModelInvoker | None = None,
    plan_metadata: dict[str, Any] | None = None,
    gate_mode: str | None = None,
    workers: int = 1,
    synthesizer_factory: Callable[[], CausalCotSynthesizer] | None = None,
) -> dict[str, Any]:
    """Execute bounded causal Action CoT synthesis over `packets_path`, isolate hard errors, enforce per-call budgets, and write audited outputs."""
    if workers < 1:
        raise ValueError("workers must be >= 1")
    effective_gate = synthesizer.gate_mode if gate_mode is None else gate_mode
    if effective_gate not in VALID_GATE_MODES:
        raise ValueError(f"gate_mode must be one of {sorted(VALID_GATE_MODES)}")
    strict_gate = effective_gate == "strict"
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    packets = load_synthesis_packets(
        packets_path,
        limit=limit,
        max_actions_per_episode=max_actions_per_episode,
    )
    out_dir.mkdir(parents=True)

    if plan_metadata is not None:
        (out_dir / "synthesis_plan.json").write_text(
            json.dumps(plan_metadata, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    tracker = TokenBudgetTracker(
        max_total_tokens, max_weighted_credits=max_weighted_credits,
        require_exact_usage_bound=require_exact_usage_bound,
    )
    by_ep_records: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    accepted_frames_cache: dict[int, dict[int, list[CameraFrame]]] = {}
    audit_by_uid: dict[int, dict[str, Any]] = {}
    reserved_record_ids: set[str] = set()
    ep_memories: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    ep_supports: dict[Any, set[str]] = defaultdict(set)
    ep_shared_boundaries: dict[Any, dict[str, Any] | None] = {}
    audits: list[dict[str, Any]] = []
    quarantined: list[dict[str, Any]] = []
    human_review_items: list[dict[str, Any]] = []
    spot_checks: list[dict[str, Any]] = []
    repaired_count = 0
    pkt_uid_seq = 0

    gen_mode = str(getattr(synthesizer.generator, "mode", "single_call"))
    ev_mode = str(
        getattr(synthesizer.evidence_extractor, "mode", "single_call")
        if synthesizer.evidence_extractor is not None
        else "single_call"
    )
    needs_dense_or_workdir = gen_mode in ("auto", "harness") or ev_mode in (
        "auto",
        "harness",
    )
    allowed_roots = [Path(data_dir).resolve(), packets_path.parent.resolve()]
    materialized_local_images: dict[str, str] = {}
    materialize_lock = threading.Lock()
    rid_lock = threading.Lock()

    def _materialize_local_evidence_into_outdir(
        rec_obj: dict[str, Any], fbs_map: dict[int, list[CameraFrame]]
    ) -> None:
        for sec_name in ("state_before", "action", "result"):
            sec_d = rec_obj.get(sec_name)
            if not isinstance(sec_d, dict):
                continue
            ev_list = sec_d.get("evidence")
            if not isinstance(ev_list, list):
                continue
            for ev_item in ev_list:
                if not isinstance(ev_item, dict):
                    continue
                if ev_item.get("video") or ev_item.get("fragment_id") is not None:
                    continue
                rel_img = ev_item.get("image")
                if not isinstance(rel_img, str) or not rel_img.strip():
                    continue
                raw_bytes: bytes | None = None
                suffix = ".jpg"
                try:
                    src_img = resolve_within_roots(
                        rel_img, allowed_roots, default_base=packets_path.parent
                    )
                    if src_img.is_file():
                        raw_bytes = src_img.read_bytes()
                        suffix = src_img.suffix or ".jpg"
                except ValueError:
                    raw_bytes = None
                if raw_bytes is None:
                    fr_no = int(ev_item.get("frame", -1))
                    cam_id = str(ev_item.get("camera") or "")
                    for cf_cand in fbs_map.get(fr_no) or ():
                        if (
                            not cam_id or cf_cand.camera == cam_id
                        ) and cf_cand.image_base64:
                            raw_bytes = base64.b64decode(cf_cand.image_base64)
                            break
                if raw_bytes is None:
                    continue
                # Normalize any non-JPEG local image (e.g. PNG/WebP) to canonical RGB JPEG so `review.real_packet()` verifies directly!
                if raw_bytes[:3] != b"\xff\xd8\xff":
                    from PIL import Image

                    buf = io.BytesIO()
                    Image.open(io.BytesIO(raw_bytes)).convert("RGB").save(
                        buf, format="JPEG", quality=95
                    )
                    raw_bytes = buf.getvalue()
                suffix = ".jpg"
                digest = sha256_hex(raw_bytes)
                with materialize_lock:
                    if digest not in materialized_local_images:
                        frames_dir = out_dir / "frames"
                        frames_dir.mkdir(parents=True, exist_ok=True)
                        dest_rel = f"frames/{digest[:20]}{suffix}"
                        dest_file = out_dir / dest_rel
                        if not dest_file.exists():
                            dest_file.write_bytes(raw_bytes)
                        materialized_local_images[digest] = dest_rel
                    ev_item["image"] = materialized_local_images[digest]

    # Keep measurements out of the serializable packet and load each episode
    # once per worker. An unavailable source disables measurement-based shortcuts.
    motion_meta = {}
    motion_tls = threading.local()
    episodes_file = packets_path.parent / "episodes.jsonl"
    if (
        (synthesizer.optimize_stage2_evidence or synthesizer.enable_l1_kinematic_repair)
        and episodes_file.is_file()
        and embodiment_cfg.get("format") == "parquet"
    ):
        with episodes_file.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    meta = json.loads(line)
                    if meta.get("source") == source and not meta.get("lance_fragments"):
                        motion_meta[safe_episode_meta_key(meta)] = meta

    def motion_for_packet(packet):
        key = safe_episode_meta_key(packet)
        if key not in motion_meta:
            return None
        if getattr(motion_tls, "key", None) != key:
            try:
                motion_tls.kin = load_motion_evidence(
                    motion_meta[key], embodiment_cfg, data_dir
                )
            except (
                ImportError,
                OSError,
                ValueError,
                KeyError,
                TypeError,
                RuntimeError,
            ):
                motion_tls.kin = None
            motion_tls.key = key
        return motion_tls.kin

    def _synthesize_one_prepared_packet(
        pkt_uid: int,
        pkt_raw: Any,
        pkt: dict[str, Any],
        ep_key: Any,
        audit_group: Any,
        *,
        active_synth: CausalCotSynthesizer,
        cur_memories: list[dict[str, Any]],
        cur_supports: set[str],
        cur_boundary_box: list[dict[str, Any] | None],
        cur_ep_records: list[dict[str, Any]],
        out_audits: list[tuple[int, dict[str, Any]]],
        out_quarantined: list[tuple[int, dict[str, Any]]],
        out_human_review: list[tuple[int, dict[str, Any]]],
        out_frames_cache: dict[int, dict[int, list[CameraFrame]]],
    ) -> tuple[bool, int]:
        """Decode frames and synthesize one identity-validated packet within its episode context. Returns `(should_stop_episode, repaired_inc)`."""
        try:
            frames_by_step, ev_before, ev_after = decode_packet_frames_by_step(
                pkt,
                embodiment_cfg=embodiment_cfg,
                data_dir=data_dir,
                base_dir=packets_path.parent,
                include_dense_escalation_candidates=needs_dense_or_workdir,
            )
            if pkt.get("record_id") is None:
                eff_rid = sha256_hex(
                    canonical_json(
                        [
                            ep_key[0],
                            ep_key[1],
                            ep_key[2],
                            int(pkt.get("action_index", 0)),
                            int(pkt["start_frame"]),
                            int(pkt["action_end_frame"]),
                        ]
                    )
                )[:24]
                with rid_lock:
                    if eff_rid in reserved_record_ids:
                        raise MissingVisualEvidenceError(
                            f"Duplicate resolved packet record_id={eff_rid!r} in batch"
                        )
                    reserved_record_ids.add(eff_rid)
                pkt["record_id"] = eff_rid
        except (
            MissingVisualEvidenceError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            safe_rid = json_safe_audit_scalar(pkt.get("record_id"))
            safe_grp = json_safe_audit_scalar(pkt.get("group"), default=audit_group)
            safe_ep = json_safe_audit_scalar(pkt.get("episode_id"))
            safe_act = json_safe_audit_scalar(pkt.get("action_index", 0), default=0)
            safe_err = utf8_safe_text(str(exc))
            out_quarantined.append(
                (
                    pkt_uid,
                    {
                        "record_id": safe_rid,
                        "group": safe_grp,
                        "episode_id": safe_ep,
                        "action_index": safe_act,
                        "reason": "decode_or_path_validation_error",
                        "detail": safe_err,
                    },
                )
            )
            out_audits.append(
                (
                    pkt_uid,
                    {
                        "record_id": safe_rid,
                        "group": safe_grp,
                        "action_index": safe_act,
                        "status": "quarantined_pre_call",
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "unattributed_tokens": 0,
                        "total_tokens": 0,
                        "usage_metered": True,
                        "hard_error_count": 1,
                        "issues": [
                            {
                                "code": "pre_call_evidence_invalid",
                                "severity": "error",
                                "field": "evidence",
                                "detail": safe_err,
                            }
                        ],
                    },
                )
            )
            cur_boundary_box[0] = None
            return False, 0

        enriched_pkt = {
            **pkt,
            "source": source,
            "evidence_before": pkt_raw.get("evidence_before")
            if isinstance(pkt_raw, dict)
            else None,
            "evidence_after": pkt_raw.get("evidence_after")
            if isinstance(pkt_raw, dict)
            else None,
        }
        pkt_tracker = TokenBudgetTracker(
            max_total_tokens,
            max_weighted_credits=max_weighted_credits,
            parent=tracker,
        )
        eff_prior_mem = enriched_pkt.get("frozen_prior_memory", cur_memories)
        eff_supports = set(enriched_pkt.get("frozen_locked_supports", cur_supports))
        try:
            locked = eff_supports or None
            res = active_synth.synthesize_window_action(
                enriched_pkt,
                frames_by_step,
                prior_memory=eff_prior_mem,
                shared_boundary_state=cur_boundary_box[0],
                episode_kinematics=motion_for_packet(enriched_pkt),
                locked_supports=locked,
                budget_tracker=pkt_tracker,
                allowed_roots=allowed_roots,
                default_base=packets_path.parent,
                decoded_before_locators=ev_before,
                decoded_after_locators=ev_after,
            )
        except MissingVisualEvidenceError as exc:
            cur_boundary_box[0] = None
            out_quarantined.append(
                (
                    pkt_uid,
                    {
                        "group": audit_group,
                        "episode_id": enriched_pkt.get("episode_id"),
                        "action_index": enriched_pkt.get("action_index", 0),
                        "reason": "missing_valid_visual_evidence_at_start_or_confirm",
                        "detail": str(exc),
                    },
                )
            )
            out_audits.append(
                (
                    pkt_uid,
                    {
                        "record_id": None,
                        "group": audit_group,
                        "action_index": enriched_pkt.get("action_index", 0),
                        "status": "quarantined_pre_call",
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "unattributed_tokens": 0,
                        "total_tokens": 0,
                        "usage_metered": True,
                        "hard_error_count": 1,
                        "issues": [
                            {
                                "code": "mistimed_or_missing_evidence",
                                "severity": "error",
                                "field": "evidence",
                                "detail": str(exc),
                            }
                        ],
                    },
                )
            )
            return False, 0
        except InvalidUsageError as exc:
            cur_boundary_box[0] = None
            out_quarantined.append(
                (
                    pkt_uid,
                    {
                        "record_id": enriched_pkt.get("record_id"),
                        "group": audit_group,
                        "episode_id": enriched_pkt.get("episode_id"),
                        "action_index": enriched_pkt.get("action_index", 0),
                        "reason": "invalid_usage_payload",
                        "detail": str(exc),
                    },
                )
            )
            out_audits.append(
                (
                    pkt_uid,
                    {
                        "record_id": enriched_pkt.get("record_id"),
                        "group": audit_group,
                        "action_index": enriched_pkt.get("action_index", 0),
                        "status": "quarantined_invalid_usage",
                        "calls": pkt_tracker.calls,
                        "input_tokens": pkt_tracker.input_tokens,
                        "output_tokens": pkt_tracker.output_tokens,
                        "unattributed_tokens": 0,
                        "total_tokens": pkt_tracker.total_tokens,
                        "usage_metered": False,
                        "hard_error_count": 1,
                        "issues": [
                            {
                                "code": "invalid_usage_payload",
                                "severity": "error",
                                "field": "usage",
                                "detail": str(exc),
                            }
                        ],
                    },
                )
            )
            return False, 0
        except BudgetExceededError as exc:
            cur_boundary_box[0] = None
            if pkt_tracker.calls > 0:
                pkt_in = pkt_tracker.input_tokens
                pkt_out = pkt_tracker.output_tokens
                pkt_tot = pkt_tracker.total_tokens
                out_audits.append(
                    (
                        pkt_uid,
                        {
                            "record_id": enriched_pkt.get("record_id"),
                            "group": audit_group,
                            "action_index": enriched_pkt.get("action_index", 0),
                            "status": "aborted_budget_mid_packet",
                            "strategy": active_synth._effective_strategy_for_packet(
                                enriched_pkt
                            ),
                            "calls": pkt_tracker.calls,
                            "was_repaired": False,
                            "input_tokens": pkt_in,
                            "output_tokens": pkt_out,
                            "unattributed_tokens": max(0, pkt_tot - pkt_in - pkt_out),
                            "total_tokens": pkt_tot,
                            "usage_metered": pkt_tracker.unmetered_calls == 0,
                            "hard_error_count": 0,
                            "budget_stop_reason": str(exc),
                            "issues": [],
                        },
                    )
                )
            tracker.mark_stopped(str(exc))
            return True, 0
        except (ValueError, TypeError, KeyError, RuntimeError, TimeoutError) as exc:
            cur_boundary_box[0] = None
            spent_calls = pkt_tracker.calls
            pkt_in = pkt_tracker.input_tokens
            pkt_out = pkt_tracker.output_tokens
            pkt_tot = pkt_tracker.total_tokens
            safe_err = utf8_safe_text(str(exc))
            err_issue = {
                "code": "transport_timeout"
                if isinstance(exc, TimeoutError)
                else "malformed_model_payload",
                "severity": "error",
                "field": "record",
                "detail": safe_err,
            }
            out_quarantined.append(
                (
                    pkt_uid,
                    {
                        "record_id": enriched_pkt.get("record_id"),
                        "group": audit_group,
                        "episode_id": enriched_pkt.get("episode_id"),
                        "action_index": enriched_pkt.get("action_index", 0),
                        "reason": "post_call_hard_validation_error",
                        "errors": [err_issue],
                    },
                )
            )
            out_audits.append(
                (
                    pkt_uid,
                    {
                        "record_id": enriched_pkt.get("record_id"),
                        "group": audit_group,
                        "action_index": enriched_pkt.get("action_index", 0),
                        "status": "quarantined_hard_error",
                        "strategy": active_synth._effective_strategy_for_packet(
                            enriched_pkt
                        ),
                        "calls": spent_calls,
                        "was_repaired": False,
                        "input_tokens": pkt_in,
                        "output_tokens": pkt_out,
                        "unattributed_tokens": max(0, pkt_tot - pkt_in - pkt_out),
                        "total_tokens": pkt_tot,
                        "usage_metered": (
                            spent_calls > 0 and pkt_tracker.unmetered_calls == 0
                        ),
                        "hard_error_count": 1,
                        "issues": [err_issue],
                    },
                )
            )
            return bool(tracker.stopped), 0

        rec = res["record"]
        rep_inc = 1 if res["was_repaired"] else 0
        all_errs = [i for i in res["issues"] if i["severity"] == "error"]
        blocking_errs = (
            all_errs
            if strict_gate
            else [i for i in all_errs if i["code"] in OBJECTIVE_STRUCTURAL_ERROR_CODES]
        )
        soft_semantic_flags = (
            []
            if (strict_gate and not active_synth.enable_l1_kinematic_repair) or res.get("l1_cleared")
            else [
                i
                for i in res["issues"]
                if i["code"] not in OBJECTIVE_STRUCTURAL_ERROR_CODES
            ]
        )

        audit_entry: dict[str, Any] = {
            "record_id": rec["record_id"],
            "group": audit_group,
            "action_index": rec["action_index"],
            "status": "quarantined_hard_error" if blocking_errs else "accepted",
            "gate_mode": effective_gate,
            "strategy": res["strategy"],
            "frame_packing": active_synth.frame_packing,
            "reused_shared_boundary": bool(res.get("reused_shared_boundary", False)),
            "calls": res["calls"],
            "was_repaired": res["was_repaired"],
            "input_tokens": res["total_input_tokens"],
            "output_tokens": res["total_output_tokens"],
            "unattributed_tokens": res["unattributed_tokens"],
            "total_tokens": res["total_tokens"],
            "usage_metered": res["usage_metered"],
            "hard_error_count": len(blocking_errs),
            "issues": res["issues"],
            **{key: res.get(key) for key in (
                "raw_model_outcome", "passive_settle_status", "final_outcome", "generator_session_ids",
                "shared_boundary_drop_reason", "shared_boundary_reuse_reason", "sampled_frames",
                "subgoal_hint", "l1", "l1_cleared",
            )},
        }
        if res.get("passive_settle_override") is not None:
            audit_entry["passive_settle_override"] = res["passive_settle_override"]
        if not blocking_errs and soft_semantic_flags:
            audit_entry["review_status"] = "needs_human_review"
            audit_entry["flagged_semantic_codes"] = sorted(
                {str(i["code"]) for i in soft_semantic_flags}
            )
            out_human_review.append(
                (
                    pkt_uid,
                    {
                        "record_id": rec["record_id"],
                        "group": audit_group,
                        "episode_id": enriched_pkt.get("episode_id"),
                        "action_index": rec["action_index"],
                        "review_status": "needs_human_review",
                        "flagged_semantic_codes": audit_entry["flagged_semantic_codes"],
                        "issues": soft_semantic_flags,
                    },
                )
            )
        out_audits.append((pkt_uid, audit_entry))

        # Isolate hard-error records BEFORE updating `by_ep_records`, `ep_supports`, or `ep_memories`!
        if blocking_errs:
            cur_boundary_box[0] = None
            out_quarantined.append(
                (
                    pkt_uid,
                    {
                        "record_id": rec["record_id"],
                        "group": audit_group,
                        "episode_id": enriched_pkt.get("episode_id"),
                        "action_index": rec["action_index"],
                        "reason": "post_call_hard_validation_error",
                        "errors": blocking_errs,
                        "record": rec,
                    },
                )
            )
            return bool(tracker.stopped), rep_inc

        cur_boundary_box[0] = res.get("next_shared_boundary_state")
        _materialize_local_evidence_into_outdir(rec, frames_by_step)
        rec["_pkt_uid"] = pkt_uid
        if isinstance(enriched_pkt.get("frozen_prior_memory"), list):
            rec["_has_frozen_prior"] = True
        cur_ep_records.append(rec)
        if spot_check_rate > 0.0:
            out_frames_cache[pkt_uid] = frames_by_step
        for s_name in (rec.get("object_inventory") or {}).get("supports") or ():
            if isinstance(s_name, str) and s_name:
                cur_supports.add(s_name)
        mem_upd = rec["result"].get("memory_update") or {}
        if (
            mem_upd.get("memory_status") == "confirmed"
            and isinstance(mem_upd.get("text"), str)
            and mem_upd["text"].strip()
        ):
            cand_ep_mem = {
                "action_index": rec["action_index"],
                "confirmed_frame": int(rec["result"]["confirmed_frame"]),
                "memory_status": "confirmed",
                "text": mem_upd["text"].strip(),
            }
            # Always enforce `strict_text=True` when committing into `ep_memories` (even in `audit_only`)!
            if is_causally_safe_prior_memory_entry(
                cand_ep_mem,
                start_frame=cand_ep_mem["confirmed_frame"],
                strict_text=True,
            ):
                cur_memories.append(cand_ep_mem)

        return bool(tracker.stopped), rep_inc

    progress_lock = threading.Lock()

    def _note_progress(uid, entries):
        if not plan_metadata or not plan_metadata.get("complete_plan") or not entries:
            return
        audit = entries[-1][1]
        progress = {
            k: audit.get(k)
            for k in (
                "group",
                "action_index",
                "status",
                "calls",
                "total_tokens",
                "review_status",
            )
        }
        progress["packet"] = uid
        with (
            progress_lock,
            (out_dir / "progress.jsonl").open("a", encoding="utf-8") as stream,
        ):
            stream.write(dump_jsonl_line(progress))

    def _prepare_packet_identity(
        pkt_uid: int,
        pkt_raw: Any,
        out_audits: list[tuple[int, dict[str, Any]]],
        out_quarantined: list[tuple[int, dict[str, Any]]],
    ) -> tuple[dict[str, Any], Any, Any] | None:
        pkt = copy.deepcopy(pkt_raw)
        try:
            ep_key = validate_and_resolve_packet_episode_key(pkt, source=source)
            explicit_rid = pkt.get("record_id")
            if explicit_rid is not None:
                if explicit_rid in reserved_record_ids:
                    raise MissingVisualEvidenceError(
                        f"Duplicate packet record_id={explicit_rid!r} in batch"
                    )
                reserved_record_ids.add(explicit_rid)
            audit_group = json_safe_audit_scalar(pkt.get("group"), default=ep_key[1])
            return pkt, ep_key, audit_group
        except (
            MissingVisualEvidenceError,
            ValueError,
            TypeError,
            KeyError,
            OSError,
        ) as exc:
            safe_rid = json_safe_audit_scalar(
                pkt.get("record_id") if isinstance(pkt, dict) else None
            )
            safe_grp = json_safe_audit_scalar(
                pkt.get("group") if isinstance(pkt, dict) else None
            )
            safe_ep = json_safe_audit_scalar(
                pkt.get("episode_id") if isinstance(pkt, dict) else None
            )
            safe_act = json_safe_audit_scalar(
                pkt.get("action_index", 0) if isinstance(pkt, dict) else 0,
                default=0,
            )
            safe_err = utf8_safe_text(str(exc))
            out_quarantined.append(
                (
                    pkt_uid,
                    {
                        "record_id": safe_rid,
                        "group": safe_grp,
                        "episode_id": safe_ep,
                        "action_index": safe_act,
                        "reason": "decode_or_path_validation_error",
                        "detail": safe_err,
                    },
                )
            )
            out_audits.append(
                (
                    pkt_uid,
                    {
                        "record_id": safe_rid,
                        "group": safe_grp,
                        "action_index": safe_act,
                        "status": "quarantined_pre_call",
                        "calls": 0,
                        "input_tokens": 0,
                        "output_tokens": 0,
                        "unattributed_tokens": 0,
                        "total_tokens": 0,
                        "usage_metered": True,
                        "hard_error_count": 1,
                        "issues": [
                            {
                                "code": "pre_call_evidence_invalid",
                                "severity": "error",
                                "field": "evidence",
                                "detail": safe_err,
                            }
                        ],
                    },
                )
            )
            return None

    tagged_audits: list[tuple[int, dict[str, Any]]] = []
    tagged_quarantined: list[tuple[int, dict[str, Any]]] = []
    tagged_human_review: list[tuple[int, dict[str, Any]]] = []

    if workers == 1:
        for pkt_raw in packets:
            if tracker.stopped or (
                max_total_tokens is not None
                and tracker.total_tokens >= max_total_tokens
            ):
                tracker.mark_stopped(
                    f"consumed_tokens={tracker.total_tokens} >= max_total_tokens={max_total_tokens}"
                )
                break
            pkt_uid_seq += 1
            pkt_uid = pkt_uid_seq
            prep = _prepare_packet_identity(
                pkt_uid, pkt_raw, tagged_audits, tagged_quarantined
            )
            if prep is None:
                continue
            pkt, ep_key, audit_group = prep
            b_box = [ep_shared_boundaries.get(ep_key)]
            stop_now, rep_inc = _synthesize_one_prepared_packet(
                pkt_uid,
                pkt_raw,
                pkt,
                ep_key,
                audit_group,
                active_synth=synthesizer,
                cur_memories=ep_memories[ep_key],
                cur_supports=ep_supports[ep_key],
                cur_boundary_box=b_box,
                cur_ep_records=by_ep_records[ep_key],
                out_audits=tagged_audits,
                out_quarantined=tagged_quarantined,
                out_human_review=tagged_human_review,
                out_frames_cache=accepted_frames_cache,
            )
            _note_progress(pkt_uid, tagged_audits)
            ep_shared_boundaries[ep_key] = b_box[0]
            repaired_count += rep_inc
            if stop_now or tracker.stopped:
                break
    else:
        ep_queues: dict[Any, list[tuple[int, Any, dict[str, Any], Any]]] = defaultdict(
            list
        )
        for pkt_raw in packets:
            pkt_uid_seq += 1
            pkt_uid = pkt_uid_seq
            prep = _prepare_packet_identity(
                pkt_uid, pkt_raw, tagged_audits, tagged_quarantined
            )
            if prep is None:
                continue
            pkt, ep_key, audit_group = prep
            ep_queues[ep_key].append((pkt_uid, pkt_raw, pkt, audit_group))

        def _run_episode_worker(
            ep_key_item: tuple[Any, list[tuple[int, Any, dict[str, Any], Any]]],
        ) -> dict[str, Any]:
            w_ep_key, w_items = ep_key_item
            w_synth = (
                synthesizer_factory()
                if synthesizer_factory is not None
                else synthesizer
            )
            w_records: list[dict[str, Any]] = []
            w_memories: list[dict[str, Any]] = []
            w_supports: set[str] = set()
            w_boundary_box: list[dict[str, Any] | None] = [None]
            w_audits: list[tuple[int, dict[str, Any]]] = []
            w_quarantined: list[tuple[int, dict[str, Any]]] = []
            w_human_review: list[tuple[int, dict[str, Any]]] = []
            w_frames_cache: dict[int, dict[int, list[CameraFrame]]] = {}
            w_repaired = 0
            for w_uid, w_raw, w_pkt, w_grp in w_items:
                if tracker.stopped or (
                    max_total_tokens is not None
                    and tracker.total_tokens >= max_total_tokens
                ):
                    tracker.mark_stopped(
                        f"consumed_tokens={tracker.total_tokens} >= max_total_tokens={max_total_tokens}"
                    )
                    break
                stop_now, rep_inc = _synthesize_one_prepared_packet(
                    w_uid,
                    w_raw,
                    w_pkt,
                    w_ep_key,
                    w_grp,
                    active_synth=w_synth,
                    cur_memories=w_memories,
                    cur_supports=w_supports,
                    cur_boundary_box=w_boundary_box,
                    cur_ep_records=w_records,
                    out_audits=w_audits,
                    out_quarantined=w_quarantined,
                    out_human_review=w_human_review,
                    out_frames_cache=w_frames_cache,
                )
                _note_progress(w_uid, w_audits)
                w_repaired += rep_inc
                if stop_now or tracker.stopped:
                    break
            return {
                "ep_key": w_ep_key,
                "records": w_records,
                "audits": w_audits,
                "quarantined": w_quarantined,
                "human_review": w_human_review,
                "frames_cache": w_frames_cache,
                "repaired": w_repaired,
            }

        if ep_queues:
            pool_workers = min(workers, len(ep_queues))
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=pool_workers
            ) as executor:
                ep_results = list(executor.map(_run_episode_worker, ep_queues.items()))
            for ep_res in ep_results:
                if ep_res["records"]:
                    by_ep_records[ep_res["ep_key"]] = ep_res["records"]
                tagged_audits.extend(ep_res["audits"])
                tagged_quarantined.extend(ep_res["quarantined"])
                tagged_human_review.extend(ep_res["human_review"])
                accepted_frames_cache.update(ep_res["frames_cache"])
                repaired_count += int(ep_res["repaired"])

    tagged_audits.sort(key=lambda pair: pair[0])
    tagged_quarantined.sort(key=lambda pair: pair[0])
    tagged_human_review.sort(key=lambda pair: pair[0])
    for uid_val, aud_obj in tagged_audits:
        audits.append(aud_obj)
        audit_by_uid[uid_val] = aud_obj
    quarantined.extend(q_obj for _, q_obj in tagged_quarantined)
    human_review_items.extend(hr_obj for _, hr_obj in tagged_human_review)

    compiled_all: list[dict[str, Any]] = []
    for ep_records in by_ep_records.values():
        compiled_all.extend(compile_episode_cot(
            ep_records, for_training_export=True, gate_mode=effective_gate
        ))

    # Optional independent blind spot-check sampling (`ljx` blind_review protocol)
    spot_discrepancies: list[dict[str, Any]] = []
    if spot_check_rate > 0.0 and compiled_all:
        rev_inv = spot_check_reviewer or synthesizer.generator
        k_spot = max(1, math.ceil(len(compiled_all) * min(1.0, spot_check_rate)))
        ranked_for_spot = sorted(
            compiled_all,
            key=lambda r: sha256_hex(
                canonical_json(["spot", r["record_id"], r.get("_pkt_uid", 0)])
            ),
        )[:k_spot]
        for s_rec in ranked_for_spot:
            if tracker.stopped:
                break
            s_uid = int(s_rec.get("_pkt_uid", -1))
            fbs = accepted_frames_cache.get(s_uid, {})
            if not fbs:
                continue
            try:
                sc_entry = run_blind_spot_check(
                    s_rec, fbs, reviewer=rev_inv, budget_tracker=tracker
                )
                spot_checks.append(sc_entry)
                if sc_entry.get("has_discrepancy"):
                    spot_discrepancies.append(sc_entry)
                aud_row = audit_by_uid.get(s_uid)
                if aud_row is not None:
                    b_obs = sc_entry.get("blind_observation") or {}
                    aud_row["blind_spot_check_verdict"] = b_obs.get("verdict")
                    aud_row["blind_spot_check_discrepancy"] = bool(
                        sc_entry.get("has_discrepancy")
                    )
                    if sc_entry.get("has_discrepancy"):
                        aud_row["review_status"] = "needs_human_review"
                        aud_row["discrepancy_reasons"] = sc_entry.get(
                            "discrepancy_reasons", []
                        )
            except (BudgetExceededError, InvalidUsageError):
                tracker.stopped = True
                break
            except (
                MissingVisualEvidenceError,
                ValueError,
                TypeError,
                KeyError,
                RuntimeError,
            ) as exc:
                aud_row = audit_by_uid.get(s_uid)
                if aud_row is not None:
                    aud_row["blind_spot_check_verdict"] = "error"
                    aud_row["blind_spot_check_error"] = utf8_safe_text(str(exc))
                    aud_row["review_status"] = "needs_human_review"
                if tracker.stopped:
                    break
                continue

    for row in compiled_all:
        row.pop("_pkt_uid", None)

    with (out_dir / "cot_actions.jsonl").open("x", encoding="utf-8") as f:
        for row in compiled_all:
            f.write(dump_jsonl_line(row))
    with (out_dir / "causal_audit.jsonl").open("x", encoding="utf-8") as f:
        for row in audits:
            f.write(dump_jsonl_line(row))
    with (out_dir / "quarantine.jsonl").open("x", encoding="utf-8") as f:
        for row in quarantined:
            f.write(dump_jsonl_line(row))
    if human_review_items:
        with (out_dir / "needs_human_review.jsonl").open("x", encoding="utf-8") as f:
            for row in human_review_items:
                f.write(dump_jsonl_line(row))
    if spot_checks:
        with (out_dir / "blind_spot_checks.jsonl").open("x", encoding="utf-8") as f:
            for row in spot_checks:
                f.write(dump_jsonl_line(row))
        with (out_dir / "spot_check_discrepancies.jsonl").open(
            "x", encoding="utf-8"
        ) as f:
            for row in spot_discrepancies:
                f.write(dump_jsonl_line(row))

    overrun_tokens = (
        max(0, tracker.live_total_tokens - max_total_tokens)
        if max_total_tokens is not None
        else 0
    )
    overrun_weighted = (
        round(max(0.0, tracker.live_weighted_credits - max_weighted_credits), 2)
        if max_weighted_credits is not None
        else 0.0
    )
    unattributed_tokens = max(
        0, tracker.total_tokens - tracker.input_tokens - tracker.output_tokens
    )
    summary = {
        "source": source,
        "gate_mode": effective_gate,
        "strategy": synthesizer.strategy,
        "frame_packing": synthesizer.frame_packing,
        "memory_window_policy": synthesizer.memory_window_policy,
        "compact_stage2_schema": synthesizer.compact_stage2_schema,
        "enable_l1_kinematic_repair": synthesizer.enable_l1_kinematic_repair,
        "optimize_stage2_evidence": synthesizer.optimize_stage2_evidence,
        "workers": workers,
        "packets_requested": min(limit, len(packets)),
        "records_synthesized": len(compiled_all),
        "quarantined_records": len(quarantined),
        "hard_error_records": sum(1 for a in audits if a["hard_error_count"] > 0),
        "needs_human_review_records": sum(
            1 for a in audits if a.get("review_status") == "needs_human_review"
        ),
        "deterministically_repaired_records": repaired_count,
        "blind_spot_checked_records": len(spot_checks),
        "spot_check_discrepancy_records": len(spot_discrepancies),
        "total_calls": tracker.calls,
        "unmetered_calls": tracker.unmetered_calls,
        "usage_metered": tracker.unmetered_calls == 0,
        "total_input_tokens": tracker.input_tokens,
        "total_cached_input_tokens": tracker.cached_input_tokens,
        "total_output_tokens": tracker.output_tokens,
        "unattributed_tokens": unattributed_tokens,
        "total_tokens": tracker.total_tokens,
        "total_weighted_credits": round(tracker.weighted_credits, 2),
        "live_usage": {
            "calls": tracker.live_calls,
            "input_tokens": tracker.live_input_tokens,
            "cached_input_tokens": tracker.live_cached_input_tokens,
            "output_tokens": tracker.live_output_tokens,
            "total_tokens": tracker.live_total_tokens,
            "weighted_credits": round(tracker.live_weighted_credits, 2),
        },
        "replayed_usage": {
            "calls": tracker.replayed_calls,
            "input_tokens": tracker.replayed_input_tokens,
            "cached_input_tokens": tracker.replayed_cached_input_tokens,
            "output_tokens": tracker.replayed_output_tokens,
            "total_tokens": tracker.replayed_total_tokens,
            "weighted_credits": round(tracker.replayed_weighted_credits, 2),
        },
        "budget_mode": tracker.budget_mode,
        "budget_stopped": tracker.stopped,
        "budget_stop_reason": tracker.stop_reason,
        "budget_overrun_tokens": overrun_tokens,
        "budget_overrun_weighted_credits": overrun_weighted,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(out_dir)
    return summary
