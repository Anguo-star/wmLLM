"""Frame cutoffs, evidence timing, prior memory and causal window handoffs."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from wmllm.api.types import CameraFrame
from wmllm.dataset.cot.core.codec import (
    contains_nonfinite_number,
    contains_unpaired_surrogate,
    resolve_within_roots,
    strict_nonneg_int,
)
from wmllm.dataset.cot.core.contracts import MissingVisualEvidenceError
from wmllm.dataset.cot.records import public
from wmllm.dataset.cot.validation.citations import (
    analyze_frame_citations,
    analyze_frame_citations_with_spans,
    has_non_frame_raw_coord_array,
)

SINGLE_FRAME_KEY_RE = re.compile(
    r"^(?:(?:.*_)?(?:key)?frame|(?:.*_)?(?:key)?frame_(?:id|idx|index|no|num|number))$",
    re.IGNORECASE,
)
MULTI_FRAME_KEY_RE = re.compile(
    r"^(?:(?:.*_)?(?:key)?frames|(?:.*_)?(?:key)?frame_(?:ids|indices|nos|nums|numbers|list|range|span))$",
    re.IGNORECASE,
)
_EQUIV_POINT_FRAME_STEM_PAT = r"(?:key_?)?frame(?:_(?:id|idx|index|no|num|number))?"
_LOCAL_CEILING_FRAME_KEY_RE = re.compile(
    r"^(?:(?:(?:visible_)?until|confirmed|confirmation|handoff|hand_off|cutoff|max|maximum|upper_bound|end|ending|action_end|boundary|snapshot|state|current|observation|observed)_)?(?:"
    + _EQUIV_POINT_FRAME_STEM_PAT
    + r")$",
    re.IGNORECASE,
)
_LEGACY_PENDING_END_KEYS: frozenset[str] = frozenset(
    {"confirmed_frame", "end_frame", "action_end_frame"}
)
_RESULT_ROOT_ACTION_END_KEYS: frozenset[str] = frozenset(
    {"action_end_frame", "end_frame"}
)
_SPATIAL_COORD_FRAME_KEY_RE = re.compile(
    r"^(?:(?:.*_)?frame_id|(?:coord|coordinate|ref|reference|tf|pose|spatial|target|source|parent|child)_frame)$",
    re.IGNORECASE,
)
_SPATIAL_COORD_FRAME_VALUE_RE = re.compile(
    r"^(?:world|base(?:_link|_footprint)?|robot(?:_base)?|cam(?:era)?(?:_[a-z]+)?|optical(?:_frame)?|ee|tcp|tool(?:0|_link)?|wrist(?:_[a-z]+)?|gripper(?:_[a-z]+)?|local|global|table|workspace|map|odom)$",
    re.IGNORECASE,
)


def is_spatial_coord_frame_id_field(key_name: str, val: Any) -> bool:
    """Return True when `(key_name, val)` is a ROS/kinematics spatial coordinate-frame identifier (`parameters.frame_id = 'world'`, `'base_link'`, `'camera_link'`) rather than a temporal video frame index (`15`, `210`, `'30'`)."""
    return (
        isinstance(val, str)
        and _SPATIAL_COORD_FRAME_KEY_RE.fullmatch(key_name) is not None
        and _SPATIAL_COORD_FRAME_VALUE_RE.fullmatch(val.strip()) is not None
    )


def resolve_dict_local_frame_cutoff(
    node: dict[str, Any],
    cur_cutoff: int,
    *,
    prefix: str = "",
    skip_legacy_pending_end: bool = False,
) -> int:
    """Establish subtree-local temporal ceiling across all equivalent single-point and upper-bound frame fields while preserving `result`-root `confirmed_frame`, list-field, and lower-bound (`start_frame`) semantics."""
    local_cut = cur_cutoff
    is_result_root = prefix == "result"
    for k_raw, ts_v in node.items():
        k_s = str(k_raw)
        k_low = k_s.lower()
        if skip_legacy_pending_end and k_low in _LEGACY_PENDING_END_KEYS:
            continue
        if is_result_root and k_low in _RESULT_ROOT_ACTION_END_KEYS:
            continue
        if not _LOCAL_CEILING_FRAME_KEY_RE.fullmatch(k_s):
            continue
        if (
            not isinstance(ts_v, bool)
            and isinstance(ts_v, int)
            and 0 <= ts_v <= local_cut
        ):
            local_cut = min(local_cut, int(ts_v))
    return local_cut


_DIGITS_RE = re.compile(r"\d+")
STATE_BEFORE_SPOILER_RE = re.compile(
    r"(?:\b(?:will|would\s+later|intended\s+to|intends\s+to|about\s+to|going\s+to|in\s+order\s+to|retry|subsequently|eventually|afterward(?:s)?|thereafter|soon|shortly)\b"
    r"|\b(?:is|are|remains?)\s+(?:poised|ready|set|prepared|waiting)\s+to\b"
    r"|\b(?:soon|shortly|moments?|seconds?)\s+(?:after|later)\b"
    r"|\b(?:after\s+this|following\s+this|from\s+here)\s*[,，:：]"
    r"|\bnext\b(?!\s+to\b)"
    r"|\b(?:in\s+the\s+)?(?:following|subsequent|upcoming|later)\s+(?:action|actions|step|steps|segment|segments|phase|phases|stage|stages|move|moves|turn|turns|attempt|attempts|try|tries|subtask|subtasks|window|windows|clip|clips|frame|frames|moment|moments|pass|passes)\b"
    r"|\blater\s+(?:in\s+the\s+(?:episode|video|trajectory|task)|the\s+(?:arm|hand|gripper|robot|jaws?))\b"
    r"|\b(?:proceeds?|goes?\s+on)\s+to\s+(?:pick|grasp|grab|lift|lower|release|drop|open|close|move|reach|place|insert|pull|push|retract|withdraw)\b"
    r"|\b(?:before|until|prior\s+to|ahead\s+of)\s+(?:(?:the|a|an|its)\s+)?(?:(?:left|right|both|either)\s+)?(?:arm|arms|hand|hands|gripper|grippers|jaw|jaws|finger|fingers|robot)\s+(?:picks?|grasps?|grabs?|lifts?|lowers?|releases?|drops?|opens?|closes?|moves?|reaches?|places?|inserts?|pulls?|pushes?|retracts?|withdraws?)\b"
    r"|\b(?:before|until|prior\s+to|ahead\s+of)\s+(?:(?:(?:the|a|an|its)\s+)?(?:(?:left|right|both|either)\s+)?(?:arm|arms|hand|hands|gripper|grippers|jaw|jaws|finger|fingers|robot)\s+)?(?:picking|grasping|grabbing|lifting|lowering|releasing|dropping|opening|closing|moving|reaching|placing|inserting|pulling|pushing|retracting|withdrawing)\b"
    r"|即将|准备去|随后将|最终成功"
    r"|(?:准备|等待|正要|快要|将要)(?:去|把|将|抓|拿|提|放|松|开|合|移|伸|撤)"
    r"|(?:接下来|后续|随后|此后|往后|紧接着|在这之后|在此之后)(?:[\s,，:：、。！？]|的?\s*(?:动作|步骤|阶段|操作|尝试|过程|环节)|(?:左|右|双|两|机械)?(?:臂|手|爪|夹爪|指|机器人)|要|会|将|[^。！？.!?\n]{0,20}(?:会|将|要))"
    r"|(?:在|到)?下\s*一?\s*(?:个\s*)?(?:动作|步骤|阶段|步|段|回合|帧|时刻|次(?:尝试|动作|操作)))",
    re.IGNORECASE,
)
ACTION_OUTCOME_SPOILER_RE = re.compile(
    r"(?:^\s*(?:try|tries|attempt|attempts|fail|fails)\s+to\b|\b(?:failing\s+to|failed\s+to|unsuccessfully|successfully)\b|,\s*causing\s+(?:it|the\b)|试图|尝试失败|未能夹住|导致其(?:滑落|掉落|倾倒))",
    re.IGNORECASE,
)
CAMERA_NARRATION_RE = re.compile(
    r"(?:(?:(?<![A-Za-z0-9])|_)(?:cam(?:_|\s+)(?:high|low|left(?:_|\s+)wrist|right(?:_|\s+)wrist)|exterior(?:_|\s+)image(?:_|\s+)\d(?:(?:_|\s+)left)?|wrist(?:_|\s+)image(?:_|\s+)left|robot0(?:_|\s+)agentview(?:_|\s+)(?:left|right)|robot0(?:_|\s+)eye(?:_|\s+)in(?:_|\s+)hand|image(?:_|\s+)[0-3])(?:(?![A-Za-z0-9])|_)|\b(?:wrist|overhead|top|left|right|front|side)\s+(?:camera|view)\s+(?:shows|reveals|indicates|captures)\b|相机(?:画面|视角)|腕部(?:相机|视角)(?:显示|可以看到))",
    re.IGNORECASE,
)
_STRUCTURAL_TOKEN_KEYS: frozenset[str] = frozenset(
    {
        "id",
        "held_by",
        "supported_by",
        "holding",
        "opening_state",
        "aperture_grade",
        "contact_state",
        "outcome",
        "memory_status",
        "phase",
        "principal_effectors",
    }
)
_SIMPLE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_KNOWN_SCHEMA_DICT_KEYS: frozenset[str] = _STRUCTURAL_TOKEN_KEYS | frozenset(
    {
        "state_before",
        "action",
        "result",
        "object_inventory",
        "window_handoff",
        "boundary_state",
        "object_states",
        "grippers",
        "grippers_after",
        "left",
        "right",
        "arm",
        "objects",
        "supports",
        "ignored_background",
        "relations",
        "state_changes",
        "related_object_changes",
        "transition_reasoning",
        "memory_update",
        "prior_memory",
        "pending_actions",
        "evidence",
        "source",
        "dataset_id",
        "episode_id",
        "group",
        "record_id",
        "schema_version",
        "task",
        "causal_task",
        "action_index",
        "window_index",
        "frame",
        "frames",
        "start_frame",
        "end_frame",
        "action_end_frame",
        "confirmed_frame",
        "handoff_frame",
        "visible_until_frame",
        "summary",
        "name",
        "description",
        "rationale",
        "text",
        "memory",
        "window_summary",
        "scene_description",
        "state",
        "contact_note",
        "carriage_mm",
        "position_mm",
        "effectors",
        "parameters",
        "motion",
        "status_at_start",
        "image",
        "video",
        "pts_s",
        "camera",
        "camera_ids",
        "fragment_id",
        "physical_row",
        "table",
    }
)


def prose_with_deunderscored_tokens(txt: str) -> str:
    """Expose underscore-joined tokens (`wooden_tray_will_be_released`) to word-boundary spoiler/camera regexes while preserving exact camera IDs (`cam_high`)."""
    return txt if "_" not in txt else f"{txt} {txt.replace('_', ' ')}"


def as_list_or_empty(val: Any) -> Sequence[Any]:
    return val if isinstance(val, (list, tuple)) else ()


def structural_token_text_for_causal_scan(val: str) -> str | None:
    """Return normalized text when a structural identifier embeds an explicit temporal frame reference, spoiler, or camera name (`wooden_tray_seen_in_frame_210`, `wooden_tray_will_fall`), while returning None for ordinary numbered IDs (`wooden_tray_210`)."""
    s = val.strip()
    if not s:
        return None
    s_norm = s.replace("_", " ")
    for cand_s in (s, s_norm) if s_norm != s else (s,):
        cited, inc = analyze_frame_citations(cand_s)
        if (
            cited
            or inc
            or STATE_BEFORE_SPOILER_RE.search(cand_s)
            or ACTION_OUTCOME_SPOILER_RE.search(cand_s)
            or CAMERA_NARRATION_RE.search(cand_s)
        ):
            return s_norm
    return None


def _dict_key_text_for_causal_scan(k_str: str, val: Any) -> str | None:
    """Extract causally scannable text from dynamic/entity dict keys (`object_states.<oid>`) while skipping known schema/timestamp keys."""
    if k_str in _KNOWN_SCHEMA_DICT_KEYS:
        return None
    if SINGLE_FRAME_KEY_RE.fullmatch(k_str) and (
        isinstance(val, int) or is_spatial_coord_frame_id_field(k_str, val)
    ):
        return None
    if MULTI_FRAME_KEY_RE.fullmatch(k_str) and isinstance(val, (list, tuple)):
        return None
    if _SIMPLE_IDENTIFIER_RE.fullmatch(k_str.strip()):
        return structural_token_text_for_causal_scan(k_str)
    return k_str


def _iter_nested_text_leaves(
    node: Any,
    prefix: str,
    *,
    skip_evidence: bool = True,
    skip_structural_tokens: bool = True,
) -> Iterator[tuple[str, str]]:
    """Yield `(path, string_value)` across arbitrarily nested dicts and lists, including dynamic entity keys."""
    if isinstance(node, str):
        last_key = prefix.rsplit(".", 1)[-1].split("[", 1)[0]
        if (
            skip_structural_tokens
            and last_key in _STRUCTURAL_TOKEN_KEYS
            and _SIMPLE_IDENTIFIER_RE.fullmatch(node.strip())
        ):
            causal_id_txt = structural_token_text_for_causal_scan(node)
            if causal_id_txt is not None:
                yield prefix, causal_id_txt
            return
        yield prefix, node
    elif isinstance(node, dict):
        for k, v in node.items():
            k_str = str(k)
            if skip_evidence and k_str == "evidence":
                continue
            child_p = f"{prefix}.{k_str}" if prefix else k_str
            if not _is_evidence_locator_leaf_path(child_p):
                key_scan = _dict_key_text_for_causal_scan(k_str, v)
                if key_scan is not None:
                    yield f"{child_p}.__key__", key_scan
            if (
                skip_structural_tokens
                and k_str in _STRUCTURAL_TOKEN_KEYS
                and isinstance(v, list)
                and all(
                    isinstance(x, str) and _SIMPLE_IDENTIFIER_RE.fullmatch(x.strip())
                    for x in v
                )
            ):
                for idx_x, x_val in enumerate(v):
                    causal_id_txt = structural_token_text_for_causal_scan(x_val)
                    if causal_id_txt is not None:
                        yield f"{child_p}[{idx_x}]", causal_id_txt
                continue
            yield from _iter_nested_text_leaves(
                v,
                child_p,
                skip_evidence=skip_evidence,
                skip_structural_tokens=skip_structural_tokens,
            )
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            yield from _iter_nested_text_leaves(
                item,
                f"{prefix}[{idx}]",
                skip_evidence=skip_evidence,
                skip_structural_tokens=skip_structural_tokens,
            )


_EVIDENCE_LOCATOR_STRING_KEYS: frozenset[str] = frozenset(
    {
        "image",
        "img",
        "path",
        "file",
        "filepath",
        "uri",
        "url",
        "video",
        "video_path",
        "table",
        "lance_table",
        "camera",
        "cam",
        "camera_id",
        "sha256",
        "hash",
        "mime",
        "mime_type",
        "format",
        "codec",
        "source",
        "split",
        "modality",
    }
)


def _is_evidence_locator_leaf_path(path: str) -> bool:
    """Return True when `path` addresses a media/file locator field inside an `evidence[*]` entry (`image`, `video`, `table`, `camera`, `sha256`, ...), which should never be parsed as natural-language prose."""
    if not (".evidence[" in path or path.startswith("evidence[")):
        return False
    last_key = path.rsplit(".", 1)[-1].split("[", 1)[0]
    return last_key.lower() in _EVIDENCE_LOCATOR_STRING_KEYS


def iter_text_leaves_with_local_cutoff(
    node: Any,
    prefix: str,
    cur_cutoff: int,
    *,
    skip_top_evidence_prefix: str | None = None,
    skip_structural_tokens: bool = True,
    is_legacy_fineart_schema: bool = False,
) -> Iterator[tuple[str, str, int]]:
    """Yield `(path, string_value, effective_local_cutoff)` across arbitrarily nested dicts and lists (including dynamic entity keys), skipping media locator paths inside `evidence[*]` while inspecting any explanatory prose."""
    if isinstance(node, str):
        if _is_evidence_locator_leaf_path(prefix):
            return
        last_key = prefix.rsplit(".", 1)[-1].split("[", 1)[0]
        if (
            skip_structural_tokens
            and last_key in _STRUCTURAL_TOKEN_KEYS
            and _SIMPLE_IDENTIFIER_RE.fullmatch(node.strip())
        ):
            causal_id_txt = structural_token_text_for_causal_scan(node)
            if causal_id_txt is not None:
                yield prefix, causal_id_txt, cur_cutoff
            return
        yield prefix, node, cur_cutoff
    elif isinstance(node, dict):
        is_legacy_pending = (
            is_legacy_fineart_schema
            and prefix.startswith(
                (
                    "state_before.pending_actions[",
                    "pending_actions[",
                    "action.pending_actions[",
                )
            )
            and node.get("status_at_start") in ("awaiting_confirmation", "in_progress")
        )
        local_cut = resolve_dict_local_frame_cutoff(
            node,
            cur_cutoff,
            prefix=prefix,
            skip_legacy_pending_end=is_legacy_pending,
        )
        for k, v in node.items():
            k_str = str(k)
            if (
                skip_top_evidence_prefix is not None
                and prefix == skip_top_evidence_prefix
                and k_str == "evidence"
            ):
                continue
            child_p = f"{prefix}.{k_str}" if prefix else k_str
            if not _is_evidence_locator_leaf_path(child_p):
                key_scan = _dict_key_text_for_causal_scan(k_str, v)
                if key_scan is not None:
                    yield f"{child_p}.__key__", key_scan, local_cut
            if (
                skip_structural_tokens
                and k_str in _STRUCTURAL_TOKEN_KEYS
                and isinstance(v, list)
                and all(
                    isinstance(x, str) and _SIMPLE_IDENTIFIER_RE.fullmatch(x.strip())
                    for x in v
                )
            ):
                for idx_x, x_val in enumerate(v):
                    causal_id_txt = structural_token_text_for_causal_scan(x_val)
                    if causal_id_txt is not None:
                        yield f"{child_p}[{idx_x}]", causal_id_txt, local_cut
                continue
            yield from iter_text_leaves_with_local_cutoff(
                v,
                child_p,
                local_cut,
                skip_top_evidence_prefix=skip_top_evidence_prefix,
                skip_structural_tokens=skip_structural_tokens,
                is_legacy_fineart_schema=is_legacy_fineart_schema,
            )
    elif isinstance(node, (list, tuple)):
        for idx, item in enumerate(node):
            yield from iter_text_leaves_with_local_cutoff(
                item,
                f"{prefix}[{idx}]",
                cur_cutoff,
                skip_top_evidence_prefix=skip_top_evidence_prefix,
                skip_structural_tokens=skip_structural_tokens,
                is_legacy_fineart_schema=is_legacy_fineart_schema,
            )


def valid_evidence_item(
    item: Any, *, max_frame: int, exact_frame: int | None = None
) -> tuple[bool, str]:
    if not isinstance(item, dict):
        return False, "evidence entry must be an object"
    fr = item.get("frame")
    if isinstance(fr, bool) or not isinstance(fr, int) or fr < 0:
        return False, "evidence.frame must be a non-negative integer"
    if exact_frame is not None and fr != exact_frame:
        return False, f"evidence.frame={fr} must equal boundary frame={exact_frame}"
    if fr > max_frame:
        return False, f"evidence.frame={fr} exceeds causal cutoff={max_frame}"
    has_img = isinstance(item.get("image"), str) and bool(item["image"].strip())
    has_vid = (
        isinstance(item.get("video"), str)
        and bool(item["video"].strip())
        and isinstance(item.get("pts_s"), (int, float))
    )
    has_lance = (
        not isinstance(item.get("fragment_id"), bool)
        and isinstance(item.get("fragment_id"), int)
        and item["fragment_id"] >= 0
        and not isinstance(item.get("physical_row"), bool)
        and isinstance(item.get("physical_row"), int)
        and item["physical_row"] >= 0
    )
    if not (has_img or has_vid or has_lance):
        return (
            False,
            "evidence item lacks resolvable locator (image, video+pts_s, or lance fragment_id+physical_row)",
        )
    return True, "ok"


def validate_supplied_boundary_evidence(
    supplied: Any,
    *,
    expected_frame: int,
    decoded_views: Sequence[CameraFrame],
    decoded_locators: Sequence[dict[str, Any]] | None = None,
    allowed_roots: Sequence[Path] | None = None,
    default_base: Path | None = None,
) -> list[dict[str, Any]]:
    """Verify explicit `evidence_before` / `evidence_after` matches actual decoded locators or existing root-contained files."""
    if not isinstance(supplied, list) or not supplied:
        raise MissingVisualEvidenceError(
            f"Empty boundary evidence at frame={expected_frame}"
        )
    decoded_cams = {cf.camera for cf in decoded_views}
    gt_by_cam: dict[str, dict[str, Any]] = {}
    if decoded_locators is not None:
        for loc in decoded_locators:
            if isinstance(loc, dict) and loc.get("camera"):
                gt_by_cam[str(loc["camera"])] = loc

    validated: list[dict[str, Any]] = []
    for idx, ev in enumerate(supplied):
        ok, why = valid_evidence_item(
            ev, max_frame=expected_frame, exact_frame=expected_frame
        )
        if not ok:
            raise MissingVisualEvidenceError(
                f"Invalid boundary evidence[{idx}] at frame={expected_frame}: {why}"
            )
        cam_name = str(ev.get("camera") or "").strip()
        gt_loc: dict[str, Any] | None = None
        if gt_by_cam:
            if cam_name:
                gt_loc = gt_by_cam.get(cam_name)
                if gt_loc is None:
                    raise MissingVisualEvidenceError(
                        f"Boundary evidence camera {cam_name!r} missing from decoded locators at frame={expected_frame}"
                    )
            else:
                # Missing/empty `camera`: ONLY admit if the supplied locator uniquely matches exactly ONE decoded locator at `expected_frame`!
                matching_locs: list[dict[str, Any]] = []
                for cand_loc in gt_by_cam.values():
                    if (
                        isinstance(ev.get("image"), str)
                        and ev["image"].strip()
                        and isinstance(cand_loc.get("image"), str)
                    ):
                        if allowed_roots:
                            try:
                                ev_p = resolve_within_roots(
                                    ev["image"],
                                    allowed_roots,
                                    default_base=default_base,
                                )
                                cd_p = resolve_within_roots(
                                    cand_loc["image"],
                                    allowed_roots,
                                    default_base=default_base,
                                )
                            except ValueError as exc:
                                raise MissingVisualEvidenceError(str(exc)) from exc
                            if ev_p == cd_p:
                                matching_locs.append(cand_loc)
                        elif ev["image"] == cand_loc["image"]:
                            matching_locs.append(cand_loc)
                    elif (
                        "video" in ev
                        and "pts_s" in ev
                        and "video" in cand_loc
                        and "pts_s" in cand_loc
                    ):
                        if (
                            Path(str(ev["video"])).as_posix()
                            == Path(str(cand_loc["video"])).as_posix()
                            and abs(float(ev["pts_s"]) - float(cand_loc["pts_s"]))
                            <= 1e-3
                        ):
                            matching_locs.append(cand_loc)
                    elif (
                        "fragment_id" in ev
                        and "physical_row" in ev
                        and "fragment_id" in cand_loc
                        and "physical_row" in cand_loc
                        and int(ev["fragment_id"]) == int(cand_loc["fragment_id"])
                        and int(ev["physical_row"]) == int(cand_loc["physical_row"])
                    ):
                        matching_locs.append(cand_loc)
                if len(matching_locs) != 1:
                    raise MissingVisualEvidenceError(
                        f"Boundary evidence[{idx}] at frame={expected_frame} lacks explicit camera and matches {len(matching_locs)} decoded locators"
                    )
                gt_loc = matching_locs[0]
                cam_name = str(gt_loc["camera"])
        elif decoded_cams and not cam_name:
            raise MissingVisualEvidenceError(
                f"Boundary evidence[{idx}] at frame={expected_frame} is missing required camera identifier"
            )

        has_real_file = False
        if isinstance(ev.get("image"), str) and ev["image"].strip():
            if allowed_roots:
                try:
                    img_p = resolve_within_roots(
                        ev["image"], allowed_roots, default_base=default_base
                    )
                except ValueError as exc:
                    raise MissingVisualEvidenceError(str(exc)) from exc
                if not img_p.is_file():
                    raise MissingVisualEvidenceError(
                        f"Boundary evidence image does not exist: {ev['image']!r}"
                    )
                if gt_loc is not None and isinstance(gt_loc.get("image"), str):
                    gt_p = resolve_within_roots(
                        gt_loc["image"], allowed_roots, default_base=default_base
                    )
                    if img_p != gt_p:
                        raise MissingVisualEvidenceError(
                            f"Boundary evidence image {ev['image']!r} != decoded image {gt_loc['image']!r} at frame={expected_frame}"
                        )
                has_real_file = True
            elif gt_loc is not None and gt_loc.get("image") != ev["image"]:
                raise MissingVisualEvidenceError(
                    f"Boundary evidence image {ev['image']!r} != decoded image {gt_loc.get('image')!r}"
                )

        if "video" in ev or "pts_s" in ev:
            if gt_loc is not None:
                if "video" not in gt_loc or "pts_s" not in gt_loc:
                    raise MissingVisualEvidenceError(
                        f"Supplied video locator for {cam_name!r} does not match non-video decoded evidence at frame={expected_frame}"
                    )
                if (
                    Path(str(ev.get("video") or "")).as_posix()
                    != Path(str(gt_loc["video"])).as_posix()
                ):
                    raise MissingVisualEvidenceError(
                        f"Supplied video {ev.get('video')!r} != decoded video {gt_loc['video']!r} at frame={expected_frame}"
                    )
                if abs(float(ev["pts_s"]) - float(gt_loc["pts_s"])) > 1e-3:
                    raise MissingVisualEvidenceError(
                        f"Supplied pts_s={float(ev['pts_s']):.6f} != decoded pts_s={float(gt_loc['pts_s']):.6f} at frame={expected_frame}"
                    )
            elif allowed_roots and isinstance(ev.get("video"), str):
                try:
                    vid_p = resolve_within_roots(
                        ev["video"], allowed_roots, default_base=default_base
                    )
                except ValueError as exc:
                    raise MissingVisualEvidenceError(str(exc)) from exc
                if not vid_p.is_file():
                    raise MissingVisualEvidenceError(
                        f"Boundary evidence video does not exist: {ev['video']!r}"
                    )

        if ("fragment_id" in ev or "physical_row" in ev) and gt_loc is not None:
            ev_fid = strict_nonneg_int(
                ev.get("fragment_id"), f"boundary evidence[{idx}].fragment_id"
            )
            ev_row = strict_nonneg_int(
                ev.get("physical_row"), f"boundary evidence[{idx}].physical_row"
            )
            if ev_fid != int(gt_loc.get("fragment_id", -2)) or ev_row != int(
                gt_loc.get("physical_row", -2)
            ):
                raise MissingVisualEvidenceError(
                    f"Supplied Lance locator ({ev_fid}, {ev_row}) != decoded ({gt_loc.get('fragment_id')}, {gt_loc.get('physical_row')}) at frame={expected_frame}"
                )

        if not has_real_file and not decoded_views:
            raise MissingVisualEvidenceError(
                f"Boundary evidence[{idx}] at frame={expected_frame} has no decoded visual frames"
            )
        if (
            not has_real_file
            and decoded_cams
            and cam_name
            and cam_name not in decoded_cams
        ):
            raise MissingVisualEvidenceError(
                f"Boundary evidence camera {cam_name!r} missing from decoded views at frame={expected_frame}"
            )
        validated.append(dict(gt_loc) if gt_loc is not None else dict(ev))
    return validated


def _node_has_invalid_structural_frames(node: Any, *, cutoff: int) -> bool:
    """Return True if any nested structural frame key (`frame`, `frames`, `*_frame`, `*_frames`, etc.) is malformed or exceeds `cutoff` (respecting unified subtree-local ceilings)."""
    if isinstance(node, dict):
        for k_raw, tv in node.items():
            k_rs = str(k_raw)
            if is_spatial_coord_frame_id_field(k_rs, tv):
                continue
            if _LOCAL_CEILING_FRAME_KEY_RE.fullmatch(k_rs) and (
                isinstance(tv, bool)
                or not isinstance(tv, int)
                or tv < 0
                or int(tv) > cutoff
            ):
                return True
        local_cut = resolve_dict_local_frame_cutoff(node, cutoff)
        for k, v in node.items():
            k_s = str(k)
            if SINGLE_FRAME_KEY_RE.fullmatch(k_s):
                if is_spatial_coord_frame_id_field(k_s, v):
                    continue
                if (
                    isinstance(v, bool)
                    or not isinstance(v, int)
                    or v < 0
                    or int(v) > local_cut
                ):
                    return True
            elif MULTI_FRAME_KEY_RE.fullmatch(k_s):
                if not isinstance(v, (list, tuple)) or any(
                    isinstance(x, bool)
                    or not isinstance(x, int)
                    or x < 0
                    or int(x) > local_cut
                    for x in v
                ):
                    return True
            elif isinstance(
                v, (dict, list, tuple)
            ) and _node_has_invalid_structural_frames(v, cutoff=local_cut):
                return True
    elif isinstance(node, (list, tuple)):
        return any(
            _node_has_invalid_structural_frames(item, cutoff=cutoff) for item in node
        )
    return False


def is_causally_safe_prior_memory_entry(
    entry: Any, *, start_frame: int, strict_text: bool = True
) -> bool:
    """Verify a `prior_memory` entry is confirmed `<= start_frame` and (when `strict_text=True`) none of its strings leak future frames or spoilers."""
    if not isinstance(entry, dict):
        return False
    if contains_nonfinite_number(entry) or contains_unpaired_surrogate(entry):
        return False
    mc = entry.get("confirmed_frame")
    if isinstance(mc, bool) or not isinstance(mc, int) or mc < 0 or mc > start_frame:
        return False
    if entry.get("memory_status") != "confirmed":
        return False
    entry_cutoff = min(mc, start_frame)
    if _node_has_invalid_structural_frames(entry, cutoff=entry_cutoff):
        return False
    if not strict_text:
        txt_val = entry.get("text")
        return isinstance(txt_val, str) and bool(txt_val.strip())
    for _p, txt, leaf_cut in iter_text_leaves_with_local_cutoff(
        entry,
        "prior_memory",
        entry_cutoff,
        skip_top_evidence_prefix=None,
        skip_structural_tokens=False,
    ):
        if not txt.strip():
            continue
        try:
            txt.encode("utf-8")
            public(txt)
        except (UnicodeEncodeError, ValueError):
            return False
        cited_list, has_incomplete_frames, frame_container_spans = (
            analyze_frame_citations_with_spans(txt)
        )
        if has_incomplete_frames or any(cited > leaf_cut for cited in cited_list):
            return False
        if has_non_frame_raw_coord_array(txt, frame_container_spans):
            return False
        scan_prose = prose_with_deunderscored_tokens(txt)
        if STATE_BEFORE_SPOILER_RE.search(scan_prose) or CAMERA_NARRATION_RE.search(
            scan_prose
        ):
            return False
    return True


def _collect_handoff_timestamps(node: Any) -> tuple[bool, list[int]]:
    """Collect every `frame`, `frames`, `*_frame`, `*_frames`, and `frame_*` integer inside `window_handoff`; return `(all_valid, values)`."""
    vals: list[int] = []
    if isinstance(node, dict):
        for k, v in node.items():
            k_s = str(k)
            if SINGLE_FRAME_KEY_RE.fullmatch(k_s):
                if is_spatial_coord_frame_id_field(k_s, v):
                    continue
                if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                    return False, []
                vals.append(int(v))
            elif MULTI_FRAME_KEY_RE.fullmatch(k_s):
                if not isinstance(v, (list, tuple)) or any(
                    isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in v
                ):
                    return False, []
                vals.extend(int(x) for x in v)
            elif isinstance(v, (dict, list, tuple)):
                ok_sub, sub_vals = _collect_handoff_timestamps(v)
                if not ok_sub:
                    return False, []
                vals.extend(sub_vals)
    elif isinstance(node, (list, tuple)):
        for item in node:
            ok_sub, sub_vals = _collect_handoff_timestamps(item)
            if not ok_sub:
                return False, []
            vals.extend(sub_vals)
    return True, vals


def _validate_handoff_subtree_causality(
    node: Any,
    *,
    inherited_cutoff: int,
    path_prefix: str = "window_handoff",
) -> bool:
    """Recursively enforce unified subtree-local temporal ceilings (`_LOCAL_CEILING_FRAME_KEY_RE`), entity-key scanning, media-locator role exclusion, public tags, and anti-spoilers."""
    if isinstance(node, dict):
        ok_sub_ts, sub_ts = _collect_handoff_timestamps(node)
        if not ok_sub_ts:
            return False
        for ceil_k, cv in node.items():
            ck_s = str(ceil_k)
            if is_spatial_coord_frame_id_field(ck_s, cv):
                continue
            if _LOCAL_CEILING_FRAME_KEY_RE.fullmatch(ck_s):
                if isinstance(cv, bool) or not isinstance(cv, int) or cv < 0:
                    return False
                if int(cv) > inherited_cutoff:
                    return False
                if sub_ts and max(sub_ts) > int(cv):
                    return False
        local_cut = resolve_dict_local_frame_cutoff(
            node, inherited_cutoff, prefix=path_prefix
        )
        for k, v in node.items():
            k_str = str(k)
            child_p = f"{path_prefix}.{k_str}" if path_prefix else k_str
            if not _is_evidence_locator_leaf_path(child_p):
                key_scan = _dict_key_text_for_causal_scan(k_str, v)
                if key_scan is not None and not _validate_handoff_subtree_causality(
                    key_scan,
                    inherited_cutoff=local_cut,
                    path_prefix=f"{child_p}.__key__",
                ):
                    return False
            if not _validate_handoff_subtree_causality(
                v,
                inherited_cutoff=local_cut,
                path_prefix=child_p,
            ):
                return False
        return True
    if isinstance(node, (list, tuple)):
        return all(
            _validate_handoff_subtree_causality(
                item,
                inherited_cutoff=inherited_cutoff,
                path_prefix=f"{path_prefix}[{idx}]",
            )
            for idx, item in enumerate(node)
        )
    if isinstance(node, str):
        if not node.strip():
            return True
        try:
            node.encode("utf-8")
            public(node)
        except (UnicodeEncodeError, ValueError):
            return False
        if _is_evidence_locator_leaf_path(path_prefix):
            return True
        cited_list, has_incomplete_frames, frame_container_spans = (
            analyze_frame_citations_with_spans(node)
        )
        if has_incomplete_frames or any(
            cited > inherited_cutoff for cited in cited_list
        ):
            return False
        if has_non_frame_raw_coord_array(node, frame_container_spans):
            return False
        scan_prose = prose_with_deunderscored_tokens(node)
        return not (
            STATE_BEFORE_SPOILER_RE.search(scan_prose)
            or ACTION_OUTCOME_SPOILER_RE.search(scan_prose)
            or CAMERA_NARRATION_RE.search(scan_prose)
        )
    return True


def sanitize_causal_window_handoff(
    window_handoff: Any, *, cutoff_frame: int, strict_text: bool = True
) -> dict[str, Any] | None:
    """Validate all explicit `window_handoff` timestamps (and prose causality when `strict_text=True`) before building prompts."""
    if not isinstance(window_handoff, dict) or not window_handoff:
        return None
    if contains_nonfinite_number(window_handoff) or contains_unpaired_surrogate(
        window_handoff
    ):
        return None
    top_ts_keys = [k for k in window_handoff if SINGLE_FRAME_KEY_RE.fullmatch(str(k))]
    if not top_ts_keys:
        return None
    ok_ts, all_ts = _collect_handoff_timestamps(window_handoff)
    if not ok_ts or not all_ts:
        return None
    # Reject both forward (`visible_until_frame=260 > handoff_frame=176`) AND reverse (`visible_until_frame=5 < handoff_frame=10`) conflicts!
    commit_vals = [
        int(window_handoff[k])
        for k in ("handoff_frame", "confirmed_frame")
        if k in window_handoff
        and not isinstance(window_handoff[k], bool)
        and isinstance(window_handoff[k], int)
    ]
    if commit_vals and max(all_ts) > max(commit_vals):
        return None
    if "visible_until_frame" in window_handoff:
        vis_h = int(window_handoff["visible_until_frame"])
        if max(all_ts) > vis_h:
            return None
    effective_hf = max(all_ts)
    if effective_hf > cutoff_frame:
        return None
    handoff_clean = copy.deepcopy(
        {
            k: window_handoff[k]
            for k in ("object_inventory", "boundary_state", "window_summary")
            if k in window_handoff
        }
    )
    if not handoff_clean:
        return None
    root_cutoff = min(
        cutoff_frame,
        effective_hf,
        *(commit_vals or ()),
        *(
            [int(window_handoff["visible_until_frame"])]
            if "visible_until_frame" in window_handoff
            else ()
        ),
    )
    if not strict_text:
        if _node_has_invalid_structural_frames(window_handoff, cutoff=root_cutoff):
            return None
        return handoff_clean
    if not _validate_handoff_subtree_causality(
        window_handoff, inherited_cutoff=root_cutoff
    ):
        return None
    return handoff_clean
