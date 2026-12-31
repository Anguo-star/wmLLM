"""Motion configuration, source identifiers and prompt hygiene."""

from __future__ import annotations

import contextlib
import functools
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any
from urllib.parse import unquote

from wmllm.dataset.cot.core.codec import canonical_json, sha256_hex
from wmllm.dataset.cot.core.contracts import (
    FINEART_APERTURE_LIMITS_MM,
    EpisodeProfile,
    require,
    thaw,
)
from wmllm.paths import ROOT

DEFAULT_CONFIG = ROOT / "configs/data/cot/motion.yaml"


_PRIVATE_LABELS = {
    "vifailback_flags",
    "object_box",
    "affordance_box",
    "placement_proposal",
    "contact_frame",
    "future_boxes",
    "time_clip",
}


def strip_annotations(value):
    """Drop upstream labels even inside structured control and language columns."""
    if isinstance(value, Mapping):
        return {
            k: strip_annotations(v)
            for k, v in value.items()
            if str(k).rsplit(".", 1)[-1].lower() not in _PRIVATE_LABELS
        }
    if isinstance(value, (tuple, list)):
        return [
            strip_annotations(v)
            for v in value
            if not (
                isinstance(v, Mapping)
                and str(v.get("kind")).rsplit(".", 1)[-1].lower() in _PRIVATE_LABELS
            )
        ]
    return value


def guard_droid_prompt(source: str, *values: Any) -> None:
    """Never send subset identifiers or outcome-bearing paths as observation text."""
    for value in values:
        text = unquote(str(value)).replace(chr(92), "/")
        if any(key in text.lower() for key in _PRIVATE_LABELS):
            raise ValueError("Upstream annotation in prompt")
        if re.search(
            r"droid[\s_:/-]*(?:success|failure)|"
            r"[/_.:-][\w.-]*(?:success|failure)|(?:success|failure)[\w.-]*[/_:-]",
            text,
            re.IGNORECASE,
        ):
            name = "DROID" if source.lower().startswith("droid") else "Dataset"
            raise ValueError(f"{name} outcome path label leaked into prompt")


def load_config_mapping(path: str | Path) -> dict[str, Any]:
    """Load a YAML or JSON configuration mapping without requiring PyYAML in minimal media/geometry envs."""
    text = Path(path).read_text(encoding="utf-8")
    with contextlib.suppress(json.JSONDecodeError):
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    import yaml

    parsed = yaml.safe_load(text)
    if not isinstance(parsed, dict):
        raise TypeError(f"Expected mapping in config {path}")
    return parsed


@functools.lru_cache(maxsize=1)
def source_profiles() -> dict[str, Any]:
    """Share the default camera and dataset configuration across media readers."""
    return load_config_mapping(DEFAULT_CONFIG)["sources"]


_PLACEHOLDER_TASK_TOKENS: frozenset[str] = frozenset(
    {
        "",
        "__unknown__",
        "unknown",
        "none",
        "null",
        "n/a",
        "-",
        "no action",
        "not action",
        "no_action",
    }
)


def validate_worker_count(
    workers: int,
    *,
    min_workers: int = 100,
    max_workers: int = 160,
    allow_small_for_tests: bool = False,
) -> int:
    if isinstance(workers, bool) or not isinstance(workers, int):
        raise TypeError("workers must be an integer")
    lower = 1 if allow_small_for_tests else min_workers
    if not (lower <= workers <= max_workers):
        raise ValueError(
            f"workers={workers} outside allowed production range [{lower}, {max_workers}]"
        )
    return workers


def normalize_task_text(raw_task: Any) -> str | None:
    """Return a clean non-placeholder task string, or None if empty/placeholder (`' |  | '`, `'No action | ...'`, `'__UNKNOWN__'`)."""
    if isinstance(raw_task, (list, tuple)):
        parts: list[str] = []
        for item in raw_task:
            norm = normalize_task_text(item)
            if norm and norm not in parts:
                parts.append(norm)
        return " | ".join(parts) if parts else None
    if not isinstance(raw_task, str):
        return None
    cleaned = raw_task.strip()
    if not cleaned:
        return None
    clauses = [c.strip() for c in cleaned.split("|")]
    valid_clauses = [c for c in clauses if c.lower() not in _PLACEHOLDER_TASK_TOKENS]
    if not valid_clauses:
        return None
    # Collapse duplicate repeated clauses like `Pour cup | Pour cup | Pour cup`
    deduped: list[str] = []
    for c in valid_clauses:
        if c not in deduped:
            deduped.append(c)
    return " | ".join(deduped)


def public_group_id(
    source_id: str,
    subset_or_table: str | None,
    episode_id: int,
    first_state: list[float],
) -> str:
    """Stable parent group alias that NEVER leaks DROID outcome directory names (`success` / `failure`)."""
    if source_id in ("droid_success", "droid_failure"):
        digest = sha256_hex(
            canonical_json([episode_id, [round(float(x), 5) for x in first_state]])
        )[:20]
        return f"droid:{digest}"
    if source_id == "hy_umi" and subset_or_table:
        return f"hy_umi:{subset_or_table}:{episode_id}"
    return f"{source_id}:{episode_id}"


EPISODE_CONFIG = DEFAULT_CONFIG.with_name("episode.yaml")


def episode_profile(
    source: str,
    *,
    motion_path=DEFAULT_CONFIG,
    episode_path=EPISODE_CONFIG,
    source_cfg=None,
    overrides=None,
) -> EpisodeProfile:
    """Pin resolved units and thresholds once. No dataset reads or environment defaults."""
    motion = load_config_mapping(motion_path)
    real = load_config_mapping(ROOT / motion["profiles_path"])
    cfg = load_config_mapping(episode_path)
    embodiment = thaw(
        source_cfg if source_cfg is not None else motion["sources"][source]
    )
    arms = embodiment["arms"]
    cameras = embodiment["fixed_cameras"] + embodiment["wrist_cameras"]
    require(
        arms and len(set(arms)) == len(arms) and "mobile_base" not in arms,
        "Invalid arms",
    )
    require(
        1 <= len(embodiment["fixed_cameras"]) <= 4
        and len(embodiment["wrist_cameras"]) <= 2
        and len(set(cameras)) == len(cameras),
        "Invalid camera topology",
    )
    layout = real["sources"].get(embodiment.get("profile_source"), {})
    robot = real["robots"].get(embodiment["robot"], {})
    require(
        not layout
        or (layout["order"] == arms and layout["robot"] == embodiment["robot"]),
        "Inconsistent calibration",
    )
    cfg.update(
        embodiment=embodiment,
        layout=layout,
        robot=robot,
        timing=motion["timing"],
        position_field=embodiment.get(
            "position_field",
            "joints_rad"
            if embodiment["robot"] == "aloha_joint_only"
            else "position_mm",
        ),
    )
    if embodiment["calibrated_aperture"]:
        cfg["aperture_limits_mm"] = list(FINEART_APERTURE_LIMITS_MM)
    cfg["vision"]["reference_cameras"] = (
        []
        if embodiment["has_mobile_base"]
        else embodiment["fixed_cameras"][:1]
        if source == "fineart"
        else embodiment["fixed_cameras"]
    )
    cfg["planning"] = {**motion["planning"], **cfg["planning"]}
    cfg["interaction"]["bimanual"] = embodiment.get("bimanual", len(arms) == 2)
    # Uncalibrated channels stay in native units throughout. Scale the jaw
    # thresholds by the source event amplitude, never relabel them as mm.
    if not embodiment["calibrated_aperture"]:
        thresholds = embodiment["thresholds"]
        step, still = (
            thresholds["gripper_event_delta"],
            thresholds["stationary_grip_excursion"],
        )
        pos = 1000 * thresholds["stationary_arm_excursion"]
        cfg["motion"].update(
            stationary_mm=pos,
            turn_mm=1.5 * pos,
            error_mm=2 * pos,
            stationary_grip=still,
            turn_grip=still,
            error_grip=step / 2,
            trend_grip=still,
            simultaneous_grip=still,
            actor_grip=still,
            idle_grip=still,
        )
        cfg["interaction"].update(
            jaw_event=step,
            closing_low=step,
            jaw_recent=still,
            proximity_grip=step / 2,
            opposed_grip=step,
            priority_open=0.75 * step,
        )

    def merge(dest, delta):
        for key, value in delta.items():
            require(key in dest, f"Unknown episode setting {key}")
            if isinstance(dest[key], dict):
                merge(dest[key], value)
            else:
                dest[key] = value

    overrides = overrides or {}
    require(
        not set(overrides).intersection(
            {
                "robot",
                "layout",
                "embodiment",
                "position_field",
                "aperture_limits_mm",
                "version",
            }
        ),
        "Use source_cfg or a calibration profile to change embodiment",
    )
    # Preserve legacy profile fingerprints when the optional tolerances are absent.
    for section, keys in (
        (
            "motion",
            ("vertical_mm", "reverse_mm", "check_turn_mm", "check_turn_grip_mm"),
        ),
        ("interaction", ("identity_window_s", "identity_lookback_s")),
    ):
        for key in keys:
            if key in overrides.get(section, {}):
                cfg[section].setdefault(key, overrides[section][key])
    merge(cfg, overrides)
    require(
        cfg["version"] == "1.3"
        and type(cfg["blind_review"]["seed"]) is int
        and all(
            type(v) is bool
            for v in (
                cfg["tiered_repair"],
                cfg["compact_self_check"],
                cfg["full_unit_review"],
                cfg["blind_review"]["include_all_changes"],
            )
        ),
        "Invalid review policy",
    )
    require(
        cfg["position_field"] in ("joints_rad", "position_mm")
        and tuple(cfg.get("aperture_limits_mm", FINEART_APERTURE_LIMITS_MM))
        == FINEART_APERTURE_LIMITS_MM,
        "Invalid position or aperture calibration",
    )
    planning = cfg["planning"]
    cap = planning["max_overview_frames"]
    require(
        type(cap) is int
        and (cap == 0 or cap >= 2)
        and planning["max_single_plan_duration_s"] > 0
        and planning["overview_interval_s"] > 0,
        "Invalid planning policy",
    )
    vis = cfg["vision"]
    require(
        set(vis["reference_cameras"]) <= set(embodiment["fixed_cameras"])
        and not (embodiment["has_mobile_base"] and vis["reference_cameras"]),
        "Invalid static reference",
    )
    for box in (vis["workspace"], vis["wrist_box"]):
        x, y, u, v = box
        require(0 <= x < u <= 640 and 0 <= y < v <= 360, "Invalid crop box")
    for offsets, width, limit in zip(
        (vis["detail_x"], vis["detail_y"]), vis["fixed_size"], (640, 360), strict=True
    ):
        require(
            offsets
            and width > 0
            and min(offsets) >= 0
            and max(offsets) + width <= limit,
            "Invalid crop grid",
        )
    ncc = vis["ncc"]
    require(
        3 <= ncc["radius"] <= 64
        and 0 < ncc["peak"] <= 1
        and 0 < ncc["margin"] <= 1
        and min(ncc.values()) > 0
        and vis["mask_kernel"] % 2 == 1
        and vis["mask_kernel"] > 0,
        "Invalid visual thresholds",
    )
    policy = cfg["evidence_sampling"]
    require(
        policy["profile"] in ("full", "balanced")
        and type(policy["protect_bimanual"]) is bool,
        "Invalid evidence profile",
    )
    require(
        type(cfg["actions_per_unit"]) is int and 1 <= cfg["actions_per_unit"] <= 4,
        "Invalid unit size",
    )
    for rate in (
        cfg["physical_review"]["non_high_sample_rate"],
        cfg["blind_review"]["sample_rate"],
    ):
        require(type(rate) in (int, float) and 0 <= rate <= 1, "Invalid sample rate")
    for risk in ("low", "medium", "high"):
        seconds = policy["history_s"][risk]
        offsets = policy["draft_offsets_frames"][risk]
        require(
            seconds
            and all(type(v) in (float, int) and v > 0 for v in seconds)
            and list(seconds) == sorted(set(seconds)),
            "Invalid history",
        )
        require(
            all(type(v) is int and v > 0 for v in offsets)
            and list(offsets) == sorted(set(offsets)),
            "Invalid offsets",
        )
    if policy["profile"] == "full":
        policy["history_s"] = {
            risk: policy["history_s"]["high"] for risk in policy["history_s"]
        }
    a = policy["action"]
    require(
        all(
            type(a[k]) is int
            for k in ("min_middle", "max_middle", "stride_frames", "offset_frames")
        )
        and 0 <= a["min_middle"] <= a["max_middle"]
        and 0 <= a["offset_frames"] < a["stride_frames"]
        and a["grip_weight"] > 0,
        "Invalid action sampling",
    )
    require(
        all(
            type(v) in (float, int) and v > 0
            for group in ("motion", "interaction")
            for k, v in cfg[group].items()
            if k != "bimanual"
        )
        and type(cfg["interaction"]["bimanual"]) is bool
        and all(
            type(v) in (float, int) and v > 0 for v in policy["interaction"].values()
        ),
        "Invalid tolerances",
    )
    require(cfg["terminal_state"] == "awaiting_verdict", "Invalid terminal state")
    return EpisodeProfile(source, cfg)
