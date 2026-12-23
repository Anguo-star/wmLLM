"""Unified audit records and conservative entity coverage, independent of storage."""

from __future__ import annotations

import hashlib
import json
import math
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA = ROOT / "configs/protocols/data/wm_sample_v1/schema.json"
GATES = ("identity_mapping", "context_coverage", "nominal_replay", "clock_sync", "physical_model")


class DataError(ValueError):
    """Permanent data failure: quarantine without consuming retry attempts."""


def _pairs(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise DataError(f"duplicate_json_key:{key}")
        result[key] = value
    return result


def loads(text):
    def invalid(value):
        raise DataError(f"nonfinite_json:{value}")

    def finite_float(value):
        result = float(value)
        if not math.isfinite(result):
            raise DataError("nonfinite_json:" + value)
        return result
    return json.loads(text, object_pairs_hook=_pairs, parse_constant=invalid, parse_float=finite_float)


def encode(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(encode(value).encode()).hexdigest()


def file_digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def read_rows(path):
    with Path(path).open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if line.strip():
                try:
                    value = loads(line)
                    if not isinstance(value, dict):
                        raise DataError("expected_object")
                    yield value
                except (ValueError, TypeError) as exc:
                    raise DataError(f"{path}:{line_no}:{exc}") from exc


def inside(root, relative):
    if not isinstance(relative, str) or not relative or "\\" in relative:
        raise DataError("invalid_asset_path")
    rel = Path(relative)
    if rel.is_absolute() or ".." in rel.parts:
        raise DataError("asset_path_escape")
    root = Path(root).resolve()
    target = root / rel
    if not target.resolve().is_relative_to(root) or not target.is_file():
        raise DataError(f"missing_or_escaped_asset:{relative}")
    return target


@lru_cache(maxsize=1)
def validator():
    from jsonschema import Draft202012Validator

    schema = loads(SCHEMA.read_text())
    Draft202012Validator.check_schema(schema)
    return Draft202012Validator(schema)


def coverage(entities, required, *, scope="window", gates=None, episode_complete=False):
    ids = [e["entity_id"] for e in entities]
    if len(ids) != len(set(ids)) or len(required) != len(set(required)):
        raise DataError("duplicate_entity")
    by_id = {e["entity_id"]: e for e in entities}
    missing, unknown = [], []
    for key in required:
        item = by_id.get(key)
        if item is None or item["mapping_status"] == "missing":
            missing.append(key)
        elif item["mapping_status"] != "verified" or not item["sim_entity_ids"]:
            unknown.append(key)
        elif any(item[k] != "pass" for k in ("geometry", "pose")):
            unknown.append(key)
    checks = dict.fromkeys(GATES, "unknown")
    checks.update(gates or {})
    if checks.keys() != set(GATES) or set(checks.values()) - {"pass", "fail", "unknown", "not_applicable"}:
        raise DataError("invalid_coverage_gates")
    if missing or unknown:
        checks["identity_mapping"] = "fail" if missing else "unknown"
    allowed = bool(required) and not missing and not unknown and all(v == "pass" for v in checks.values())
    reasons = []
    if not required:
        reasons.append("UNKNOWN_REQUIRED_ENTITIES")
    if missing:
        reasons.append("MISSING_REQUIRED_ENTITY")
    if unknown:
        reasons.append("UNVERIFIED_ENTITY_MAPPING")
    reasons.extend(k.upper() + "_" + v.upper() for k, v in checks.items() if v != "pass")
    data = {
        "scope": scope,
        "real_interacted_entity_ids": [e["entity_id"] for e in entities if e["role"] == "manipulated"],
        "sim_modeled_interacted_entity_ids": [e["entity_id"] for e in entities if e["role"] == "manipulated" and e["mapping_status"] == "verified"],
        "required_entity_ids": required,
        "required_missing_entity_ids": missing,
        "required_unknown_entity_ids": unknown,
        "gates": checks,
        "whole_episode_equivalence": "verified" if episode_complete and allowed else "not_claimed",
    }
    return data, {"counterfactual": "allowed" if allowed else "blocked", "claim": "sim_internal" if allowed else "none", "allowed_supervision": [], "reason_codes": reasons}


def record(key, *, source, kind, domain, task, robot, before, after, action=None,
           entities=None, required=None, gates=None, simulation=None, cot_style="none"):
    cov, eligible = coverage(entities or [], required or [], gates=gates)
    eligible["allowed_supervision"] = [kind]
    return {
        "schema_version": "wm_sample_v1", "record_id": key, "sample_type": kind, "cot_style": cot_style,
        "source": source,
        "hierarchy": {"episode_id": source["source_unit_id"], "object_task_id": None, "stage_id": None, "decision_id": key},
        "split": {"name": "unassigned", "group_id": source["dataset_id"] + ":" + source["source_unit_id"], "aliases": []},
        "robot": robot, "task": {"episode_goal": task, "object_goal": None, "stage_goal": None},
        "observations": {"domain": domain, "timebase_ref": "episode_seconds", "before": before, "after": after,
                         "proprio_schema_ref": "ArmState" if robot else None, "proprio": None, "raw_payload_ref": None},
        "action": action, "entities": entities or [], "coverage": cov,
        "simulation": simulation or {"scene_ref": None, "scene_revision": None, "engine_ref": None,
                                     "physics_profile": None, "snapshot_available": False, "real_alignment": "unknown"},
        "eligibility": eligible, "fork": None,
        "labels": {"origin": "real_observation" if domain == "real" else "sim_execution", "label_domain": domain,
                   "world_state_ref": None, "physical_facts_ref": None, "result_ref": None,
                   "failure_record_ref": None, "recovery_result_ref": None, "loss_mask_ref": None, "approved_target_ref": None},
        "review": {"status": "pending", "author_id": "wmllm:production", "reviewer_id": None, "evidence_refs": []},
        "training_export_allowed": False, "extensions": {},
    }


def validate(row, *, assets=None):
    errors = sorted(validator().iter_errors(row), key=lambda e: str(e.path))
    if errors:
        raise DataError("schema:" + str(list(errors[0].path)) + ":" + errors[0].message)
    # Recompute sets; do not accept a caller's empty missing list as evidence.
    calculated, eligibility = coverage(row["entities"], row["coverage"]["required_entity_ids"],
                                      scope=row["coverage"]["scope"], gates=row["coverage"]["gates"])
    for field in ("required_missing_entity_ids", "required_unknown_entity_ids"):
        if set(calculated[field]) != set(row["coverage"][field]):
            raise DataError("false_entity_coverage:" + field)
    if row["eligibility"]["counterfactual"] == "allowed" and eligibility["counterfactual"] != "allowed":
        raise DataError("false_counterfactual_eligibility")
    if row["eligibility"]["claim"] == "real_aligned":
        raise DataError("real_alignment_requires_independent_verifier_not_yet_supported")
    if row["coverage"]["whole_episode_equivalence"] == "verified":
        if row["coverage"]["scope"] != "episode" or not set(row["coverage"]["real_interacted_entity_ids"]) <= set(row["coverage"]["required_entity_ids"]):
            raise DataError("partial_task_claimed_as_whole_episode")
    if row["training_export_allowed"] and row["review"]["author_id"] == row["review"]["reviewer_id"]:
        raise DataError("self_review")
    if assets is not None and row.get("fork"):
        from wmllm.dataset.cot.forks import read_fork_segments

        link = row["fork"]
        segments = read_fork_segments(inside(assets, link["segments_ref"]))
        matching = [s for s in segments if (s.fork_group_id, s.comparison_id, s.branch_id) ==
                    (link["fork_group_id"], link["comparison_id"], link["branch_id"])]
        if len(matching) != 1:
            raise DataError("missing_or_ambiguous_fork_reference")
    if assets is not None:
        for key, value in row["labels"].items():
            if key.endswith("_ref") and value:
                inside(assets, value)
    for phase in ("before", "after"):
        views = set()
        for frame in row["observations"][phase]:
            if frame["domain"] != row["observations"]["domain"] or frame["view_id"] in views:
                raise DataError("mixed_or_duplicate_views")
            views.add(frame["view_id"])
            for key in ("time_s", "video_pts_s"):
                if frame[key] is not None and not math.isfinite(frame[key]):
                    raise DataError("nonfinite_time")
            if assets is not None:
                inside(assets, frame["asset_ref"])
    before, after = row["observations"]["before"], row["observations"]["after"]
    if before and after:
        if {f["view_id"] for f in before} != {f["view_id"] for f in after}:
            raise DataError("mismatched_camera_sets")
        a = [f["time_s"] for f in before if f["time_s"] is not None]
        b = [f["time_s"] for f in after if f["time_s"] is not None]
        if a and b and max(a) > min(b):
            raise DataError("backward_observation_time")
    return row
