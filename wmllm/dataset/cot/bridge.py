"""Non-destructive bridge and deterministic causal audit for published Action CoT releases.

Restores resolvable `state_before.evidence` and `result.evidence` video/PTS (and optional content-addressed
JPEG) locators into a brand-new `wmLLM` directory without touching the read-only source release, and audits
every record against `collect_cot_issues` (separating hard causal/structural errors from semantic warnings).
"""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from typing import Any

from wmllm.dataset.cot.trajectory import save_frame

from .core.codec import canonical_json, file_sha256, sha256_hex, write_sha256sums
from .ingest import media
from .ingest.profiles import DEFAULT_CONFIG as DEFAULT_MOTION_CONFIG
from .ingest.profiles import guard_droid_prompt, load_config_mapping
from .validation.action_rules import collect_cot_issues

# Compatibility names used by existing callers.
episode_videos = media.episode_videos
_load_episode_video_index = media.load_episode_video_index
_decode_pts_jpeg = media.decode_pts_jpeg


def decode_pts_jpeg(video_file: Path, pts_s: float, tolerance_s: float = 0.06) -> bytes:
    """Resolve the bridge decoder at call time for review callers."""
    return _decode_pts_jpeg(video_file, pts_s, tolerance_s)


def _normalize_camera_key(cam: str) -> str:
    if cam.startswith(("observation.images.", "observation.image.")):
        return cam
    return f"observation.images.{cam}"


def _iter_published_records(
    source_path: Path,
) -> tuple[Path, list[tuple[str, int, dict[str, Any]]]]:
    """Read either a single `cot_actions.jsonl` file or a full release `index.jsonl` / directory without modifying source files."""
    if source_path.is_dir():
        idx_file = source_path / "index.jsonl"
        if not idx_file.is_file():
            raise FileNotFoundError(
                f"Release directory missing index.jsonl: {source_path}"
            )
        source_path = idx_file

    if source_path.name == "index.jsonl":
        release_root = source_path.parent.resolve()
        records: list[tuple[str, int, dict[str, Any]]] = []
        with source_path.open("r", encoding="utf-8") as idx_stream:
            for idx_line_no, raw_idx in enumerate(idx_stream, start=1):
                if not raw_idx.strip():
                    continue
                entry = json.loads(raw_idx)
                rel_p = Path(str(entry["path"]))
                if rel_p.is_absolute() or ".." in rel_p.parts:
                    raise ValueError(
                        f"Unsafe path in index.jsonl:{idx_line_no}: {rel_p}"
                    )
                ep_file = (release_root / rel_p).resolve()
                if not ep_file.is_relative_to(release_root) or not ep_file.is_file():
                    raise FileNotFoundError(f"Missing indexed episode file: {ep_file}")
                count = 0
                with ep_file.open("r", encoding="utf-8") as ep_stream:
                    for ep_line_no, raw_rec in enumerate(ep_stream, start=1):
                        if not raw_rec.strip():
                            continue
                        records.append(
                            (rel_p.as_posix(), ep_line_no, json.loads(raw_rec))
                        )
                        count += 1
                if "actions" in entry and count != int(entry["actions"]):
                    raise ValueError(
                        f"Action count mismatch for {rel_p}: expected {entry['actions']}, got {count}"
                    )
        return release_root, records

    records = []
    with source_path.open("r", encoding="utf-8") as stream:
        for line_no, raw_line in enumerate(stream, start=1):
            if raw_line.strip():
                records.append((source_path.name, line_no, json.loads(raw_line)))
    return source_path.parent.resolve(), records


def _expand_evidence_entries(
    raw_ev: Any, boundary_frame: int, cameras
) -> list[dict[str, Any]]:
    """Expand grouped `camera_ids: [...]` (`ljx` v1.1..1.3) or per-camera dicts into 1 item per camera view."""
    if not isinstance(raw_ev, list) or not raw_ev:
        return [{"frame": boundary_frame, "camera": v} for v in cameras]
    expanded: list[dict[str, Any]] = []
    for item in raw_ev:
        if not isinstance(item, dict):
            expanded.append(item)
            continue
        cam_ids = item.get("camera_ids")
        if isinstance(cam_ids, list) and cam_ids:
            base = {k: v for k, v in item.items() if k != "camera_ids"}
            for cid in cam_ids:
                expanded.append({**base, "camera": str(cid)})
        else:
            expanded.append(dict(item))
    return expanded


def bridge_published_cot_jsonl(
    source_jsonl: str | Path,
    out_dir: str | Path,
    *,
    fineart_root: str | Path | None = None,
    motion_config: str | Path = DEFAULT_MOTION_CONFIG,
    materialize_images_limit: int = 0,
) -> dict[str, Any]:
    """Build a non-destructive `wmLLM` bridge & causal audit directory from a read-only published `cot_actions.jsonl` or `index.jsonl`."""
    src_path = Path(source_jsonl).resolve()
    out = Path(out_dir).resolve()
    from wmllm.paths import current_paths

    if not (src_path.is_file() or src_path.is_dir()):
        raise FileNotFoundError(f"Published CoT source not found: {src_path}")
    if out.exists():
        raise FileExistsError(f"Bridge output directory already exists: {out}")

    guard_root = src_path if src_path.is_dir() else src_path.parent
    if out.is_relative_to(guard_root):
        raise ValueError(
            "Bridge output directory must be outside the read-only source release directory"
        )

    release_root, all_records = _iter_published_records(src_path)
    if out.is_relative_to(release_root):
        raise ValueError(
            "Bridge output directory must be outside the read-only source release directory"
        )

    cfg = load_config_mapping(motion_config)
    video_indexes = {}

    out.mkdir(parents=True)
    if materialize_images_limit > 0:
        (out / "images").mkdir()

    review_ready: list[dict[str, Any]] = []
    quarantine: list[dict[str, Any]] = []
    audits: list[dict[str, Any]] = []
    issue_counter: Counter[str] = Counter()
    episodes_seen = set()
    materialized_episodes = set()

    for rel_file, line_no, orig in all_records:
        orig_sha = sha256_hex(canonical_json(orig))
        rec = copy.deepcopy(orig)

        src_info = rec.get("source") if isinstance(rec.get("source"), dict) else {}
        raw_ep = src_info.get("episode_id", rec.get("episode"))
        source = str(src_info.get("dataset_id", "fineart")).lower()
        emb_cfg = cfg["sources"].get(source)
        if not emb_cfg or type(raw_ep) is not int:
            quarantine.append(
                {
                    "file": rel_file,
                    "line": line_no,
                    "reason": "unknown_source_or_episode",
                }
            )
            continue
        guard_droid_prompt(source, rec.get("task"))
        root = (
            Path(fineart_root)
            if source == "fineart" and fineart_root
            else current_paths().data_dir / emb_cfg["dataset"]
        ).resolve()
        is_lance = emb_cfg["format"] == "lance_partitioned"
        ep_videos = {}
        if not is_lance:
            if source not in video_indexes:
                video_indexes[source] = _load_episode_video_index(root)
            fps, video_index = video_indexes[source]
            if raw_ep not in video_index:
                quarantine.append(
                    {"file": rel_file, "line": line_no, "reason": "unknown_episode"}
                )
                continue
            ep_videos = video_index[raw_ep]
        ep_key = (source, src_info.get("group"), raw_ep)
        episodes_seen.add(ep_key)
        do_materialize = materialize_images_limit > 0 and (
            ep_key in materialized_episodes
            or len(materialized_episodes) < materialize_images_limit
        )
        if do_materialize:
            materialized_episodes.add(ep_key)

        start_f = int(
            rec.get("state_before", {}).get(
                "frame", rec.get("action", {}).get("start_frame", -1)
            )
        )
        conf_f = int(
            rec.get("result", {}).get(
                "confirmed_frame", rec.get("result", {}).get("action_end_frame", -1)
            )
        )

        locator_error: str | None = None
        sections = [("state_before", start_f), ("result", conf_f)]
        if rec.get("action", {}).get("evidence"):
            sections.append(("action", start_f))
        for sec_key, boundary_f in sections:
            sec_obj = rec.get(sec_key)
            if not isinstance(sec_obj, dict) or boundary_f < 0:
                locator_error = f"invalid_{sec_key}_frame"
                break
            ev_items = _expand_evidence_entries(
                sec_obj.get("evidence"), boundary_f, ep_videos
            )
            restored_ev: list[dict[str, Any]] = []
            for ev in ev_items:
                if not isinstance(ev, dict):
                    locator_error = "non_object_evidence_item"
                    break
                cam_key = _normalize_camera_key(
                    str(ev.get("camera") or ev.get("view") or "")
                )
                ev_f = ev.get("frame", boundary_f)
                if (
                    type(ev_f) is not int
                    or not 0 <= ev_f <= conf_f
                    or (sec_key != "action" and ev_f != boundary_f)
                ):
                    locator_error = "mistimed_evidence"
                    break
                # Drop unverified image paths. Only resolved, causally matched
                # images are allowed to be materialized in the bridge output.
                new_ev = {"camera": cam_key, "frame": ev_f}
                try:
                    if is_lance:
                        for key in ("fragment_id", "physical_row", "table"):
                            new_ev[key] = ev[key]
                        jpg = media.decode_lance_locator_jpeg(
                            {
                                **new_ev,
                                "_dataset_id": source,
                                "_episode_id": raw_ep,
                            }
                        )
                    else:
                        if (
                            cam_key not in ep_videos
                            or ev_f >= ep_videos[cam_key]["length"]
                        ):
                            raise ValueError("Unknown camera or out-of-range frame")
                        vmeta = ep_videos[cam_key]
                        pts_s = round(vmeta["from_timestamp"] + ev_f / fps, 6)
                        video = (root / vmeta["video"]).resolve()
                        if not video.is_relative_to(root):
                            raise ValueError("Video path outside dataset")
                        new_ev.update(video=vmeta["video"], pts_s=pts_s)
                        if do_materialize:
                            jpg = _decode_pts_jpeg(video, pts_s)
                    if do_materialize:
                        new_ev["image"] = save_frame(out, jpg, png=False)
                except (ValueError, KeyError, TypeError, RuntimeError, OSError) as exc:
                    locator_error = f"locator_error:{exc}"
                    break
                restored_ev.append(new_ev)
            if locator_error:
                break
            sec_obj["evidence"] = restored_ev

        if locator_error:
            quarantine.append(
                {
                    "file": rel_file,
                    "line": line_no,
                    "episode_id": raw_ep,
                    "source_sha256": orig_sha,
                    "reason": locator_error,
                }
            )
            continue

        # Historical FineART releases may omit source metadata.
        rec.setdefault("source", {})
        rec["source"].setdefault("dataset_id", "FineART")
        rec["source"]["episode_id"] = raw_ep
        rec.setdefault(
            "provenance",
            {"pre_state_mode": "posthoc_2A", "forward_safe_pre_state": False},
        )

        has_legacy_rationale = bool(
            rec.get("rationale") or rec.get("action", {}).get("rationale")
        )
        issues = collect_cot_issues(
            rec,
            embodiment_cfg=emb_cfg,
            include_rationale=has_legacy_rationale,
        )
        hard_errors = [i.to_dict() for i in issues if i.severity == "error"]
        warnings = [i.to_dict() for i in issues if i.severity == "warning"]
        for i in issues:
            issue_counter[f"{i.severity}:{i.code}"] += 1

        audits.append(
            {
                "file": rel_file,
                "line": line_no,
                "record_id": rec.get("record_id"),
                "episode_id": raw_ep,
                "source_sha256": orig_sha,
                "status": "hard_error"
                if hard_errors
                else "semantic_warning"
                if warnings
                else "clean",
                "hard_errors": hard_errors,
                "warnings": warnings,
            }
        )
        if hard_errors:
            quarantine.append(
                {
                    "file": rel_file,
                    "line": line_no,
                    "record_id": rec.get("record_id"),
                    "episode_id": raw_ep,
                    "source_sha256": orig_sha,
                    "reason": "hard_causal_or_schema_error",
                    "errors": hard_errors,
                }
            )
        else:
            review_ready.append(rec)

    direct_image_records = [
        r
        for r in review_ready
        if all(
            isinstance(ev.get("image"), str) and bool(ev["image"])
            for sec in ("state_before", "result")
            for ev in (r.get(sec, {}).get("evidence") or ())
        )
    ]
    for fname, rows in (
        ("review_ready.jsonl", review_ready),
        ("direct_image_review_ready.jsonl", direct_image_records),
        ("causal_audit.jsonl", audits),
        ("quarantine.jsonl", quarantine),
    ):
        with (out / fname).open("x", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")

    status_counts = Counter(a["status"] for a in audits)
    summary_sha_target = src_path / "index.jsonl" if src_path.is_dir() else src_path
    summary = {
        "source_jsonl": str(src_path),
        "source_sha256": file_sha256(summary_sha_target),
        "episodes_seen": len(episodes_seen),
        "materialized_image_episodes": len(materialized_episodes),
        "total_records_audited": len(audits),
        "review_ready_records": len(review_ready),
        "direct_image_review_ready_records": len(direct_image_records),
        "video_locator_review_ready_records": len(review_ready)
        - len(direct_image_records),
        "quarantined_records": len(quarantine),
        "audit_status_counts": dict(sorted(status_counts.items())),
        "issue_counts": dict(sorted(issue_counter.items())),
    }
    (out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(out)
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--fineart-root", type=Path)
    parser.add_argument("--motion-config", type=Path, default=DEFAULT_MOTION_CONFIG)
    parser.add_argument(
        "--materialize-images-limit",
        type=int,
        default=0,
        help="Optional max number of episodes for which to materialize PTS JPEG frames into images/",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    res = bridge_published_cot_jsonl(
        args.source_jsonl,
        args.out,
        fineart_root=args.fineart_root,
        motion_config=args.motion_config,
        materialize_images_limit=args.materialize_images_limit,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
