"""Freeze an immutable paired Action CoT benchmark with locked per-step history context.

Exports:
1. `full/`: Complete planned episodes, segments, and frame packets enriched with exact
   `frozen_prior_memory` and `frozen_locked_supports` snapshots at every action step.
2. `subset12/`: Deterministic 12-action stratified subset (6 physical interactions,
   3 approach/retract transitions, 3 unflagged controls) so `separate` / `composite` /
   `hybrid` / `sliding_memory` ablations evaluate on identical boundaries, frames, and
   prior memories without re-running preceding episode actions.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from wmllm.dataset.cot.motion import (
    DEFAULT_CONFIG,
    canonical_json,
    file_sha256,
    load_config_mapping,
    write_sha256sums,
)
from wmllm.dataset.cot.plan_checks import complete_plan_count, verify_plan_output
from wmllm.dataset.cot.synthesis import compile_episode_cot
from wmllm.paths import current_paths


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def select_stratified_paired_subset(
    segments: list[dict[str, Any]],
    actions_by_key: dict[tuple[str, Any, int], dict[str, Any]],
    flagged_rids: set[str],
    *,
    seed: str = "cot_paired_abc_v1",
    n_interaction: int = 6,
    n_transition: int = 3,
    n_unflagged_control: int = 3,
) -> list[dict[str, Any]]:
    """Deterministically pre-register a stratified paired subset across episodes."""

    def _rank_key(tag: str, seg: dict[str, Any]) -> str:
        raw = canonical_json(
            [seed, tag, seg["group"], seg["episode_id"], seg["action_index"]]
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    chosen_keys: set[tuple[str, Any, int]] = set()
    selected: list[dict[str, Any]] = []

    def _key(seg: dict[str, Any]) -> tuple[str, Any, int]:
        return (str(seg["group"]), seg["episode_id"], int(seg["action_index"]))

    # 1. Transitions: explicitly include terminal retracts + approach/align transitions
    transition_pool: list[dict[str, Any]] = []
    for seg in segments:
        k = _key(seg)
        act = actions_by_key[k]
        name_low = str(act["action"].get("name") or "").lower()
        is_trans = (
            act["action"].get("phase") == "goal_directed_transition"
            or seg.get("phase") == "goal_directed_transition"
            or name_low.startswith(("approach", "retract", "withdraw", "return"))
        )
        if is_trans:
            transition_pool.append(seg)

    transition_pool.sort(
        key=lambda s: (
            0
            if str(actions_by_key[_key(s)]["action"].get("name") or "")
            .lower()
            .startswith(("retract", "approach"))
            else 1,
            _rank_key("transition", s),
        )
    )
    for seg in transition_pool[:n_transition]:
        k = _key(seg)
        chosen_keys.add(k)
        selected.append({"key": list(k), "stratum": "transition"})

    # 2. High-risk physical interactions (bimanual, jaw excursion, partial/uncertain, or flagged)
    interaction_pool: list[dict[str, Any]] = []
    for seg in segments:
        k = _key(seg)
        if k in chosen_keys:
            continue
        act = actions_by_key[k]
        is_high = (
            seg.get("risk_tier") == "high"
            or bool(seg.get("bimanual_active"))
            or act["result"].get("outcome") != "succeeded"
            or act["record_id"] in flagged_rids
        )
        if is_high and act["action"].get("phase") == "physical_interaction":
            interaction_pool.append(seg)

    interaction_pool.sort(key=lambda s: _rank_key("interaction", s))
    for seg in interaction_pool[:n_interaction]:
        k = _key(seg)
        chosen_keys.add(k)
        selected.append({"key": list(k), "stratum": "high_risk_interaction"})

    # 3. Unflagged clean controls (never triggered `needs_human_review.jsonl`)
    control_pool: list[dict[str, Any]] = []
    for seg in segments:
        k = _key(seg)
        if k in chosen_keys:
            continue
        act = actions_by_key[k]
        if act["record_id"] not in flagged_rids:
            control_pool.append(seg)

    control_pool.sort(key=lambda s: _rank_key("control", s))
    for seg in control_pool[:n_unflagged_control]:
        k = _key(seg)
        chosen_keys.add(k)
        selected.append({"key": list(k), "stratum": "unflagged_control"})

    selected.sort(key=lambda item: (str(item["key"][0]), int(item["key"][2])))
    return selected


def freeze_paired_benchmark(
    plan_source_dir: Path,
    cot_dir: Path,
    out_dir: Path,
    *,
    seed: str = "cot_paired_abc_v1",
) -> dict[str, Any]:
    """Export immutable `full` and `subset12` benchmark packets with locked historical context."""
    if out_dir.exists():
        raise FileExistsError(f"Output directory already exists: {out_dir}")
    frames_path = plan_source_dir / "frames.jsonl"
    segments_path = plan_source_dir / "segments.jsonl"
    episodes_path = plan_source_dir / "episodes.jsonl"
    actions_path = cot_dir / "cot_actions.jsonl"
    review_path = cot_dir / "needs_human_review.jsonl"

    for req in (frames_path, segments_path, episodes_path, actions_path):
        if not req.is_file():
            raise FileNotFoundError(f"Required benchmark input not found: {req}")

    total_verified = verify_plan_output(frames_path, cot_dir)
    episodes = _read_jsonl(episodes_path)
    segments = _read_jsonl(segments_path)
    frames = _read_jsonl(frames_path)
    actions = _read_jsonl(actions_path)
    reviews = _read_jsonl(review_path) if review_path.is_file() else []
    flagged_rids = {str(r["record_id"]) for r in reviews if r.get("record_id")}

    if not (len(segments) == len(frames) == len(actions) == total_verified):
        raise ValueError("Mismatched counts across segments, frames, and cot_actions")

    actions_by_key: dict[tuple[str, Any, int], dict[str, Any]] = {}
    for act in actions:
        src_obj = act["source"]
        k = (str(src_obj["group"]), src_obj["episode_id"], int(act["action_index"]))
        actions_by_key[k] = act

    # Rebuild committed history from the preceding confirmed results. A digest of a
    # corrupted (but still time-ordered) history alone would not catch drift.
    by_episode = defaultdict(list)
    for act in actions:
        by_episode[act["source"]["group"], act["source"]["episode_id"]].append(act)
    for episode in by_episode.values():
        for rebuilt in compile_episode_cot(episode):
            key = (
                rebuilt["source"]["group"],
                rebuilt["source"]["episode_id"],
                rebuilt["action_index"],
            )
            if rebuilt["state_before"]["prior_memory"] != actions_by_key[key][
                "state_before"
            ].get("prior_memory", []):
                raise ValueError(
                    f"Prior memory differs from confirmed history at {key}"
                )

    if (plan_source_dir / "summary.json").exists():
        complete_plan_count(frames_path, episodes[0]["source"])
        if not review_path.is_file():
            raise ValueError("Missing review log for control stratum")
    if not flagged_rids.issubset({a["record_id"] for a in actions}):
        raise ValueError("Unmatched review record")
    videos = {}
    sources = load_config_mapping(DEFAULT_CONFIG)["sources"]
    for ep in episodes:
        root = (current_paths().data_dir / sources[ep["source"]]["dataset"]).resolve()
        for video in ep.get("videos", {}).values():
            path = (root / video["path"]).resolve()
            if not path.is_relative_to(root):
                raise ValueError("Video outside dataset")
            videos[video["path"]] = file_sha256(path)

    # Track cumulative locked_supports exactly as `run_batch_cot_synthesis` accumulated them
    supports_by_ep: dict[tuple[str, Any], set[str]] = {}
    enriched_segments: list[dict[str, Any]] = []
    enriched_frames: list[dict[str, Any]] = []

    for seg, frm in zip(segments, frames, strict=True):
        ep_k = (str(seg["group"]), seg["episode_id"])
        act_k = (ep_k[0], ep_k[1], int(seg["action_index"]))
        act = actions_by_key[act_k]
        if (
            (frm["group"], frm["episode_id"], frm["action_index"]) != act_k
            or frm["frame"] != seg["start_frame"]
            or frm["end_frame"] != seg["action_end_frame"]
            or frm["confirmed_frame"] != seg["confirmed_frame"]
            or frm["confirmed_frame"] != act["result"]["confirmed_frame"]
            or any(
                frm.get(key) != seg.get(key)
                for key in (
                    "process_frames",
                    "pre_state_lookback_frames",
                    "causal_lookback_frames",
                    "settle_check_until_frame",
                )
            )
        ):
            raise ValueError(f"Mismatched frozen evidence at {act_k}")
        prior_mem = copy.deepcopy(act["state_before"].get("prior_memory") or [])
        cur_locked = sorted(supports_by_ep.get(ep_k, set()))

        seg_copy = copy.deepcopy(seg)
        seg_copy["frozen_prior_memory"] = prior_mem
        seg_copy["frozen_locked_supports"] = cur_locked
        seg_copy["reference_record_id"] = act["record_id"]
        enriched_segments.append(seg_copy)

        frm_copy = copy.deepcopy(frm)
        frm_copy["frozen_prior_memory"] = copy.deepcopy(prior_mem)
        frm_copy["frozen_locked_supports"] = list(cur_locked)
        frm_copy["reference_record_id"] = act["record_id"]
        enriched_frames.append(frm_copy)

        inv_supports = (act.get("object_inventory") or {}).get("supports") or []
        ep_set = supports_by_ep.setdefault(ep_k, set())
        for s_name in inv_supports:
            if isinstance(s_name, str) and s_name:
                ep_set.add(s_name)

    subset_meta = select_stratified_paired_subset(
        enriched_segments,
        actions_by_key,
        flagged_rids,
        seed=seed,
    )
    subset_key_map = {
        (str(it["key"][0]), it["key"][1], int(it["key"][2])): it["stratum"]
        for it in subset_meta
    }

    sub_segments: list[dict[str, Any]] = []
    sub_frames: list[dict[str, Any]] = []
    sub_actions: list[dict[str, Any]] = []
    for seg, frm in zip(enriched_segments, enriched_frames, strict=True):
        k = (str(seg["group"]), seg["episode_id"], int(seg["action_index"]))
        if k in subset_key_map:
            s_it = copy.deepcopy(seg)
            s_it["paired_stratum"] = subset_key_map[k]
            f_it = copy.deepcopy(frm)
            f_it["paired_stratum"] = subset_key_map[k]
            sub_segments.append(s_it)
            sub_frames.append(f_it)
            sub_actions.append(copy.deepcopy(actions_by_key[k]))

    if len(actions) >= 12 and Counter(subset_key_map.values()) != {
        "transition": 3,
        "high_risk_interaction": 6,
        "unflagged_control": 3,
    }:
        raise ValueError("Insufficient candidates for stratified 6/3/3 subset")
    full_dir = out_dir / "full"
    sub_dir = out_dir / "subset12"
    _write_jsonl(full_dir / "episodes.jsonl", episodes)
    _write_jsonl(full_dir / "segments.jsonl", enriched_segments)
    _write_jsonl(full_dir / "frames.jsonl", enriched_frames)
    _write_jsonl(full_dir / "reference_cot_actions.jsonl", actions)

    _write_jsonl(sub_dir / "episodes.jsonl", episodes)
    _write_jsonl(sub_dir / "segments.jsonl", sub_segments)
    _write_jsonl(sub_dir / "frames.jsonl", sub_frames)
    _write_jsonl(sub_dir / "reference_cot_actions.jsonl", sub_actions)

    manifest = {
        "version": "cot_frozen_paired_benchmark_v1",
        "seed": seed,
        "source_plan_dir": str(plan_source_dir.resolve()),
        "source_cot_dir": str(cot_dir.resolve()),
        "video_sha256": videos,
        "input_sha256": {
            "motion.yaml": file_sha256(DEFAULT_CONFIG),
            **{
                path.name: file_sha256(path)
                for path in (
                    review_path,
                    cot_dir / "synthesis_plan.json",
                    plan_source_dir / "planning_audit.jsonl",
                )
                if path.is_file()
            },
            "episodes.jsonl": file_sha256(episodes_path),
            "segments.jsonl": file_sha256(segments_path),
            "frames.jsonl": file_sha256(frames_path),
            "cot_actions.jsonl": file_sha256(actions_path),
        },
        "full_action_count": len(enriched_segments),
        "subset_action_count": len(sub_segments),
        "subset_selection": subset_meta,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    write_sha256sums(full_dir)
    write_sha256sums(sub_dir)
    write_sha256sums(out_dir)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-source-dir", type=Path, required=True)
    parser.add_argument("--cot-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", default="cot_paired_abc_v1")
    args = parser.parse_args(argv)
    manifest = freeze_paired_benchmark(
        args.plan_source_dir,
        args.cot_dir,
        args.out,
        seed=args.seed,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
