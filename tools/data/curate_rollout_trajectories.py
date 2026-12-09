#!/usr/bin/env python3
"""Curate closed-loop rollout trajectories into multimodal SFT datasets.

Reads `EpisodeRecord` JSONL logs produced by `wmllm.workflow.TrajectorySink` (from
`sim_closed_loop`, `AReaL-v2` rollouts, or teleoperation sessions), selects successful
multi-turn episodes featuring closed-loop feedback adaptation or teleop guidance, and
writes:
  1. `episodes.jsonl`: selected full `EpisodeRecord` entries
  2. `sft_chat.jsonl`: `chat_files`-compatible multimodal SFT training samples
  3. `summary.json`: breakdown by feedback/adaptation event category
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

_WM_ROOT = Path(__file__).resolve().parents[2]
if str(_WM_ROOT) not in sys.path:
    sys.path.insert(0, str(_WM_ROOT))

from wmllm.api.protocol import FineARTEeDeltaProtocol


def classify_turn_events(turn: dict[str, Any]) -> list[str]:
    """Identify closed-loop feedback, guard, teleop, or lookahead events on one turn."""
    events: list[str] = []
    meta = turn.get("metadata") or {}
    info = meta.get("info") if isinstance(meta.get("info"), dict) else {}

    if turn.get("parse_error") or meta.get("format_retried"):
        events.append("format_retry")

    exec_err = str(turn.get("execution_error") or "")
    if info.get("guard_rejected") or "SafetyGuardViolation" in exec_err:
        events.append("guard_clamp")
    elif exec_err and not turn.get("parse_error"):
        events.append("controller_feedback")

    if meta.get("intervened"):
        events.append("teleop_intervened")

    if int(meta.get("lookahead_trials") or 1) > 1:
        events.append("lookahead_replan")

    return events


def curate_rollout_records(
    records: Iterable[dict[str, Any]],
    *,
    default_position_unit: str = "cm",
    require_saved_images: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter successful feedback-adapted episodes and compile clean multi-turn SFT rows."""
    default_sys_prompt = FineARTEeDeltaProtocol(position_unit=default_position_unit).render_system()

    total_episodes = 0
    successful_episodes = 0
    curated_episodes: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    turn_event_counter: Counter[str] = Counter()
    episode_event_counter: Counter[str] = Counter()

    for rec in records:
        total_episodes += 1
        if not rec.get("success"):
            continue
        successful_episodes += 1

        turns: list[dict[str, Any]] = list(rec.get("turns") or ())
        if not turns:
            continue

        ep_events: set[str] = set()
        first_adapted_idx: int | None = None
        for idx, turn in enumerate(turns):
            ev_list = classify_turn_events(turn)
            if ev_list:
                turn_event_counter.update(ev_list)
                ep_events.update(ev_list)
                unexecuted = bool(turn.get("parse_error") or turn.get("execution_error"))
                candidate_start = idx + 1 if unexecuted else idx
                if first_adapted_idx is None or candidate_start < first_adapted_idx:
                    first_adapted_idx = candidate_start

        if not ep_events or first_adapted_idx is None:
            continue

        episode_event_counter.update(ep_events)
        rec_copy = dict(rec)
        rec_meta = dict(rec_copy.get("metadata") or {})
        rec_meta["curation_events"] = sorted(ep_events)
        rec_copy["metadata"] = rec_meta
        curated_episodes.append(rec_copy)

        sys_prompt = str(rec_meta.get("system_prompt") or default_sys_prompt)

        for idx in range(first_adapted_idx, len(turns)):
            turn = turns[idx]
            if turn.get("parse_error") or turn.get("execution_error"):
                continue
            raw_resp = str(turn.get("raw_response") or "").strip()
            user_text = str(turn.get("user_text") or "").strip()
            if not raw_resp or not user_text:
                continue

            frames = turn.get("frames") or ()
            img_paths = [str(f["path"]) for f in frames if isinstance(f, dict) and f.get("path")]
            n_placeholders = user_text.count("<image>")

            if n_placeholders > 0 and len(img_paths) != n_placeholders:
                if require_saved_images:
                    continue
                user_text = "\n".join(
                    line for line in user_text.splitlines() if line.strip() != "<image>"
                ).strip()
                img_paths = []

            row: dict[str, Any] = {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_text},
                    {"role": "assistant", "content": raw_resp},
                ],
                "episode_id": rec.get("episode_id"),
                "turn_index": turn.get("turn_index"),
                "curation_events": sorted(ep_events),
            }
            if img_paths:
                row["images"] = img_paths
            sft_rows.append(row)

    summary: dict[str, Any] = {
        "total_episodes": total_episodes,
        "successful_episodes": successful_episodes,
        "curated_episodes": len(curated_episodes),
        "curated_share_of_successful": (
            round(len(curated_episodes) / successful_episodes, 4)
            if successful_episodes > 0
            else 0.0
        ),
        "exported_sft_turns": len(sft_rows),
        "episodes_by_event": dict(sorted(episode_event_counter.items())),
        "turn_events": dict(sorted(turn_event_counter.items())),
    }
    return curated_episodes, sft_rows, summary


def iter_jsonl_files(paths: Sequence[str | Path]) -> Iterable[dict[str, Any]]:
    for raw_p in paths:
        p = Path(raw_p)
        files = sorted(p.rglob("*.jsonl")) if p.is_dir() else [p]
        for file_path in files:
            with file_path.open("r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s:
                        yield json.loads(s)


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Curate feedback-adapted closed-loop rollout episodes into SFT chat datasets."
    )
    p.add_argument(
        "--inputs",
        nargs="+",
        required=True,
        help="One or more TrajectorySink JSONL files or directories",
    )
    p.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for episodes.jsonl, sft_chat.jsonl, and summary.json",
    )
    p.add_argument("--position-unit", type=str, default="cm", choices=["cm", "mm"])
    p.add_argument(
        "--require-saved-images",
        action="store_true",
        help="Only export SFT turns that have saved on-disk camera frame paths",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_argparser().parse_args(argv)
    curated_eps, sft_rows, summary = curate_rollout_records(
        iter_jsonl_files(args.inputs),
        default_position_unit=args.position_unit,
        require_saved_images=args.require_saved_images,
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "episodes.jsonl").open("w", encoding="utf-8") as f:
        for ep in curated_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    with (out_dir / "sft_chat.jsonl").open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
