#!/usr/bin/env python3
"""Extract high-value failure/intervention -> recovery episodes from closed-loop rollouts.

Reads `EpisodeRecord` JSONL logs written by `wmllm.workflow.TrajectorySink` (from
`sim_closed_loop`, `AReaL-v2` rollouts, or real-robot teleop sessions) and exports:
  1. `recovery_episodes.jsonl`: full successful EpisodeRecords containing >=1 recovery event
  2. `recovery_sft_chat.jsonl`: `chat_files`-compatible multimodal SFT samples teaching the
     model how to recover after receiving error/guard/intervention feedback
  3. `recovery_stats.json`: summary counts by trigger type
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


def classify_turn_triggers(turn: dict[str, Any]) -> list[str]:
    """Identify all failure / guard / intervention / lookahead-replan triggers on one turn."""
    triggers: list[str] = []
    meta = turn.get("metadata") or {}
    info = meta.get("info") if isinstance(meta.get("info"), dict) else {}

    if turn.get("parse_error") or meta.get("repaired"):
        triggers.append("parse_error")

    exec_err = str(turn.get("execution_error") or "")
    if info.get("guard_rejected") or "SafetyGuardViolation" in exec_err:
        triggers.append("guard_rejected")
    elif exec_err and not turn.get("parse_error"):
        triggers.append("execution_error")

    if meta.get("intervened"):
        triggers.append("human_intervened")

    if int(meta.get("lookahead_trials") or 1) > 1:
        triggers.append("lookahead_replan")

    return triggers


def extract_recovery_from_records(
    records: Iterable[dict[str, Any]],
    *,
    default_position_unit: str = "cm",
    require_saved_images: bool = False,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """Filter recovery episodes and compile clean post-trigger SFT turns."""
    default_sys_prompt = FineARTEeDeltaProtocol(position_unit=default_position_unit).render_system()

    total_episodes = 0
    successful_episodes = 0
    recovery_episodes: list[dict[str, Any]] = []
    sft_rows: list[dict[str, Any]] = []
    trigger_counter: Counter[str] = Counter()
    episode_trigger_counter: Counter[str] = Counter()

    for rec in records:
        total_episodes += 1
        if not rec.get("success"):
            continue
        successful_episodes += 1

        turns: list[dict[str, Any]] = list(rec.get("turns") or ())
        if not turns:
            continue

        ep_triggers: set[str] = set()
        first_fault_idx: int | None = None
        for idx, turn in enumerate(turns):
            t_list = classify_turn_triggers(turn)
            if t_list:
                trigger_counter.update(t_list)
                ep_triggers.update(t_list)
                # Faults that fail turn `idx` require corrective action on turn `> idx`;
                # in-turn recoveries (repaired / lookahead_replan / human_intervened) make turn `idx` itself valid!
                has_unexecuted_fault = bool(turn.get("parse_error") or turn.get("execution_error"))
                candidate_start = idx + 1 if has_unexecuted_fault else idx
                if first_fault_idx is None or candidate_start < first_fault_idx:
                    first_fault_idx = candidate_start

        if not ep_triggers or first_fault_idx is None:
            continue

        episode_trigger_counter.update(ep_triggers)
        rec_copy = dict(rec)
        rec_meta = dict(rec_copy.get("metadata") or {})
        rec_meta["recovery_triggers"] = sorted(ep_triggers)
        rec_copy["metadata"] = rec_meta
        recovery_episodes.append(rec_copy)

        sys_prompt = str(rec_meta.get("system_prompt") or default_sys_prompt)

        for idx in range(first_fault_idx, len(turns)):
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
                # Strip `<image>` lines when rollouts were logged without `--save-frames`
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
                "recovery_triggers": sorted(ep_triggers),
            }
            if img_paths:
                row["images"] = img_paths
            sft_rows.append(row)

    stats: dict[str, Any] = {
        "total_episodes": total_episodes,
        "successful_episodes": successful_episodes,
        "recovery_episodes": len(recovery_episodes),
        "recovery_share_of_successful": (
            round(len(recovery_episodes) / successful_episodes, 4)
            if successful_episodes > 0
            else 0.0
        ),
        "exported_sft_turns": len(sft_rows),
        "episodes_by_trigger": dict(sorted(episode_trigger_counter.items())),
        "turn_events_by_trigger": dict(sorted(trigger_counter.items())),
    }
    return recovery_episodes, sft_rows, stats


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
        description="Extract failure/intervention -> recovery episodes & SFT samples from rollout JSONL logs."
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
        help="Output directory for recovery_episodes.jsonl, recovery_sft_chat.jsonl, and recovery_stats.json",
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
    recovery_eps, sft_rows, stats = extract_recovery_from_records(
        iter_jsonl_files(args.inputs),
        default_position_unit=args.position_unit,
        require_saved_images=args.require_saved_images,
    )

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "recovery_episodes.jsonl").open("w", encoding="utf-8") as f:
        for ep in recovery_eps:
            f.write(json.dumps(ep, ensure_ascii=False) + "\n")

    with (out_dir / "recovery_sft_chat.jsonl").open("w", encoding="utf-8") as f:
        for row in sft_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    (out_dir / "recovery_stats.json").write_text(
        json.dumps(stats, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
