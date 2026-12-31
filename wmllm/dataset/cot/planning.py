"""Cross-embodiment single-call Global Semantic Action Planning (`motion -> plan -> synthesize`).

Generalizes `ljx/cot-data`'s pre-annotation global episode semantic segmentation (`gpt_episode.py`)
across arbitrary robot embodiments, camera layouts, and frame rates while enforcing a strict
planning-to-synthesis numeric causal firewall:
1. Decodes `1 Hz` multi-view timestamp tiles (preserving original aspect ratio with non-overlapping
   camera header strips and explicit `MISSING` slots) packed into `3x3` contact sheets, paired with
   dense kinematic candidate cues and a compact `0.4s` trajectory table.
2. Plans complete physical sub-goal intervals `[start_frame, action_end_frame]` in 1 single model
   call for normal episodes (`<= 180s`) and automatically splits/stitches overlapping windows for
   marathon episodes (`> 180s` or custom `--max-plan-window-s`).
3. Enforces a strict numeric causal firewall: all planning prose (`episode_overview`, `plan_note`,
   `rough_phase`, inventory) stays exclusively in `planning_audit.jsonl`; ONLY validated integer frame
   boundaries cross into full-rate `compile_episode_segments(..., adaptive_middle_frames=True)`
   to emit clean `<out>/<source>/{episodes,windows,segments,frames,holds,quarantine}.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path

from wmllm.agent.backends import ModelInvoker, create_invoker

from .annotate import planner, windows
from .annotate.planner import run_batch_global_planning
from .core import budget, codec, contracts
from .core.contracts import DEFAULT_SYNTHESIS_MODEL
from .ingest import kinematics, media, profiles, readers, segments, spans
from .ingest.profiles import DEFAULT_CONFIG as DEFAULT_MOTION_CONFIG
from .ingest.profiles import load_config_mapping
from .plan_checkpoint import rotating_invoker

# Compatibility names used by existing callers.
TokenBudgetTracker = budget.TokenBudgetTracker
_BudgetedInvokerProxy = budget.BudgetedInvokerProxy
canonical_json = codec.canonical_json
sha256_hex = codec.sha256_hex
write_sha256sums = codec.write_sha256sums
_contains_nonfinite_number = codec.contains_nonfinite_number
_resolve_within_roots = codec.resolve_within_roots
_utf8_safe_text = codec.utf8_safe_text
_write_jsonl = codec.write_jsonl
BudgetExceededError = contracts.BudgetExceededError
extract_embodiment_kinematics = kinematics.extract_embodiment_kinematics
_extract_prominent_gripper_pivots = kinematics.extract_prominent_gripper_pivots
inspect_rgb_frame_bytes = media.inspect_rgb_frame_bytes
render_multiview_composite_bytes = media.render_multiview_composite_bytes
GLOBAL_PLAN_SCHEMA = planner.GLOBAL_PLAN_SCHEMA
build_global_plan_system_prompt = planner.build_global_plan_system_prompt
build_overview_contact_sheets = planner.build_overview_contact_sheets
decode_episode_overview_views = planner.decode_episode_overview_views
plan_episode_semantic_segments = planner.plan_episode_semantic_segments
select_episode_overview_frames = planner.select_episode_overview_frames
guard_droid_prompt = profiles.guard_droid_prompt
load_episode_full_trajectory = readers.load_episode_full_trajectory
build_episode_output_rows = segments.build_episode_output_rows
compile_episode_segments = segments.compile_episode_segments
extract_episode_planning_cues = segments.extract_episode_planning_cues
check_span_overmerge = spans.check_span_overmerge
span_is_stationary = spans.span_is_stationary
_rolling_path_sum = spans.rolling_path_sum
project_and_validate_planned_spans = windows.project_and_validate_planned_spans
snap_planned_internal_cuts = windows.snap_planned_internal_cuts
split_planning_windows = windows.split_planning_windows
trim_edge_stationary_from_spans = windows.trim_edge_stationary_from_spans
validate_window_inventory = windows.validate_window_inventory
validate_window_plan = windows.validate_window_plan


def main(argv: list[str] | None = None) -> None:
    from wmllm.real2sim import dataset_dir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--episodes-jsonl",
        type=Path,
        required=True,
        help="Input episodes.jsonl produced by motion segmentation (e.g. @motion/fineart/episodes.jsonl)",
    )
    parser.add_argument(
        "--source", required=True, help="Source key in configs/data/cot/motion.yaml"
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--motion-config", type=Path, default=DEFAULT_MOTION_CONFIG)
    parser.add_argument(
        "--model",
        required=True,
        help="Planner model spec, e.g. 'gpt 6.3 astra medium', 'gemini 4 neon high', 'local:Qwen4-35B-A3B'",
    )
    parser.add_argument("--server-max-calls", type=int, default=6)
    parser.add_argument("--default-model", default=DEFAULT_SYNTHESIS_MODEL)
    parser.add_argument("--effort", help="Optional explicit reasoning effort")
    parser.add_argument("--api-base", help="Optional HTTP API base URL")
    parser.add_argument("--api-key", help="Optional API key for --api-base")
    parser.add_argument(
        "--invocation-mode",
        choices=("single_call", "auto", "harness"),
        default="single_call",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Episode-level concurrent planning worker count",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        nargs="+",
        help="Optional explicit episode ID subset",
    )
    parser.add_argument("--limit", type=int, help="Optional episode count cap")
    parser.add_argument(
        "--max-plan-window-s",
        type=float,
        help="Override max duration (seconds) planned in a single call before soft-window splitting (default 180s)",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        help="Optional soft token budget ceiling",
    )
    parser.add_argument(
        "--allow-transport-reconnects",
        action="store_true",
        help="Allow benign Codex/HTTP transport reconnect notifications during single_call turns",
    )
    parser.add_argument(
        "--allow-models",
        action="store_true",
        help="Explicit confirmation required to invoke live models",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    args = parser.parse_args(argv)

    if not args.allow_models:
        parser.error(
            "Live global planning requires explicit --allow-models authorization"
        )
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.max_plan_window_s is not None and args.max_plan_window_s <= 0.0:
        parser.error("--max-plan-window-s must be > 0")
    if not args.episodes_jsonl.is_file():
        parser.error(f"Episodes file not found: {args.episodes_jsonl}")

    cfg = load_config_mapping(args.motion_config)
    if args.source not in cfg["sources"]:
        parser.error(
            f"Unknown --source {args.source!r}; choose from {list(cfg['sources'])}"
        )
    resolved_data_dir = (
        args.data_dir.resolve()
        if args.data_dir is not None
        else Path(dataset_dir({"dataset": ""})).resolve()
    )

    def _make_planner() -> ModelInvoker:
        return rotating_invoker(create_invoker(
            args.model,
            mode=args.invocation_mode,
            effort=args.effort,
            endpoint=args.api_base,
            api_key=args.api_key,
            allow_transport_reconnects=args.allow_transport_reconnects,
            default_model=args.default_model,
        ), args.server_max_calls)

    main_planner = _make_planner()
    worker_planners: list[ModelInvoker] = []
    wp_lock = threading.Lock()
    tls = threading.local()

    def _thread_local_planner() -> ModelInvoker:
        cached = getattr(tls, "planner", None)
        if cached is not None:
            return cached
        w_inv = _make_planner()
        with wp_lock:
            worker_planners.append(w_inv)
        tls.planner = w_inv
        return w_inv

    try:
        meta = {
            "source": args.source,
            "episodes_jsonl": str(args.episodes_jsonl.resolve()),
            "server_max_calls": args.server_max_calls,
            "model": args.model,
            "default_model": args.default_model,
            "effort": args.effort,
            "api_base": args.api_base,
            "invocation_mode": main_planner.mode,
            "backend": main_planner.backend,
            "workers": args.workers,
            "episodes": args.episodes,
            "limit": args.limit,
            "max_plan_window_s": args.max_plan_window_s,
            "max_total_tokens": args.max_total_tokens,
            "allow_transport_reconnects": args.allow_transport_reconnects,
        }
        summary = run_batch_global_planning(
            args.episodes_jsonl,
            args.out,
            source=args.source,
            planner=main_planner,
            motion_cfg=cfg,
            data_dir=resolved_data_dir,
            episodes_filter=args.episodes,
            limit=args.limit,
            max_plan_window_s=args.max_plan_window_s,
            max_total_tokens=args.max_total_tokens,
            workers=args.workers,
            planner_factory=_thread_local_planner if args.workers > 1 else None,
            plan_metadata=meta,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
    finally:
        for inv in (main_planner, *worker_planners):
            close_fn = getattr(inv, "close", None)
            if callable(close_fn):
                close_fn()


if __name__ == "__main__":
    main()
