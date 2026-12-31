"""Cross-embodiment causal Action CoT synthesis (`2A` / `2C` / `Auto`), `ljx` v1.3 validator, atomic-rollback repair, and causal compiler.

Preserves and generalizes every hard-won design rule from `ljx/cot-data`:
1. Strict 4-timestamp causal visibility (`start_frame`, `action_end_frame`, `confirmed_frame`,
   `visible_until_frame`) so pre-action state/decisions never see future frames, future multi-stage
   subtasks, or un-gated window handoffs.
2. Orthogonal user configuration: `strategy` (`2A` single-stage vs `2C` blind-pre-state-then-synthesis
   vs `auto_route`), `mode` (`single_call`, `auto`, `harness`), and `model` (Codex GPT, AGY Gemini,
   mode shorthands `harness`/`auto`, or HTTP `vLLM` / commercial API).
3. Full deterministic `ljx` v1.3 pitfall validation (`collect_cot_issues`): temporal order,
   resolvable root-contained evidence locators, recursive nested future-frame citations,
   `state_before` future spoilers, `action` outcome spoilers, dynamic embodiment effectors,
   ground-truth measured `carriage_mm` & 5-grade aperture checks vs uncalibrated opening honesty,
   wrist-camera parallax rules, camera narration ban, raw coordinate array ban, opaque/transient
   object ID ban (`remaining_*` clutter sets allowed), locked `support_alias_drift`,
   `gripper_object_holding_conflict`, cross-field template-echo checks, and per-arm full-excursion
   jaw/Z kinematic direction consistency (`z_max_rise_mm` / `z_max_drop_mm`).
4. Low-cost deterministic ground-truth aperture sync + grammar-safe single-field Z micro-rewrite
   with strict atomic rollback, pre-flight visual evidence gating, hard-error quarantine preventing
   memory/support/export contamination, end-to-end cross-action passive settle confirmation,
   per-call token budget enforcement, isolated causal harness workdirs, and blind spot-checking.
"""

from __future__ import annotations

import argparse
import json
import threading
from pathlib import Path
from typing import Any

from wmllm.agent.backends import ModelInvoker, create_invoker

from .annotate import action_repair, compiler, model_io, single_action, single_batch
from .core import budget, codec, contracts, schema
from .ingest import media, packets, profiles
from .plan_checkpoint import PlanCheckpoint
from .validation import action_rules, causality, citations, jaw_grammar

# Compatibility names used by existing callers.
atomic_repair_action_record = action_repair.atomic_repair_action_record
collect_cot_issues = action_rules.collect_cot_issues
validate_object_id = action_rules.validate_object_id
_fold_z_legs = action_rules.fold_z_legs
TokenBudgetTracker = budget.TokenBudgetTracker
_BudgetedInvokerProxy = budget.BudgetedInvokerProxy
_extract_usage_metrics = budget.extract_usage_metrics
_is_causally_safe_prior_memory_entry = causality.is_causally_safe_prior_memory_entry
_sanitize_causal_window_handoff = causality.sanitize_causal_window_handoff
_validate_supplied_boundary_evidence = causality.validate_supplied_boundary_evidence
_analyze_frame_citations = citations.analyze_frame_citations
_analyze_frame_citations_with_spans = citations.analyze_frame_citations_with_spans
_cited_frames = citations.cited_frames
_has_incomplete_explicit_frame_list_or_range = citations.has_incomplete_explicit_frame_list_or_range
_has_non_frame_raw_coord_array = citations.has_non_frame_raw_coord_array
canonical_json = codec.canonical_json
sha256_hex = codec.sha256_hex
write_sha256sums = codec.write_sha256sums
_contains_nonfinite_number = codec.contains_nonfinite_number
_contains_unpaired_surrogate = codec.contains_unpaired_surrogate
_deep_utf8_safe = codec.deep_utf8_safe
_dump_jsonl_line = codec.dump_jsonl_line
_resolve_within_roots = codec.resolve_within_roots
_strict_nonneg_int = codec.strict_nonneg_int
_utf8_safe_text = codec.utf8_safe_text
_validate_clean_utf8_text = codec.validate_clean_utf8_text
compile_episode_cot = compiler.compile_episode_cot
_compress_prior_memory_window = compiler.compress_prior_memory_window
_merge_cot_issues = compiler.merge_cot_issues
_strip_pipeline_gripper_fields = compiler.strip_pipeline_gripper_fields
DEFAULT_GATE_MODE = contracts.DEFAULT_GATE_MODE
DEFAULT_SYNTHESIS_MODEL = contracts.DEFAULT_SYNTHESIS_MODEL
BudgetExceededError = contracts.BudgetExceededError
CotIssue = contracts.CotIssue
FINEART_APERTURE_GRADES = contracts.FINEART_APERTURE_GRADES
MissingVisualEvidenceError = contracts.MissingVisualEvidenceError
VALID_FRAME_PACKINGS = contracts.VALID_FRAME_PACKINGS
VALID_GATE_MODES = contracts.VALID_GATE_MODES
VALID_MEMORY_POLICIES = contracts.VALID_MEMORY_POLICIES
classify_fineart_aperture_grade = contracts.classify_fineart_aperture_grade
classify_fineart_opening_state = contracts.classify_fineart_opening_state
_OBJECTIVE_STRUCTURAL_ERROR_CODES = contracts.OBJECTIVE_STRUCTURAL_ERROR_CODES
_DYNAMIC_JAW_OPEN_VERB_PARADIGMS = jaw_grammar.DYNAMIC_JAW_OPEN_VERB_PARADIGMS
_find_valid_jaw_close_matches = jaw_grammar.find_valid_jaw_close_matches
_find_valid_jaw_open_matches = jaw_grammar.find_valid_jaw_open_matches
_mask_nominal_jaw_objects = jaw_grammar.mask_nominal_jaw_objects
_strip_negated_jaw_claims = jaw_grammar.strip_negated_jaw_claims
detect_visual_passive_settle_detail = media.detect_visual_passive_settle_detail
inspect_rgb_frame_bytes = media.inspect_rgb_frame_bytes
render_multiview_composite_bytes = media.render_multiview_composite_bytes
prepare_isolated_harness_workdir = model_io.prepare_isolated_harness_workdir
_build_causal_escalation_request = model_io.build_causal_escalation_request
_pack_step_views_for_request = model_io.pack_step_views_for_request
_sanitize_causal_escalation_reason = model_io.sanitize_causal_escalation_reason
decode_packet_frames_by_step = packets.decode_packet_frames_by_step
iter_synthesis_packets = packets.iter_synthesis_packets
load_motion_evidence = packets.load_motion_evidence
load_synthesis_packets = packets.load_synthesis_packets
_safe_episode_meta_key = packets.safe_episode_meta_key
_validate_and_resolve_packet_episode_key = packets.validate_and_resolve_packet_episode_key
DEFAULT_MOTION_CONFIG = profiles.DEFAULT_CONFIG
load_config_mapping = profiles.load_config_mapping
guard_droid_prompt = profiles.guard_droid_prompt
build_action_cot_schema = schema.build_action_cot_schema
build_compact_post_frozen_cot_schema = schema.build_compact_post_frozen_cot_schema
build_cot_system_prompt = schema.build_cot_system_prompt
build_pre_state_stage_schema = schema.build_pre_state_stage_schema
build_shared_boundary_cot_schema = schema.build_shared_boundary_cot_schema
_OBSERVATION_STAGE_SCHEMA = schema.OBSERVATION_STAGE_SCHEMA
_aligned_motion = single_action.aligned_motion
_approach_and_preshape = single_action.approach_and_preshape
_merge_boundary_inventory = single_action.merge_boundary_inventory
_optimized_stage2_steps = single_action.optimized_stage2_steps
_recent_anomaly = single_action.recent_anomaly
run_batch_cot_synthesis = single_batch.run_batch_cot_synthesis
run_blind_spot_check = single_batch.run_blind_spot_check


def _scoped_causal_invoker(*args, **kwargs):
    return model_io.scoped_causal_invoker(
        *args, prepare_workdir=prepare_isolated_harness_workdir, **kwargs
    )


def _prepare_workdir(frames_by_step, *, visible_until_frame):
    return prepare_isolated_harness_workdir(
        frames_by_step, visible_until_frame=visible_until_frame
    )


class CausalCotSynthesizer(single_action.CausalCotSynthesizer):
    """Resolve the public gate at construction and the workdir factory at each hop."""

    def __init__(
        self,
        generator: ModelInvoker,
        *,
        embodiment_cfg: dict[str, Any],
        strategy: str = "2A",
        evidence_extractor: ModelInvoker | None = None,
        include_rationale: bool = False,
        gate_mode: str | None = None,
        frame_packing: str = "separate",
        memory_window_policy: str = "full",
        memory_window_k: int = 3,
        compact_stage2_schema: bool = False,
        optimize_stage2_evidence: bool = False,
        enable_l1_kinematic_repair: bool = False,
    ) -> None:
        super().__init__(
            generator,
            embodiment_cfg=embodiment_cfg,
            strategy=strategy,
            evidence_extractor=evidence_extractor,
            include_rationale=include_rationale,
            gate_mode=DEFAULT_GATE_MODE if gate_mode is None else gate_mode,
            frame_packing=frame_packing,
            memory_window_policy=memory_window_policy,
            memory_window_k=memory_window_k,
            compact_stage2_schema=compact_stage2_schema,
            optimize_stage2_evidence=optimize_stage2_evidence,
            enable_l1_kinematic_repair=enable_l1_kinematic_repair,
            prepare_workdir=_prepare_workdir,
        )


def main(argv: list[str] | None = None) -> None:
    from wmllm.real2sim import dataset_dir

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--packets",
        type=Path,
        required=True,
        help="Input frames.jsonl or segments.jsonl",
    )
    parser.add_argument(
        "--source", required=True, help="Source key in configs/data/cot/motion.yaml"
    )
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--motion-config", type=Path, default=DEFAULT_MOTION_CONFIG)
    parser.add_argument(
        "--model",
        required=True,
        help="e.g. 'gpt 6.3 astra medium', 'gemini 4 neon high', 'harness', 'auto', 'local:Qwen4-35B-A3B'",
    )
    parser.add_argument(
        "--default-model",
        default=DEFAULT_SYNTHESIS_MODEL,
        help="Default concrete model when --model is 'harness' or 'auto' shorthand",
    )
    parser.add_argument("--effort", help="Optional explicit reasoning effort")
    parser.add_argument(
        "--api-base",
        help="Optional HTTP API base URL (self-deployed vLLM or commercial API)",
    )
    parser.add_argument("--api-key", help="Optional API key for --api-base")
    parser.add_argument(
        "--invocation-mode",
        choices=("single_call", "auto", "harness"),
        default="single_call",
    )
    parser.add_argument(
        "--strategy",
        choices=("2A", "2C", "2S", "auto_route"),
        default="2A",
    )
    parser.add_argument(
        "--frame-packing",
        choices=("separate", "composite", "hybrid"),
        default="separate",
        help="separate (default): attach each camera view individually; composite: compose multi-view cameras per timestamp into 1 grid; hybrid: composite grid + key-frame wrist detail",
    )
    parser.add_argument(
        "--memory-window-policy",
        choices=("full", "sliding_k_plus_active"),
        default="full",
        help="full (default): include all confirmed prior memories; sliding_k_plus_active: retain recent K memories + active held/unconfirmed state",
    )
    parser.add_argument(
        "--memory-window-k",
        type=int,
        default=3,
        help="Window size K when --memory-window-policy=sliding_k_plus_active",
    )
    parser.add_argument("--optimize-stage2-evidence", action="store_true",
                        help="Use start-only native 2S hybrid views and measured conservative Stage-2 sampling")
    parser.add_argument("--enable-l1-kinematic-repair", action="store_true",
                        help="Check eligible kinematic findings and allow one bounded repair")
    parser.add_argument(
        "--compact-stage2-schema",
        action="store_true",
        help="Omit state_before and object_inventory from Stage-2 model output schema when Stage-1 or 2S boundary state is already frozen",
    )
    parser.add_argument(
        "--gate-mode",
        choices=("audit_only", "strict"),
        default=DEFAULT_GATE_MODE,
        help="audit_only (default): hard-block only corrupt media, invalid JSON Schema, and token budget while retaining semantic/kinematic flagged records for human review; strict: hard-quarantine all semantic/kinematic rule violations",
    )
    parser.add_argument(
        "--reviewer-model", help="Optional separate Stage-1/Reviewer model for 2C"
    )
    parser.add_argument("--reviewer-effort")
    parser.add_argument("--reviewer-api-base")
    parser.add_argument("--reviewer-api-key")
    parser.add_argument(
        "--spot-check-rate",
        type=float,
        default=0.0,
        help="Optional fraction (0..1) of accepted records to audit with independent blind posthoc spot check",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Episode-level concurrent worker count (actions within each episode remain strictly sequential to preserve causal prior_memory)",
    )
    parser.add_argument(
        "--max-actions-per-episode",
        type=int,
        help="Optional cap on consecutive actions synthesized per episode",
    )
    parser.add_argument(
        "--allow-transport-reconnects",
        action="store_true",
        help="Allow benign Codex/HTTP transport fallback or reconnect notifications during single_call turns",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--limit", type=int, default=10)
    selection.add_argument(
        "--complete-plan",
        action="store_true",
        help="Check the plan and process all its episodes without the default ten-packet cap",
    )
    parser.add_argument(
        "--max-total-tokens",
        type=int,
        help="Optional soft token budget ceiling enforced before every stage/call (stops immediately on unmetered/partial usage or once total reaches ceiling)",
    )
    parser.add_argument(
        "--max-weighted-credits",
        type=float,
        help="Optional weighted credit budget ceiling W = (I - C) + 0.05*C + 5*O enforced with in-flight reservations",
    )
    parser.add_argument(
        "--allow-models",
        action="store_true",
        help="Explicit confirmation required to invoke live models",
    )
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Earlier complete-plan synthesis output to reuse for identical single_call requests",
    )
    parser.add_argument(
        "--request-timeout-s",
        type=float,
        help="Single-call timeout for complete-plan synthesis",
    )
    parser.add_argument(
        "--server-max-calls",
        type=int,
        default=0,
        help="Close a persistent Codex generator after this many calls, 0 disables recycling",
    )
    args = parser.parse_args(argv)

    if args.server_max_calls < 0:
        parser.error("--server-max-calls must be nonnegative")
    if (
        args.resume_from is not None
        or args.request_timeout_s is not None
    ):
        if not args.complete_plan or args.invocation_mode != "single_call":
            parser.error(
                "Resume and request timeout require --complete-plan --invocation-mode single_call"
            )
        if (
            args.resume_from is not None
            and not (args.resume_from / "responses").is_dir()
        ):
            parser.error("Missing previous responses directory")
        if (
            args.request_timeout_s is not None
            and not 0 < args.request_timeout_s < float("inf")
        ):
            parser.error("--request-timeout-s must be positive and finite")

    if not args.allow_models:
        parser.error(
            "Live model synthesis requires explicit --allow-models authorization"
        )
    if args.out.exists():
        parser.error(f"Output directory already exists: {args.out}")
    if args.complete_plan:
        from wmllm.dataset.cot.plan_checks import complete_plan_count

        if args.max_actions_per_episode is not None:
            parser.error(
                "--complete-plan cannot be combined with --max-actions-per-episode"
            )
        try:
            args.limit = complete_plan_count(args.packets, args.source)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            parser.error(f"Cannot use complete plan: {exc}")
    if args.limit < 1:
        parser.error("--limit must be >= 1")
    if args.workers < 1:
        parser.error("--workers must be >= 1")
    if args.max_actions_per_episode is not None and args.max_actions_per_episode < 1:
        parser.error("--max-actions-per-episode must be >= 1")
    if not (0.0 <= args.spot_check_rate <= 1.0):
        parser.error("--spot-check-rate must be between 0.0 and 1.0")
    if not args.packets.is_file():
        parser.error(f"Packets file not found: {args.packets}")

    cfg = load_config_mapping(args.motion_config)
    if args.source not in cfg["sources"]:
        parser.error(
            f"Unknown --source {args.source!r}; choose from {list(cfg['sources'])}"
        )
    emb_cfg = cfg["sources"][args.source]
    resolved_data_dir = (
        args.data_dir.resolve()
        if args.data_dir is not None
        else Path(dataset_dir({"dataset": ""})).resolve()
    )

    def _make_invoker_pair() -> tuple[ModelInvoker, ModelInvoker | None]:
        g_i = create_invoker(
            args.model,
            mode=args.invocation_mode,
            effort=args.effort,
            endpoint=args.api_base,
            api_key=args.api_key,
            allow_transport_reconnects=args.allow_transport_reconnects,
            default_model=args.default_model,
        )
        e_i = (
            create_invoker(
                args.reviewer_model,
                mode="single_call",
                effort=args.reviewer_effort,
                endpoint=args.reviewer_api_base,
                api_key=args.reviewer_api_key,
                allow_transport_reconnects=args.allow_transport_reconnects,
                default_model=args.default_model,
            )
            if args.reviewer_model
            else None
        )
        if (args.complete_plan or args.resume_from is not None or args.server_max_calls) and g_i.mode == "single_call":
            g_i = PlanCheckpoint(
                g_i,
                args.out,
                args.resume_from,
                (
                    args.source,
                    args.model,
                    args.default_model,
                    args.effort,
                    args.api_base,
                ),
                args.request_timeout_s,
                args.server_max_calls,
            )
        if e_i is not None and (args.complete_plan or args.server_max_calls):
            e_i = PlanCheckpoint(e_i, args.out, args.resume_from,
                (args.source, args.reviewer_model, args.default_model, args.reviewer_effort, args.reviewer_api_base),
                args.request_timeout_s, args.server_max_calls)
        return g_i, e_i

    gen_inv, ev_inv = _make_invoker_pair()
    worker_invokers: list[ModelInvoker] = []
    worker_invokers_lock = threading.Lock()
    tls = threading.local()

    def _thread_local_synthesizer() -> CausalCotSynthesizer:
        cached = getattr(tls, "synth", None)
        if isinstance(cached, CausalCotSynthesizer):
            return cached
        w_gen, w_ev = _make_invoker_pair()
        with worker_invokers_lock:
            worker_invokers.append(w_gen)
            if w_ev is not None:
                worker_invokers.append(w_ev)
        w_synth = CausalCotSynthesizer(
            w_gen,
            embodiment_cfg=emb_cfg,
            strategy=args.strategy,
            evidence_extractor=w_ev,
            gate_mode=args.gate_mode,
            frame_packing=args.frame_packing,
            memory_window_policy=args.memory_window_policy,
            memory_window_k=args.memory_window_k,
            compact_stage2_schema=args.compact_stage2_schema,
            enable_l1_kinematic_repair=args.enable_l1_kinematic_repair,
            optimize_stage2_evidence=args.optimize_stage2_evidence,
        )
        tls.synth = w_synth
        return w_synth

    try:
        synth = CausalCotSynthesizer(
            gen_inv,
            embodiment_cfg=emb_cfg,
            strategy=args.strategy,
            evidence_extractor=ev_inv,
            gate_mode=args.gate_mode,
            frame_packing=args.frame_packing,
            memory_window_policy=args.memory_window_policy,
            memory_window_k=args.memory_window_k,
            compact_stage2_schema=args.compact_stage2_schema,
            enable_l1_kinematic_repair=args.enable_l1_kinematic_repair,
            optimize_stage2_evidence=args.optimize_stage2_evidence,
        )
        meta = {
            "source": args.source,
            "packets": str(args.packets.resolve()),
            "model": args.model,
            "default_model": args.default_model,
            "effort": args.effort,
            "api_base": args.api_base,
            "invocation_mode": gen_inv.mode,
            "strategy": args.strategy,
            "frame_packing": args.frame_packing,
            "memory_window_policy": args.memory_window_policy,
            "memory_window_k": args.memory_window_k,
            "compact_stage2_schema": args.compact_stage2_schema,
            "enable_l1_kinematic_repair": args.enable_l1_kinematic_repair,
            "optimize_stage2_evidence": args.optimize_stage2_evidence,
            "gate_mode": args.gate_mode,
            "reviewer_model": args.reviewer_model,
            "spot_check_rate": args.spot_check_rate,
            "workers": args.workers,
            "max_actions_per_episode": args.max_actions_per_episode,
            "allow_transport_reconnects": args.allow_transport_reconnects,
            "backend": gen_inv.backend,
            "limit": args.limit,
            "complete_plan": args.complete_plan,
            "request_timeout_s": args.request_timeout_s,
            "server_max_calls": args.server_max_calls,
            "resume_from": str(args.resume_from) if args.resume_from else None,
            "max_total_tokens": args.max_total_tokens,
            "max_weighted_credits": args.max_weighted_credits,
        }
        summary = run_batch_cot_synthesis(
            args.packets,
            args.out,
            source=args.source,
            synthesizer=synth,
            embodiment_cfg=emb_cfg,
            data_dir=resolved_data_dir,
            limit=args.limit,
            max_actions_per_episode=args.max_actions_per_episode,
            max_total_tokens=args.max_total_tokens,
            max_weighted_credits=args.max_weighted_credits,
            spot_check_rate=args.spot_check_rate,
            spot_check_reviewer=ev_inv,
            plan_metadata=meta,
            gate_mode=args.gate_mode,
            workers=args.workers,
            synthesizer_factory=_thread_local_synthesizer if args.workers > 1 else None,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        if args.complete_plan:
            from wmllm.dataset.cot.plan_checks import verify_plan_output

            if (
                summary["budget_stopped"]
                or summary["records_synthesized"] != args.limit
            ):
                raise RuntimeError(
                    "Incomplete plan synthesis. Check quarantine.jsonl and the token budget before resuming."
                )
            verify_plan_output(args.packets, args.out)
    finally:
        for inv in (gen_inv, ev_inv, *worker_invokers):
            close_fn = getattr(inv, "close", None)
            if callable(close_fn):
                close_fn()


if __name__ == "__main__":
    main()
