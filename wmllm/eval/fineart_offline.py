"""Pure objective offline quantitative action evaluation for FineART FAST.

Reports strictly parameter-free, industry-standard physical & protocol metrics
(Parse Rate, Kinematic Violation Rate, 1-Step Pos L2 / Chunk ADE / Chunk FDE in mm,
Relative Error Reduction vs Zero-Motion, 3D Direction Cosine, Exact SO(3) Geodesic
Rotation Error in deg, Gripper L1 & Open/Close/Hold 3-Class Macro-F1, Active-Arm
Accuracy, Step Count MAE, and TTFT / Latency).

All RL reward shaping and GRPO group scoring live separately in `wmllm.reward`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import html
import json
import math
import threading
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from wmllm.api.protocol import FineARTEeDeltaProtocol, ParseError
from wmllm.api.types import CameraFrame, TaskSpec, ThinkMode
from wmllm.dataset.fineart_fast import CAMERAS
from wmllm.env.offline_fineart import (
    OfflineFineARTEnvBackend,
    convert_fineart_reference_to_unit,
    discover_fineart_robot_prompt,
    task_spec_from_fineart_row,
)
from wmllm.workflow.context import ContextBudget, ContextWindow

from .client import (
    OpenAICompatiblePolicyClient,
    PolicyCallStats,
    PolicyClient,
    PolicyResponse,
    StaticWaitPolicyClient,
    _ThreadLocalHistoryMixin,
    encode_camera_frame_data_url,
)

_GRIP_CLASSES = ("close", "hold", "open")
discover_robot_prompt = discover_fineart_robot_prompt


def compute_manifest_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def coerce_fineart_task(
    task_or_row: TaskSpec | dict[str, Any],
    *,
    task_id: str = "fineart_sample",
    anchor_dir: str | Path | None = None,
) -> TaskSpec:
    """Accept a `TaskSpec`, a serialized `TaskSpec` dict, or a raw FineART JSONL row."""
    if isinstance(task_or_row, TaskSpec):
        return task_or_row
    if not isinstance(task_or_row, dict):
        raise TypeError(f"Expected TaskSpec or dict, got {type(task_or_row).__name__}")
    if "task_id" in task_or_row and "init_kwargs" in task_or_row:
        return TaskSpec.from_dict(task_or_row)
    if "messages" in task_or_row and "images" in task_or_row:
        return task_spec_from_fineart_row(
            task_or_row, task_id=task_id, anchor_dir=anchor_dir
        )
    raise ValueError("Unrecognized FineART task/row dict schema")


def load_task_manifest(path: str | Path, *, limit: int | None = None) -> list[TaskSpec]:
    manifest_path = Path(path)
    tasks: list[TaskSpec] = []
    with manifest_path.open("r", encoding="utf-8") as reader:
        for idx, line in enumerate(reader):
            if not line.strip():
                continue
            tasks.append(coerce_fineart_task(json.loads(line), task_id=f"manifest_{idx:05d}"))
            if limit is not None and len(tasks) >= limit:
                break
    if not tasks:
        raise ValueError(f"No TaskSpec entries found in {manifest_path}")
    return tasks


class OracleFineARTPolicyClient(_ThreadLocalHistoryMixin):
    """Ground-truth reference policy client (converts GT unit to target unit) for self-tests."""

    model_name = "baseline:oracle_gt"

    def __init__(self, tasks: Sequence[TaskSpec], *, position_unit: str = "cm") -> None:
        self._init_history()
        self.position_unit = position_unit
        self._lock = threading.Lock()
        self._tls_task = threading.local()
        self._ordered_answers = [
            convert_fineart_reference_to_unit(
                t.init_kwargs["reference_response"],
                source_unit=str(t.init_kwargs.get("source_position_unit", "mm")),
                target_unit=position_unit,
            )
            for t in tasks
        ]
        self._cursor = 0

    def bind_sample_index(self, sample_index: int) -> None:
        self._tls_task.sample_index = sample_index

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        frames: Sequence[CameraFrame] = (),
        turn_index: int = 1,
    ) -> PolicyResponse:
        del messages, frames, turn_index
        bound_idx: int | None = getattr(self._tls_task, "sample_index", None)
        if bound_idx is not None:
            self._tls_task.sample_index = None
            text = self._ordered_answers[bound_idx]
        else:
            with self._lock:
                idx = min(self._cursor, len(self._ordered_answers) - 1)
                self._cursor += 1
                text = self._ordered_answers[idx]
        stats = PolicyCallStats(latency_ms=0.0, ttft_ms=0.0, prompt_tokens=0, completion_tokens=0)
        self._record_stats(stats)
        return PolicyResponse(text=text, stats=stats)

    def __call__(
        self,
        messages: list[dict[str, str]],
        frames: list[CameraFrame],
        turn_index: int,
    ) -> str:
        return self.generate(messages, frames, turn_index).text


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return float(sorted_vals[0])
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _dist_stats(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    ordered = sorted(float(v) for v in values)
    return {
        "mean": round(sum(ordered) / len(ordered), 4),
        "median": round(_percentile(ordered, 0.50), 4),
        "p95": round(_percentile(ordered, 0.95), 4),
    }


def _compute_grip_sign_f1(
    pairs: Sequence[tuple[str, str]],
) -> tuple[float | None, float | None, dict[str, float]]:
    if not pairs:
        return None, None, {}
    correct = sum(1 for pred, ref in pairs if pred == ref)
    accuracy = round(correct / len(pairs), 6)
    per_class: dict[str, float] = {}
    active_f1s: list[float] = []
    for cls in _GRIP_CLASSES:
        tp = sum(1 for pred, ref in pairs if pred == cls and ref == cls)
        fp = sum(1 for pred, ref in pairs if pred == cls and ref != cls)
        fn = sum(1 for pred, ref in pairs if pred != cls and ref == cls)
        denom = 2 * tp + fp + fn
        f1 = 1.0 if denom == 0 else (2.0 * tp) / denom
        per_class[cls] = round(f1, 6)
        if (tp + fn) > 0 or (tp + fp) > 0:
            active_f1s.append(f1)
    macro_f1 = round(sum(active_f1s) / len(active_f1s), 6) if active_f1s else 1.0
    return accuracy, macro_f1, per_class


def aggregate_sample_records(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate sample-level offline evaluation records into parameter-free physical stats."""
    n_total = len(records)
    if n_total == 0:
        raise ValueError("Cannot aggregate empty evaluation records")

    parsed_recs = [r for r in records if r["parse_ok"]]
    n_parsed = len(parsed_recs)
    n_transport_err = sum(1 for r in records if r.get("transport_error") is not None)

    first_pos = [r["metrics"]["first_pos_l2_mm"] for r in parsed_recs]
    ade_pos = [r["metrics"]["chunk_pos_ade_mm"] for r in parsed_recs]
    fde_pos = [r["metrics"]["chunk_pos_fde_mm"] for r in parsed_recs]
    zero_ade_pos = [r["metrics"]["zero_pos_ade_mm"] for r in parsed_recs]
    cos_sims = [
        r["metrics"]["active_dir_cos_sim"]
        for r in parsed_recs
        if r["metrics"].get("active_dir_cos_sim") is not None
    ]

    first_rot = [r["metrics"]["first_rot_so3_deg"] for r in parsed_recs]
    ade_rot = [r["metrics"]["chunk_rot_so3_ade_deg"] for r in parsed_recs]
    fde_rot = [r["metrics"]["chunk_rot_so3_fde_deg"] for r in parsed_recs]

    first_grip = [r["metrics"]["first_grip_l1_mm"] for r in parsed_recs]
    ade_grip = [r["metrics"]["chunk_grip_ade_mm"] for r in parsed_recs]
    fde_grip = [r["metrics"]["chunk_grip_fde_mm"] for r in parsed_recs]

    in_bounds_count = sum(1 for r in parsed_recs if r["metrics"]["carriage_in_bounds"])
    carriage_in_bounds_rate = (in_bounds_count / n_parsed) if n_parsed else 0.0
    carriage_violation_rate = (1.0 - carriage_in_bounds_rate) if n_parsed else 0.0

    grip_pairs: list[tuple[str, str]] = []
    for rec in parsed_recs:
        sign_map = rec["metrics"].get("grip_sign_pairs") or {}
        for arm in ("left", "right"):
            if arm in sign_map:
                grip_pairs.append((sign_map[arm]["pred"], sign_map[arm]["ref"]))
    grip_acc, grip_macro_f1, grip_class_f1 = _compute_grip_sign_f1(grip_pairs)
    grip_exact_rate = (
        round(sum(1 for r in parsed_recs if r["metrics"]["grip_action_exact"]) / n_parsed, 6)
        if n_parsed
        else None
    )

    arm_acc = (
        round(sum(r["metrics"]["active_arm_accuracy"] for r in parsed_recs) / n_parsed, 6)
        if n_parsed
        else None
    )
    arm_exact_rate = (
        round(sum(1 for r in parsed_recs if r["metrics"]["active_arm_exact"]) / n_parsed, 6)
        if n_parsed
        else None
    )
    zero_collapse_rate = (
        round(sum(1 for r in parsed_recs if r["metrics"]["zero_motion_collapse"]) / n_parsed, 6)
        if n_parsed
        else None
    )

    step_diffs = [r["metrics"]["step_count_diff"] for r in parsed_recs]
    progress_f1s = [
        r["metrics"]["progress_token_f1"]
        for r in parsed_recs
        if r["metrics"].get("progress_token_f1") is not None
    ]

    # Dimensionless error reduction relative to zero-motion on parsed samples:
    #   1.0 = exact match (0 error), 0.0 = equal to zero-motion, < 0.0 = worse than standing still
    sum_zero_pos = sum(zero_ade_pos)
    pos_ade_reduction = (
        round(1.0 - (sum(ade_pos) / sum_zero_pos), 6)
        if n_parsed and sum_zero_pos > 1e-6
        else None
    )

    latencies = [
        r["call_stats"]["latency_ms"]
        for r in records
        if r.get("call_stats") and r["call_stats"].get("latency_ms") is not None
    ]
    ttfts = [
        r["call_stats"]["ttft_ms"]
        for r in records
        if r.get("call_stats") and r["call_stats"].get("ttft_ms") is not None
    ]
    total_retries = sum(
        int((r.get("call_stats") or {}).get("retries", 0)) for r in records
    )

    return {
        "num_samples": n_total,
        "num_parsed": n_parsed,
        "num_transport_errors": n_transport_err,
        "parse_success_rate": round(n_parsed / n_total, 6),
        "carriage_in_bounds_rate": round(carriage_in_bounds_rate, 6),
        "carriage_violation_rate": round(carriage_violation_rate, 6),
        "first_pos_l2_mm": _dist_stats(first_pos),
        "chunk_pos_ade_mm": _dist_stats(ade_pos),
        "chunk_pos_fde_mm": _dist_stats(fde_pos),
        "pos_ade_reduction_vs_zero_motion": pos_ade_reduction,
        "active_dir_cos_sim_mean": (
            round(sum(cos_sims) / len(cos_sims), 6) if cos_sims else None
        ),
        "first_rot_so3_deg": _dist_stats(first_rot),
        "chunk_rot_so3_ade_deg": _dist_stats(ade_rot),
        "chunk_rot_so3_fde_deg": _dist_stats(fde_rot),
        "first_grip_l1_mm": _dist_stats(first_grip),
        "chunk_grip_ade_mm": _dist_stats(ade_grip),
        "chunk_grip_fde_mm": _dist_stats(fde_grip),
        "grip_action_accuracy": grip_acc,
        "grip_action_exact_rate": grip_exact_rate,
        "grip_action_macro_f1": grip_macro_f1,
        "grip_action_per_class_f1": grip_class_f1,
        "active_arm_accuracy": arm_acc,
        "active_arm_exact_rate": arm_exact_rate,
        "zero_motion_collapse_rate": zero_collapse_rate,
        "step_count_mae": (
            round(sum(step_diffs) / len(step_diffs), 4) if step_diffs else None
        ),
        "step_count_exact_rate": (
            round(sum(1 for d in step_diffs if d == 0) / len(step_diffs), 6)
            if step_diffs
            else None
        ),
        "progress_token_f1_mean": (
            round(sum(progress_f1s) / len(progress_f1s), 6) if progress_f1s else None
        ),
        "latency_ms": _dist_stats(latencies),
        "ttft_ms": _dist_stats(ttfts),
        "total_retries": total_retries,
    }


class FineARTOfflineEvaluator:
    """Pure objective evaluator for FineART FAST tasks (callable in-memory or with file export)."""

    def __init__(
        self,
        *,
        position_unit: str = "cm",
        allow_null_progress: bool = True,
        robot_prompt: str | None = None,
        robot_prompt_file: str | Path | None = None,
        think_mode: ThinkMode | str = ThinkMode.FAST,
        anchor_dir: str | Path | None = None,
    ) -> None:
        self.position_unit = position_unit
        self.allow_null_progress = allow_null_progress
        self.think_mode = ThinkMode(think_mode)
        self.anchor_dir = anchor_dir
        resolved_prompt = robot_prompt
        if resolved_prompt is None and robot_prompt_file is not None:
            resolved_prompt = Path(robot_prompt_file).read_text(encoding="utf-8")
        self.robot_prompt = resolved_prompt
        self.protocol = FineARTEeDeltaProtocol(
            position_unit=position_unit,
            allow_null_progress=allow_null_progress,
            robot_prompt=resolved_prompt,
        )

    def _protocol_for_tasks(
        self,
        tasks: Sequence[TaskSpec],
        manifest_path: Path | None = None,
    ) -> FineARTEeDeltaProtocol:
        if self.robot_prompt is not None:
            return self.protocol
        discovered = discover_fineart_robot_prompt(manifest_path, tasks)
        if discovered is None:
            return self.protocol
        return FineARTEeDeltaProtocol(
            position_unit=self.position_unit,
            allow_null_progress=self.allow_null_progress,
            robot_prompt=discovered,
        )

    def build_prompt(
        self,
        task_or_row: TaskSpec | dict[str, Any],
    ) -> tuple[list[dict[str, str]], list[CameraFrame]]:
        """Render exact SFT/RL chat messages and ordered CameraFrames for one sample."""
        task = coerce_fineart_task(task_or_row, anchor_dir=self.anchor_dir)
        proto = self._protocol_for_tasks((task,))
        backend = OfflineFineARTEnvBackend()
        obs = backend.reset(task)
        budget = ContextBudget(max_turns=1, think_mode=self.think_mode)
        window = ContextWindow(proto.render_system(think_mode=self.think_mode), budget)
        user_text = proto.render_user(task, obs, turn=1)
        window.push_observation(user_text, obs.frames)
        return window.build_model_inputs()

    def evaluate_response(
        self,
        task_or_row: TaskSpec | dict[str, Any],
        raw_response: str,
        *,
        sample_index: int = 0,
    ) -> dict[str, Any]:
        """Compute pure objective physical metrics for one raw model response."""
        task = coerce_fineart_task(
            task_or_row, task_id=f"sample_{sample_index:04d}", anchor_dir=self.anchor_dir
        )
        proto = self._protocol_for_tasks((task,))
        return _evaluate_one_sample(
            sample_index=sample_index,
            task=task,
            policy=lambda _m, _f, _t: raw_response,
            protocol=proto,
            think_mode=self.think_mode,
        )

    def evaluate(
        self,
        tasks: Sequence[TaskSpec | dict[str, Any]],
        policy: PolicyClient,
        *,
        out_dir: str | Path | None = None,
        manifest_path: str | Path | None = None,
        manifest_sha256: str | None = None,
        concurrency: int = 8,
        top_k_badcases: int = 16,
        thumb_max_edge: int = 240,
        include_predictions: bool = False,
    ) -> dict[str, Any]:
        """Run batch offline evaluation; writes JSONL/JSON/HTML only when `out_dir` is set."""
        normalized_tasks = [
            coerce_fineart_task(t, task_id=f"sample_{idx:04d}", anchor_dir=self.anchor_dir)
            for idx, t in enumerate(tasks)
        ]
        return evaluate_fineart_offline(
            normalized_tasks,
            policy,
            out_dir=out_dir,
            manifest_path=manifest_path,
            manifest_sha256=manifest_sha256,
            robot_prompt=self.robot_prompt,
            position_unit=self.position_unit,
            allow_null_progress=self.allow_null_progress,
            think_mode=self.think_mode,
            concurrency=concurrency,
            top_k_badcases=top_k_badcases,
            thumb_max_edge=thumb_max_edge,
            include_predictions=include_predictions,
        )


def _evaluate_one_sample(
    sample_index: int,
    task: TaskSpec,
    policy: Any,
    protocol: FineARTEeDeltaProtocol,
    think_mode: ThinkMode,
) -> dict[str, Any]:
    backend = OfflineFineARTEnvBackend()
    obs = backend.reset(task)
    budget = ContextBudget(max_turns=1, think_mode=think_mode)
    window = ContextWindow(protocol.render_system(think_mode=think_mode), budget)
    user_text = protocol.render_user(task, obs, turn=1)
    window.push_observation(user_text, obs.frames)
    messages, frames = window.build_model_inputs()

    bind_idx = getattr(policy, "bind_sample_index", None)
    if callable(bind_idx):
        bind_idx(sample_index)

    reset_history = getattr(policy, "reset_thread_stats", None)
    if callable(reset_history):
        reset_history()

    try:
        raw_response = policy(messages, frames, 1)
    except Exception as exc:
        transport_error = f"{type(exc).__name__}: {exc}"
        pop_stats = getattr(policy, "pop_thread_stats", None)
        stats_list = pop_stats() if callable(pop_stats) else []
        last_stats = (
            stats_list[-1].to_dict()
            if stats_list
            else PolicyCallStats(latency_ms=0.0, error=transport_error).to_dict()
        )
        return {
            "sample_index": sample_index,
            "task_id": task.task_id,
            "instruction": task.instruction,
            "episode_id": task.metadata.get("episode_id"),
            "parse_ok": False,
            "parse_error": None,
            "transport_error": transport_error,
            "raw_response": "",
            "predicted_action": None,
            "reference_response": task.init_kwargs.get("reference_response"),
            "initial_state": task.init_kwargs.get("state"),
            "images": task.init_kwargs.get("images"),
            "metrics": None,
            "call_stats": last_stats,
        }

    pop_stats = getattr(policy, "pop_thread_stats", None)
    stats_list = pop_stats() if callable(pop_stats) else []
    call_stats = (
        stats_list[-1].to_dict()
        if stats_list
        else PolicyCallStats(latency_ms=0.0).to_dict()
    )

    parse_error: str | None = None
    action = None
    try:
        action = protocol.parse_response(raw_response, think_mode=think_mode)
    except ParseError as exc:
        parse_error = str(exc)

    metrics = None
    if action is not None:
        outcome = backend.step(action)
        metrics = outcome.info

    return {
        "sample_index": sample_index,
        "task_id": task.task_id,
        "instruction": task.instruction,
        "episode_id": task.metadata.get("episode_id"),
        "parse_ok": action is not None,
        "parse_error": parse_error,
        "transport_error": None,
        "raw_response": raw_response,
        "predicted_action": None if action is None else action.to_dict(),
        "reference_response": task.init_kwargs.get("reference_response"),
        "initial_state": task.init_kwargs.get("state"),
        "images": task.init_kwargs.get("images"),
        "metrics": metrics,
        "call_stats": call_stats,
    }


def _run_batch(
    tasks: Sequence[TaskSpec],
    policy: PolicyClient,
    protocol: FineARTEeDeltaProtocol,
    think_mode: ThinkMode,
    concurrency: int,
) -> list[dict[str, Any]]:
    if concurrency <= 1 or len(tasks) <= 1:
        return [
            _evaluate_one_sample(idx, task, policy, protocol, think_mode)
            for idx, task in enumerate(tasks)
        ]

    ordered: list[dict[str, Any] | None] = [None] * len(tasks)
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        future_to_idx = {
            pool.submit(_evaluate_one_sample, idx, task, policy, protocol, think_mode): idx
            for idx, task in enumerate(tasks)
        }
        for future in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[future]
            ordered[idx] = future.result()
    return [item for item in ordered if item is not None]


def _frame_from_spec_entry(cam_name: str, entry: Any) -> CameraFrame | None:
    if isinstance(entry, str):
        p = Path(entry)
        return CameraFrame(camera=cam_name, path=str(p)) if p.is_file() else None
    if isinstance(entry, dict):
        if entry.get("image_base64"):
            return CameraFrame(
                camera=cam_name,
                image_base64=str(entry["image_base64"]),
                mime_type=str(entry.get("mime_type", "image/jpeg")),
            )
        if entry.get("path") and Path(str(entry["path"])).is_file():
            return CameraFrame(camera=cam_name, path=str(entry["path"]))
    return None


def _safe_thumb_data_url(cam_name: str, entry: Any, max_edge: int = 240) -> str | None:
    frame = _frame_from_spec_entry(cam_name, entry)
    if frame is None:
        return None
    try:
        return encode_camera_frame_data_url(frame, max_image_edge=max_edge, jpeg_quality=72)
    except Exception:
        try:
            return encode_camera_frame_data_url(frame, max_image_edge=None)
        except Exception:
            return None


def _fmt_num(val: float | None, decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def _fmt_pct(val: float | None) -> str:
    if val is None:
        return "—"
    return f"{val * 100.0:.1f}%"


def _pretty_json(raw: Any) -> str:
    if raw is None:
        return "null"
    if isinstance(raw, str):
        try:
            return json.dumps(json.loads(raw), indent=2, ensure_ascii=False)
        except Exception:
            return raw
    return json.dumps(raw, indent=2, ensure_ascii=False)


def render_badcases_html(
    summary: dict[str, Any],
    records: Sequence[dict[str, Any]],
    *,
    top_k_badcases: int = 16,
    top_k_best: int = 3,
    thumb_max_edge: int = 240,
) -> str:
    """Render a 100% self-contained single-file offline HTML badcase report."""
    overall = summary["overall"]
    wait_base = summary["zero_motion_baseline"]
    per_task: dict[str, dict[str, Any]] = summary["per_task"]

    def _badness_key(rec: dict[str, Any]) -> tuple[int, int, int, float]:
        if not rec["parse_ok"]:
            return (1, 1, 1, 1e9)
        m = rec["metrics"]
        oob = 0 if m["carriage_in_bounds"] else 1
        intent_miss = 0 if (m["active_arm_exact"] and m["grip_action_exact"]) else 1
        return (0, oob, intent_miss, float(m["chunk_pos_ade_mm"]))

    ranked_worst = sorted(records, key=_badness_key, reverse=True)[: max(1, top_k_badcases)]
    worst_indices = {r["sample_index"] for r in ranked_worst}
    ranked_best = [
        r
        for r in sorted(
            records,
            key=lambda r: (
                0 if r["parse_ok"] else 1,
                0
                if (
                    r["parse_ok"]
                    and r["metrics"]["carriage_in_bounds"]
                    and r["metrics"]["active_arm_exact"]
                    and r["metrics"]["grip_action_exact"]
                )
                else 1,
                float(r["metrics"]["chunk_pos_ade_mm"]) if r["parse_ok"] else 1e9,
            ),
        )
        if r["sample_index"] not in worst_indices
    ][: max(0, top_k_best)]

    def _metric_card(title: str, main_val: str, sub_val: str) -> str:
        return (
            f'<div class="card"><div class="card-title">{html.escape(title)}</div>'
            f'<div class="card-val">{html.escape(main_val)}</div>'
            f'<div class="card-sub">{html.escape(sub_val)}</div></div>'
        )

    ade_med = (overall.get("chunk_pos_ade_mm") or {}).get("median")
    ade_p95 = (overall.get("chunk_pos_ade_mm") or {}).get("p95")
    wait_ade_med = (wait_base.get("chunk_pos_ade_mm") or {}).get("median")
    p1_med = (overall.get("first_pos_l2_mm") or {}).get("median")
    fde_med = (overall.get("chunk_pos_fde_mm") or {}).get("median")
    rot_med = (overall.get("chunk_rot_so3_ade_deg") or {}).get("median")
    rot_p95 = (overall.get("chunk_rot_so3_ade_deg") or {}).get("p95")
    grip_med = (overall.get("chunk_grip_ade_mm") or {}).get("median")
    lat_med = (overall.get("latency_ms") or {}).get("median")
    ttft_med = (overall.get("ttft_ms") or {}).get("median")

    cards_html = "".join(
        [
            _metric_card(
                "Valid Parse / In-Bounds",
                f"{_fmt_pct(overall['parse_success_rate'])} / {_fmt_pct(overall['carriage_in_bounds_rate'])}",
                f"OOB Violation: {_fmt_pct(overall['carriage_violation_rate'])} | N={overall['num_samples']}",
            ),
            _metric_card(
                "Chunk Pos ADE (Med / P95)",
                f"{_fmt_num(ade_med, 1, ' mm')} / {_fmt_num(ade_p95, 1, ' mm')}",
                f"Zero-Motion Med: {_fmt_num(wait_ade_med, 1, ' mm')}",
            ),
            _metric_card(
                "1-Step L2 / Chunk FDE (Med)",
                f"{_fmt_num(p1_med, 1, ' mm')} / {_fmt_num(fde_med, 1, ' mm')}",
                f"ADE Reduction vs Zero: {_fmt_pct(overall.get('pos_ade_reduction_vs_zero_motion'))}",
            ),
            _metric_card(
                "Direction CosSim / Active Arm",
                f"{_fmt_num(overall.get('active_dir_cos_sim_mean'), 3)} / {_fmt_pct(overall['active_arm_accuracy'])}",
                f"Zero-Motion Collapse: {_fmt_pct(overall['zero_motion_collapse_rate'])}",
            ),
            _metric_card(
                "SO(3) Rot ADE (Med / P95)",
                f"{_fmt_num(rot_med, 1, '°')} / {_fmt_num(rot_p95, 1, '°')}",
                f"Zero-Motion Rot Med: {_fmt_num((wait_base.get('chunk_rot_so3_ade_deg') or {}).get('median'), 1, '°')}",
            ),
            _metric_card(
                "Gripper ADE / 3-Class Macro-F1",
                f"{_fmt_num(grip_med, 2, ' mm')} / {_fmt_num(overall['grip_action_macro_f1'], 3)}",
                f"Grip Sign Acc: {_fmt_pct(overall['grip_action_accuracy'])}",
            ),
            _metric_card(
                "Step Count MAE / Exact",
                f"{_fmt_num(overall['step_count_mae'], 2)} / {_fmt_pct(overall['step_count_exact_rate'])}",
                f"Progress Text F1: {_fmt_num(overall['progress_token_f1_mean'], 3)}",
            ),
            _metric_card(
                "Latency / TTFT (Med)",
                f"{_fmt_num(lat_med, 0, ' ms')} / {_fmt_num(ttft_med, 0, ' ms')}",
                f"Retries: {overall['total_retries']}",
            ),
        ]
    )

    def _task_sort_key(kv: tuple[str, dict[str, Any]]) -> tuple[float, float]:
        st = kv[1]
        ade = (st.get("chunk_pos_ade_mm") or {}).get("median")
        return (float(st["parse_success_rate"]), -(ade if ade is not None else 1e9))

    task_rows: list[str] = []
    for task_name, t_stats in sorted(per_task.items(), key=_task_sort_key):
        t_p1 = (t_stats.get("first_pos_l2_mm") or {}).get("median")
        t_ade = (t_stats.get("chunk_pos_ade_mm") or {}).get("median")
        t_fde = (t_stats.get("chunk_pos_fde_mm") or {}).get("median")
        t_rot = (t_stats.get("chunk_rot_so3_ade_deg") or {}).get("median")
        t_grip = (t_stats.get("chunk_grip_ade_mm") or {}).get("median")
        task_rows.append(
            "<tr>"
            f"<td>{html.escape(task_name)}</td>"
            f"<td>{t_stats['num_samples']}</td>"
            f"<td>{_fmt_pct(t_stats['parse_success_rate'])}</td>"
            f"<td>{_fmt_pct(t_stats['carriage_violation_rate'])}</td>"
            f"<td>{_fmt_num(t_p1, 1, ' mm')}</td>"
            f"<td>{_fmt_num(t_ade, 1, ' mm')}</td>"
            f"<td>{_fmt_num(t_fde, 1, ' mm')}</td>"
            f"<td>{_fmt_num(t_rot, 1, '°')}</td>"
            f"<td>{_fmt_num(t_grip, 2, ' mm')}</td>"
            f"<td>{_fmt_num(t_stats['grip_action_macro_f1'], 3)}</td>"
            "</tr>"
        )

    def _render_case(rec: dict[str, Any], tag: str, tag_cls: str) -> str:
        images = rec.get("images") or []
        cam_cells: list[str] = []
        for idx, (cam_key, cam_label) in enumerate(CAMERAS):
            entry = images[idx] if idx < len(images) else None
            url = _safe_thumb_data_url(cam_key, entry, max_edge=thumb_max_edge)
            if url:
                img_html = f'<img src="{url}" alt="{html.escape(cam_key)}" loading="lazy" />'
            else:
                img_html = '<div class="img-missing">Image unavailable</div>'
            cam_cells.append(
                f'<div class="cam-box">{img_html}<div class="cam-cap">{html.escape(cam_label)}</div></div>'
            )

        m = rec.get("metrics") or {}
        if not rec["parse_ok"]:
            err_msg = rec.get("transport_error") or rec.get("parse_error") or "Unknown parse failure"
            badges = f'<span class="badge badge-err">Parse Failed: {html.escape(str(err_msg))}</span>'
        else:
            oob_badge = (
                ""
                if m.get("carriage_in_bounds", True)
                else '<span class="badge badge-err">Carriage Out-of-Bounds</span>'
            )
            badges = (
                f'{oob_badge}'
                f'<span class="badge">1-Step={m.get("first_pos_l2_mm", 0.0):.1f} mm</span>'
                f'<span class="badge">ADE={m.get("chunk_pos_ade_mm", 0.0):.1f} mm</span>'
                f'<span class="badge">FDE={m.get("chunk_pos_fde_mm", 0.0):.1f} mm</span>'
                f'<span class="badge">SO(3)={m.get("chunk_rot_so3_ade_deg", 0.0):.1f}°</span>'
                f'<span class="badge">Grip ADE={m.get("chunk_grip_ade_mm", 0.0):.2f} mm</span>'
                f'<span class="badge">steps={m.get("pred_steps")}/{m.get("ref_steps")}</span>'
            )

        gt_pretty = html.escape(_pretty_json(rec.get("reference_response")))
        pred_raw = html.escape(rec.get("raw_response") or "<empty>")
        state_pretty = html.escape(json.dumps(rec.get("initial_state") or {}, ensure_ascii=False))
        ep_label = rec.get("episode_id") or "n/a"

        return (
            f'<section class="case-card">'
            f'<div class="case-head">'
            f'<div><span class="tag {tag_cls}">{html.escape(tag)}</span> '
            f'<strong>#{rec["sample_index"]} · {html.escape(rec["instruction"])}</strong> '
            f'<span class="muted">({html.escape(rec["task_id"])}, ep={html.escape(str(ep_label))})</span></div>'
            f'<div class="badges">{badges}</div>'
            f'</div>'
            f'<div class="cam-grid">{"".join(cam_cells)}</div>'
            f'<div class="state-bar"><strong>Initial State (mm):</strong> <code>{state_pretty}</code></div>'
            f'<div class="diff-grid">'
            f'<div><div class="col-title">Expert Reference Action (source mm)</div><pre>{gt_pretty}</pre></div>'
            f'<div><div class="col-title">Model Raw Output ({html.escape(summary["position_unit"])})</div><pre>{pred_raw}</pre></div>'
            f'</div>'
            f'</section>'
        )

    worst_html = "".join(
        _render_case(rec, f"Badcase #{rank}", "tag-bad")
        for rank, rec in enumerate(ranked_worst, 1)
    )
    best_html = "".join(
        _render_case(rec, f"Lowest-ADE #{rank}", "tag-good")
        for rank, rec in enumerate(ranked_best, 1)
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>FineART Offline Action Eval · {html.escape(summary['model_name'])}</title>
<style>
  :root {{
    --bg: #f8fafc; --surface: #ffffff; --border: #e2e8f0; --text: #0f172a;
    --muted: #64748b; --accent: #1d4ed8; --bad: #b91c1c; --bad-bg: #fef2f2;
    --good: #15803d; --good-bg: #f0fdf4;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0; padding: 24px 32px; background: var(--bg); color: var(--text);
    font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
  }}
  header {{ margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px; font-size: 22px; }}
  h2 {{ margin: 28px 0 12px; font-size: 17px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .meta {{ color: var(--muted); font-size: 13px; }}
  .cards {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }}
  .card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 12px 14px; }}
  .card-title {{ font-size: 12px; color: var(--muted); text-transform: uppercase; letter-spacing: 0.03em; }}
  .card-val {{ font-size: 20px; font-weight: 700; margin: 4px 0; }}
  .card-sub {{ font-size: 12px; color: var(--muted); }}
  table {{ width: 100%; border-collapse: collapse; background: var(--surface); border: 1px solid var(--border); font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid var(--border); text-align: left; }}
  th {{ background: #f1f5f9; font-weight: 600; }}
  .case-card {{ background: var(--surface); border: 1px solid var(--border); border-radius: 8px; padding: 14px; margin-bottom: 16px; }}
  .case-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 8px; margin-bottom: 10px; }}
  .muted {{ color: var(--muted); font-size: 12px; }}
  .tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
  .tag-bad {{ background: var(--bad-bg); color: var(--bad); }}
  .tag-good {{ background: var(--good-bg); color: var(--good); }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 6px; }}
  .badge {{ background: #f1f5f9; border: 1px solid var(--border); border-radius: 4px; padding: 2px 7px; font-size: 12px; }}
  .badge-err {{ background: var(--bad-bg); color: var(--bad); border-color: #fecaca; font-weight: 600; }}
  .cam-grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 10px; }}
  .cam-box {{ border: 1px solid var(--border); border-radius: 6px; overflow: hidden; background: #0f172a; text-align: center; }}
  .cam-box img {{ width: 100%; height: 150px; object-fit: contain; display: block; }}
  .img-missing {{ height: 150px; display: flex; align-items: center; justify-content: center; color: #94a3b8; font-size: 12px; }}
  .cam-cap {{ background: #f8fafc; color: var(--muted); font-size: 11px; padding: 3px 6px; border-top: 1px solid var(--border); }}
  .state-bar {{ font-size: 12px; background: #f8fafc; border: 1px solid var(--border); border-radius: 4px; padding: 6px 8px; margin-bottom: 10px; overflow-x: auto; }}
  .diff-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
  .col-title {{ font-size: 12px; font-weight: 600; color: var(--muted); margin-bottom: 4px; }}
  pre {{ margin: 0; padding: 10px; background: #0f172a; color: #e2e8f0; border-radius: 6px; font-size: 12px; overflow-x: auto; max-height: 240px; }}
</style>
</head>
<body>
<header>
  <h1>FineART Offline Open-Loop Quantitative Action Evaluation</h1>
  <div class="meta">
    Model: <strong>{html.escape(summary['model_name'])}</strong> ·
    Mode: <code>{html.escape(summary['think_mode'])}</code> ·
    Unit: <code>{html.escape(summary['position_unit'])}</code> ·
    Samples: <strong>{summary['num_samples']}</strong> ·
    Manifest SHA256: <code>{html.escape(summary['manifest_sha256'][:16])}…</code> ·
    Generated: {html.escape(summary['timestamp_utc'])}
  </div>
</header>

<div class="cards">{cards_html}</div>

<h2>Per-Task Physical Error Breakdown (Sorted by Lowest Parse Rate / Highest ADE)</h2>
<table>
  <thead>
    <tr>
      <th>Task</th><th>N</th><th>Parse</th><th>OOB</th>
      <th>1-Step L2</th><th>Chunk ADE</th><th>Chunk FDE</th>
      <th>SO(3) ADE</th><th>Grip ADE</th><th>Grip F1</th>
    </tr>
  </thead>
  <tbody>{"".join(task_rows)}</tbody>
</table>

<h2>Top-{len(ranked_worst)} Badcases</h2>
{worst_html}

<h2>Lowest-Error Reference Cases ({len(ranked_best)})</h2>
{best_html}
</body>
</html>
"""


def evaluate_fineart_offline(
    tasks: Sequence[TaskSpec],
    policy: PolicyClient,
    *,
    out_dir: str | Path | None = None,
    manifest_path: str | Path | None = None,
    manifest_sha256: str | None = None,
    robot_prompt: str | None = None,
    position_unit: str = "cm",
    allow_null_progress: bool = True,
    think_mode: ThinkMode = ThinkMode.FAST,
    concurrency: int = 8,
    top_k_badcases: int = 16,
    thumb_max_edge: int = 240,
    include_predictions: bool = False,
) -> dict[str, Any]:
    """Run pure objective FineART offline evaluation (writes disk files only if `out_dir` is set)."""
    if not tasks:
        raise ValueError("evaluate_fineart_offline requires at least one TaskSpec")

    m_path = Path(manifest_path) if manifest_path is not None else None
    resolved_sha = (
        manifest_sha256
        if manifest_sha256 is not None
        else (
            compute_manifest_sha256(m_path)
            if m_path is not None and m_path.is_file()
            else hashlib.sha256(
                json.dumps([t.to_dict() for t in tasks], sort_keys=True).encode("utf-8")
            ).hexdigest()
        )
    )
    resolved_prompt = (
        robot_prompt
        if robot_prompt is not None
        else discover_fineart_robot_prompt(m_path, tasks)
    )
    protocol = FineARTEeDeltaProtocol(
        position_unit=position_unit,
        allow_null_progress=allow_null_progress,
        robot_prompt=resolved_prompt,
    )

    records = _run_batch(tasks, policy, protocol, think_mode, concurrency=concurrency)
    wait_records = _run_batch(
        tasks, StaticWaitPolicyClient(), protocol, ThinkMode.FAST, concurrency=1
    )

    overall = aggregate_sample_records(records)
    wait_summary = aggregate_sample_records(wait_records)

    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_task[rec["instruction"]].append(rec)
    per_task = {
        task_name: aggregate_sample_records(task_recs)
        for task_name, task_recs in sorted(by_task.items())
    }

    summary: dict[str, Any] = {
        "suite": "fineart_offline",
        "model_name": policy.model_name,
        "think_mode": think_mode.value,
        "position_unit": position_unit,
        "allow_null_progress": allow_null_progress,
        "has_structured_robot_prompt": resolved_prompt is not None,
        "manifest_path": str(m_path) if m_path is not None else None,
        "manifest_sha256": resolved_sha,
        "num_samples": len(records),
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "overall": overall,
        "zero_motion_baseline": wait_summary,
        "per_task": per_task,
    }

    if out_dir is not None:
        out_root = Path(out_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        for pred_fname in ("predictions.jsonl", "fineart_offline_predictions.jsonl"):
            predictions_path = out_root / pred_fname
            with predictions_path.open("w", encoding="utf-8") as writer:
                for rec in records:
                    writer.write(json.dumps(rec, ensure_ascii=False) + "\n")

        summary_txt = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
        (out_root / "summary.json").write_text(summary_txt, encoding="utf-8")
        (out_root / "fineart_offline_summary.json").write_text(summary_txt, encoding="utf-8")

        html_path = out_root / "badcases.html"
        html_path.write_text(
            render_badcases_html(
                summary,
                records,
                top_k_badcases=top_k_badcases,
                thumb_max_edge=thumb_max_edge,
            ),
            encoding="utf-8",
        )

    if include_predictions:
        return {**summary, "predictions": records}
    return summary


def build_arg_parser(prog: str | None = None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Run pure objective FineART offline quantitative action evaluation.",
    )
    parser.add_argument("--manifest", required=True, help="Path to FineART TaskSpec JSONL manifest.")
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Output directory for predictions/summary/HTML (omit for stdout-only run).",
    )
    parser.add_argument(
        "--base-url",
        default=None,
        help="OpenAI-compatible server base URL (e.g. http://127.0.0.1:30000/v1). Omit when --policy=all_wait|oracle.",
    )
    parser.add_argument("--model", "--model-name", dest="model", default="Qwen3.5-9B", help="Served model identifier.")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument(
        "--policy",
        choices=("openai", "all_wait", "oracle"),
        default="openai",
        help="Policy client (`openai` HTTP endpoint, `all_wait` zero-motion baseline, or `oracle` GT self-test).",
    )
    parser.add_argument("--think-mode", choices=("fast", "slow_short", "slow_free", "slow"), default="fast")
    parser.add_argument("--position-unit", choices=("cm", "mm"), default="cm")
    parser.add_argument(
        "--disallow-null-progress",
        dest="allow_null_progress",
        action="store_false",
        default=True,
        help="Reject null progress in prompt and response parsing.",
    )
    parser.add_argument("--robot-prompt-file", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max-tokens", type=int, default=512)
    parser.add_argument("--timeout-s", type=float, default=90.0)
    parser.add_argument("--max-retries", type=int, default=2)
    parser.add_argument("--max-image-edge", type=int, default=None)
    parser.add_argument("--no-stream", action="store_true")
    parser.add_argument("--top-k-badcases", type=int, default=16)
    return parser


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    parser = build_arg_parser(prog=prog)
    args = parser.parse_args(argv)

    think_mode = ThinkMode(args.think_mode)
    manifest_path = Path(args.manifest).resolve()
    tasks = load_task_manifest(manifest_path, limit=args.limit)
    robot_prompt = discover_fineart_robot_prompt(
        manifest_path, tasks, args.robot_prompt_file
    )

    if args.policy == "all_wait":
        client: PolicyClient = StaticWaitPolicyClient()
    elif args.policy == "oracle":
        client = OracleFineARTPolicyClient(tasks, position_unit=args.position_unit)
    else:
        if not args.base_url:
            raise SystemExit("--base-url is required when --policy=openai")
        eff_max_tokens = max(args.max_tokens, 1024) if think_mode != ThinkMode.FAST else args.max_tokens
        client = OpenAICompatiblePolicyClient(
            base_url=args.base_url,
            model_name=args.model,
            api_key=args.api_key,
            think_mode=think_mode,
            temperature=args.temperature,
            max_tokens=eff_max_tokens,
            timeout_s=args.timeout_s,
            max_retries=args.max_retries,
            stream=not args.no_stream,
            max_image_edge=args.max_image_edge,
        )

    manifest_sha = compute_manifest_sha256(manifest_path) if args.limit is None else None
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    summary = evaluate_fineart_offline(
        tasks,
        client,
        out_dir=out_dir,
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha,
        robot_prompt=robot_prompt,
        position_unit=args.position_unit,
        allow_null_progress=args.allow_null_progress,
        think_mode=think_mode,
        concurrency=args.concurrency,
        top_k_badcases=args.top_k_badcases,
    )
    ov = summary["overall"]
    compact = {
        "model_name": summary["model_name"],
        "num_samples": summary["num_samples"],
        "manifest_sha256": summary["manifest_sha256"],
        "parse_success_rate": ov["parse_success_rate"],
        "carriage_violation_rate": ov["carriage_violation_rate"],
        "first_pos_l2_mm": ov["first_pos_l2_mm"],
        "chunk_pos_ade_mm": ov["chunk_pos_ade_mm"],
        "chunk_pos_fde_mm": ov["chunk_pos_fde_mm"],
        "pos_ade_reduction_vs_zero_motion": ov["pos_ade_reduction_vs_zero_motion"],
        "active_dir_cos_sim_mean": ov["active_dir_cos_sim_mean"],
        "chunk_rot_so3_ade_deg": ov["chunk_rot_so3_ade_deg"],
        "chunk_grip_ade_mm": ov["chunk_grip_ade_mm"],
        "grip_action_macro_f1": ov["grip_action_macro_f1"],
        "active_arm_accuracy": ov["active_arm_accuracy"],
        "latency_ms": ov["latency_ms"],
        "ttft_ms": ov["ttft_ms"],
    }
    print(json.dumps(compact, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
