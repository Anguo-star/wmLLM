"""Per-call usage validation, reservation and settlement for model invocations."""

from __future__ import annotations

import json
import math
import re
import threading
import time
from contextlib import contextmanager
from copy import copy
from dataclasses import replace
from typing import Any

from wmllm.agent.backends import InvokeRequest, InvokeResult, TokenUsage
from wmllm.agent.backends.invoke import (
    InvalidUsageError,
    is_valid_single_call_usage,
    validate_request_messages_and_frames,
)
from wmllm.dataset.cot.core.codec import utf8_safe_text
from wmllm.dataset.cot.core.contracts import (
    BudgetExceededError,
    ReplayError,
    SessionConflict,
)
from wmllm.dataset.cot.core.scheduling import InvokerPool, ModelUnavailable, timed_out
from wmllm.dataset.cot.plan_checkpoint import PlanCheckpoint, billable_token_counts
from wmllm.dataset.cot.plan_checkpoint import (
    compute_weighted_credits as compute_usage_weighted_credits,
)


def extract_usage_metrics(usage: TokenUsage) -> tuple[int, int, int, bool]:
    """Return `(input_tokens, output_tokens, total_tokens, is_fully_metered)` using `is_valid_single_call_usage` as the single source of truth."""
    is_valid, resolved_total = is_valid_single_call_usage(usage)
    if getattr(usage, "invalid", False):
        return 0, 0, resolved_total, False
    in_tok = (
        max(0, int(usage.input_tokens))
        if isinstance(usage.input_tokens, int)
        and not isinstance(usage.input_tokens, bool)
        else 0
    )
    out_tok = (
        max(0, int(usage.output_tokens))
        if isinstance(usage.output_tokens, int)
        and not isinstance(usage.output_tokens, bool)
        else 0
    )
    if (
        usage.input_tokens is None
        and usage.output_tokens is not None
        and usage.total_tokens is not None
        and is_valid
    ):
        return 0, out_tok, resolved_total, True
    if (
        usage.output_tokens is None
        and usage.input_tokens is not None
        and usage.total_tokens is not None
        and is_valid
    ):
        return in_tok, 0, resolved_total, True
    if usage.input_tokens is None and usage.output_tokens is None:
        return 0, 0, resolved_total, is_valid
    return in_tok, out_tok, resolved_total, is_valid


class TokenBudgetTracker:
    """Thread-safe per-call pre-flight, in-flight reservation, and post-call token/credit budget gate."""

    def __init__(
        self,
        max_total_tokens: int | None,
        *,
        max_weighted_credits: float | None = None,
        require_exact_usage_bound: bool = False,
        parent: TokenBudgetTracker | None = None,
    ) -> None:
        self.max_total_tokens = (
            int(max_total_tokens) if max_total_tokens is not None else None
        )
        self.max_weighted_credits = (
            float(max_weighted_credits) if max_weighted_credits is not None else None
        )
        if self.max_weighted_credits is not None and not (0 < self.max_weighted_credits < math.inf):
            raise ValueError("max_weighted_credits must be positive and finite")
        self._parent = parent
        self.require_exact_usage_bound = require_exact_usage_bound or (
            parent is not None and parent.require_exact_usage_bound
        )
        limits = (self.max_weighted_credits, parent._weighted_limit if parent else None)
        self._weighted_limit = min((v for v in limits if v is not None), default=None)
        self._all_calls_bounded: bool | None = None
        # Parent and descendants share one reentrant lock. Settlement replaces
        # the reservation without exposing a double charge to other workers.
        self._lock = parent._lock if parent else threading.RLock()
        self.input_tokens = 0
        self.cached_input_tokens = 0
        self.output_tokens = 0
        self.total_tokens = 0
        self.weighted_credits = 0.0
        self.calls = 0
        self.unmetered_calls = 0
        self.unmetered_penalty_tokens = 0
        self.max_unmetered_calls = 1
        self.unmetered_call_penalty = 0
        self.live_calls = 0
        self.live_input_tokens = 0
        self.live_cached_input_tokens = 0
        self.live_output_tokens = 0
        self.live_total_tokens = 0
        self.live_weighted_credits = 0.0
        self.replayed_calls = 0
        self.replayed_input_tokens = 0
        self.replayed_cached_input_tokens = 0
        self.replayed_output_tokens = 0
        self.replayed_total_tokens = 0
        self.replayed_weighted_credits = 0.0
        self.in_flight_tokens = 0
        self.in_flight_weighted_credits = 0.0
        self.stopped = False
        self.stop_reason = ""

    @property
    def has_active_budget(self) -> bool:
        return (
            self.max_total_tokens is not None
            or self.max_weighted_credits is not None
        )

    @property
    def has_weighted_budget(self) -> bool:
        return self._weighted_limit is not None

    @property
    def budget_mode(self) -> str:
        if self.has_weighted_budget and self._all_calls_bounded:
            return "hard_weighted_upper_bound"
        if self.has_weighted_budget or self.has_active_budget:
            return "in_flight_reserved_floor_plus_inter_call_gate"
        return "unlimited"

    @staticmethod
    def estimate_min_request_tokens(request: InvokeRequest) -> int:
        text_chars = sum(
            len(str(m.get("content") or "")) for m in (request.messages or ())
        )
        # Conservative minimum token floor: >= 1 token per call, >= 64 tokens per image + text floor
        return max(1, (text_chars // 16) + len(request.frames) * 64)

    def mark_stopped(self, reason: str = "") -> None:
        with self._lock:
            self.stopped = True
            if reason and not self.stop_reason:
                self.stop_reason = reason
            cur_reason = self.stop_reason
        if self._parent is not None:
            self._parent.mark_stopped(reason or cur_reason)

    def reserve_before_call(
        self, request: InvokeRequest, *, usage_bound: tuple[int, int] | None = None
    ) -> tuple[int, float]:
        if usage_bound is not None:
            if not (
                isinstance(usage_bound, tuple) and len(usage_bound) == 2
                and all(type(v) is int and v > 0 for v in usage_bound)
            ):
                self.mark_stopped("backend_invalid_usage_upper_bound")
                raise BudgetExceededError(self.stop_reason)
            inputs, outputs = usage_bound
            tokens, credits = inputs + outputs, float(inputs + 5 * outputs)
        elif self.require_exact_usage_bound:
            self.mark_stopped("backend_missing_enforceable_usage_upper_bound")
            raise BudgetExceededError(self.stop_reason)
        else:
            tokens = self.estimate_min_request_tokens(request)
            credits = float(tokens)
            if self._weighted_limit is not None:
                # App-server turns have no enforceable output cap. Reserve prompt
                # and schema bytes at 3 bytes/token, 512 per image and an output
                # allowance. A small budget can admit one turn above the floor.
                prompt = json.dumps([request.messages, request.schema], ensure_ascii=False)
                inputs = math.ceil(len(prompt.encode("utf-8")) / 3) + 512 * len(request.frames)
                estimate = inputs + 5 * (request.max_tokens or 2048)
                credits = max(credits, min(estimate, self._weighted_limit))
        # A child that rejects its own limit must roll the parent back before
        # a sibling can observe the temporary reservation.
        with self._lock:
            self._reserve(tokens, credits, bounded=usage_bound is not None)
        return tokens, credits

    def _reserve(self, min_floor: int, min_w_floor: float, *, bounded: bool) -> None:
        # All levels must settle exactly the same reservation.
        if self._parent is not None:
            try:
                self._parent._reserve(min_floor, min_w_floor, bounded=bounded)
            except BudgetExceededError as exc:
                with self._lock:
                    self.stopped = True
                    self.stop_reason = self._parent.stop_reason or str(exc)
                raise
        try:
            with self._lock:
                if self.stopped:
                    raise BudgetExceededError(self.stop_reason or "token_budget_stopped")
                # Include rejected preflights, even if they prevented the first call.
                self._all_calls_bounded = bounded and self._all_calls_bounded is not False
                if self.max_total_tokens is not None:
                    eff_used = self.live_total_tokens + self.in_flight_tokens + self.unmetered_penalty_tokens
                    if eff_used >= self.max_total_tokens:
                        self.stopped = True
                        self.stop_reason = (
                            f"consumed_or_reserved_tokens={eff_used} >= max_total_tokens={self.max_total_tokens}"
                        )
                        raise BudgetExceededError(self.stop_reason)
                    if eff_used + min_floor > self.max_total_tokens:
                        self.stopped = True
                        self.stop_reason = (
                            f"remaining_budget={self.max_total_tokens - eff_used} "
                            f"< min_call_floor={min_floor}"
                        )
                        raise BudgetExceededError(self.stop_reason)
                if self.max_weighted_credits is not None:
                    eff_w = self.live_weighted_credits + self.in_flight_weighted_credits
                    if eff_w + min_w_floor > self.max_weighted_credits:
                        self.stopped = True
                        self.stop_reason = (
                            f"remaining_weighted_credits={self.max_weighted_credits - eff_w:.2f} "
                            f"< required_reservation={min_w_floor:.2f}"
                        )
                        raise BudgetExceededError(self.stop_reason)
                self.in_flight_tokens += min_floor
                self.in_flight_weighted_credits += min_w_floor
        except BaseException:
            if self._parent is not None:
                self._parent.release_in_flight(min_floor, min_w_floor)
            raise

    def release_in_flight(self, reserved_tok: int, reserved_w: float) -> None:
        with self._lock:
            self.in_flight_tokens = max(0, self.in_flight_tokens - int(reserved_tok))
            self.in_flight_weighted_credits = max(
                0.0, self.in_flight_weighted_credits - float(reserved_w)
            )
            if self._parent is not None:
                self._parent.release_in_flight(reserved_tok, reserved_w)

    def settle(self, reservation, result, *, replay, bound):
        with self._lock:
            self.record_after_call(result, is_replay=replay)
            if not replay and (self.has_weighted_budget or bound is not None):
                valid, total = is_valid_single_call_usage(result.usage)
                if not valid:
                    self.mark_stopped("unmetered_or_partial_usage_with_active_budget")
                    raise BudgetExceededError(self.stop_reason)
                if bound is not None:
                    # A cache discount must never hide an output overrun.
                    inputs, outputs = billable_token_counts(result.usage, total)
                    if (
                        inputs > bound[0]
                        or outputs > bound[1]
                        or compute_usage_weighted_credits(result.usage) > reservation[1]
                    ):
                        self.mark_stopped("backend_usage_bound_violation")
                        raise BudgetExceededError(self.stop_reason)
            self.release_in_flight(*reservation)

    def check_before_call(self, request: InvokeRequest) -> None:
        res_tok, res_w = self.reserve_before_call(request)
        self.release_in_flight(res_tok, res_w)

    def record_failed_call(
        self, reason: str, *, raise_budget_if_active: bool = False
    ) -> None:
        should_raise = False
        raise_msg = ""
        with self._lock:
            self.calls += 1
            self.live_calls += 1
            self.unmetered_calls += 1
            self.unmetered_penalty_tokens += self.unmetered_call_penalty
            committed = self.live_total_tokens + self.in_flight_tokens + self.unmetered_penalty_tokens
            if self.has_active_budget and (
                raise_budget_if_active
                or self.unmetered_calls >= self.max_unmetered_calls
                or (self.max_total_tokens is not None and committed >= self.max_total_tokens)
            ):
                self.stopped = True
                self.stop_reason = reason
                should_raise = raise_budget_if_active
                raise_msg = self.stop_reason
        if self._parent is not None:
            try:
                self._parent.record_failed_call(
                    reason, raise_budget_if_active=raise_budget_if_active
                )
            except BudgetExceededError as exc:
                with self._lock:
                    self.stopped = True
                    if not self.stop_reason:
                        self.stop_reason = str(exc)
                raise
        if should_raise:
            raise BudgetExceededError(raise_msg)

    def record_after_call(
        self, result: InvokeResult, *, is_replay: bool = False
    ) -> None:
        in_t, out_t, tot_t, metered = extract_usage_metrics(result.usage)
        raw_c = result.usage.cached_input_tokens
        cached_t = (
            min(in_t, max(0, int(raw_c)))
            if isinstance(raw_c, int) and not isinstance(raw_c, bool)
            else 0
        )
        w_cred = compute_usage_weighted_credits(result.usage)
        call_inc = max(1, int(result.attempts or 1))
        with self._lock:
            self.input_tokens += in_t
            self.cached_input_tokens += cached_t
            self.output_tokens += out_t
            self.total_tokens += tot_t
            self.weighted_credits = round(self.weighted_credits + w_cred, 2)
            self.calls += call_inc
            if is_replay:
                self.replayed_calls += call_inc
                self.replayed_input_tokens += in_t
                self.replayed_cached_input_tokens += cached_t
                self.replayed_output_tokens += out_t
                self.replayed_total_tokens += tot_t
                self.replayed_weighted_credits = round(
                    self.replayed_weighted_credits + w_cred, 2
                )
            else:
                self.live_calls += call_inc
                self.live_input_tokens += in_t
                self.live_cached_input_tokens += cached_t
                self.live_output_tokens += out_t
                self.live_total_tokens += tot_t
                self.live_weighted_credits = round(
                    self.live_weighted_credits + w_cred, 2
                )
            if not metered:
                self.unmetered_calls += 1
            if self.has_active_budget and not is_replay:
                if not metered:
                    self.stopped = True
                    self.stop_reason = "unmetered_or_partial_usage_with_active_budget"
                elif (
                    self.max_total_tokens is not None
                    and self.live_total_tokens + self.unmetered_penalty_tokens >= self.max_total_tokens
                ):
                    self.stopped = True
                    self.stop_reason = (
                        f"consumed_tokens={self.live_total_tokens + self.unmetered_penalty_tokens} >= max_total_tokens={self.max_total_tokens}"
                    )
                elif (
                    self.max_weighted_credits is not None
                    and self.live_weighted_credits >= self.max_weighted_credits
                ):
                    self.stopped = True
                    self.stop_reason = (
                        f"consumed_weighted_credits={self.live_weighted_credits:.2f} >= max_weighted_credits={self.max_weighted_credits:.2f}"
                    )
        if self._parent is not None:
            self._parent.record_after_call(result, is_replay=is_replay)
            if self._parent.stopped:
                with self._lock:
                    self.stopped = True
                    if not self.stop_reason:
                        self.stop_reason = self._parent.stop_reason


class BudgetedInvokerProxy:
    """Wrap a `ModelInvoker` (including `AutoEscalateInvoker` sub-legs) with `TokenBudgetTracker` checks."""

    def __init__(self, inner: Any, tracker: TokenBudgetTracker) -> None:
        self._inner = inner
        self._tracker = tracker

    @property
    def backend(self) -> str:
        return str(getattr(self._inner, "backend", "custom"))

    @property
    def mode(self) -> str:
        return str(getattr(self._inner, "mode", "single_call"))

    def invoke(self, request: InvokeRequest) -> InvokeResult:
        # If wrapping an `AutoEscalateInvoker`, gate its `.primary` and `.escalation` legs individually
        primary = getattr(self._inner, "primary", None)
        if primary is not None and not isinstance(primary, BudgetedInvokerProxy):
            # Bind the two legs on a per-invocation copy. Concurrent callers must
            # never see another job's proxy or restore a stale transport.
            scoped = copy(self._inner)
            scoped.primary = BudgetedInvokerProxy(primary, self._tracker)
            escalation = getattr(self._inner, "escalation", None)
            if escalation is not None:
                scoped.escalation = BudgetedInvokerProxy(escalation, self._tracker)
            return scoped.invoke(request)

        validate_request_messages_and_frames(request)
        tracker = self._tracker
        transport = self._inner
        if isinstance(transport, PlanCheckpoint):
            cached = transport.try_replay(request)
            if cached is not None:
                tracker.record_after_call(cached, is_replay=True)
                return cached
            transport = transport.inner
            if isinstance(transport, InvokerPool):

                def invoke_live(client):
                    checkpoint = copy(self._inner)
                    checkpoint.inner = client
                    return self._invoke_live(request, checkpoint, client)

                return transport.call(invoke_live, request=request)
        return self._invoke_live(request, self._inner, transport)

    def _invoke_live(self, request, inner, transport):
        tracker = self._tracker
        bound = None
        if tracker.has_weighted_budget or tracker.require_exact_usage_bound:
            estimate = getattr(transport, "usage_upper_bound", None)
            if callable(estimate):
                bound = estimate(request)
                if bound is None:
                    tracker.mark_stopped("backend_invalid_usage_upper_bound")
                    raise BudgetExceededError(tracker.stop_reason)
        reserved = tracker.reserve_before_call(request, usage_bound=bound)
        settled = False
        try:
            try:
                res = inner.invoke(request)
            except BaseException as exc:
                invalid = isinstance(exc, InvalidUsageError)
                reason = "invalid_usage_payload" if invalid else "unmetered_failed_call"
                # Replace the failed reservation atomically, without charging its floor twice.
                with tracker._lock:
                    tracker.release_in_flight(*reserved)
                    settled = True
                    tracker.record_failed_call(
                        f"{reason}_with_active_budget: {utf8_safe_text(str(exc))}",
                        raise_budget_if_active=invalid,
                    )
                raise
            replay = bool(getattr(inner, "last_call_was_replay", False))
            tracker.settle(reserved, res, replay=replay, bound=bound)
            settled = True
            return res
        finally:
            # Settle all parent/child ledgers before another worker can spend
            # this reservation, even on a timeout or invalid usage.
            if not settled:
                tracker.release_in_flight(*reserved)


@contextmanager
def reduction_checkpoint(checkpoint, request, enabled):
    """Replay the exact split decision, including after an interrupted child call."""
    if not enabled:
        yield
        return
    target = checkpoint.out.parent / "reductions"
    previous = checkpoint.previous
    if target.is_symlink() or (previous and (previous / "reductions").is_symlink()):
        raise ValueError("Linked reduction path")
    if previous and (previous / "reductions").is_dir():
        key = checkpoint.request_digest(request)
        marker = previous / "reductions" / key
        if marker.is_file() and not (previous / "responses" / (key + ".json")).is_file():
            if marker.is_symlink() or marker.stat().st_size:
                raise ValueError("Invalid reduction marker")
            target.mkdir(exist_ok=True, parents=True)
            if marker != target / key:
                (target / key).touch()
            raise TimeoutError("Replay smaller request")
    try:
        yield
    except Exception as exc:
        if timed_out(exc):
            target.mkdir(exist_ok=True, parents=True)
            (target / checkpoint.request_digest(request)).touch()
        raise


class EpisodeCalls:
    """Each call has an independent request and cache scope, with one shared budget."""

    def __init__(self, transport, directory, identity, tracker, *, prior_sessions=None,
                 previous=None, replay_only=False, effort=None):
        self.transport = transport
        self.directory = directory
        self.identity = identity
        self.tracker = tracker
        self.previous = directory if previous is None else previous
        self.replay_only = replay_only
        self.effort = effort
        self._sessions = []
        self._used = None
        if prior_sessions is not None:
            self._used = {row["thread_id"] for row in prior_sessions}
            if (
                not self._used
                or "" in self._used
                or len(self._used) != len(prior_sessions)
            ):
                raise SessionConflict("Missing or reused author thread_id")
        self._lock = threading.Lock()
        for root in {directory, self.previous}:
            responses = root / "responses"
            if root.is_symlink() or responses.is_symlink() or any(p.is_symlink() for p in responses.glob("*")):
                raise ValueError("Linked response path")

    @property
    def sessions(self):
        with self._lock:
            return sorted(
                self._sessions, key=lambda row: (row["role"], row["thread_id"])
            )

    def invoke(self, request):
        return self.invoke_scoped(request, ())

    def invoke_scoped(self, request, scope, *, shrinkable=False, cache_only=False):
        if self.effort and request.effort == "medium":
            request = replace(request, effort=self.effort)
        checkpoint = PlanCheckpoint(
            self.transport,
            self.directory,
            self.previous,
            (*self.identity, *scope),
            None,
        )
        with reduction_checkpoint(checkpoint, request, shrinkable):
            result = self._lookup(checkpoint, request, cache_only)
        # App-server IDs are thread:turn. A new turn in a prior thread is not independent.
        thread = (result.request_id or "").partition(":")[0].strip()
        with self._lock:
            if self._used is not None:
                if not thread or thread in self._used:
                    raise SessionConflict("Missing or reused audit thread_id")
                self._used.add(thread)
            self._sessions.append({"role": request.schema_name, "thread_id": thread})
        return result

    def _lookup(self, checkpoint, request, cache_only):
        if self.replay_only or cache_only:
            try:
                result = checkpoint.try_replay(request)
            except (OSError, ValueError, TypeError) as exc:
                raise ReplayError(f"Invalid cached response for {request.schema_name}") from exc
            if result is None:
                raise ReplayError(f"Missing cached response for {request.schema_name}")
            self.tracker.record_after_call(result, is_replay=True)
        else:
            proxy = BudgetedInvokerProxy(checkpoint, self.tracker)
            for attempt in range(3):
                try:
                    return proxy.invoke(request)
                except (RuntimeError, ConnectionError) as exc:
                    # A standalone CLI pool owns transport retries. The pilot
                    # coordinator already handles these retries for its clients.
                    error = exc.__cause__ if isinstance(exc, ModelUnavailable) else exc
                    recoverable = isinstance(error, ConnectionError) or re.search(
                        r"workspace routing discovery failed|connection (?:reset|closed)|stream disconnected|HTTP 429\b",
                        str(error), re.IGNORECASE,
                    )
                    if (not isinstance(self.transport, InvokerPool) or not recoverable
                        or timed_out(exc) or attempt == 2 or self.tracker.stopped):
                        raise
                    time.sleep(2 ** attempt)
        return result
