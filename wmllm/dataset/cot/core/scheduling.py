"""Bounded scheduling for whole episodes and their single-call model transports."""

from __future__ import annotations

import re
import threading
import time
from collections import Counter, deque
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass

from .contracts import BudgetExceededError, require
from .request_size import estimate_input, request_class


class ModelUnavailable(RuntimeError):
    """An adaptive batch can isolate a transient failure without repeating a call."""


def timed_out(exc):
    if isinstance(exc, ModelUnavailable) and exc.__cause__ is not None:
        exc = exc.__cause__
    return isinstance(exc, TimeoutError) or (
        isinstance(exc, RuntimeError)
        and bool(
            re.search(r"\btimed out\b|\btimeout\b|HTTP 408", str(exc), re.IGNORECASE)
        )
    )


class InvokerPool:
    """One lease per live call. Replay and queued work use no budget reservations."""

    def __init__(self, first, factory, *, slots, initial_slots, gap):
        require(
            1 <= initial_slots <= slots and 0 <= gap < float("inf"),
            "Invalid pool limits",
        )
        self.backend, self.mode = first.backend, first.mode
        self.factory = factory
        self.slots = slots
        self.limit = initial_slots
        self.adaptive = initial_slots < slots
        self.gap = gap
        self._condition = threading.Condition()
        self._idle = [first]
        self._queue = deque()
        self._busy = Counter()
        self._caps = {}
        self._successes = Counter()
        self._cuts = Counter()
        self._active = 0
        self._next_start = 0.0
        self._stopped = False
        self._budget_error = None
        self._healthy = self._transient = 0
        self._peak = self._increases = self._decreases = 0
        self._wait_seconds = 0.0

    def stats(self):
        with self._condition:
            return {
                "peak_slots": self._peak,
                "final_slots": self.limit,
                "slot_increases": self._increases,
                "slot_decreases": self._decreases,
                "queue_seconds": round(self._wait_seconds, 3),
                "class_decreases": dict(self._cuts),
            }

    def current(self):
        with self._condition:
            return {
                "active_slots": self._active,
                "slot_limit": self.limit,
                "waiting_calls": len(self._queue),
                "peak_slots": self._peak,
                "heavy_share": self._heavy_share(),
                "heavy_borrowed": max(0, self._busy["heavy"] - self._heavy_share()),
                "active_by_class": dict(self._busy),
                "waiting_by_class": dict(Counter(k for _, k in self._queue)),
                "class_limits": {
                    k: self._capacity(k) for k in ("light", "normal", "heavy")
                },
            }

    def stop(self, budget_error=None):
        with self._condition:
            if budget_error is not None:
                self._budget_error = str(budget_error)
            self._stopped = True
            self._condition.notify_all()

    def _heavy_share(self):
        return max(1, self.limit // 4)

    def _capacity(self, kind):
        # A timeout or reconnect imposes a hard cap even when slots are idle.
        return min(self.limit, self._caps.get(kind, self.limit))

    def _next_ticket(self):
        """FIFO within the heavy share. Lend spare slots only after shorter calls."""
        borrower = None
        for ticket in self._queue:
            kind = ticket[1]
            if self._busy[kind] >= self._capacity(kind):
                continue
            if kind == "heavy" and self._busy[kind] >= self._heavy_share():
                if borrower is None:
                    borrower = ticket
                continue
            return ticket
        return borrower

    def _acquire(self, kind):
        start = time.monotonic()
        ticket = (object(), kind)
        with self._condition:
            self._queue.append(ticket)
            try:
                while True:
                    if self._stopped:
                        if self._budget_error is not None:
                            raise BudgetExceededError(self._budget_error)
                        raise RuntimeError("Episode batch stopped")
                    delay = None
                    if self._active < self.limit and self._next_ticket() is ticket:
                        delay = self._next_start - time.monotonic()
                        if delay <= 0:
                            break
                    self._condition.wait(delay)
                client = self._idle.pop() if self._idle else self.factory()
                now = time.monotonic()
                self._wait_seconds += now - start
                self._next_start = now + self.gap
                self._active += 1
                self._busy[kind] += 1
                self._peak = max(self._peak, self._active)
                return client
            finally:
                self._queue.remove(ticket)
                self._condition.notify_all()

    def _adjust(self, signal, kind):
        if kind != "unclassified":
            if signal == "transient":
                self._successes[kind] = 0
                self._healthy = 0
                cap = self._capacity(kind)
                if cap > 1:
                    self._caps[kind] = max(1, cap // 2)
                    self._cuts[kind] += 1
                return
            if signal == "ok" and kind in self._caps:
                self._successes[kind] += 1
                if self._successes[kind] >= 2 * self._capacity(kind):
                    self._successes[kind] = 0
                    self._caps[kind] += 1
                    if self._caps[kind] >= self.slots:
                        del self._caps[kind]
        # Only increase after two healthy rounds at capacity. Existing calls
        # drain naturally when the new limit is below current occupancy.
        if signal == "ok":
            self._transient = 0
            if self._active >= self.limit and self.limit < self.slots:
                self._healthy += 1
                if self._healthy >= 2 * self.limit:
                    self.limit = min(self.slots, self.limit + 4)
                    self._increases += 1
                    self._healthy = 0
            return
        self._healthy = 0
        self._transient += 1
        if signal == "throttled" or self._transient >= 2:
            self._transient = 0
            if self.limit > 1:
                self.limit = max(1, self.limit // 2)
                self._decreases += 1
            if signal == "throttled":
                self._next_start = max(self._next_start, time.monotonic() + 1)

    def invoke(self, request):
        return self.call(lambda client: client.invoke(request), request=request)

    def call(self, invoke, *, request=None):
        kind = (
            request_class(estimate_input(request))
            if request is not None
            else "unclassified"
        )
        client = self._acquire(kind)
        signal = None
        try:
            result = invoke(client)
            signal = "transient" if getattr(result, "reconnects", 0) else "ok"
            return result
        except BudgetExceededError as exc:
            self.stop(exc)
            raise
        except (RuntimeError, ConnectionError, TimeoutError) as exc:
            if re.search(
                r"\b429\b|rate[ _-]?limit|too many requests", str(exc), re.IGNORECASE
            ):
                signal = "throttled"
            elif (
                isinstance(exc, ConnectionError)
                or timed_out(exc)
                or re.search(
                    r"HTTP (?:transport error|50[234])\b|\breconnecting\b|connection reset",
                    str(exc),
                    re.IGNORECASE,
                )
            ):
                signal = "transient"
            else:
                raise
            if not self.adaptive:
                raise
            raise ModelUnavailable(str(exc)) from exc
        finally:
            with self._condition:
                if signal and (self.adaptive or kind != "unclassified"):
                    self._adjust(signal, kind)
                self._active -= 1
                self._busy[kind] -= 1
                self._idle.append(client)
                self._condition.notify_all()


@dataclass
class PendingAudit:
    bundle: object
    packet: object
    reader: object


def schedule(
    jobs,
    process,
    report,
    *,
    max_active,
    authors,
    reviewers,
    pool=None,
    progress=None,
    unit_slots=None,
):
    """Keep at most max_active loaded episodes, including those waiting for audit."""
    require(
        all(type(n) is int and n > 0 for n in (max_active, authors, reviewers)),
        "Invalid episode concurrency",
    )
    pending = iter(enumerate(jobs))
    running = {}
    ready = deque()
    results = []
    finished = {}
    counts = [0, 0]
    statuses = Counter()
    exhausted = False

    def width():
        available = pool.limit if pool else unit_slots
        return max(1, available // max(1, sum(counts)))

    def publish(state):
        if progress:
            progress(
                {
                    "state": state,
                    "total": len(jobs) if hasattr(jobs, "__len__") else None,
                    "authoring": counts[0],
                    "reviewing": counts[1],
                    "waiting_review": len(ready),
                    "finished": sum(statuses.values()),
                    "status_counts": dict(statuses),
                }
            )

    def launch(index, job, audit=None):
        phase = int(audit is not None)
        counts[phase] += 1
        unit_limit = width if pool or unit_slots else None
        future = executor.submit(process, job, audit, unit_limit)
        running[future] = (index, job, phase)

    with ThreadPoolExecutor(max_workers=max_active) as executor:
        try:
            while True:
                while ready and counts[1] < reviewers:
                    launch(*ready.popleft())
                while (
                    not exhausted
                    and counts[0] < authors
                    and len(running) + len(ready) < max_active
                ):
                    item = next(pending, None)
                    if item is None:
                        exhausted = True
                        break
                    launch(*item)
                if not running:
                    publish("completed")
                    break
                publish("running")
                done, _ = wait(
                    running,
                    timeout=5 if progress else None,
                    return_when=FIRST_COMPLETED,
                )
                for future in done:
                    index, job, phase = running.pop(future)
                    counts[phase] -= 1
                    result = future.result()
                    if isinstance(result, PendingAudit):
                        ready.append((index, job, result))
                    else:
                        statuses[result["status"]] += 1
                        finished[index] = result
                # Only the coordinator writes. Slow earlier jobs never hold a worker.
                while len(results) in finished:
                    row = finished.pop(len(results))
                    report(row)
                    results.append(row)
        except BaseException:
            if pool:
                pool.stop()
            for future in running:
                future.cancel()
            publish("stopping")
            raise
    return results
