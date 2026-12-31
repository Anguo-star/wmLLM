"""CLI for the fixed 200-trajectory pilot. Use run_episode_pilot.sh to set the adapter paths."""

import argparse
import json
import os
import re
import signal
import threading
import time
from collections import Counter
from contextlib import ExitStack
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import pilot_batch
from discrete.storage import save
from pilot_runtime import MODEL, ROTATION, TIMEOUT, error_kind
from pilot_tasks import verify_result

from tools.data.episode_pilot_discrete import discrete_episode
from wmllm.agent.backends import create_invoker
from wmllm.agent.backends.invoke import is_valid_single_call_usage
from wmllm.dataset.cot import episode as ep
from wmllm.dataset.cot.core.codec import file_sha256
from wmllm.dataset.cot.core.contracts import require
from wmllm.dataset.cot.core.request_size import (
    MAX_TOKENS,
    TARGET_TOKENS,
    estimate_input,
    request_class,
)
from wmllm.dataset.cot.core.scheduling import InvokerPool, schedule, timed_out
from wmllm.dataset.cot.ingest.video_cache import CachedVideo, VideoReader
from wmllm.dataset.cot.plan_checkpoint import rotating_invoker
from wmllm.dataset.cot.validation.episode_rules import scan_idle_ranges, validate_plan

ROOT = Path("work/episode_pilot_200").resolve()
PREVIOUS = pilot_batch.WORK / "cot_pilot_200_live_v1"
CASES = PREVIOUS / "cases"
AB = ROOT.parent / "episode_ab_W001/attempt2/recovered"


def read(path):
    return json.loads(path.read_bytes())


def check_own(job, info):
    directory = ROOT / "cases" / job["id"]
    require(
        info["case"] == job["id"] and info["source"] == job["source"], "Case mismatch"
    )
    path = (directory / info["file"]).resolve()
    require(
        path.is_relative_to(directory.resolve())
        and file_sha256(path) == info["sha256"],
        "Output changed",
    )
    if job["kind"] == "discrete":
        verify_result(job, directory, info)
    else:
        bundle = ep.verify_seal(path.parent)
        require(
            bundle.episode == job["episode_id"]
            and bundle.action_count == info["count"] > 0,
            "Wrong episode seal",
        )


def load_inputs():
    jobs, canary, ordered, _, specs, orig = pilot_batch.load()
    require(
        {**orig, "mode": "live"} == read(PREVIOUS / "run.json"),
        "Pilot input or model drift",
    )
    done, records = {}, {}
    for source, s in specs.items():
        data = Path(s["data_dir"])
        profile, rows = ep.episode_inputs(
            source=source,
            index=Path(s["episodes_jsonl"]),
            data_dir=data,
            motion_path=Path(s["motion_config"]),
            policy=ep.EPISODE_CONFIG,
            overrides={},
            episodes=None,
            limit=None,
        )
        for row in rows:
            records[source, row["episode_id"]] = (data, profile, row)
    for job in jobs:
        case = job["id"]
        prev = CASES / case
        current = ROOT / "cases" / case / "complete.json"
        if (prev / "complete.json").is_file():
            info = read(prev / "complete.json")
            verify_result(job, prev, info)
            done[case] = {
                "origin": "prior",
                "count": info["count"],
                "path": str(prev / info["file"]),
            }
        elif case == "W001":
            info = read(AB / "summary.json")["episodes"][0]
            bundle = ep.verify_seal(AB / info["directory"] / "sealed" / info["digest"])
            require(
                bundle.episode == job["episode_id"]
                and read(bundle.directory / "batch.json")["source"] == job["source"],
                "Wrong W001",
            )
            done[case] = {
                "origin": "experiment",
                "count": bundle.action_count,
                "path": str(bundle.directory / "actions.jsonl"),
            }
        elif current.is_file():
            info = read(current)
            check_own(job, info)
            done[case] = {
                "origin": "episode",
                "count": info["count"],
                "path": str(current.parent / info["file"]),
            }
    remaining = [r for r in canary + ordered if r["id"] not in done]
    require(
        len(done) + len(remaining) == 200
        and len({r["id"] for r in remaining}) == len(remaining),
        "Incomplete selection",
    )
    return (
        jobs,
        remaining,
        done,
        records,
        {
            "pilot": orig,
            "policy": file_sha256(ep.EPISODE_CONFIG),
            "model_self_check": False,
            "tiered_repair": True,
            "stage": "annotate",
            "actions_per_unit": 4,
            "discrete": "frozen_pre_grouped_post_v1",
        },
    )


class Paused(Exception):
    pass


class Run:
    def __init__(self, options, done):
        self.options = options
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.id = str(time.time_ns())
        self.started = time.time()
        self.log = ROOT / f"events-{self.id}.jsonl"
        self.pause = ROOT / ("pause-" + self.id)
        self.done = done
        self.active = {}
        self.errors = {}
        self.stats = Counter()
        self.previous_usage = Counter()
        for path in ROOT.glob("session-*.json"):
            previous = read(path)
            self.previous_usage.update(previous["session"])
            # Older coordinators logged cancelled queue entries as failed calls.
            log = ROOT / f"events-{previous['run']}.jsonl"
            if previous["state"] == "paused" and log.exists():
                with log.open() as stream:
                    cancelled = sum(
                        '"detail":"Episode batch stopped"' in line for line in stream
                    )
                self.previous_usage["failed"] -= cancelled
                self.previous_usage["cancelled"] += cancelled
        self.stages = Counter()
        self.by_case = Counter()
        self.old = len(done)
        self.reason = ""

    def event(self, case, status, stage=None, **data):
        with self.lock:
            if stage:
                if case in self.active:
                    self.active[case] = stage
                if status == "ok":
                    self.stats["calls"] += 1
                    self.stats["tokens"] += data["tokens"]
                    self.stats["reconnects"] += data["reconnects"]
                    self.by_case[case] += data["tokens"]
                    self.stages[stage] += 1
                elif status in ("replayed", "failed"):
                    self.stats[status] += 1
            with self.log.open("ab") as f:
                f.write(
                    ep.json_bytes(
                        dict(
                            time=time.time(),
                            case=case,
                            status=status,
                            stage=stage,
                            **data,
                        )
                    )
                )

    def halt(self, reason):
        self.reason = reason
        self.stop.set()

    def progress(self, snapshot):
        if self.pause.exists():
            self.halt("operator pause")
        if self.stop.is_set():
            self.pool.stop()
        with self.lock:
            state = snapshot["state"]
            if self.stop.is_set():
                state = "stopping" if self.active else "paused"
            elif state == "completed" and len(self.done) != 200:
                state = "incomplete"
            obj = dict(
                run=self.id,
                pid=os.getpid(),
                started=self.started,
                updated=time.time(),
                state=state,
                reason=self.reason,
                complete=len(self.done),
                prior=self.old,
                new=len(self.done) - self.old,
                actions=sum(s["count"] for s in self.done.values()),
                remaining=200 - len(self.done),
                active=dict(self.active),
                failures=dict(self.errors),
                session=dict(self.stats),
                cumulative=dict(self.previous_usage + self.stats),
                planning_budget={
                    "target": self.options.plan_target_tokens,
                    "limit": self.options.plan_max_tokens,
                },
                stage_calls=dict(self.stages),
                case_tokens=dict(self.by_case),
                **self.pool.current(),
            )
            save(ROOT / "progress.json", obj)
            save(ROOT / "index.json", self.done)
            if state != "running":
                save(ROOT / f"session-{self.id}.json", obj)

    def process(self, job, audit, width):
        if self.stop.is_set():
            raise Paused()
        case = job["id"]
        folder = ROOT / "cases" / case
        folder.mkdir(parents=True, exist_ok=True)
        with self.lock:
            self.active[case] = "loading"
        self.event(case, "started")
        try:
            client = Client(self, case)
            if job["kind"] == "continuous":
                key = (job["source"], job["episode_id"])
                path, n, flags = continuous(
                    job, folder, client, self.records[key], width
                )
            else:
                path, n, flags = discrete_episode(job, folder, client, CASES)
            info = {
                "case": case,
                "source": job["source"],
                "count": n,
                "review": flags,
                "file": str(path.relative_to(folder)),
                "sha256": file_sha256(path),
            }
            check_own(job, info)
            save(folder / "complete.json", info)
            with self.lock:
                self.done[case] = {"origin": "episode", "count": n, "path": str(path)}
            self.event(case, "complete", actions=n)
            return {"status": "complete", "case": case}
        except Exception as e:
            if self.stop.is_set():
                raise Paused() from e
            info = {"error": type(e).__name__, "message": str(e)[:600]}
            save(folder / f"failure-{self.id}.json", info)
            with self.lock:
                self.errors[case] = info
            self.event(case, "quarantined", **info)
            return {"status": "quarantined", "case": case}
        finally:
            with self.lock:
                del self.active[case]


class Client:
    backend = "codex_app_server"
    mode = "single_call"

    def __init__(self, run, case):
        self.run = run
        self.case = case

    def replay(self, request, result):
        self.run.event(self.case, "replayed", request.schema_name)

    def invoke(self, request):
        run = self.run
        stage = request.schema_name
        require(
            stage not in ("episode_self_check", "episode_compact_self_check"),
            "Self-check disabled",
        )
        request = replace(request, timeout_s=TIMEOUT)
        estimated = estimate_input(request)
        size = request_class(estimated)
        for attempt in range(3):
            if run.stop.is_set():
                raise Paused()
            run.event(
                self.case,
                "queued",
                stage,
                attempt=attempt,
                estimated_input=estimated,
                size=size,
                images=len(request.frames),
            )
            t = time.monotonic()

            def send(client, t=t):
                run.event(
                    self.case, "admitted", stage, wait_s=round(time.monotonic() - t, 3)
                )
                return client.invoke(request)

            try:
                result = run.pool.call(send, request=request)
                valid, tokens = is_valid_single_call_usage(result.usage)
                require(valid, "Missing usage for live call")
            except Exception as e:
                if run.stop.is_set() and str(e) == "Episode batch stopped":
                    raise Paused() from e
                kind = error_kind(e)
                run.event(self.case, "failed", stage, kind=kind, detail=str(e)[:300])
                if kind == "halt":
                    run.halt("authentication or quota error")
                if timed_out(e) and stage in (
                    "episode_plan",
                    "episode_unit",
                    "episode_repair",
                    "episode_self_check",
                    "discrete_episode_unit_v1",
                ):
                    # Return control to the window or unit splitter immediately.
                    raise
                if attempt == 2 or kind not in ("transient", "throttle"):
                    raise
                run.stop.wait((15 if kind == "throttle" else 3) * (attempt + 1))
            else:
                run.event(
                    self.case,
                    "ok",
                    stage,
                    tokens=tokens,
                    input_tokens=result.usage.input_tokens,
                    output_tokens=result.usage.output_tokens,
                    cached=result.usage.cached_input_tokens,
                    seconds=round(result.latency_s, 3),
                    reconnects=result.reconnects,
                    estimated_input=estimated,
                    size=size,
                )
                return result
        raise AssertionError("Unreachable")


def plan_error(folder, packet):
    """Only feed back local timeline diagnostics. Never reuse arbitrary provider text."""
    for path in sorted(folder.glob("failure-*.json")):
        message = read(path)["message"]
        if (
            " in idle range [" in message
            and not (folder / "replan" / "batch.json").exists()
        ):
            # Recheck old idle failures locally before spending a new planning call.
            plans = list(folder.glob("*/plan.json"))
            if len(plans) == 1:
                plan = validate_plan(read(plans[0]), packet.n)
                try:
                    scan_idle_ranges(packet, plan)
                except ValueError:
                    pass
                else:
                    continue
        if re.fullmatch(
            r"Invalid confirmation|Unknown or future object in span|Invalid action continuation"
            r"|Unconfirmed or conflicting reused ID|Conflicting seam objects|Invalid inventory remapping"
            r"|Gap or overlap at frame \d+|Overlapping or unsorted intervals|Incomplete coverage"
            r"|Object visibility outside window|Episode has no actions|Unmatched planning seam"
            r"|(?:Unconfirmed passive motion|Active \w+) in idle range \[\d+,\d+\)",
            message,
        ):
            return (
                message
                + ". Replan from the evidence. Each [start, end) uses a null confirm "
                "unless additional settling evidence is needed at end <= confirm < n. "
                "Use only IDs visible by the observation or confirmation frame. "
                "Include active motion and passive settling in the responsible action. "
                "Reserve idle ranges for genuinely stationary intervals."
            )
    return None


def planning_attempt(folder, packet):
    """Give rejected seams one fresh checkpoint, preserving all earlier calls."""
    retry = folder / "replan_seam"
    if not (retry / "batch.json").is_file():
        feedback = plan_error(folder, packet)
        current = folder / "replan" if feedback else folder
        latest = max(folder.glob("failure-*.json"), default=None)
        batch = current / "batch.json"
        # An interruption during a corrected attempt is not a new rejection.
        if (
            latest is None
            or not batch.is_file()
            or latest.stat().st_mtime_ns <= batch.stat().st_mtime_ns
            or read(latest)["message"]
            not in (
                "Conflicting seam objects",
                "Ambiguous inventory mapping",
            )
            or any(current.glob("*/plan.json"))
        ):
            return current, feedback

    return retry, (
        "A previous plan failed cross-window object validation. Replan from the "
        "evidence. Map local objects one-to-one to the existing inventory, using "
        "distinct IDs for distinct items. For an action continuing across a seam, "
        "the first span must use the same ordered object_ids as previous_action "
        "after alias mapping. Keep incidental background objects out of the action. "
        "If the activity genuinely changes at the boundary, mark a new action. "
        "Use only objects visible by the observation or confirmation frame."
    )


def continuous(job, folder, client, record, width):
    data, profile, row = record
    require(row["group"] == job["groupid"], "Wrong episode group")
    packet = ep.load_episode_source(row, data_dir=data, profile=profile)
    # Every attempt shares the same native frames but keeps its own pixel pins.
    frames = folder / "frames"
    folder, feedback = planning_attempt(folder, packet)
    folder.mkdir(exist_ok=True)
    source = ep.episode_view_reader(row, packet, data)
    reader = (
        CachedVideo(source, frames)
        if isinstance(source, VideoReader)
        else lru_cache(maxsize=64)(source)
    )
    batch = ep.EpisodeBatch(
        folder,
        client,
        client.run.model,
        effort="medium",
        model_self_check=False,
        planning_feedback=feedback,
        plan_target_tokens=client.run.options.plan_target_tokens,
        plan_max_tokens=client.run.options.plan_max_tokens,
        tiered_repair=True,
        compact_self_check=False,
        training_allowed=job["use"] == "训练候选",
    )
    try:
        bundle = batch.run(
            packet, reader, workers=client.run.options.units, unit_limit=width
        )
    finally:
        if isinstance(reader, CachedVideo):
            client.run.event(
                job["id"],
                "frame_cache",
                decoded=reader.decoded,
                batches=reader.batches,
                reused=reader.reused,
                hits=reader.hits,
            )
        else:
            reader.cache_clear()
    report = {
        "episode": packet.episode,
        "table": packet.table,
        "status": "sealed",
        "digest": bundle.digest,
        "directory": bundle.directory.parent.parent.name,
    }
    if "native_frame_offset" in packet.locator:
        report["native_frame_offset"] = packet.locator["native_frame_offset"]
        report["native_length"] = row["length"]
    stats = {
        k: getattr(batch.tracker, k)
        for k in (
            "live_calls",
            "live_total_tokens",
            "replayed_calls",
            "replayed_total_tokens",
        )
    }
    save(
        folder / "summary.json",
        {
            "stage": "annotate",
            "data_dir": str(data),
            "status": "sealed",
            "reviewer": None,
            "published": False,
            "episodes": [report],
            "status_counts": {"sealed": 1},
            "budget": stats,
        },
    )
    scan = read(bundle.directory / "scan.json")
    require(not scan["errors"], "Unresolved hard errors")
    return (
        bundle.directory / "actions.jsonl",
        bundle.action_count,
        len(scan["findings"]),
    )


def show():
    path = ROOT / "progress.json"
    if not path.exists():
        print("No episode pilot started.")
        return
    info = read(path)
    obj = {
        k: v for k, v in info.items() if k not in ("active", "failures", "case_tokens")
    }
    obj.update(
        running=len(info["active"]),
        quarantined=len(info["failures"]),
        age_seconds=round(time.time() - info["updated"]),
    )
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def wait_for_retry(run_id):
    """Only follow a cleanly drained batch, never a pause, crash or replacement."""
    while True:
        info = read(ROOT / "progress.json")
        if (
            info["run"] != run_id
            or info["reason"]
            or (ROOT / f"pause-{run_id}").exists()
        ):
            return False
        if info["state"] not in ("running", "incomplete"):
            return False
        if info["state"] == "incomplete":
            try:
                with ep.exclusive(ROOT):
                    return bool(info["failures"])
            except BlockingIOError:
                pass
        else:
            try:
                os.kill(info["pid"], 0)
            except ProcessLookupError:
                if read(ROOT / "progress.json")["state"] != "incomplete":
                    return False
        time.sleep(5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for flag in ("preview", "allow-models", "status", "pause"):
        mode.add_argument("--" + flag, action="store_true")
    parser.add_argument("--max-active", type=int, default=80)
    parser.add_argument("--units", type=int, default=16)
    parser.add_argument("--initial-slots", type=int, default=8)
    parser.add_argument("--slots", type=int, default=24)
    parser.add_argument("--plan-target-tokens", type=int, default=TARGET_TOKENS)
    parser.add_argument("--plan-max-tokens", type=int, default=MAX_TOKENS)
    parser.add_argument(
        "--retry-after", type=int, help="Retry once after this run drains"
    )
    args = parser.parse_args()
    if args.retry_after is not None:
        if not args.allow_models:
            parser.error("--retry-after requires --allow-models")
        if not wait_for_retry(str(args.retry_after)):
            return
    if args.status:
        show()
        return
    if args.pause:
        info = read(ROOT / "progress.json")
        (ROOT / ("pause-" + str(int(info["run"])))).touch()
        return
    require(
        0 < args.initial_slots <= args.slots and min(args.units, args.max_active) > 0,
        "Bad concurrency",
    )
    require(
        0 < args.plan_target_tokens <= args.plan_max_tokens, "Invalid planning budget"
    )
    jobs, remaining, done, records, config = load_inputs()
    print(
        json.dumps(
            {
                "total": len(jobs),
                "verified": len(done),
                "remaining": len(remaining),
                "pending": Counter(j["source"] for j in remaining),
                "settings": vars(args),
            },
            indent=2,
        )
    )
    if args.preview or not remaining:
        return
    with ep.exclusive(ROOT), ExitStack() as stack:
        if args.retry_after is not None:
            prior = read(ROOT / "progress.json")
            if (
                prior["run"] != str(args.retry_after)
                or (ROOT / f"pause-{args.retry_after}").exists()
                or prior["state"] != "incomplete"
                or {job["id"] for job in remaining} != set(prior["failures"])
            ):
                return
        ep.pin(ROOT / "config.json", ep.json_bytes(config))
        run = Run(args, done)
        run.records = records

        def factory():
            transport = create_invoker(
                MODEL, mode="single_call", allow_transport_reconnects=True
            )
            stack.callback(transport.close)
            require(transport.backend == Client.backend, "Unexpected backend")
            run.model = transport.default_model
            return rotating_invoker(transport, ROTATION)

        run.pool = InvokerPool(
            factory(),
            factory,
            slots=args.slots,
            initial_slots=args.initial_slots,
            gap=0.0,
        )
        for sig in (signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, lambda *a: run.halt("signal"))
        run.progress({"state": "running"})
        try:
            schedule(
                remaining,
                run.process,
                lambda row: print(row, flush=True),
                max_active=args.max_active,
                authors=args.max_active,
                reviewers=1,
                pool=run.pool,
                progress=run.progress,
            )
        except Paused:
            run.progress({"state": "paused"})
        show()
        if len(run.done) != 200:
            raise SystemExit(2)


if __name__ == "__main__":
    main()
