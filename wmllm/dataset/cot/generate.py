"""Single-step simulator generation. Replay, export, report and preview are offline."""

from __future__ import annotations

import argparse
import inspect
import json
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack, closing
from functools import lru_cache, partial
from pathlib import Path

from wmllm.agent.backends import create_invoker
from wmllm.agent.backends.model_spec import parse_model_spec

from .annotate.generate import build_request, build_rethink_request, decide
from .core.budget import BudgetedInvokerProxy, TokenBudgetTracker, extract_usage_metrics
from .core.codec import file_sha256, iter_jsonl, write_jsonl
from .core.contracts import BudgetExceededError, ReplayError
from .core.scheduling import InvokerPool
from .plan_checkpoint import PlanCheckpoint, compute_weighted_credits, rotating_invoker
from .sim_adapters import (
    CALIBRATION,
    DEFAULT_ENV,
    adapter_for,
    get_sim_adapter,
    historical_jobs,
)
from .validation.generate import (
    HOLDOUT,
    LEGACY,
    REASONING_VERSION,
    VERSION,
    classify_trajectory,
    feedback_for_next_turn,
    frame_hashes,
    manifest_version,
    request_identity,
    rethink_inputs,
    revision_identity,
)

WORKER = get_sim_adapter().worker_module
DEFAULTS = {
    "workers": 1,
    "slots": 1,
    "initial_slots": 1,
    "allow_transport_reconnects": False,
    "server_max_calls": 6,
    "max_steps_per_turn": 16,
    "max_turns": 4,
    "max_calls": 28,
    "max_total_tokens": 180000,
    "include_subtask": True,
    "effort": "medium",
}


def simulator(env_id=DEFAULT_ENV):
    return get_sim_adapter(env_id).factory()


@lru_cache(maxsize=16)
def _layouts(scenario, seeds):
    with closing(simulator()) as env:
        return env._call("layouts", {"scenario": scenario, "seeds": [*HOLDOUT, *seeds]})


def _preflight(options):
    profile = adapter_for(options)
    jobs = options["jobs"]
    history = ()
    exclude = options.get("exclude_history")
    if profile.env_id == DEFAULT_ENV and (exclude or options.get("stage", "collect") != "replay"):
        batches = historical_jobs()
        if exclude is None:
            # A historical recipe may itself be previewed. IDs are assigned by prepare().
            def signature(batch):
                return [{k: v for k, v in job.items() if k != "id"} for job in batch]

            exclude = all(signature(jobs) != signature(batch) for batch in batches)
        if exclude:
            history = tuple(job for batch in batches for job in batch)
    groups = {}
    for job in (*jobs, *history):
        groups.setdefault(job["scenario"], set()).add(job["seed"])
    bindings = {j["scenario"]: profile.binding(j) for j in jobs}

    def inspect(name):
        seeds = tuple(sorted(groups[name]))
        if profile.env_id == DEFAULT_ENV:
            return _layouts(name, seeds)
        with closing(simulator(profile.env_id)) as env:
            return env._call("layouts", {"scenario": name, "seeds": list(seeds), **bindings[name]})

    with ThreadPoolExecutor(min(options["workers"], len(groups))) as pool:
        hashes = dict(zip(groups, pool.map(inspect, groups)))
    return profile.check_layouts(jobs, hashes, history=history, unique_seeds=bool(exclude))


def prepare(fields, *, preflight=True):
    stage = fields.get("stage", "collect")
    if stage in ("export", "report", "replay"):
        if set(fields) != {"stage", "source"} or not fields["source"]:
            raise ValueError(f"{stage} requires only a source")
        source = Path(fields["source"])
        if source.name in ("turns.jsonl", "reasoning_revisions.jsonl"):
            source = source.parent
        if stage != "replay":
            return {"stage": stage, "source": source}
        manifest = json.loads((source / "manifest.json").read_bytes())
        if manifest["settings"].get("stage") != "collect":
            raise ReplayError("Expected a collection manifest")
        options = prepare(manifest["settings"], preflight=False)
        options = dict(
            options,
            stage="replay",
            source=source,
            backend=manifest["backend"],
            version=manifest_version(manifest),
        )
        if preflight:
            started = time.monotonic()
            options["layouts"] = _preflight(options)
            options["preflight_seconds"] = time.monotonic() - started
        return options
    if stage == "rethink":
        allowed = {
            "stage",
            "source",
            "resume_from",
            "model",
            "effort",
            "endpoint",
            "slots",
            "initial_slots",
            "allow_transport_reconnects",
            "server_max_calls",
            "max_calls",
            "max_total_tokens",
        }
        if fields.keys() - allowed or not fields.get("source"):
            raise ValueError("rethink requires a collection source and model settings only")
        options = {
            **{k: v for k, v in DEFAULTS.items() if k in allowed and not k.startswith("max_")},
            "max_total_tokens": 900_000,
            **fields,
        }
        source = Path(fields["source"])
        options["source"] = source.parent if source.name == "turns.jsonl" else source
    elif stage == "collect" and not fields.keys() - DEFAULTS.keys() - {
        "stage",
        "jobs",
        "env_id",
        "exclude_history",
        *CALIBRATION,
        "model",
        "endpoint",
        "resume_from",
    }:
        options = {**DEFAULTS, **fields, "stage": stage}
    else:
        raise ValueError("Invalid generate operation")
    for key, default in DEFAULTS.items():
        if key not in options:
            continue
        if type(default) is int and (type(options[key]) is not int or options[key] < 1):
            raise ValueError(f"Invalid {key}")
        if type(default) is bool and type(options[key]) is not bool:
            raise ValueError(f"Invalid {key}")
    if options["initial_slots"] > options["slots"]:
        raise ValueError("Invalid slots")
    if not options.get("model"):
        raise ValueError("An explicit model is required")
    spec = parse_model_spec(options["model"], effort=options["effort"], api_base=options.get("endpoint"))
    if spec.inferred_mode not in (None, "single_call"):
        raise ValueError("Generation requires single_call")
    if stage == "rethink":
        return options
    profile = adapter_for(options)
    if "exclude_history" in options and (
        profile.env_id != DEFAULT_ENV or type(options["exclude_history"]) is not bool
    ):
        raise ValueError("Invalid exclude_history")

    jobs = options.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Empty generation jobs")
    options["jobs"] = []
    episode_ids = set()
    for job in jobs:
        if not isinstance(job, dict) or not {"scenario", "seed", "start", "request_mode"} <= job.keys():
            raise ValueError("Incomplete job")
        family, seed, start = job["scenario"], job["seed"], job["start"]
        profile.validate_job(job)
        if "max_turns" in job and (type(job["max_turns"]) is not int or job["max_turns"] < 1):
            raise ValueError("Invalid job max_turns")
        for mode in (job["request_mode"], job.get("next_mode", job["request_mode"])):
            if (
                mode not in ("fast", "action", "actions", "adaptive", "rollout")
                or options["max_steps_per_turn"] > 24
            ):
                raise ValueError("Invalid generation mode or horizon")
        episode_id = job.get("id", f"{family}_s{seed}_{start}_{job['request_mode']}")
        if not isinstance(episode_id, str) or not episode_id.strip():
            raise ValueError("Invalid job id")
        if episode_id in episode_ids:
            raise ValueError(f"Duplicate job id: {episode_id}")
        episode_ids.add(episode_id)
        options["jobs"].append(dict(job, id=episode_id))
    if preflight:
        started = time.monotonic()
        options["layouts"] = _preflight(options)
        options["preflight_seconds"] = time.monotonic() - started
    return options


class CallBudget(TokenBudgetTracker):
    """Reserve one single-call dispatch atomically with its token floor."""

    def __init__(self, options):
        super().__init__(options["max_total_tokens"])
        self.remaining = options["max_calls"]
        if options.get("stage", "collect") == "collect":
            self.max_unmetered_calls = min(8, max(1, self.remaining // 100))
            self.unmetered_call_penalty = 15_000
        self.allow_transport_reconnects = options.get("allow_transport_reconnects", False)
        self.dispatch_lock = threading.Lock()

    def progress(self, completed, total, start):
        with self._lock:
            return {
                "completed_episodes": completed,
                "total_episodes": total,
                "live_calls": self.live_calls,
                "live_tokens": self.live_total_tokens,
                "elapsed_seconds": time.monotonic() - start,
            }

    def reserve_before_call(self, request, **kwargs):
        with self.dispatch_lock:
            if not self.remaining:
                self.mark_stopped("max_calls")
                raise BudgetExceededError("max_calls")
            reserved = super().reserve_before_call(request, **kwargs)
            self.remaining -= 1
            return reserved


def _dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf8")


def _invoke(req, *, row, checkpoint, tracker, replay):
    try:
        return _invoke_once(req, row=row, checkpoint=checkpoint, tracker=tracker, replay=replay)
    except Exception as exc:
        if (
            replay or not tracker.allow_transport_reconnects or tracker.stopped
            or isinstance(exc, BudgetExceededError)
            or "flagged as potentially violating our usage policy" not in str(exc)
        ):
            raise
    return _invoke_once(req, row=row, checkpoint=checkpoint, tracker=tracker, replay=False)


def _invoke_once(req, *, row, checkpoint, tracker, replay):
    before = time.monotonic()
    entry = {"request_digest": checkpoint.request_digest(req)}
    row["calls"].append(entry)
    try:
        if replay:
            result = checkpoint.try_replay(req)
            if result is None:
                raise ReplayError(f"No matching checkpoint for {row['episode_id']} turn {row['turn']}")
            tracker.record_after_call(result, is_replay=True)
        else:
            result = BudgetedInvokerProxy(checkpoint, tracker).invoke(req)
    except BudgetExceededError:
        entry["blocked"] = True
        raise
    except Exception:
        entry["unmetered"] = True
        raise
    finally:
        entry["wall_seconds"] = time.monotonic() - before

    inputs, outputs, total, metered = extract_usage_metrics(result.usage)
    entry.update(
        replayed=checkpoint.last_call_was_replay,
        attempts=result.attempts,
        input_tokens=inputs,
        cached_input_tokens=result.usage.cached_input_tokens or 0,
        output_tokens=outputs,
        total_tokens=total,
        weighted_credits=compute_weighted_credits(result.usage),
        unmetered=not metered,
    )
    if not metered:
        raise ValueError("unmetered_teacher_reply")
    return result


def _episode(env, options, job, layout, checkpoint, tracker):
    start_time = time.monotonic()
    profile = adapter_for(options)
    max_turns = job.get("max_turns", options["max_turns"])
    scene = profile.scene(job)
    initial = env._call("start", scene)
    if initial["layout_hash"] != layout:
        raise ValueError("Physical layout changed after preflight")
    observation = initial["observation"]
    base = dict(
        scene | profile.metadata,
        episode_id=job["id"],
        instruction=initial["instruction"],
        layout_hash=layout,
        split_group_id=layout,
        start_state_hash=initial["start_state_hash"],
        prefix_steps=initial["prefix_steps"],
        max_steps_per_turn=options["max_steps_per_turn"],
        include_subtask=options["include_subtask"],
    )
    if "batch" in base:
        base["layout_batch"] = base.pop("batch")
    rows = []
    if initial["injected"]:
        rows.append(
            dict(
                **base,
                turn=0,
                injected_fault=True,
                execution=initial["injected"],
                teacher_reply=None,
                feedback_in={},
                calls=[],
                attempts=[],
                wall_seconds=time.monotonic() - start_time,
            )
        )
    for turn in range(1, max_turns + 1):
        started = time.monotonic()
        mode = job.get("next_mode", job["request_mode"]) if turn > 1 else job["request_mode"]
        feedback = feedback_for_next_turn(rows[-1]["execution"]["feedback"], profile=profile) if rows else {}
        row = dict(
            **base,
            turn=turn,
            injected_fault=False,
            request_mode=mode,
            observation=observation,
            feedback_in=feedback,
            calls=[],
            attempts=[],
            teacher_reply=None,
            execution={"task_success": False},
        )
        if turn == 1 and initial["pair"]:
            row["failure_scene"] = initial["pair"]
        settings = {
            "mode": mode,
            "profile": profile,
            "limit": base["max_steps_per_turn"],
            "include_subtask": base["include_subtask"],
        }
        request, prompt, fast = build_request(
            base["instruction"],
            observation,
            rows,
            effort=options["effort"],
            version=options.get("version", VERSION),
            **settings,
        )
        row.update(messages=prompt, fast_messages=fast)

        invoke = partial(
            _invoke, row=row, checkpoint=checkpoint, tracker=tracker, replay=options["stage"] == "replay"
        )
        try:
            teacher = decide(request, invoke, row["attempts"], **settings)
            row["teacher_reply"] = teacher
            row["execution"] = env._call(
                "execute", {"actions": teacher["actions"], "final": turn == max_turns}
            )
            observation = row["execution"].pop("observation")
            row["stop_observation"] = observation
            if "c_observation" in row["execution"]:
                row["c_observation"] = row["execution"].pop("c_observation")
        except ReplayError:
            raise
        except Exception as exc:
            if options["stage"] == "replay" and not str(exc).startswith("invalid_teacher_reply"):
                raise
            row["error"] = type(exc).__name__
            row["error_detail"] = (
                str(exc) if isinstance(exc, (BudgetExceededError, ValueError)) else "execution failed"
            )
        row["wall_seconds"] = time.monotonic() - started
        rows.append(row)
        if "error" in row or row["execution"]["task_success"] or "C" in row["execution"].get("pair", {}):
            break
    classify_trajectory(rows)
    rows[-1]["episode_wall_seconds"] = time.monotonic() - start_time
    return rows


def _read_quota(client):
    """Read only the official primary counter. Never serialize the RPC response or errors."""
    try:
        read = getattr(client, "read_rate_limits", None)
        if not callable(read):
            return None
        result = read()
        limits = result.get("rateLimits") or {}
        if not limits.get("primary"):
            limits = (result.get("rateLimitsByLimitId") or {}).get("codex") or {}
        primary = limits["primary"]
        used = primary["usedPercent"]
        if type(used) not in (int, float) or not 0 <= used <= 100:
            return None

        def label(value):
            # Short product/plan slugs only, excluding UUIDs and arbitrary account text.
            return (
                value
                if isinstance(value, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,30}", value)
                else None
            )

        def integer(value):
            return value if type(value) is int else None

        limit_id = label(limits.get("limitId") or "codex")
        if not limit_id:
            return None
        return {
            "limit_id": limit_id,
            "plan_type": label(limits.get("planType")),
            "window_minutes": integer(primary.get("windowDurationMins")),
            "used_percent": used,
            "resets_at": integer(primary.get("resetsAt")),
        }
    except Exception:  # noqa: BLE001 - optional quota telemetry must never stop collection
        return None


def _quota_telemetry(before, after):
    delta = None
    if before and after and all(before[k] == after[k] for k in ("limit_id", "window_minutes", "resets_at")):
        delta = after["used_percent"] - before["used_percent"]
    return {"before": before, "after": after, "used_percent_delta": delta}


def _invoker_pool(options, factory, stack):
    transport_options = {}
    if options["allow_transport_reconnects"]:
        try:
            inspect.signature(factory).bind_partial(allow_transport_reconnects=True)
        except (TypeError, ValueError):
            pass  # Older custom factories only accept mode, effort and endpoint.
        else:
            transport_options["allow_transport_reconnects"] = True

    def transport():
        client = factory(
            options["model"],
            mode="single_call",
            effort=options["effort"],
            endpoint=options.get("endpoint"),
            **transport_options,
        )
        if hasattr(client, "close"):
            stack.callback(client.close)
        return client

    first = transport()
    rotate = partial(rotating_invoker, server_max_calls=options["server_max_calls"])
    pool = InvokerPool(
        rotate(first),
        lambda: rotate(transport()),
        slots=options["slots"],
        initial_slots=options["initial_slots"],
        gap=0,
    )
    return pool, partial(_read_quota, first)


def _rethink(options, dest, factory):
    from .audit.generate import revision_billing, revision_source

    started = time.monotonic()
    source = options["source"].resolve()
    binding, rows = revision_source(source)
    tasks = list(rethink_inputs(rows))
    if not tasks:
        raise ValueError("No supervised turns to rethink")
    previous = options.get("resume_from")
    if previous:
        previous = Path(previous)
        old = json.loads((previous / "revision_manifest.json").read_bytes())
        if any(old.get(k) != v for k, v in binding.items()) or not (previous / "responses").is_dir():
            raise ReplayError("Resume source does not match the original collection")
    settings = {k: v for k, v in options.items() if k not in ("source", "resume_from", "preview")}
    settings.setdefault("max_calls", 3 * len(tasks))
    settings.setdefault("max_total_tokens", 900_000)
    tracker = CallBudget(settings)
    manifest_path = dest / "revision_manifest.json"
    ledger = dest / "reasoning_revisions.jsonl"
    with ExitStack() as stack:
        pool, sample = _invoker_pool(settings, factory, stack)
        manifest = dict(
            binding,
            settings=settings,
            backend=pool.backend,
            reasoning_version=REASONING_VERSION,
            supervised_turns=len(tasks),
            complete=False,
        )
        _dump(manifest_path, manifest)

        def revise(item):
            row, inputs = item
            request = build_rethink_request(**inputs, effort=settings["effort"])
            checkpoint = PlanCheckpoint(pool, dest, previous, revision_identity(settings, row), None)
            revision = {
                "episode_id": row["episode_id"],
                "turn": row["turn"],
                "request_digest": checkpoint.request_digest(request),
                "fixed_action_json": inputs["fixed_action_json"],
                "image_sha256": frame_hashes(inputs["frames"], profile=inputs["profile"]),
                "calls": [],
            }
            invoke = partial(_invoke, row=revision, checkpoint=checkpoint, tracker=tracker, replay=False)
            attempts = []
            reply = decide(
                request,
                invoke,
                attempts,
                mode=inputs["mode"],
                profile=inputs["profile"],
                limit=inputs["limit"],
                include_subtask=inputs["include_subtask"],
                fixed_action_json=inputs["fixed_action_json"],
            )
            revision["raw_text"] = reply["raw_text"]
            revision["rejections"] = [a["rejection"] for a in attempts if "rejection" in a]
            return revision

        before = sample()
        try:
            with ThreadPoolExecutor(settings["slots"]) as workers:
                revisions = list(workers.map(revise, tasks))
            write_jsonl(ledger, revisions)
            manifest.update(
                complete=True,
                revisions_sha256=file_sha256(ledger),
                billing=revision_billing(revisions),
            )
        finally:
            manifest.update(
                quota_telemetry=_quota_telemetry(before, sample()),
                wall_seconds=time.monotonic() - started,
                live_calls=tracker.live_calls,
                replayed_calls=tracker.replayed_calls,
                live_tokens=tracker.live_total_tokens,
                replayed_tokens=tracker.replayed_total_tokens,
                live_weighted_credits=tracker.live_weighted_credits,
                unmetered_calls=tracker.unmetered_calls,
                stop_reason=tracker.stop_reason,
                pool=pool.stats(),
            )
            _dump(manifest_path, manifest)


def preview_rethink(options):
    from .audit.generate import revision_source

    binding, rows = revision_source(options["source"])
    count = images = 0
    for _, inputs in rethink_inputs(rows):
        request = build_rethink_request(**inputs, effort=options["effort"])
        count += 1
        images += len(request.frames)
    return {
        "stage": "rethink",
        **binding,
        "turns": len(rows),
        "pending_turns": count,
        "rejected": len(rows) - count,
        "images": images,
        "live_calls": 0,
    }


def _collect(options, dest, factory):
    start = time.monotonic()
    tracker = CallBudget(options)
    replay = options["stage"] == "replay"
    version = options["version"] if replay else VERSION
    previous = options.get("source") if replay else options.get("resume_from")
    if previous and not (Path(previous) / "responses").is_dir():
        raise ReplayError("Missing checkpoint directory")
    layouts = _preflight(options)
    local = threading.local()
    with ExitStack() as stack:
        if replay:
            from types import SimpleNamespace

            pool = SimpleNamespace(backend=options["backend"], mode="single_call")
        else:
            pool, sample = _invoker_pool(options, factory, stack)
        settings = {
            k: v
            for k, v in options.items()
            if k not in ("layouts", "source", "resume_from", "backend", "version", "preflight_seconds")
        }
        manifest = {"version": version, "settings": dict(settings, stage="collect"), "backend": pool.backend}
        _dump(dest / "manifest.json", manifest)

        def process(item):
            index, job = item
            if not hasattr(local, "env"):
                env = simulator(options["env_id"]) if "env_id" in options else simulator()
                local.env = stack.enter_context(closing(env))
            identity = request_identity(options, layouts[index], job["id"], version)
            checkpoint = PlanCheckpoint(pool, dest, Path(previous) if previous else None, identity, None)
            return _episode(local.env, options, job, layouts[index], checkpoint, tracker)

        before = None if replay else sample()
        try:
            with ThreadPoolExecutor(options["workers"]) as workers:
                pending = {workers.submit(process, item): item[0] for item in enumerate(options["jobs"])}
                episodes = [None] * len(pending)
                for completed, future in enumerate(as_completed(pending), 1):
                    episodes[pending[future]] = future.result()
                    tmp = dest / ".progress.json.tmp"
                    _dump(tmp, tracker.progress(completed, len(episodes), start))
                    tmp.replace(dest / "progress.json")
        finally:
            if not replay:
                manifest["quota_telemetry"] = _quota_telemetry(before, sample())
                _dump(dest / "manifest.json", manifest)
    rows = [row for episode in episodes for row in episode]
    if replay and (previous / "turns.jsonl").is_file():

        def physical_trace(execution):
            if version != LEGACY or "pair" not in execution:
                return execution
            # Original ledger did not record A or facts and incorrectly copied
            # B's plan id onto direct teacher completions. Compare physical fields.
            pair = dict(execution["pair"])
            pair.pop("A", None)
            for branch in ("B", "C"):
                if branch in pair:
                    result = pair[branch].copy()
                    result.pop("facts", None)
                    if result.get("mode") == "teacher_end_to_end":
                        result["remaining_plan_id"] = None
                    else:
                        result.pop("mode", None)
                    pair[branch] = result
            return dict(execution, pair=pair)

        def evidence(items):
            return [
                (
                    r["episode_id"],
                    r["turn"],
                    r["start_state_hash"],
                    r["teacher_reply"],
                    physical_trace(r["execution"]),
                )
                for r in items
            ]

        if evidence(rows) != evidence(iter_jsonl(previous / "turns.jsonl")):
            raise ReplayError("Physical replay differs from saved turns")
    preflight = options.get("preflight_seconds", 0)
    rows[-1]["batch"] = {
        "preflight_seconds": preflight,
        "wall_seconds": time.monotonic() - start + preflight,
        "stage": options["stage"],
        "budget_mode": tracker.budget_mode,
        "stop_reason": tracker.stop_reason,
        "live_calls": tracker.live_calls,
        "replayed_calls": tracker.replayed_calls,
        "unmetered_calls": tracker.unmetered_calls,
        "unmetered_penalty_tokens": tracker.unmetered_penalty_tokens,
        "pool": {} if replay else pool.stats(),
    }
    if not replay:
        rows[-1]["batch"]["quota_telemetry"] = manifest["quota_telemetry"]
    write_jsonl(dest / "turns.jsonl", rows)


def _legacy_controls(source):
    """Old runs lack A. Measure it locally and require the recorded F and B to match."""
    if (source / "revision_manifest.json").is_file():
        return {}
    manifest = json.loads((source / "manifest.json").read_bytes())
    if manifest_version(manifest) != LEGACY:
        return {}
    missing = {
        row["episode_id"]
        for row in iter_jsonl(source / "turns.jsonl")
        if "failure_scene" in row and "A" not in row["failure_scene"]
    }
    if not missing:
        return {}
    controls = {}
    with closing(simulator()) as env:
        for job in manifest["settings"]["jobs"]:
            if job["id"] in missing:
                scene = {k: job[k] for k in ("scenario", "seed", "start", "intervention")}
                controls[job["id"]] = env._call("start", scene)["pair"]
    return controls


def execute(options, dest, *, allow_models=False, factory=None, mirror_html=None):
    from .audit.generate import export, report

    stage = options["stage"]
    if stage not in ("collect", "rethink", "replay", "report", "export"):
        raise ValueError("Invalid generate stage")
    if stage in ("collect", "rethink") and allow_models is not True:
        raise ValueError("Live generation requires --allow-models")
    dest = Path(dest)
    if "source" in options:
        source = Path(options["source"]).resolve()
        if dest.resolve().is_relative_to(source) or (
            mirror_html and Path(mirror_html).resolve().is_relative_to(source)
        ):
            raise ValueError("Outputs must be outside the source directory")
    dest.mkdir(parents=True)
    if stage == "rethink":
        _rethink(options, dest, factory or create_invoker)
    if stage in ("collect", "replay"):
        _collect(options, dest, factory or create_invoker)
    source = options.get("source") if stage in ("report", "export") else dest
    project = report if stage == "report" else export
    controls = _legacy_controls(source) if stage in ("report", "export") else None
    return project(source, dest, mirror_html=mirror_html, legacy_controls=controls)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("collect", "rethink", "replay", "report", "export"))
    parser.add_argument("--recipe", type=Path, default=Path("configs/data/cot/recipes/generate_pilot.yaml"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--model")
    parser.add_argument("--effort", default="medium")
    parser.add_argument("--slots", type=int, default=1)
    parser.add_argument("--initial-slots", type=int, default=1)
    parser.add_argument("--max-calls", type=int, help="rethink only (default 3 per supervised turn)")
    parser.add_argument("--max-total-tokens", type=int, help="rethink only (default 900000)")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--mirror-html", type=Path)
    parser.add_argument("--preview", action="store_true")
    parser.add_argument("--allow-models", action="store_true")
    parser.add_argument("--allow-transport-reconnects", action="store_true")
    args = parser.parse_args(argv)
    budget = {k: v for k, v in vars(args).items() if k in ("max_calls", "max_total_tokens") and v is not None}
    if budget and args.stage != "rethink":
        parser.error("CLI budget overrides are for rethink only")
    if args.stage == "collect":
        text = args.recipe.read_text(encoding="utf8")
        try:
            recipe = json.loads(text)
        except json.JSONDecodeError:
            import yaml

            recipe = yaml.safe_load(text)
        (step,) = recipe["steps"]
        if step["op"] != "generate" or step.get("stage", "collect") != "collect":
            parser.error("Expected a single generate collection step")
        if args.resume_from is not None:
            step["resume_from"] = args.resume_from
        options = prepare({k: v for k, v in step.items() if k not in ("op", "id")})
        if args.allow_transport_reconnects:
            options["allow_transport_reconnects"] = True
    elif args.stage == "rethink":
        options = prepare(
            {
                "stage": "rethink",
                **budget,
                "source": args.source,
                "resume_from": args.resume_from,
                "model": args.model or ("codex:gpt-6.3-astra" if args.preview else None),
                "effort": args.effort,
                "slots": args.slots,
                "initial_slots": args.initial_slots,
                "allow_transport_reconnects": args.allow_transport_reconnects,
            }
        )
        if args.preview:
            print(json.dumps(preview_rethink(options)))
            return
    else:
        options = prepare({"stage": args.stage, "source": args.source})
    if args.preview:
        print(json.dumps({"stage": args.stage, "layouts": options.get("layouts"), "live_calls": 0}))
        return
    if args.out is None:
        parser.error("--out is required")
    execute(options, args.out, allow_models=args.allow_models, mirror_html=args.mirror_html)


if __name__ == "__main__":
    main()
