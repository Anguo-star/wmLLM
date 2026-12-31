"""Post-hoc authoring and independent audit. Approval always requires a separate verdict."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import threading
from collections import Counter
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

from wmllm.agent.backends import ModelInvoker, create_invoker
from wmllm.paths import current_paths

from .annotate.compiler import compile_episode_records
from .annotate.planner import EPISODE_PLAN_RULES, plan_whole_episode
from .annotate.repair import revise_episode
from .annotate.units import EPISODE_DRAFT_RULES, annotate_units, plan_units
from .audit.blind import blind_review
from .audit.facts import review_facts
from .audit.release import (
    SnapshotConflict,
    check_identity,
    check_verdict_target,
    exclusive,
    export_approved_training,
    finish_audit,
    json_bytes,
    load_receipt,
    pin,
    record_verdict,
    register_stage,
    seal,
    start_audit,
    verify_handoff,
    verify_seal,
)
from .audit.spatial import review_units
from .core.budget import EpisodeCalls, TokenBudgetTracker
from .core.codec import file_sha256, iter_jsonl, sha256_hex
from .core.contracts import (
    DEFAULT_SYNTHESIS_MODEL,
    BudgetExceededError,
    EpisodeProfile,
    EpisodeSourcePacket,
    UnitPlanSnapshot,
    freeze,
    require,
)
from .core.request_size import MAX_TOKENS, TARGET_TOKENS
from .core.scheduling import InvokerPool, ModelUnavailable, PendingAudit, schedule
from .core.schema import (
    build_episode_action_schema,
    build_episode_draft_schema,
    build_episode_plan_schema,
)
from .ingest.profiles import DEFAULT_CONFIG, EPISODE_CONFIG
from .ingest.readers import episode_view_reader, load_episode_source
from .ingest.sources import episode_inputs, select_records
from .ingest.video_cache import CachedVideo, VideoReader, prefetch
from .ingest.vision import interaction_events, native_views, scan_changes
from .plan_checkpoint import rotating_invoker
from .validation.episode_rules import VALIDATION_VERSION, validate_plan

__all__ = [
    "EpisodeBatch",
    "SnapshotConflict",
    "execute",
    "export_approved_training",
    "load_receipt",
    "main",
    "parse_options",
    "prepare",
    "record_verdict",
    "verify_seal",
]


class _PinnedViews:
    """Keep pixel digests independent of the disposable native JPEG cache."""

    def __init__(self, directory, packet, reader, *, frames=None, previous=None):
        if isinstance(reader, VideoReader):
            reader = CachedVideo(reader, frames or directory / "frames", previous)
        self.packet, self.reader = packet, reader
        self.directory = directory / "media"
        require(not self.directory.is_symlink(), "Linked media directory")
        self.directory.mkdir(exist_ok=True)
        self.lock = threading.Lock()
        self.hashes = {}
        self.cached = lru_cache(maxsize=16)(self._load)
        self.verify(int(p.stem) for p in self.directory.glob("*.json"))

    def prefetch(self, times):
        prefetch(self.reader, times)

    def verify_source(self):
        if isinstance(self.reader, CachedVideo):
            self.reader.verify_source()

    def verify(self, times):
        times = sorted(set(times))
        self.prefetch(times)
        for t in times:
            self(t)

    def _load(self, t):
        require(type(t) is int and 0 <= t < self.packet.n, "Invalid view index")
        views = native_views(self.reader(t), self.packet.profile)
        stamp = {k: [*im.size, sha256_hex(im.tobytes())] for k, im in views.items()}
        if str(t) not in self.hashes:
            pin(self.directory / f"{t}.json", json_bytes(stamp))
            self.hashes[str(t)] = stamp
        elif self.hashes[str(t)] != stamp:
            raise SnapshotConflict(f"Media changed at frame {t}")
        return {k: im.copy() for k, im in views.items()}

    def __call__(self, t):
        with self.lock:
            return self.cached(t)


def prepare(
    packet,
    read_views,
    invoker,
    model,
    plan=None,
    *,
    planning_feedback=None,
    overview=None,
):
    plan = (
        plan_whole_episode(
            packet,
            read_views,
            invoker,
            model,
            planning_feedback=planning_feedback,
            overview=overview,
        )
        if plan is None
        else validate_plan(plan, packet.n)
    )
    events = interaction_events(packet, read_views)
    units, routes = plan_units(packet, plan, events=events)
    evidence = {
        "routes": list(routes.values()),
        "events": events,
        "units": [
            {
                "start_action": u.start_action,
                "spans": u.spans,
                "required_states": u.required_states,
                "frames": u.frames,
                "details": u.details,
                "protected": u.protected,
            }
            for u in units
        ],
    }
    if overview:
        evidence["overview"] = overview
    return plan, units, evidence


class EpisodeBatch:
    """Caller supplies the transport. All planning and drafting calls share a single ledger."""

    def __init__(
        self,
        directory,
        invoker: ModelInvoker,
        model: str,
        *,
        tracker=None,
        author="",
        training_allowed=True,
        tiered_repair=None,
        compact_self_check=None,
        model_self_check=None,
        planning_feedback=None,
        plan_target_tokens=None,
        plan_max_tokens=None,
        resume_from=None,
        replay_only=False,
        effort=None,
        endpoint_digest=None,
    ):
        require(
            isinstance(author, str) and type(training_allowed) is bool,
            "Invalid author or training flag",
        )
        self.author = author.strip()
        self.training_allowed = training_allowed
        self.model_self_check = model_self_check
        self.planning_feedback = planning_feedback
        self.plan_target_tokens = plan_target_tokens
        self.plan_max_tokens = plan_max_tokens
        self.policies = {
            "tiered_repair": tiered_repair,
            "compact_self_check": compact_self_check,
        }
        self.directory = Path(directory)
        self.invoker = invoker
        self._batch_lock = threading.Lock()
        self.model = model
        self.previous = Path(resume_from) if resume_from is not None else None
        self.replay_only = replay_only
        self.effort = effort
        self.endpoint_digest = endpoint_digest
        if self.previous is not None:
            require(
                self.previous.is_dir()
                and not self.previous.is_symlink()
                and self.previous.resolve() != self.directory.resolve()
                and (self.previous / "batch.json").is_file()
                and not (self.previous / "batch.json").is_symlink(),
                "Invalid prior batch",
            )
        require(not replay_only or self.previous is not None, "Missing replay source")
        self.tracker = tracker if tracker is not None else TokenBudgetTracker(None)
        require(
            model and invoker.mode == "single_call", "Use an explicit single-call model"
        )

    def _calls(self, directory, identity, prior_sessions=None):
        previous = (
            self.previous / directory.relative_to(self.directory)
            if self.previous
            else None
        )
        return EpisodeCalls(
            self.invoker,
            directory,
            identity,
            self.tracker,
            prior_sessions=prior_sessions,
            previous=previous,
            replay_only=self.replay_only,
            effort=self.effort,
        )

    def _pin_batch(self, profile):
        path = self.directory / "batch.json"
        if path.is_symlink():
            raise SnapshotConflict("Linked batch")
        saved = json.loads(path.read_bytes()) if path.exists() else None
        policy = {}
        if self.effort:
            policy["effort"] = self.effort
        if self.endpoint_digest:
            policy["endpoint_digest"] = self.endpoint_digest
        for key, override in self.policies.items():
            desired = profile.config.get(key, False) if override is None else override
            if type(desired) is not bool:
                raise ValueError(f"Invalid {key}")
            if saved is not None and key not in saved:
                if override:
                    raise SnapshotConflict(f"Legacy batch disables {key}")
                continue
            policy[key] = desired
        # Legacy batches always ran the model on findings. Preserve their exact
        # configuration bytes (and response keys) on resume or offline replay.
        prior = saved
        if prior is None and self.previous:
            prior = json.loads((self.previous / "batch.json").read_bytes())
        feedback = self.planning_feedback
        if feedback is None and prior is not None:
            feedback = prior.get("planning_feedback")
        if feedback is not None:
            require(
                isinstance(feedback, str) and 0 < len(feedback) <= 1024,
                "Invalid planning feedback",
            )
            policy["planning_feedback"] = feedback
        enabled = self.model_self_check
        if enabled is None:
            enabled = (
                prior.get("model_self_check", True)
                if prior is not None and self.policies["compact_self_check"] is not True
                else policy.get("compact_self_check", False)
            )
        require(type(enabled) is bool, "Invalid model_self_check")
        if prior is None or "model_self_check" in prior:
            policy["model_self_check"] = enabled
        elif not enabled:
            raise SnapshotConflict("Legacy batch requires model self-check")
        require(
            enabled or not policy.get("compact_self_check"),
            "Compact check requires model self-check",
        )
        if (
            saved is None
            or "author" in saved
            or self.author
            or not self.training_allowed
        ):
            policy.update(author=self.author, training_allowed=self.training_allowed)
        action_schema = build_episode_action_schema(profile)
        if saved is not None and "author" not in saved:
            # The old contract did not serialize the post-hoc provenance tag.
            action_schema["properties"].pop("provenance")
            action_schema["required"].remove("provenance")
        batch = json_bytes(
            {
                **policy,
                "model": self.model,
                "backend": self.invoker.backend,
                "mode": self.invoker.mode,
                "source": profile.source,
                "config": profile.config,
                "fingerprint": profile.fingerprint,
                "contract_sha256": sha256_hex(
                    json_bytes(
                        [
                            EPISODE_PLAN_RULES,
                            EPISODE_DRAFT_RULES,
                            build_episode_plan_schema(window=True),
                            build_episode_draft_schema(profile, [0], 1),
                            action_schema,
                        ]
                    )
                ),
            }
        )
        if self.previous and (self.previous / "batch.json").read_bytes() != batch:
            raise SnapshotConflict("Prior batch configuration changed")
        pin(self.directory / "batch.json", batch)
        return batch, policy

    def _overview_policy(self, root):
        """Preserve prior plans and replay only the cached prefix of an unfinished legacy run."""
        old = self.previous / root.name if self.previous else root
        path = old / "overview.json"
        if path.exists():
            policy = _read(path)
        elif (old / "plan.json").exists():
            return None
        else:
            policy = {
                "version": 1,
                "target": TARGET_TOKENS,
                "limit": MAX_TOKENS,
                "cached_prefix": len(list((old / "responses").glob("*.json"))),
            }
        for key, value in (
            ("target", self.plan_target_tokens),
            ("limit", self.plan_max_tokens),
        ):
            if value is not None:
                require(
                    not path.exists() or policy[key] == value,
                    "Different planning budget",
                )
                policy[key] = value
        require(
            policy["version"] == 1
            and all(
                type(policy[k]) is int for k in ("target", "limit", "cached_prefix")
            )
            and 0 < policy["target"] <= policy["limit"]
            and policy["cached_prefix"] >= 0,
            "Invalid planning budget",
        )
        pin(root / "overview.json", json_bytes(policy))
        return policy

    def _validation_version(self, name):
        """Reproduce sealed originals. Unfinished drafts can reuse calls under new rules."""
        if self.previous:
            sealed = self.previous / name / "sealed"
            require(not sealed.is_symlink(), "Linked seal directory")
            if sealed.is_dir():
                for path in sealed.iterdir():
                    bundle = verify_seal(path)
                    if not _read(bundle.directory / "source.json").get("parent_digest"):
                        return _read(bundle.directory / "scan.json").get(
                            "validation_version", 1
                        )
        return VALIDATION_VERSION

    def _run(self, packet, views, plan, workers, *, unit_limit=None):
        profile = packet.profile
        require(
            re.fullmatch(r"[A-Za-z0-9_-]+", profile.source), "Unsafe source identifier"
        )
        with self._batch_lock:
            batch, policy = self._pin_batch(profile)
        require(
            not packet.table or re.fullmatch(r"[A-Za-z0-9_.-]+", packet.table),
            "Unsafe table identifier",
        )
        name = "-".join(
            filter(None, (profile.source, packet.table, str(packet.episode)))
        )
        root = self.directory / name
        with exclusive(root):
            raw = json_bytes(
                {
                    "episode": packet.episode,
                    "table": packet.table,
                    "locator": packet.locator,
                    "fps": packet.fps,
                    "task": packet.task,
                    "revision": packet.revision,
                    "trajectory": packet.trajectory,
                    "events": packet.events,
                    "subtasks": packet.subtasks,
                }
            )
            source = json_bytes(
                {
                    "batch_sha256": sha256_hex(batch),
                    "packet_sha256": sha256_hex(raw),
                    "provided_plan_sha256": sha256_hex(json_bytes(plan))
                    if plan is not None
                    else None,
                }
            )
            if self.previous:
                prior = self.previous / name
                if prior.is_symlink() or (
                    prior.exists() and (prior / "source.json").read_bytes() != source
                ):
                    raise SnapshotConflict("Prior episode inputs changed")
            pin(root / "source.json", source)
            pin(root / "packet.json", raw)
            sealed = root / "sealed"
            require(not sealed.is_symlink(), "Linked seal directory")
            existing = list(sealed.iterdir()) if sealed.exists() else []
            if existing:
                require(
                    not self.replay_only, "Replay requires a fresh output directory"
                )
                versions = [verify_seal(p) for p in existing]
                originals = [
                    v
                    for v in versions
                    if not json.loads((v.directory / "source.json").read_bytes()).get(
                        "parent_digest"
                    )
                ]
                require(len(originals) == 1, "Conflicting sealed versions")
                bundle = originals[0]
                for filename, expected in (
                    ("batch.json", batch),
                    ("source.json", source),
                    ("packet.json", raw),
                ):
                    if (bundle.directory / filename).read_bytes() != expected:
                        raise SnapshotConflict(f"Sealed input drift in {filename}")
                expected_media = json.loads(
                    (bundle.directory / "media.json").read_bytes()
                )
                reader = _PinnedViews(root, packet, views)
                reader.verify(
                    int(t) for t in expected_media.keys() - reader.hashes.keys()
                )
                if reader.hashes != expected_media:
                    raise SnapshotConflict("Sealed media drift")
                return bundle
            # Offline replay still verifies against the original video. Ordinary
            # resume can also read unsealed JPEGs from the prior run.
            prior_frames = (
                self.previous / name / "frames"
                if self.previous and not self.replay_only
                else None
            )
            reader = _PinnedViews(root, packet, views, previous=prior_frames)
            caller = self._calls(root, (sha256_hex(source),))
            overview = self._overview_policy(root) if plan is None else None
            if self.previous and overview:
                # Earlier attempts may have decoded extra frames before timing out.
                marks = list((self.previous / name / "media").glob("*.json"))
                reader.verify(int(mark.stem) for mark in marks)
                for mark in marks:
                    pin(root / "media" / mark.name, mark.read_bytes())
            plan, units, evidence = prepare(
                packet,
                reader,
                caller,
                self.model,
                plan,
                planning_feedback=policy.get("planning_feedback"),
                overview=overview,
            )
            pin(root / "plan.json", json_bytes(plan))
            pin(root / "evidence.json", json_bytes(evidence))
            draft = annotate_units(
                packet,
                plan,
                units,
                reader,
                caller,
                self.model,
                workers=workers,
                unit_limit=unit_limit,
            )
            draft, scan = revise_episode(
                packet,
                plan,
                units,
                draft,
                reader,
                caller,
                self.model,
                tiered=policy.get("tiered_repair", False),
                compact=policy.get("compact_self_check", False),
                model_self_check=policy.get("model_self_check", True),
                validation_version=self._validation_version(name),
                events=evidence["events"],
                visual_changes=scan_changes(packet, plan, reader),
            )
            scan["sessions"] = caller.sessions
            rows = compile_episode_records(packet, plan, draft)
            files = {
                "batch.json": batch,
                "source.json": source,
                "packet.json": raw,
                "plan.json": json_bytes(plan),
                "evidence.json": json_bytes(evidence),
                "draft.json": json_bytes(draft),
                "scan.json": json_bytes(scan),
                "actions.jsonl": b"".join(map(json_bytes, rows)),
                "media.json": json_bytes(reader.hashes),
            }
            reader.verify_source()
            bundle = seal(root, files)
            if self.replay_only:
                verify_seal(self.previous / name / "sealed" / bundle.digest)
            return bundle

    def run(
        self,
        packet: EpisodeSourcePacket,
        read_views,
        *,
        plan=None,
        workers=1,
        unit_limit=None,
    ):
        with exclusive(self.directory):
            return self._run(packet, read_views, plan, workers, unit_limit=unit_limit)

    def run_pipeline(
        self,
        packet,
        read_views,
        *,
        reviewer,
        plan=None,
        workers=1,
        lease_seconds=86400,
        instance_history=False,
    ):
        """Complete automatic processing and return handoff.json. Never decide a verdict."""
        check_identity(self.author, reviewer)
        with exclusive(self.directory):
            bundle = self._run(packet, read_views, plan, workers)
            return self._audit(
                bundle, packet, read_views, reviewer, lease_seconds, instance_history
            )

    def _audit(
        self, bundle, packet, read_views, reviewer, lease_seconds, instance_history
    ):
        root = bundle.directory.parent.parent
        with exclusive(root):
            review = root / "review"
            prior = self.previous / root.name if self.previous else None
            if prior and (prior / "review/lease.json").exists():
                require(
                    not (prior / "review").is_symlink()
                    and not review.is_symlink()
                    and not (prior / "review/lease.json").is_symlink(),
                    "Linked review",
                )
                review.mkdir(exist_ok=True)
                pin(review / "lease.json", (prior / "review/lease.json").read_bytes())
            if self.replay_only:
                lease = json.loads((review / "lease.json").read_bytes())
                original, _, _ = verify_handoff(
                    prior / "handoff.json", at=lease["start"]
                )
                require(
                    original.digest == bundle.digest
                    and reviewer == lease["reviewer"]
                    and instance_history == lease["instance_history"],
                    "Different audit inputs",
                )
            else:
                start_audit(bundle, reviewer, lease_seconds, instance_history)
            path = root / "handoff.json"
            if path.exists():
                verify_handoff(path)
                return path

            def sealed(name):
                return freeze(json.loads((bundle.directory / name).read_bytes()))

            evidence = sealed("evidence.json")
            units = tuple(UnitPlanSnapshot(**u) for u in evidence["units"])
            draft, plan, scan = (
                sealed("draft.json"),
                sealed("plan.json"),
                sealed("scan.json"),
            )
            batch = sealed("batch.json")
            caller = self._calls(
                review,
                (bundle.digest, file_sha256(review / "lease.json")),
                prior_sessions=scan["sessions"],
            )
            reader = _PinnedViews(review, packet, read_views, frames=root / "frames")
            expected = sealed("media.json")

            def views(t):
                images = reader(t)
                if str(t) in expected and json_bytes(
                    reader.hashes[str(t)]
                ) != json_bytes(expected[str(t)]):
                    raise SnapshotConflict("Audit media differs from sealed media")
                return images

            views.prefetch = reader.prefetch
            facts = review_facts(
                packet,
                draft["states"],
                views,
                caller,
                self.model,
                instance_history=instance_history,
            )
            pin(review / "facts.json", json_bytes(facts))
            if not self.replay_only:
                register_stage(review, "facts_registered")
            candidate = review_units(
                packet, plan, units, draft, scan, facts, views, caller, self.model
            )
            proposal, report = revise_episode(
                packet,
                plan,
                units,
                candidate,
                views,
                caller,
                self.model,
                events=evidence["events"],
                visual_changes=scan["visual_changes"],
                tiered=batch.get("tiered_repair", False),
                compact=False,
                proposal=True,
                validation_version=scan.get("validation_version", 1),
            )
            compile_episode_records(packet, plan, proposal)
            reader.verify_source()
            pin(review / "proposal.json", json_bytes(proposal))
            pin(review / "scan.json", json_bytes(report))
            revised = facts
            if proposal["states"] != draft["states"]:
                revised = review_facts(
                    packet,
                    proposal["states"],
                    views,
                    caller,
                    self.model,
                    instance_history=instance_history,
                    scope=("proposal",),
                )
            pin(review / "proposal_facts.json", json_bytes(revised))
            if not self.replay_only:
                register_stage(review, "reviewed")
            blind = blind_review(
                packet, units, draft, proposal, views, caller, self.model
            )
            pin(review / "blind.json", json_bytes(blind))
            require(verify_seal(bundle.directory) == bundle, "Sealed version changed")
            if self.replay_only:
                pin(review / "sessions.json", json_bytes(caller.sessions))
                pin(review / "media.json", json_bytes(reader.hashes))
                for artifact in review.glob("*.json"):
                    if (
                        artifact.read_bytes()
                        != (prior / "review" / artifact.name).read_bytes()
                    ):
                        raise SnapshotConflict(f"Replay drift in {artifact.name}")
                # Verification cannot issue a second lease or a second approvable handoff.
                return prior / "handoff.json"
            register_stage(review, "blind_checked")
            return finish_audit(bundle, caller.sessions, reader.hashes)

    def run_batch(
        self,
        jobs,
        *,
        load=None,
        workers=1,
        max_active=1,
        authors=None,
        reviewers=None,
        unit_slots=None,
        reviewer=None,
        lease_seconds=86400,
        instance_history=False,
    ):
        """Process a bounded set of lazy jobs, reporting in input order."""
        if reviewer is not None:
            check_identity(self.author, reviewer)
        require(type(workers) is int and workers > 0, "Invalid worker count")
        require(
            unit_slots is None or (type(unit_slots) is int and unit_slots > 0),
            "Invalid unit capacity",
        )
        pool = self.invoker if isinstance(self.invoker, InvokerPool) else None

        def process(job, audit, unit_limit):
            episode, table = (
                (job["episode_id"], job.get("table", ""))
                if load
                else (job[0].episode, job[0].table)
            )
            try:
                if audit is None:
                    packet, reader, plan = load(job) if load else job
                    bundle = self._run(
                        packet, reader, plan, workers, unit_limit=unit_limit
                    )
                    if reviewer is not None:
                        return PendingAudit(bundle, packet, reader)
                else:
                    bundle = audit.bundle
                    self._audit(
                        bundle,
                        audit.packet,
                        audit.reader,
                        reviewer,
                        lease_seconds,
                        instance_history,
                    )
            except (SnapshotConflict, BudgetExceededError):
                raise
            except (
                ValueError,
                KeyError,
                TypeError,
                FileNotFoundError,
                ModelUnavailable,
            ) as exc:
                if self.replay_only:
                    raise
                return {
                    "episode": episode,
                    "table": table,
                    "status": "quarantined",
                    "error": type(exc).__name__,
                    "detail": str(exc),
                }
            return {
                "episode": episode,
                "table": table,
                "status": "sealed" if reviewer is None else "awaiting_verdict",
                "digest": bundle.digest,
                "directory": bundle.directory.parent.parent.name,
            }

        def report(row):
            fd = os.open(
                self.directory / "report.jsonl",
                os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW,
                0o600,
            )
            with os.fdopen(fd, "ab") as out:
                out.write(json_bytes(row))

        def progress(snapshot):
            snapshot.update(
                live_calls=self.tracker.live_calls,
                replayed_calls=self.tracker.replayed_calls,
                live_total_tokens=self.tracker.live_total_tokens,
                live_weighted_credits=self.tracker.live_weighted_credits,
            )
            if pool:
                snapshot.update(pool.current())
            with tempfile.NamedTemporaryFile(dir=self.directory, delete=False) as tmp:
                tmp.write(json_bytes(snapshot))
            Path(tmp.name).replace(self.directory / "progress.json")

        with exclusive(self.directory):
            return schedule(
                jobs,
                process,
                report,
                max_active=max_active,
                authors=max_active if authors is None else authors,
                reviewers=max_active if reviewers is None else reviewers,
                pool=pool,
                unit_slots=unit_slots,
                progress=progress if pool or max_active > 1 else None,
            )


LIVE_STAGES = ("annotate", "audit")
STAGES = (*LIVE_STAGES, "replay", "verdict", "export")


def parse_options(argv=None):
    """Validate both command lines and recipe previews without creating a transport."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=STAGES, default="audit")
    parser.add_argument("--out", required=True, type=Path, help="New step directory")
    parser.add_argument(
        "--resume-from",
        type=Path,
        help="Prior batch, or a handoff/receipt for human review",
    )
    parser.add_argument("--episodes-jsonl", type=Path)
    parser.add_argument("--source")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--episodes", type=int, nargs="+")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--motion-config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--policy", type=Path, default=EPISODE_CONFIG)
    parser.add_argument("--model")
    parser.add_argument("--default-model", default=DEFAULT_SYNTHESIS_MODEL)
    parser.add_argument("--effort")
    parser.add_argument("--api-base")
    parser.add_argument("--api-key")
    parser.add_argument(
        "--invocation-mode", choices=["single_call"], default="single_call"
    )
    parser.add_argument("--server-max-calls", type=int, default=6)
    parser.add_argument("--allow-transport-reconnects", action="store_true")
    parser.add_argument("--allow-models", action="store_true")
    parser.add_argument("--plan-target-tokens", type=int)
    parser.add_argument("--plan-max-tokens", type=int)
    parser.add_argument(
        "--model-self-check",
        action=argparse.BooleanOptionalAction,
        help="Have the model review nonblocking findings (default off for new batches). Hard errors still trigger repair.",
    )
    concurrency = parser.add_argument_group("episode scheduling")
    concurrency.add_argument(
        "--concurrency-profile",
        choices=["batch"],
        help="Batch preset: 80 active, 80 authors, 20 reviewers, 16 units, 8 to 24 slots",
    )
    concurrency.add_argument(
        "--max-active", type=int, help="Concurrent episodes (default 1)"
    )
    concurrency.add_argument(
        "--authors", type=int, help="Concurrent authoring episodes"
    )
    concurrency.add_argument(
        "--reviewers", type=int, help="Concurrent auditing episodes"
    )
    units = concurrency.add_mutually_exclusive_group()
    units.add_argument("--workers", type=int, help="Maximum drafting units per episode")
    units.add_argument("--units", dest="workers", type=int, help="Alias for --workers")
    concurrency.add_argument(
        "--slots", type=int, help="Maximum live calls across the batch"
    )
    concurrency.add_argument(
        "--initial-slots",
        type=int,
        help="Start below --slots to enable adaptive concurrency",
    )
    concurrency.add_argument(
        "--gap", type=float, default=0.0, help="Seconds between call starts"
    )
    parser.add_argument("--max-total-tokens", type=int)
    parser.add_argument("--max-weighted-credits", type=float)
    parser.add_argument("--sampling-profile", choices=["balanced", "full"])
    for flag in (
        "protect-bimanual",
        "tiered-repair",
        "compact-self-check",
        "blind-all-changes",
    ):
        parser.add_argument("--" + flag, action=argparse.BooleanOptionalAction)
    parser.add_argument("--blind-sample-rate", type=float)
    parser.add_argument("--author")
    parser.add_argument("--reviewer")
    parser.add_argument(
        "--verdict", choices=["approved", "needs_revision", "escalated"]
    )
    parser.add_argument("--adopt", choices=["sealed", "proposal"], default="sealed")
    parser.add_argument("--note", default="")
    parser.add_argument(
        "--patches", type=Path, help="Reviewed JSON array of text edits for one episode"
    )
    args = parser.parse_args(argv)
    target = (
        args.plan_target_tokens
        if args.plan_target_tokens is not None
        else TARGET_TOKENS
    )
    maximum = args.plan_max_tokens if args.plan_max_tokens is not None else MAX_TOKENS
    require(0 < target <= maximum, "Invalid planning token limits")
    require(
        args.model_self_check is not False or not args.compact_self_check,
        "Compact check requires model self-check",
    )
    if args.stage in LIVE_STAGES:
        require(
            args.model and args.model.strip() and args.allow_models,
            "Explicit model and --allow-models required",
        )
        require(
            args.episodes_jsonl or args.source, "Specify --episodes-jsonl or --source"
        )
        if args.stage == "audit":
            check_identity(args.author, args.reviewer)
    else:
        require(args.resume_from, "Specify --resume-from for an offline stage")
    if args.stage == "verdict":
        require(
            args.verdict and args.reviewer and args.reviewer.strip(),
            "Specify --verdict and --reviewer",
        )
        require(
            args.verdict == "approved" or (not args.patches and args.adopt == "sealed"),
            "Only approval can select a version or corrections",
        )
    else:
        require(
            not args.verdict and not args.note and args.adopt == "sealed",
            "Verdict options require --stage verdict",
        )
    require(
        not args.patches or args.stage in ("verdict", "export"),
        "Corrections require verdict or export",
    )
    preset = args.concurrency_profile == "batch"
    if args.max_active is None:
        args.max_active = 80 if preset else 1
    if args.authors is None:
        args.authors = args.max_active
    if args.reviewers is None:
        args.reviewers = min(20, args.max_active) if preset else args.max_active
    if args.workers is None:
        args.workers = 16 if preset else 1
    if args.slots is None:
        args.slots = 24 if preset else min(24, args.max_active * args.workers)
    if args.initial_slots is None:
        args.initial_slots = min(8, args.slots) if preset else args.slots
    require(
        min(args.max_active, args.authors, args.reviewers, args.workers) > 0
        and 1 <= args.initial_slots <= args.slots
        and 0 <= args.gap < math.inf
        and args.server_max_calls >= 0,
        "Invalid concurrency or rotation limit",
    )
    for n in (args.limit, args.max_total_tokens, args.max_weighted_credits):
        require(n is None or 0 < n < math.inf, "Limits must be positive and finite")
    require(
        args.blind_sample_rate is None or 0 <= args.blind_sample_rate <= 1,
        "Invalid blind sample rate",
    )
    if args.episodes:
        require(
            min(args.episodes) >= 0 and len(set(args.episodes)) == len(args.episodes),
            "Invalid episode selection",
        )
    return args


def _overrides(args):
    settings = {
        "evidence_sampling": {
            "profile": args.sampling_profile,
            "protect_bimanual": args.protect_bimanual,
        },
        "blind_review": {
            "sample_rate": args.blind_sample_rate,
            "include_all_changes": args.blind_all_changes,
        },
    }
    return {
        k: {key: v for key, v in group.items() if v is not None}
        for k, group in settings.items()
    }


def _read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_bytes())


def _prior_rows(args, summary):
    rows = select_records(
        (dict(r, episode_id=r["episode"]) for r in summary["episodes"]),
        args.episodes,
        args.limit,
    )
    require(
        all(r["status"] != "quarantined" for r in rows),
        "Quarantined episode in selection",
    )
    return rows


def _episode_root(batch, row):
    name = row["directory"]
    require(
        re.fullmatch(r"[\w.-]+", name) and name not in (".", ".."),
        "Invalid episode directory",
    )
    root = batch / name
    require(
        root.is_dir() and not root.is_symlink(), "Missing or linked episode directory"
    )
    return root


def _decide_or_export(args):
    base = args.resume_from.absolute()
    require(not base.is_symlink(), "Linked input")
    filename = "handoff.json" if args.stage == "verdict" else "receipt.json"
    if base.is_file():
        require(base.name == filename, f"Expected {filename}")
        base = base.parent
    if (base / filename).is_file():
        require(
            not args.episodes and not args.limit,
            "Use a batch directory for episode selection",
        )
        roots = [(base, None)]
    else:
        summary = _read(base / "summary.json")
        rows = _prior_rows(args, summary)
        if summary["stage"] == "verdict" and args.stage == "export":
            roots = [
                (Path(row["receipt"]).parent, row["receipt_digest"]) for row in rows
            ]
        else:
            require(summary["stage"] == "audit", "Expected an audit batch")
            roots = [(_episode_root(base, row), None) for row in rows]
            for (root, _), row in zip(roots, rows, strict=True):
                require(
                    _read(root / "handoff.json")["sealed_digest"] == row["digest"],
                    "Wrong audit version",
                )
    patches = _read(args.patches) if args.patches else None
    require(
        not args.patches or (len(roots) == 1 and isinstance(patches, list)),
        "Patches require one episode",
    )
    if args.stage == "verdict" and len(roots) > 1:
        for root, _ in roots:
            check_verdict_target(root / filename, args.reviewer, args.note)
    receipts = []
    for root, digest in roots:
        if args.stage == "verdict":
            receipt = record_verdict(
                root / filename,
                args.verdict,
                reviewer=args.reviewer,
                note=args.note,
                adopt_proposal=args.adopt == "proposal",
                patches=patches or [],
            )
        else:
            receipt = load_receipt(root)
            require(
                digest is None or receipt.digest == digest, "Different verdict receipt"
            )
        receipts.append(receipt)
    if args.stage == "export":
        export_approved_training(receipts, args.out, patches=patches)
    results = []
    for item in receipts:
        packet = _read(item.directory / "sealed" / item.version_digest / "packet.json")
        results.append(
            {
                "episode": packet["episode"],
                "table": packet["table"],
                "status": item.verdict,
                "digest": item.version_digest,
                "receipt": str(item.directory / "receipt.json"),
                "receipt_digest": item.digest,
            }
        )
    return results


def _replay(args, tracker):
    previous = args.resume_from
    info = _read(previous / "summary.json")
    require(
        info["stage"] in LIVE_STAGES,
        "Replay needs an original annotation or audit batch",
    )
    saved = _read(previous / "batch.json")
    if info["stage"] == "audit":
        check_identity(saved["author"], info["reviewer"])
    else:
        require(info["reviewer"] is None, "Unexpected reviewer for annotation")
    profile = EpisodeProfile(saved["source"], saved["config"])
    require(
        args.source in (None, profile.source)
        and args.author in (None, saved["author"])
        and args.reviewer in (None, info["reviewer"]),
        "Different replay source or identity",
    )
    for section, values in _overrides(args).items():
        require(
            all(profile.config[section][k] == v for k, v in values.items()),
            "Different replay policy",
        )
    for option in ("tiered_repair", "compact_self_check"):
        require(
            getattr(args, option) in (None, saved[option]), "Different replay policy"
        )
    require(
        args.model_self_check in (None, saved.get("model_self_check", True)),
        "Different replay policy",
    )
    rows = _prior_rows(args, info)
    data_dir = args.data_dir or Path(info["data_dir"])
    indexed = None
    if args.episodes_jsonl:
        inputs = select_records(
            iter_jsonl(args.episodes_jsonl), args.episodes, args.limit
        )
        indexed = {(r.get("table", ""), r["episode_id"]): r for r in inputs}
        require(
            indexed.keys() == {(r["table"], r["episode"]) for r in rows},
            "Different replay selection",
        )

    def load(row):
        root = _episode_root(previous, row)
        require(
            re.fullmatch("[0-9a-f]{64}", row["digest"])
            and not (root / "sealed").is_symlink(),
            "Invalid seal",
        )
        bundle = verify_seal(root / "sealed" / row["digest"])
        packet = EpisodeSourcePacket(profile, **_read(bundle.directory / "packet.json"))
        require(
            bundle.episode == row["episode_id"] and packet.table == row["table"],
            "Different replay episode",
        )
        if indexed is not None:
            current = load_episode_source(
                indexed[packet.table, packet.episode],
                data_dir=data_dir,
                profile=profile,
            )
            require(current == packet, "Changed replay telemetry")
        record = dict(
            packet.locator,
            episode_id=packet.episode,
            table=packet.table,
            source=profile.source,
        )
        return packet, episode_view_reader(record, packet, data_dir), None

    # Checkpoint lookup needs only the backend name. There is no live invoke method.
    offline = SimpleNamespace(backend=saved["backend"], mode="single_call")
    batch = EpisodeBatch(
        args.out,
        offline,
        saved["model"],
        author=saved["author"],
        tracker=tracker,
        resume_from=previous,
        replay_only=True,
        plan_target_tokens=args.plan_target_tokens,
        plan_max_tokens=args.plan_max_tokens,
        effort=saved.get("effort"),
        endpoint_digest=saved.get("endpoint_digest"),
        tiered_repair=saved["tiered_repair"],
        compact_self_check=saved["compact_self_check"],
        model_self_check=saved.get("model_self_check", True),
        training_allowed=saved["training_allowed"],
    )
    return batch.run_batch(
        rows,
        load=load,
        reviewer=info["reviewer"],
        workers=args.workers,
        unit_slots=args.slots,
        max_active=args.max_active,
        authors=args.authors,
        reviewers=args.reviewers,
    )


def _generate(args, tracker, data_dir):
    profile, rows = episode_inputs(
        source=args.source,
        index=args.episodes_jsonl,
        data_dir=data_dir,
        motion_path=args.motion_config,
        policy=args.policy,
        overrides=_overrides(args),
        episodes=args.episodes,
        limit=args.limit,
    )

    def load(row):
        packet = load_episode_source(row, data_dir=data_dir, profile=profile)
        return packet, episode_view_reader(row, packet, data_dir), None

    with ExitStack() as stack:

        def create():
            transport = create_invoker(
                args.model,
                mode=args.invocation_mode,
                effort=args.effort,
                endpoint=args.api_base,
                api_key=args.api_key,
                default_model=args.default_model,
                allow_transport_reconnects=args.allow_transport_reconnects,
            )
            close = getattr(transport, "close", None)
            if close:
                stack.callback(close)
            return transport

        def channel(transport):
            return rotating_invoker(transport, args.server_max_calls)

        transport = create()
        pool = InvokerPool(
            channel(transport),
            lambda: channel(create()),
            slots=args.slots,
            initial_slots=args.initial_slots,
            gap=args.gap,
        )
        endpoint = getattr(transport, "endpoint", None) or args.api_base
        batch = EpisodeBatch(
            args.out,
            pool,
            getattr(transport, "default_model", None) or args.model,
            author=args.author or "",
            tracker=tracker,
            resume_from=args.resume_from,
            effort=getattr(transport, "default_effort", None) or args.effort,
            endpoint_digest=sha256_hex(endpoint) if endpoint else None,
            tiered_repair=args.tiered_repair,
            compact_self_check=args.compact_self_check,
            model_self_check=args.model_self_check,
            plan_target_tokens=args.plan_target_tokens,
            plan_max_tokens=args.plan_max_tokens,
        )
        results = batch.run_batch(
            rows,
            load=load,
            workers=args.workers,
            max_active=args.max_active,
            authors=args.authors,
            reviewers=args.reviewers,
            reviewer=args.reviewer if args.stage == "audit" else None,
        )
        return results, pool.stats()


def execute(args):
    """Execute exactly one stage. Only an explicit export writes a training file."""
    tracker = TokenBudgetTracker(
        args.max_total_tokens, max_weighted_credits=args.max_weighted_credits
    )
    if args.stage in LIVE_STAGES:
        require(
            args.allow_models is True and args.invocation_mode == "single_call",
            "Unauthorized model mode",
        )
    args.out.mkdir(parents=True)
    summary = {"stage": args.stage}
    if args.stage in LIVE_STAGES:
        data_dir = (args.data_dir or current_paths().data_dir).resolve()
        summary.update(
            data_dir=str(data_dir),
            reviewer=args.reviewer if args.stage == "audit" else None,
        )
        rows, stats = _generate(args, tracker, data_dir)
        summary["concurrency"] = {
            "max_active": args.max_active,
            "authors": args.authors,
            "reviewers": args.reviewers,
            "workers": args.workers,
            "initial_slots": args.initial_slots,
            "slots": args.slots,
            "gap": args.gap,
            **stats,
        }
    elif args.stage == "replay":
        rows = _replay(args, tracker)
    else:
        rows = _decide_or_export(args)
    counts = Counter(row["status"] for row in rows)
    summary.update(
        status="quarantined" if counts["quarantined"] else next(iter(counts)),
        status_counts=dict(counts),
        episodes=rows,
        published=args.stage == "export",
        budget={
            k: getattr(tracker, k)
            for k in (
                "live_calls",
                "replayed_calls",
                "live_total_tokens",
                "replayed_total_tokens",
                "live_weighted_credits",
                "replayed_weighted_credits",
                "budget_mode",
            )
        },
    )
    pin(args.out / "summary.json", json_bytes(summary))
    return summary


def main(argv=None):
    try:
        args = parse_options(argv)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    summary = execute(args)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
