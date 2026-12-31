"""Content-addressed episode versions, audit leases and explicit approval receipts."""

from __future__ import annotations

import errno
import json
import os
import re
import tempfile
import time
from collections import Counter
from contextlib import contextmanager
from pathlib import Path

from ..core.codec import canonical_json, file_sha256, sha256_hex, write_sha256sums
from ..core.contracts import (
    AuditReceipt,
    EpisodeProfile,
    EpisodeSourcePacket,
    SealedEpisodeBundle,
    require,
    thaw,
)
from ..ingest.sampling import state_routing
from ..validation.episode_records import (
    compile_episode_records,
    prior_memory,
    validate_episode_records,
)
from ..validation.episode_rules import scan_episode
from .blind import select


class SnapshotConflict(ValueError):
    """Refuse to mix data, models or policies with a pre-existing run."""


def json_bytes(value):
    return (canonical_json(thaw(value)) + "\n").encode()


def pin(path, raw):
    if path.is_symlink():
        raise SnapshotConflict(f"Unexpected link {path.name}")
    if path.exists():
        if path.read_bytes() != raw:
            raise SnapshotConflict(f"Resume drift in {path.name}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        tmp.write(raw)
    Path(tmp.name).replace(path)


@contextmanager
def exclusive(path):
    import fcntl

    if path.is_symlink():
        raise SnapshotConflict("Unexpected linked run directory")
    path.mkdir(parents=True, exist_ok=True)
    with os.fdopen(
        os.open(path / ".lock", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+"
    ) as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


_FILES = {
    "batch.json",
    "source.json",
    "packet.json",
    "plan.json",
    "evidence.json",
    "draft.json",
    "actions.jsonl",
    "scan.json",
    "media.json",
}


def verify_seal(directory) -> SealedEpisodeBundle:
    """Rebuild the manifest from a closed file set. Never follow paths from the manifest."""
    root = Path(directory)
    require(not root.is_symlink() and root.is_dir(), "Missing or linked seal")
    require(
        {p.name for p in root.iterdir()} == _FILES | {"SHA256SUMS", "COMPLETE"}
        and all(p.is_file() and not p.is_symlink() for p in root.iterdir()),
        "Incomplete or unexpected sealed files",
    )
    manifest = "".join(
        f"{file_sha256(root / k)}  {k}\n" for k in sorted(_FILES)
    ).encode()
    digest = sha256_hex(manifest)
    require(
        root.name == digest
        and (root / "SHA256SUMS").read_bytes() == manifest
        and (root / "COMPLETE").read_bytes() == (digest + "\n").encode(),
        "Sealed content mismatch",
    )
    packet = json.loads((root / "packet.json").read_bytes())
    return SealedEpisodeBundle(
        root,
        digest,
        packet["episode"],
        len((root / "actions.jsonl").read_bytes().splitlines()),
    )


def seal(directory, files, *, child=False):
    sealed = directory / "sealed"
    require(
        not sealed.is_symlink() and files.keys() == _FILES,
        "Invalid seal destination or payload",
    )
    sealed.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, raw in files.items():
            (stage / name).write_bytes(raw)
        digest = file_sha256(write_sha256sums(stage))
        (stage / "COMPLETE").write_text(digest + "\n", encoding="ascii")
        dest = sealed / digest
        if dest.exists() or (not child and any(sealed.iterdir())):
            if not child and set(sealed.iterdir()) != {dest}:
                raise SnapshotConflict("Conflicting sealed version")
            return verify_seal(dest)
        for path in stage.iterdir():
            path.chmod(0o444)
        try:
            stage.rename(dest)
        except PermissionError as exc:
            # Some shared mounts permit only file renames. Under the episode
            # lock, install the manifest and data first. Readers require COMPLETE.
            if exc.errno != errno.EPERM:
                raise
            dest.mkdir()
            for name in (*sorted(files), "SHA256SUMS", "COMPLETE"):
                (stage / name).rename(dest / name)
        dest.chmod(0o555)
    return verify_seal(dest)


def _read(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return json.loads(path.read_bytes())


def _digest(path):
    require(path.is_file() and not path.is_symlink(), f"Missing or linked {path.name}")
    return file_sha256(path)


def check_identity(author, reviewer):
    require(
        isinstance(author, str)
        and isinstance(reviewer, str)
        and author.strip()
        and reviewer.strip()
        and author.strip().casefold() != reviewer.strip().casefold(),
        "Independent author and reviewer required",
    )


def start_audit(bundle, reviewer, lease_seconds, instance_history):
    root = bundle.directory.parent.parent
    review = root / "review"
    require(not review.is_symlink(), "Linked review")
    review.mkdir(exist_ok=True)
    batch = _read(bundle.directory / "batch.json")
    check_identity(batch.get("author"), reviewer)
    require(type(instance_history) is bool, "Invalid history setting")
    require(
        type(lease_seconds) in (float, int) and 0 < lease_seconds < float("inf"),
        "Invalid lease duration",
    )
    path = review / "lease.json"
    now = time.time()
    start = _read(path)["start"] if path.exists() else now
    lease = {
        "state": "audit_leased",
        "sealed_digest": bundle.digest,
        "author": batch["author"],
        "reviewer": reviewer,
        "instance_history": instance_history,
        "start": start,
        "expires": start + lease_seconds,
    }
    pin(path, json_bytes(lease))
    require(start <= now < lease["expires"], "Expired lease")
    return review


_ARTIFACTS = {
    "lease_digest": "lease.json",
    "facts_digest": "facts.json",
    "proposal_digest": "proposal.json",
    "proposal_facts_digest": "proposal_facts.json",
    "blind_digest": "blind.json",
    "sessions_digest": "sessions.json",
    "media_digest": "media.json",
    "scan_digest": "scan.json",
}


_STAGES = {
    "facts_registered": ("facts.json",),
    "reviewed": ("proposal.json", "scan.json", "proposal_facts.json"),
    "blind_checked": ("blind.json",),
}


def _stage_bytes(review, state):
    stages = ["lease", *_STAGES]
    previous = stages[stages.index(state) - 1]
    return json_bytes(
        {
            "state": state,
            "previous_digest": _digest(review / f"{previous}.json"),
            "artifacts": {key: _digest(review / key) for key in _STAGES[state]},
        }
    )


def register_stage(review, state):
    """A completed stage pins the prior receipt and the exact bytes it produced."""
    lease = _read(review / "lease.json")
    require(lease["start"] <= time.time() < lease["expires"], "Expired audit lease")
    pin(review / f"{state}.json", _stage_bytes(review, state))


def _verify_stages(review):
    for state in _STAGES:
        require(
            _digest(review / f"{state}.json")
            == sha256_hex(_stage_bytes(review, state)),
            f"Invalid {state} receipt",
        )


def _artifacts(review):
    return {k: _digest(review / name) for k, name in _ARTIFACTS.items()}


def _calls(review):
    responses = review / "responses"
    require(responses.is_dir() and not responses.is_symlink(), "Missing audit calls")
    return sha256_hex(
        json_bytes({p.name: _digest(p) for p in responses.glob("*.json")})
    )


def finish_audit(bundle, sessions, media):
    root = bundle.directory.parent.parent
    review = root / "review"
    pin(review / "sessions.json", json_bytes(sessions))
    pin(review / "media.json", json_bytes(media))
    handoff = dict(
        state="awaiting_verdict",
        sealed_digest=bundle.digest,
        episode=bundle.episode,
        stages=["sealed", "audit_leased", *_STAGES, "awaiting_verdict"],
        last_stage_digest=_digest(review / "blind_checked.json"),
        calls_digest=_calls(review),
        **_artifacts(review),
    )
    _verify_stages(review)
    _verify_sessions(bundle, review)
    path = root / "handoff.json"
    pin(path, json_bytes(handoff))
    pin(review / "HANDOFF", (_digest(path) + "\n").encode())
    verify_handoff(path)
    return path


def _version(root, digest):
    require(
        re.fullmatch("[0-9a-f]{64}", digest) and not (root / "sealed").is_symlink(),
        "Invalid sealed version",
    )
    return verify_seal(root / "sealed" / digest)


def _packet(bundle):
    batch = _read(bundle.directory / "batch.json")
    profile = EpisodeProfile(batch["source"], batch["config"])
    require(profile.fingerprint == batch["fingerprint"], "Profile drift")
    return EpisodeSourcePacket(profile, **_read(bundle.directory / "packet.json"))


def _verify_facts(packet, draft, report):
    times = [
        r["frame"]
        for r in state_routing(packet, draft["states"])
        if r["reason"] != "regular"
    ]
    require(
        report["episode"] == packet.episode
        and report["inspected"] == len(times)
        and [r["route"]["frame"] for r in report["results"]] == times,
        "Incomplete physical review",
    )
    for t, r in zip(times, report["results"], strict=True):
        require(
            sha256_hex(canonical_json(draft["states"][str(t)])) == r["state_hash"],
            "Physical candidate mismatch",
        )


def _verify_sessions(bundle, review):
    directory = bundle.directory
    initial = _read(directory / "scan.json")["sessions"]
    sessions = _read(review / "sessions.json")
    require(initial and sessions, "Missing sessions")
    threads = [row["thread_id"] for row in initial + sessions]
    require(
        all(isinstance(v, str) and v.strip() for v in threads)
        and len(set(threads)) == len(threads),
        "Missing or reused thread_id",
    )
    units = _read(directory / "evidence.json")["units"]
    counts = Counter(row["role"] for row in sessions)
    require(
        sum(row["role"] == "episode_unit" for row in initial) == len(units)
        and counts["spatial"] >= len(units),
        "Incomplete unit coverage",
    )
    facts = _read(review / "facts.json")
    require(
        counts["observe"] == counts["compare"] >= facts["inspected"]
        and counts["arbitrate"] >= sum(r["adjudicated"] for r in facts["results"]),
        "Missing physical sessions",
    )
    blind = _read(review / "blind.json")
    original = _read(directory / "draft.json")
    proposal = _read(review / "proposal.json")
    spec = _read(directory / "batch.json")["config"]["blind_review"]
    selection = select(bundle.episode, original, proposal, spec)
    require(
        blind["policy"] == spec
        and blind["selection"] == selection
        and [a["index"] for a in blind["actions"]]
        == selection["sample"] + selection["extra"]
        and [r["frame"] for r in blind["extra_states"]] == selection["extra_states"],
        "Blind coverage mismatch",
    )
    for kind in ("state", "action"):
        votes = sum(len(a["parts"][kind]["votes"]) for a in blind["actions"])
        if kind == "state":
            votes += sum(len(r["votes"]) for r in blind["extra_states"])
        require(counts[f"blind_{kind}"] == votes, "Blind session count mismatch")


def verify_handoff(handoff, *, at=None):
    path = Path(handoff)
    root = path.parent
    review = root / "review"
    require(
        path.name == "handoff.json"
        and not root.is_symlink()
        and not review.is_symlink(),
        "Invalid handoff",
    )
    data = _read(path)
    _verify_stages(review)
    require(
        data["last_stage_digest"] == _digest(review / "blind_checked.json")
        and _digest(review / "HANDOFF") == sha256_hex(_digest(path) + "\n")
        and data["state"] == "awaiting_verdict"
        and data["calls_digest"] == _calls(review)
        and all(data[k] == v for k, v in _artifacts(review).items()),
        "Audit digest mismatch",
    )
    bundle = _version(root, data["sealed_digest"])
    directory = bundle.directory
    lease = _read(review / "lease.json")
    author = _read(directory / "batch.json")["author"]
    check_identity(author, lease["reviewer"])
    require(
        lease["sealed_digest"] == bundle.digest
        and lease["author"] == author
        and lease["start"] <= (time.time() if at is None else at) < lease["expires"],
        "Invalid or expired lease",
    )
    _verify_sessions(bundle, review)
    packet = _packet(bundle)
    reports = []
    for draft, report in (
        (directory / "draft.json", review / "facts.json"),
        (review / "proposal.json", review / "proposal_facts.json"),
    ):
        facts = _read(report)
        _verify_facts(packet, _read(draft), facts)
        reports.append(facts)
    return bundle, lease, sorted({t for r in reports for t in r["manual_frames"]})


def _adopt(bundle, review):
    packet = _packet(bundle)
    d = bundle.directory
    plan = _read(d / "plan.json")
    draft = _read(review / "proposal.json")
    scan = _read(d / "scan.json")
    report = scan_episode(
        packet,
        plan,
        draft,
        events=_read(d / "evidence.json")["events"],
        visual_changes=scan["visual_changes"],
        validation_version=scan.get("validation_version", 1),
    )
    require(report == _read(review / "scan.json"), "Proposal scan changed")
    files = {name: (d / name).read_bytes() for name in _FILES}
    files.update(
        {
            "source.json": json_bytes(
                dict(
                    **_read(d / "source.json"),
                    parent_digest=bundle.digest,
                    facts_digest=_digest(review / "proposal_facts.json"),
                )
            ),
            "draft.json": json_bytes(draft),
            "scan.json": json_bytes(report),
            "actions.jsonl": b"".join(
                map(json_bytes, compile_episode_records(packet, plan, draft))
            ),
        }
    )
    return seal(d.parent.parent, files, child=True)


def check_history(rows):
    seen = set()
    shared = {}
    for i, row in enumerate(rows):
        before = row["state_before"]
        require(
            row["record_id"] not in seen
            and before["prior_memory"] == prior_memory(rows[:i], before["frame"]),
            "Invalid prior_memory",
        )
        seen.add(row["record_id"])
        for state, clock in ((before, "frame"), (row["result"], "confirmed_frame")):
            fields = {
                k: state[k]
                for k in ("object_states", "grippers", "mobile_base", "relations")
                if k in state
            }
            require(
                shared.setdefault(state[clock], fields) == fields,
                "Divergent shared state",
            )


def apply_corrections(rows, patches):
    """Validate every source on a private copy, then rebuild all dependent memories."""
    check_history(rows)
    result = thaw(rows)
    for edit in patches:
        t, field, old, new = (
            edit[k] for k in ("frame", "field", "original", "replacement")
        )
        require(
            type(t) is int
            and isinstance(field, (tuple, list))
            and len(field) in (2, 3)
            and isinstance(old, str)
            and isinstance(new, str)
            and new.strip()
            and old != new,
            "Invalid correction",
        )
        targets = []
        key = field[-1]
        if field[0] == "memory_update" and len(field) == 2:
            targets = [
                r["memory_update"]
                for r in result
                if r["result"]["confirmed_frame"] == t and old in r["memory_update"]
            ]
            require(len(targets) == 1, "Ambiguous memory source")
        else:
            require(
                (len(field) == 2 and field[0] in ("relations", "object_states"))
                or (len(field) == 3 and field[0] == "grippers" and key == "description")
                or list(field) == ["mobile_base", "description"],
                "Only reviewed physical prose or memory is editable",
            )
            for row in result:
                for state, clock in (
                    (row["state_before"], "frame"),
                    (row["result"], "confirmed_frame"),
                ):
                    if state[clock] == t:
                        for part in field[:-1]:
                            require(
                                isinstance(part, str) and part in state,
                                "Unknown correction source",
                            )
                            state = state[part]
                        targets.append(state)
        require(targets, "No matching state")
        for target in targets:
            require(
                (
                    (
                        isinstance(target, list)
                        and type(key) is int
                        and 0 <= key < len(target)
                    )
                    or (
                        isinstance(target, dict)
                        and isinstance(key, str)
                        and key in target
                    )
                )
                and target[key] == old,
                "Correction source changed",
            )
            target[key] = new
    for i, row in enumerate(result):
        state = row["state_before"]
        state["prior_memory"] = prior_memory(result[:i], state["frame"])
    check_history(result)
    return result


def _training_rows(bundle, patches):
    for patch in patches:
        require(
            patch.get("episode", bundle.episode) == bundle.episode
            and patch.get("run", bundle.digest) == bundle.digest,
            "Wrong correction version",
        )
    rows = [
        json.loads(line)
        for line in (bundle.directory / "actions.jsonl").read_bytes().splitlines()
    ]
    packet = _packet(bundle)
    validate_episode_records(packet, rows)
    corrected = apply_corrections(rows, patches)
    validate_episode_records(packet, corrected)
    if patches:
        # The only writable text is mirrored back into a temporary draft so
        # future claims and physical contradictions cannot bypass the scan.
        directory = bundle.directory
        draft = _read(directory / "draft.json")
        plan = _read(directory / "plan.json")
        for action, row in zip(draft["actions"], corrected, strict=True):
            action["memory_update"] = row["memory_update"]
            for key, t in (
                ("state_before", action["start"]),
                ("result", action["confirm"]),
            ):
                item = row[key]
                state = draft["states"][str(t)]
                state.update(objects=item["object_states"], relations=item["relations"])
                for arm, description in item["grippers"].items():
                    state[arm] = description["description"]
                if "mobile_base" in item:
                    state["mobile_base"] = item["mobile_base"]["description"]
        scan = _read(directory / "scan.json")
        scan_episode(
            packet,
            plan,
            draft,
            events=_read(directory / "evidence.json")["events"],
            visual_changes=scan["visual_changes"],
            validation_version=scan.get("validation_version", 1),
        )
        require(
            compile_episode_records(packet, plan, draft) == corrected,
            "Noncanonical corrections",
        )
    return corrected


def _receipt(path, body):
    return AuditReceipt(
        path.parent,
        body["sealed_digest"],
        body["version_digest"],
        body["facts_digest"],
        body["handoff_digest"],
        body["verdict"],
        body["reviewer"],
        _digest(path),
    )


def check_verdict_target(handoff, reviewer, note):
    """Check the complete target before a batch starts signing individual receipts."""
    path = Path(handoff)
    require(not (path.parent / "receipt.json").exists(), "Verdict already recorded")
    bundle, lease, manual = verify_handoff(path)
    require(reviewer == lease["reviewer"], "Wrong lease reviewer")
    require(
        isinstance(note, str) and (not manual or note.strip()),
        "Disposition note required for manual_frames",
    )
    return bundle, lease, manual


def record_verdict(
    handoff, verdict, *, reviewer, note="", adopt_proposal=False, patches=()
):
    path = Path(handoff)
    root = path.parent
    require(root.is_dir(), "Missing episode")
    with exclusive(root):
        require(
            verdict in ("approved", "needs_revision", "escalated"), "Invalid verdict"
        )
        require(
            type(adopt_proposal) is bool
            and (verdict == "approved" or not (patches or adopt_proposal)),
            "Only an approval may select a training version",
        )
        bundle, lease, manual = check_verdict_target(path, reviewer, note)
        data = _read(path)
        version = _adopt(bundle, root / "review") if adopt_proposal else bundle
        if patches:
            _training_rows(version, patches)
        now = time.time()
        require(now < lease["expires"], "Expired lease")
        body = {
            "sealed_digest": bundle.digest,
            "version_digest": version.digest,
            "reviewer": reviewer,
            "verdict": verdict,
            "note": note,
            "manual_frames": manual,
            "adopt_proposal": adopt_proposal,
            "handoff_digest": _digest(path),
            "facts_digest": data[
                "proposal_facts_digest" if adopt_proposal else "facts_digest"
            ],
            "decided_at": now,
            "patches": patches,
        }
        dest = root / "receipt.json"
        pin(dest, json_bytes(body))
        pin(root / "VERDICT", (_digest(dest) + "\n").encode())
        return _receipt(dest, body)


def load_receipt(directory):
    """Reopen a durable verdict. Export independently revalidates its entire evidence chain."""
    root = Path(directory)
    path = root / "receipt.json"
    receipt = _receipt(path, _read(path))
    require(
        _digest(root / "VERDICT") == sha256_hex(receipt.digest + "\n"),
        "Invalid receipt",
    )
    return receipt


def _approved_rows(receipt, patches):
    root = receipt.directory
    path = root / "receipt.json"
    body = _read(path)
    require(load_receipt(root) == receipt, "Invalid receipt")
    handoff = root / "handoff.json"
    bundle, lease, manual = verify_handoff(handoff, at=body["decided_at"])
    data = _read(handoff)
    adopted = body["adopt_proposal"]
    require(
        receipt.reviewer == lease["reviewer"]
        and receipt.handoff_digest == _digest(handoff)
        and receipt.sealed_digest == bundle.digest
        and (not manual or body["note"].strip())
        and receipt.facts_digest
        == data["proposal_facts_digest" if adopted else "facts_digest"],
        "Receipt does not match the handoff",
    )
    version = _version(root, receipt.version_digest)
    if adopted:
        source = _read(version.directory / "source.json")
        require(
            source["parent_digest"] == bundle.digest
            and source["facts_digest"] == receipt.facts_digest
            and _digest(version.directory / "draft.json") == data["proposal_digest"],
            "Invalid child version",
        )
    else:
        require(version == bundle, "Unapproved version")
    require(
        _read(version.directory / "batch.json").get("training_allowed") is True,
        "Training excluded",
    )
    for directory in (root, root.parent):
        experiment = directory / "experiment.json"
        require(
            not experiment.is_symlink()
            and (
                not experiment.exists()
                or _read(experiment).get("training_allowed", True) is True
            ),
            "Experiment excluded from training",
        )
    require(
        patches is None or thaw(patches) == body["patches"], "Unreviewed corrections"
    )
    return _training_rows(version, body["patches"])


def export_approved_training(receipt, output, *, patches=None):
    """Publish one receipt or an ordered batch atomically. A patch belongs to one verdict."""
    receipts = tuple(receipt) if isinstance(receipt, (list, tuple)) else (receipt,)
    require(
        receipts
        and all(
            isinstance(r, AuditReceipt) and r.verdict == "approved" for r in receipts
        ),
        "Approved receipt required",
    )
    require(
        patches is None or len(receipts) == 1,
        "Bind batch patches to individual verdicts",
    )
    out = Path(output)
    require(
        not out.is_symlink()
        and all(
            not out.resolve().is_relative_to((r.directory / "sealed").resolve())
            for r in receipts
        ),
        "Unsafe export",
    )
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "cot_actions.jsonl"
    seen = set()
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        staged = Path(tmp) / dest.name
        with staged.open("wb") as stream:
            for item in receipts:
                for row in _approved_rows(item, patches):
                    key = row["record_id"]
                    require(key not in seen, "Duplicate training record")
                    seen.add(key)
                    stream.write(json_bytes(row))
        try:
            os.link(staged, dest)
        except FileExistsError:
            if _digest(dest) != _digest(staged):
                raise SnapshotConflict("Training export already exists") from None
    return dest
