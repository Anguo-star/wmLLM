"""Pure synthetic inputs and an in-process, deterministic single-call transport."""

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace

import numpy as np
import pytest
from test_cot_episode_m1_m2 import draft, packet, plan, response, views

from wmllm.agent.backends import InvokeRequest, InvokeResult, TokenUsage
from wmllm.dataset.cot import review
from wmllm.dataset.cot.annotate import repair
from wmllm.dataset.cot.annotate.units import plan_units
from wmllm.dataset.cot.audit import blind, facts, projection, release, spatial
from wmllm.dataset.cot.core.budget import EpisodeCalls, TokenBudgetTracker
from wmllm.dataset.cot.core.contracts import BudgetExceededError, SessionConflict, thaw
from wmllm.dataset.cot.episode import EpisodeBatch, SnapshotConflict, verify_seal
from wmllm.dataset.cot.ingest import vision
from wmllm.dataset.cot.validation.episode_rules import collect_episode_issues


def read(path):
    return json.loads(path.read_bytes())


class Model:
    backend = "mock"
    mode = "single_call"

    def __init__(self, **answers):
        self.answers = answers
        self.requests = []
        self.reuse = False

    def usage_upper_bound(self, request):
        return 20, 5

    def invoke(self, request):
        self.requests.append(request)
        role = request.schema_name
        q = json.loads(request.messages[-1]["content"])
        if role in self.answers:
            data = self.answers[role](q)
        elif role == "episode_unit":
            data = response(q["effectors"], q["required_states"], len(q["spans"]))
        elif role in ("episode_repair", "episode_self_check"):
            data = {"actions": {}, "states": {}}
        elif role == "observe":
            data = {
                "facts": [
                    {
                        "subject": "scene",
                        "kind": "contact",
                        "fact": "No visible touch.",
                        "certainty": "observed",
                        "frames": [q["now"]],
                    }
                ]
            }
            if "instance_history" in request.schema["properties"]:
                data["instance_history"] = []
        elif role in ("compare", "arbitrate"):
            data = check(
                q, "OK" if role == "arbitrate" else "P2", int(role == "compare")
            )
        elif role == "spatial":
            data = spatial_reply(q)
        elif role.startswith("blind_"):
            data = ratings(q, "OK")
        else:
            raise AssertionError(role)
        return InvokeResult(
            text="",
            data=data,
            request_id=f"thread{1 if self.reuse else len(self.requests)}:turn",
            usage=TokenUsage(
                input_tokens=20,
                cached_input_tokens=10,
                output_tokens=5,
                total_tokens=25,
            ),
        )

    def calls(self, role):
        return [
            json.loads(r.messages[-1]["content"])
            for r in self.requests
            if r.schema_name == role
        ]


def check(q, grade, index=1):
    return {
        "checks": [
            {
                "kind": "contact",
                "field": "objects",
                "grade": grade,
                "index": index,
                "check": "The gap is visible.",
                "frames": [q["now"]],
            }
        ]
    }


def spatial_reply(q):
    return {
        "states": {},
        "actions": {},
        "spatial_checks": {k: [] for k in q["candidate"]["actions"]},
    }


def ratings(q, level):
    return {
        k: {
            "grade": level,
            "field": "none",
            "evidence": "Visible in the supplied image.",
        }
        for k in q["versions"]
    }


def revise(p, g, d, m, **options):
    units, _ = plan_units(p, g)
    return repair.revise_episode(
        p,
        g,
        units,
        d,
        lambda t: views(p, t),
        m,
        "model",
        events=[],
        visual_changes=[],
        tiered=options.get("tiered", True),
        compact=options.get("compact", False),
        proposal=options.get("proposal", False),
        validation_version=options.get("validation_version", repair.VALIDATION_VERSION),
    )


def with_z(main=20, reverse=2):
    p = packet(5)
    rows = thaw(p.trajectory)
    for row, value in zip(
        rows,
        [0, main, main - reverse, main - 1 if reverse else main, main],
        strict=True,
    ):
        row["state"]["arm"]["position_mm"][2] = value
    if reverse == 0:
        rows[3]["state"]["arm"]["position_mm"][2] = main
    p = replace(p, trajectory=rows)
    g = plan((0, p.n))
    d = thaw(draft(p, g))
    d["actions"][0]["motion"]["arm"] = (
        "Moves left and rises with a slight dip then shifts right."
    )
    return p, g, d


@pytest.mark.parametrize(
    ("gap", "label"),
    [
        (0, "nearly closed"),
        (2, "slightly open"),
        (10, "partly open"),
        (28, "widely open"),
        (38, "nearly fully open"),
    ],
)
def test_aperture_only(gap, label):
    p = packet(source="fineart")
    rows = thaw(p.trajectory)
    rows[0]["state"]["left"]["carriage_mm"] = gap
    p = replace(p, trajectory=rows)
    g = plan((0, p.n))
    d = thaw(draft(p, g))
    old = "widely open" if label != "widely open" else "nearly closed"
    d["states"]["0"]["left"] = f"The left hand is {old}."
    m = Model()
    corrected, scan = revise(p, g, d, m, proposal=True)
    assert corrected["states"]["0"]["left"] == f"The left hand is {label}."
    assert not m.requests and not any(
        v["rule"] == "state_aperture_review" for v in scan["findings"]
    )
    for suffix in (
        " and nearly closed.",
        " for the part.",
        " around the block.",
        " and touching a part.",
    ):
        assert (
            repair.correct_absolute_grade(
                "The left hand is " + old + suffix, "left", gap
            )
            is None
        )
    p = packet()
    d = thaw(draft(p, g))
    d["states"]["0"]["arm"] = "The hand is nearly closed."
    assert thaw(revise(p, g, d, m)[0]) == d and not m.requests


@pytest.mark.parametrize(("main", "reverse"), [(15.0, 2.0), (20.0, 5.0), (20.0, 0.0)])
def test_strict_z_thresholds(main, reverse):
    p, _g, d = with_z(main, reverse)
    assert repair.motion_request(p, d["actions"][0], "arm") is None


GOOD = "Moves left and rises with a minor vertical adjustment then shifts right."


def test_z_anchors_and_atomic_rollback():
    p, g, d = with_z()
    action = d["actions"][0]
    req = repair.motion_request(p, action, "arm")
    assert req["reverse_frames"] == [1, 2]
    assert repair.checked_motion(req, {"motion": GOOD}) == GOOD
    assert repair.checked_motion(
        req, {"motion": "Moves left and rises then shifts right."}
    )
    for bad in (
        "Rises and moves left then shifts right.",
        GOOD + " Holds the load.",
        GOOD.replace("adjustment", "rise"),
        "Moves left then shifts right and rises.",
        "Moves left and rises then shifts right with a minor adjustment.",
    ):
        assert repair.checked_motion(req, {"motion": bad}) is None
    for text in (
        "Dips slightly then rises.",
        "Touches the block and rises with a slight dip.",
        "Both hands rise with a slight dip.",
        "Possibly rises with a slight dip.",
    ):
        assert (
            repair.motion_request(p, dict(action, motion={"arm": text}), "arm") is None
        )
    assert (
        repair.motion_request(p, dict(action, actors=["arm", "other"]), "arm") is None
    )
    m = Model(episode_low_repair=lambda q: {"motion": GOOD})
    # Version 1 sent measured minor reversals for editing. Preserve its replay.
    corrected, scan = revise(p, g, d, m, validation_version=1)
    assert corrected["actions"][0]["motion"]["arm"] == GOOD and not scan["errors"]
    assert (
        len(m.requests) == 1
        and m.requests[0].effort == "low"
        and not m.requests[0].frames
    )
    before = collect_episode_issues(p, g, d, validation_version=1)
    warning = {"rule": "new", "path": "other"}
    before["findings"].append(warning)

    def rescan(candidate):
        new = collect_episode_issues(p, g, candidate, validation_version=1)
        new["findings"] += [warning, warning]
        return new

    restored, _ = repair.tiered_repair(p, d, before, rescan, m, "model", "initial")
    assert restored is d and "dip" in action["motion"]["arm"]
    before["findings"].append({"action_index": 0, "rule": "other", "path": "other"})
    n = len(m.requests)
    repair.tiered_repair(p, d, before, rescan, m, "model", "initial")
    assert len(m.requests) == n


@pytest.mark.parametrize("mode", ["timeout", "drift", "wrong_shape"])
def test_bad_low_falls_back_and_edits_are_bounded(mode):
    p, g, d = with_z()

    def low(q):
        if mode == "timeout":
            raise TimeoutError
        return (
            {}
            if mode == "wrong_shape"
            else {"motion": "Rises and moves left then shifts right."}
        )

    m = Model(
        episode_low_repair=low,
        episode_repair=lambda q: {
            "actions": {"0": {"motion": {"arm": GOOD}}},
            "states": {},
        },
    )
    assert (
        revise(p, g, d, m, validation_version=1)[0]["actions"][0]["motion"]["arm"]
        == GOOD
    )
    assert (
        len(m.requests) == 2
        and m.requests[-1].frames
        and m.requests[-1].effort == "medium"
    )
    m = Model()
    with pytest.raises(repair.EditorialConflict):
        revise(p, g, d, m, tiered=False, validation_version=1)
    assert len(m.calls("episode_repair")) == 4


@pytest.mark.parametrize(
    "mode", ["keep", "review", "invalid", "missing", "reversed", "exception"]
)
def test_compact_all_or_nothing(mode):
    p = packet()
    rows = thaw(p.trajectory)
    for row in rows:
        row["state"]["arm"]["position_mm"] = [0, 0, 0]
    p = replace(p, trajectory=rows)
    g = plan((0, 5), (5, 10))
    d = draft(p, g)

    def triage(q):
        if mode == "exception":
            raise TimeoutError
        checks = [
            {
                "action": item["action"],
                "arm": "arm",
                "decision": "keep",
                "frames": [item["samples"][0][0], item["samples"][-1][0]],
                "evidence": "DO_NOT_FORWARD",
            }
            for item in q["items"]
        ]
        if mode == "review":
            checks[-1]["decision"] = "review"
        elif mode == "invalid":
            checks[-1]["frames"] = [1, 999]
        elif mode == "missing":
            checks.pop()
        elif mode == "reversed":
            checks.reverse()
        return {"checks": checks}

    m = Model(episode_compact_self_check=triage)
    revise(p, g, d, m, compact=True)
    assert m.requests[0].effort == "low" and not m.requests[0].frames
    assert len(m.calls("episode_compact_self_check")[0]["items"]) == 2
    if mode == "keep":
        assert len(m.requests) == 1
    else:
        assert (
            len(m.requests) == 2
            and m.requests[-1].frames
            and m.requests[-1].effort == "medium"
        )
        assert "DO_NOT_FORWARD" not in str(m.requests[-1].messages)
        assert ("samples" in str(m.calls("episode_self_check"))) == (mode == "review")
    p, g, d = with_z()
    item = repair.motion_evidence(p, d["actions"][0], 0, "arm", [])
    assert item["half_travel"]["z"][0] == [1, 20] and item["phases"]["z"][2] == [2, 18]


@pytest.mark.parametrize("key", ["tiered_repair", "compact_self_check"])
def test_batch_policy_frozen(tmp_path, key):
    p = packet()
    m = Model()
    EpisodeBatch(tmp_path, m, "model").run(
        p, lambda t: views(p, t), plan=plan((0, p.n))
    )
    with pytest.raises(SnapshotConflict):
        EpisodeBatch(tmp_path, m, "model", **{key: not p.profile.config[key]}).run(
            p, lambda t: views(p, t), plan=plan((0, p.n))
        )


def test_concurrent_weighted_and_exhausted_replay(tmp_path):
    started, finish = threading.Event(), threading.Event()

    def wait(q):
        started.set()
        assert finish.wait(5)
        return {}

    m = Model(test=wait)
    parent = TokenBudgetTracker(
        None, max_weighted_credits=45, require_exact_usage_bound=True
    )

    def call(index):
        tracker = TokenBudgetTracker(None, parent=parent)
        caller = EpisodeCalls(m, tmp_path, (index,), tracker)
        return caller.invoke(
            InvokeRequest(
                model="model",
                schema_name="test",
                messages=({"role": "user", "content": "{}"},),
            )
        )

    with ThreadPoolExecutor(2) as pool:
        future = pool.submit(call, 0)
        assert started.wait(5)
        try:
            with pytest.raises(BudgetExceededError):
                call(1)
        finally:
            finish.set()
        first = future.result()
    assert call(0).request_id == first.request_id
    assert (
        parent.live_weighted_credits == 35.5 and parent.in_flight_weighted_credits == 0
    )
    assert len(m.requests) == parent.replayed_calls == 1


def test_independent_witness_and_arbitration():
    p = replace(
        packet(physical_review={"non_high_sample_rate": 1}),
        task="HIDDEN_TASK",
        locator={"path": "HIDDEN_PATH"},
    )
    states = draft(p, plan((0, 10)))["states"]
    m = Model(compare=lambda q: check(q, "P1"))
    report = facts.review_facts(
        p, states, lambda t: views(p, t), m, "model", instance_history=True
    )
    assert report["manual_frames"] == [0, 9] and len(m.calls("arbitrate")) == 1
    assert not report["results"][0]["adjudicated"]
    last = report["results"][-1]
    assert (
        last["adjudicated"]
        and last["first"][0]["grade"] == "P1"
        and last["checks"][0]["grade"] == "OK"
    )
    for req in m.requests:
        q = json.loads(req.messages[1]["content"])
        assert (
            max(t.timestamp_s for t in req.frames)
            <= p.trajectory[q["now"]]["timestamp"]
        )
        assert [r["frame"] for r in q["measurements"]] == sorted(
            {r["frame"] for r in q["measurements"]}
        )
        if req.schema_name == "observe":
            for token in (
                "HIDDEN",
                "candidate",
                "red_block",
                "inventory",
                "route",
                "task",
                "risk",
            ):
                assert token not in req.messages[-1]["content"]
        if req.schema_name == "arbitrate":
            assert "observations" not in q and "checks" not in q and "candidate" in q
    bad = check({"now": 0}, "OK")
    with pytest.raises(ValueError, match="exactly once"):
        facts.validate_result(p.profile, bad, [0], count=2)
    bad["checks"] *= 2
    with pytest.raises(ValueError, match="exactly once"):
        facts.validate_result(p.profile, bad, [0], count=1)
    with pytest.raises(ValueError, match="history"):
        facts.validate_result(
            p.profile,
            {
                "facts": [
                    {
                        "kind": "identity",
                        "subject": "scene",
                        "certainty": "uncertain",
                        "fact": "One object.",
                        "frames": [0],
                    }
                ],
                "instance_history": [
                    {
                        "local_id": "block",
                        "initial": "red",
                        "continuity": "uncertain",
                        "observations": [{"frame": 1, "fact": "Visible."}],
                    }
                ],
            },
            [0],
            history=True,
        )


def test_empty_physical_report_and_priority():
    p = packet(physical_review={"non_high_sample_rate": 0})
    m = Model()
    states = draft(p, plan((0, 10)))["states"]
    report = facts.review_facts(p, states, lambda t: views(p, t), m, "model")
    assert report["inspected"] == 0 and report["manual_frames"] == [] and not m.requests
    rows = thaw(p.trajectory)
    rows[-1]["state"]["arm"]["relative_opening"] = 0.0
    p = replace(p, trajectory=rows)
    assert (
        facts.review_facts(p, states, lambda t: views(p, t), m, "model")["inspected"]
        == 1
    )


@pytest.mark.parametrize("source", ["fineart", "robocasa_atomic"])
def test_spatial_camera_frame_and_identity(source):
    p = packet(source=source)
    unit = plan_units(p, plan((0, 5), (5, 10)))[0][0]
    emb = p.profile.embodiment
    inventory = [{"id": "red_block"}]
    row = {
        "object": "red_block",
        "part": "base",
        "camera": emb["fixed_cameras"][0],
        "reference": "table edge",
        "finding": "Looks stationary.",
        "frames": [0, 5],
        "confidence": "observed",
    }

    def validate(**changes):
        spatial.validate_spatial(
            p.profile, unit, inventory, {"0": [{**row, **changes}], "1": []}
        )

    if emb["has_mobile_base"]:
        with pytest.raises(ValueError, match="static"):
            validate()
    else:
        validate()
        validate(object="unidentified", confidence="uncertain")
        for changes in (
            {"object": "unidentified"},
            {"object": "other"},
            {"camera": emb["wrist_cameras"][0]},
            {"frames": [0, 9]},
            {"frames": [5, 0]},
            {"frames": [0, 0]},
            {"frames": [0]},
        ):
            with pytest.raises(ValueError):
                validate(**changes)
    with pytest.raises(ValueError):
        spatial.validate_spatial(p.profile, unit, inventory, {"0": []})


def test_blind_selection_and_votes():
    p = packet(blind_review={"include_all_changes": True})
    g = plan((0, 5), (5, 10))
    original = draft(p, g)
    changed = thaw(original)
    for item in changed["actions"]:
        item["name"] = "Move forward"
    changed["states"]["9"]["arm"] = "The hand is still."
    spec = p.profile.config["blind_review"]
    chosen = blind.select(p.episode, thaw(original), changed, spec)
    assert (
        chosen["sample"] == blind.select(p.episode, original, original, spec)["sample"]
    )
    levels = iter(["P0", "P1", "OK"] * 2)
    m = Model(blind_action=lambda q: ratings(q, next(levels)))
    report = blind.blind_review(
        p,
        plan_units(p, g)[0],
        thaw(original),
        changed,
        lambda t: views(p, t),
        m,
        "model",
    )
    assert (
        report["summary"]["sample"]
        == report["summary"]["extra"]
        == report["summary"]["extra_states"]
        == 1
    )
    assert report["summary"]["sample_grades"]["sealed"]["P1"] == 1
    assert sum(report["summary"]["sample_grades"]["proposal"].values()) == 1
    assert len(m.calls("blind_action")) == 6 and len(m.calls("blind_state")) == 4
    a, b = m.calls("blind_action")[:2]
    assert a["versions"]["A"] == b["versions"]["B"] != a["versions"]["B"]
    for q in m.calls("blind_state"):
        assert "outcome" not in str(q) and not {
            "route",
            "proposal",
            "sealed",
            "verdict",
        }.intersection(q)
    for votes, expected in (
        (["P0", "P1", "OK"], "P1"),
        (["P0", "P0", "P1"], "P0"),
        (["U", "P0", "OK"], "U"),
        (["OK", "P1", "P2"], "U"),
        (["OK", "P2", "P2"], "P2"),
    ):
        assert blind.majority(votes) == expected


def pipeline(tmp_path, m, *, reviewer="reviewer", training=True, rate=1):
    p = packet(
        actions_per_unit=1,
        physical_review={"non_high_sample_rate": rate},
        blind_review={"include_all_changes": True},
    )
    g = plan((0, 5), (5, 10))
    batch = EpisodeBatch(
        tmp_path, m, "model", author="writer", training_allowed=training
    )
    return batch.run_pipeline(p, lambda t: views(p, t), plan=g, reviewer=reviewer)


def test_independent_pipeline_child_and_training(tmp_path):
    def review(q):
        data = spatial_reply(q)
        if not q["start_action"]:
            if "retry" not in q:
                data["spatial_checks"] = {}
                return data
            assert q["retry"]["allowed_frames"]["0"][0] == 0
            data["states"]["5"] = {"arm": "The hand is hovering."}
            data["actions"]["0"] = {"memory_update": ["The hand approaches the block."]}
        else:
            assert "5" in q["candidate"]["states"] and 5 not in q["required_states"]
        return data

    m = Model(spatial=review)
    path = pipeline(tmp_path, m)
    base = path.parent
    data = read(path)
    assert data["state"] == "awaiting_verdict" and not (base / "receipt.json").exists()
    assert len(m.calls("spatial")) == 3 and len(m.calls("observe")) == 6
    assert "spatial_checks" not in (base / "review/proposal.json").read_text()
    assert pipeline(tmp_path, m) == path and len(m.calls("spatial")) == 3
    with pytest.raises(ValueError, match="note"):
        release.record_verdict(path, "approved", reviewer="reviewer")
    patches = [
        {
            "field": ["grippers", "arm", "description"],
            "frame": 5,
            "original": "The hand is hovering.",
            "replacement": "The hand hovers above the block.",
        },
        {
            "field": ["memory_update", 0],
            "frame": 5,
            "original": "The hand approaches the block.",
            "replacement": "The hand moved toward the block.",
        },
    ]
    receipt = release.record_verdict(
        path,
        "approved",
        reviewer="reviewer",
        adopt_proposal=True,
        note="Verified all listed frames.",
        patches=patches,
    )
    assert release.load_receipt(base) == receipt
    original = verify_seal(base / "sealed" / receipt.sealed_digest)
    child = verify_seal(base / "sealed" / receipt.version_digest)
    assert (
        child.digest != original.digest
        and receipt.facts_digest == data["proposal_facts_digest"]
    )
    assert (
        read(original.directory / "draft.json")["states"]["5"]["arm"]
        == "Clear of the block."
    )
    with pytest.raises(ValueError, match="Unreviewed"):
        release.export_approved_training(receipt, tmp_path / "other", patches=[])
    output = release.export_approved_training(receipt, tmp_path / "training")
    assert (
        output.name == "cot_actions.jsonl"
        and "spatial_checks" not in output.read_text()
    )
    rows = list(map(json.loads, output.read_text().splitlines()))
    assert all(
        not projection.forward_safe_label(r)
        and r["provenance"]["forward_safe_pre_state"] is False
        for r in rows
    )
    assert rows[0]["result"]["grippers"] == rows[1]["state_before"]["grippers"]
    assert (
        rows[0]["result"]["grippers"]["arm"]["description"] == patches[0]["replacement"]
    )
    assert (
        rows[1]["state_before"]["prior_memory"][0]["memory"]
        == rows[0]["memory_update"]
        == [patches[1]["replacement"]]
    )
    with pytest.raises(ValueError, match="source"):
        release.apply_corrections(rows, patches)
    rows[1]["state_before"]["prior_memory"].clear()
    with pytest.raises(ValueError, match="prior_memory"):
        release.check_history(rows)
    with pytest.raises(ValueError):
        release.export_approved_training(
            replace(receipt, version_digest=original.digest), tmp_path / "bad"
        )
    (base / "receipt.json").write_bytes((base / "receipt.json").read_bytes() + b" ")
    with pytest.raises(ValueError, match="receipt"):
        release.export_approved_training(receipt, tmp_path / "bad")


def test_must_be_independent_and_valid_lease(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="Independent"):
        pipeline(tmp_path / "same", Model(), reviewer=" Writer ")
    m = Model()
    m.reuse = True
    with pytest.raises(ValueError, match="thread_id"):
        pipeline(tmp_path / "reuse", m)
    path = pipeline(tmp_path / "valid", Model(), rate=0)
    assert read(path.parent / "review/facts.json")["inspected"] == 0
    with pytest.raises(ValueError, match="reviewer"):
        release.record_verdict(path, "approved", reviewer="other")
    monkeypatch.setattr(release.time, "time", lambda: 1e12)
    with pytest.raises(ValueError, match="lease"):
        release.record_verdict(path, "approved", reviewer="reviewer")


@pytest.mark.parametrize(
    "artifact",
    [
        "sealed",
        "facts.json",
        "proposal.json",
        "blind.json",
        "sessions.json",
        "facts_registered.json",
        "lease.json",
    ],
)
def test_tampering_blocks_verdict_and_export(tmp_path, artifact):
    path = pipeline(tmp_path, Model(), rate=0)
    root = path.parent
    receipt = release.record_verdict(path, "approved", reviewer="reviewer")
    file = root / "review" / artifact
    if artifact == "sealed":
        file = root / "sealed" / receipt.sealed_digest / "draft.json"
        file.chmod(0o644)
    file.write_bytes(file.read_bytes() + b" ")
    with pytest.raises(ValueError):
        release.verify_handoff(path)
    with pytest.raises(ValueError):
        release.export_approved_training(receipt, tmp_path / "bad")


@pytest.mark.parametrize("verdict", ["needs_revision", "escalated", "approved"])
def test_excluded_training(tmp_path, verdict):
    path = pipeline(tmp_path, Model(), training=False, rate=0)
    receipt = release.record_verdict(path, verdict, reviewer="reviewer")
    with pytest.raises(ValueError):
        release.export_approved_training(receipt, tmp_path / "bad")


@pytest.mark.parametrize("kind", ["describe", "decide", "slow_act", "predict"])
def test_causal_invariance(kind):
    row = {
        "task": "Move a block",
        "observations": [
            {
                "frame": t,
                "images": [bytes([t])],
                "state": {
                    "arm": {
                        "position_mm": [t, 0, 0],
                        "relative_opening": 0.1,
                        "description": "hidden",
                    }
                },
            }
            for t in range(5)
        ],
        "candidate_action": {
            "description": "Reach toward the block",
            "result": "hidden",
            "control": [1, 0, 0],
        },
        "source": {"dataset_id": "droid_failure", "path": "/failure"},
        "state_before": {"description": "hidden"},
    }
    view = projection.project_forward(row, 2, kind)

    def serialized(v):
        return json.dumps(
            asdict(projection.forward_request(v, "model")), sort_keys=True
        ).encode()

    assert len(view.images) == 3 and ("candidate_action" in view.payload) == (
        kind == "predict"
    )
    for t in (3, 4):
        row["observations"][t].update(images=[object()], state=None)
    for key in (
        "source",
        "result",
        "memory",
        "prior_memory",
        "vifailback_flags",
        "RoboInter",
        "future_boxes",
        "contact_frame",
        "inventory",
        "verdict",
        "spatial_checks",
        "state_before",
        "droid_success",
        "path",
    ):
        row[key] = {"arbitrary": "/foo_success/new", "after": 123}
    changed = projection.project_forward(row, 2, kind)
    assert (
        view == changed
        and view.request_bytes() == changed.request_bytes()
        and serialized(view) == serialized(changed)
    )
    assert b"hidden" not in serialized(view) and b"success" not in serialized(view)
    with pytest.raises(TypeError):
        view.payload["observations"][0]["state"]["arm"]["relative_opening"] = 0


def test_outcome_guard_and_retrospective():
    rec = {
        "images_before": ["before.png"],
        "images_after": ["after.png"],
        "result": {"outcome": "failed"},
    }
    view = projection.project_forward(rec, 1, "compare")
    assert len(view.images) == 2 and "result" in view.payload
    with pytest.raises(ValueError):
        projection.forward_request(view, "model")
    for task in (
        "new_alias_failure/test",
        "x/MySuccessSubset/raw",
        "alias%2FtestFailureSubset",
        "x/success/label",
        r"DROID\failure\image",
    ):
        with pytest.raises(ValueError):
            projection.project_forward(dict(rec, task=task), 1)
    with pytest.raises(ValueError):
        projection.project_forward(
            dict(rec, candidate_action={"description": "The grasp failed."}),
            0,
            "predict",
        )


@pytest.mark.parametrize("stage", ["compare", "spatial", "blind_state", "blind_action"])
def test_reuse_across_audit_roles_fails(tmp_path, stage):
    class ReusingModel(Model):
        def invoke(self, request):
            res = super().invoke(request)
            if request.schema_name == stage:
                first = next(
                    i
                    for i, r in enumerate(self.requests, 1)
                    if r.schema_name == "observe"
                )
                return replace(res, request_id=f"thread{first}:different_turn")
            return res

    with pytest.raises(SessionConflict):
        pipeline(tmp_path, ReusingModel())
    assert not list(tmp_path.rglob("handoff.json"))


def test_shared_text_non_ok_gets_independent_votes():
    p = packet()
    seq = iter(["P2", "OK", "P2"])
    m = Model(blind_state=lambda q: ratings(q, next(seq)))
    same = {"arm": "The hand is stationary."}
    result = blind.assess(
        p, lambda t: views(p, t), m, "model", "state", [0, 1], (same, same), key="state"
    )
    assert result["grades"] == {"sealed": "P2", "proposal": "P2"}
    assert len(m.requests) == 3 and all(
        len(r["versions"]) == 1 for r in m.calls("blind_state")
    )


def test_review_opens_only_the_prefix():
    def build(source):
        p = packet(source=source)
        rows = thaw(p.trajectory)
        rows[1]["target"] = {"future": source}
        rows[-1]["state"]["arm"]["position_mm"][2] = len(source)
        p = replace(
            p,
            trajectory=rows,
            locator={"path": source},
            events=[{"frame": 3, "label": source}],
        )
        seen = []

        def reader(t):
            assert t <= 2
            seen.append(t)
            return views(p, t)

        req = review.episode_request(
            p, reader, "model", cut=2, kind="decide", frames=range(p.n)
        )
        assert seen == [0, 1, 2] and len(req.frames) == 3 * len(p.profile.cameras)
        return json.dumps(asdict(req), sort_keys=True).encode()

    assert build("droid_failure") == build("droid_success")


def test_predict_compiler_uses_only_prefix_for_prompt(tmp_path):
    from tools.data.compile_slow_sft_jsonl import compile_world_state_records

    def build(tag):
        rec = {
            "task": "Raise the gripper",
            "sample_id": "sample",
            "start_frame": 1,
            "observations": [
                {"frame": 1, "images": ["prefix.png"]},
                {"frame": 2, "images": [tag]},
            ],
            "action_payload": {
                "steps": [{"kind": "move", "result": tag}],
                "outcome": tag,
            },
            "after_state": {"state": tag},
            "transition": {"outcome_category": tag},
            "inventory": [tag],
            "prior_memory": [tag],
            "source": tag,
        }
        f = tmp_path / "input.jsonl"
        f.write_text(json.dumps(rec))
        compile_world_state_records([f], tmp_path, tasks=("predict",), val_ratio=0)
        row = read(tmp_path / "train_sft.jsonl")
        assert row["images"] == ["prefix.png"] and tag in row["messages"][-1]["content"]
        return row["messages"][:2]

    assert build("alias_success") == build("alias_failure")


@pytest.mark.parametrize("phase", ["corrected", "proposal"])
def test_one_tiered_pass_on_revisions(phase):
    p, g, d = with_z()
    original = d["actions"][0]["motion"]["arm"]
    if phase == "corrected":
        d["actions"][0]["motion"]["arm"] = "Moves left and rises and narrows."
    m = Model(
        episode_low_repair=lambda q: {"motion": GOOD},
        episode_self_check=lambda q: {
            "states": {},
            "actions": {"0": {"motion": {"arm": original}}},
        },
    )
    corrected, report = revise(
        p, g, d, m, proposal=phase == "proposal", validation_version=1
    )
    assert not report["errors"] and corrected["actions"][0]["motion"]["arm"] == GOOD
    assert [q["phase"] for q in m.calls("episode_low_repair")] == [phase]
    assert not m.calls("episode_repair")


def test_legacy_batch_no_implicit_opt_in(tmp_path):
    p, g, d = with_z()
    d["actions"][0]["motion"]["arm"] = "Moves left and descends sharply."
    batch = EpisodeBatch(tmp_path / "new", Model(), "model")
    other = packet()
    batch.run(other, lambda t: views(other, t), plan=plan((0, other.n)))
    policy = read(tmp_path / "new/batch.json")
    for key in ("tiered_repair", "compact_self_check"):
        del policy[key]
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "batch.json").write_bytes(release.json_bytes(policy))
    m = Model(
        episode_unit=lambda q: {
            "states": d["states"],
            "actions": [
                {
                    k: v
                    for k, v in d["actions"][0].items()
                    if k not in ("start", "end", "confirm", "process_frames")
                }
            ],
        },
        episode_repair=lambda q: {
            "states": {},
            "actions": {"0": {"motion": {"arm": GOOD}}},
        },
    )
    EpisodeBatch(legacy, m, "model").run(p, lambda t: views(p, t), plan=g)
    assert m.calls("episode_repair") and not m.calls("episode_low_repair")
    with pytest.raises(SnapshotConflict, match="Legacy"):
        EpisodeBatch(legacy, m, "model", tiered_repair=True).run(
            p, lambda t: views(p, t), plan=g
        )


def test_batch_export_is_atomic(tmp_path):
    p = packet(physical_review={"non_high_sample_rate": 0})
    m = Model()
    batch = EpisodeBatch(tmp_path / "runs", m, "model", author="author")
    jobs = [
        (replace(p, episode=i), lambda t: views(p, t), plan((0, p.n))) for i in range(2)
    ]
    results = batch.run_batch(jobs, reviewer="reader")
    assert [r["status"] for r in results] == ["awaiting_verdict"] * 2
    receipts = [
        release.record_verdict(h, "approved", reviewer="reader")
        for h in sorted((tmp_path / "runs").glob("*/handoff.json"))
    ]
    dest = tmp_path / "export"
    with pytest.raises(ValueError, match="Duplicate"):
        release.export_approved_training(receipts * 2, dest)
    assert not (dest / "cot_actions.jsonl").exists()
    path = release.export_approved_training(receipts, dest)
    assert [
        json.loads(line)["source"]["episode_id"]
        for line in path.read_text().splitlines()
    ] == [0, 1]
    assert release.export_approved_training(receipts, dest) == path
    root = receipts[-1].directory
    (root / "experiment.json").write_text(json.dumps({"training_allowed": False}))
    with pytest.raises(ValueError, match="Experiment"):
        release.export_approved_training(receipts, tmp_path / "other")
    assert not (tmp_path / "other/cot_actions.jsonl").exists()


def test_no_cv2_bidirectional_shift_and_screen(monkeypatch):
    monkeypatch.setitem(sys.modules, "cv2", None)
    a = np.random.default_rng(9).integers(0, 256, (140, 220), dtype=np.uint8)
    b = a.copy()
    b[23:103, 66:146] = a[26:106, 62:142]
    box = (75, 40, 130, 90)
    refs = [(10, 20, 45, 75), (165, 70, 205, 119)]
    assert vision.relative_shift(a, b, box, refs)["relative_px"] == [4, -3]
    assert vision.relative_shift(b, a, box, refs)["relative_px"] == [-4, 3]
    assert vision.screen(a, b, (50, 20, 150, 110))["status"] == "candidates"


def test_compact_rejects_interaction_or_mixed_unit():
    p = packet()
    g = plan((0, 5), (5, 10))
    d = thaw(draft(p, g))
    unit = plan_units(p, g)[0][0]
    notes = [
        {
            "rule": "kinematic_grip_review",
            "severity": "warning",
            "field": "motion.arm",
            "arm": "arm",
            "action_index": i,
            "path": f"actions[{i}].motion.arm",
        }
        for i in (0, 1)
    ]
    assert len(repair.compact_targets(p, d, unit, notes)) == 2
    assert not repair.compact_targets(p, d, unit, [*notes, {"rule": "other"}])
    for claim in (
        "Holds the block.",
        "Touches the part.",
        "Starts a hand-over.",
        "Both arms move.",
    ):
        d["actions"][1]["motion"]["arm"] = claim
        assert not repair.compact_targets(p, d, unit, notes)


def test_shared_budget_covers_author_and_all_review_stages(tmp_path):
    p = packet(physical_review={"non_high_sample_rate": 1})
    m = Model()
    ledger = TokenBudgetTracker(
        None, max_weighted_credits=10000, require_exact_usage_bound=True
    )
    batch = EpisodeBatch(tmp_path, m, "model", author="author", tracker=ledger)
    batch.run_pipeline(
        p, lambda t: views(p, t), reviewer="reviewer", plan=plan((0, p.n))
    )
    assert {r.schema_name for r in m.requests} == {
        "episode_unit",
        "observe",
        "compare",
        "spatial",
        "blind_action",
        "blind_state",
    }
    assert (
        ledger.live_weighted_credits == len(m.requests) * 35.5
        and ledger.in_flight_weighted_credits == 0
    )
