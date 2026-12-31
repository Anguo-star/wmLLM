"""Synthetic telemetry and native views only. No model backend or dataset required."""

from __future__ import annotations

import hashlib
import json
import sys
import threading
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from wmllm.agent.backends import InvokeResult, TokenUsage
from wmllm.dataset.cot.annotate.compiler import (
    compile_episode_records,
    validate_episode_records,
)
from wmllm.dataset.cot.annotate.planner import select_episode_overview_frames
from wmllm.dataset.cot.annotate.units import merge_patches, plan_units
from wmllm.dataset.cot.annotate.windows import stitch_episode_windows
from wmllm.dataset.cot.core.budget import TokenBudgetTracker
from wmllm.dataset.cot.core.contracts import (
    EpisodeSourcePacket,
    UnitPatch,
    action_indices,
    thaw,
)
from wmllm.dataset.cot.core.schema import (
    build_action_cot_schema,
    build_episode_action_schema,
)
from wmllm.dataset.cot.episode import EpisodeBatch, SnapshotConflict, verify_seal
from wmllm.dataset.cot.ingest import sampling, spans, vision
from wmllm.dataset.cot.ingest.profiles import episode_profile
from wmllm.dataset.cot.ingest.readers import load_episode_source
from wmllm.dataset.cot.validation.episode_rules import scan_episode, validate_plan


def packet(n=10, source="bridge", fps=30, **settings):
    profile = episode_profile(source, overrides=settings)
    poses = []
    calibrated = profile.embodiment["calibrated_aperture"]
    for f in range(n):
        state = {}
        for j, k in enumerate(profile.embodiment["arms"]):
            state[k] = {
                "position_mm": [5 * f, 300 * j, 10],
                "carriage_mm" if calibrated else "relative_opening": 10
                if calibrated
                else 0.5,
            }
        if profile.embodiment["has_mobile_base"]:
            state["mobile_base"] = {"position_mm": [0, 10 * f, 0], "yaw_rad": 0.01 * f}
        target = {k: {**v, "position_mm": [f * 7, 0, 0]} for k, v in state.items()}
        poses.append({"timestamp": f / fps, "state": state, "target": target})
    return EpisodeSourcePacket(profile, 0, fps, poses)


def plan(*pairs, idles=(), oid="red_block"):
    return {
        "inventory": [
            {
                "id": oid,
                "appearance": "Red wooden block",
                "first_visible_frame": 0,
                "role": "object",
            }
        ],
        "spans": [
            {
                "start": s,
                "end": e,
                "hint": "Reach forward",
                "object_ids": [oid],
                "confirm": None,
            }
            for s, e in pairs
        ],
        "other_ranges": [
            {"start": s, "end": e, "reason": "The arm pauses."} for s, e in idles
        ],
    }


def response(eff, frames, count):
    return {
        "states": {
            str(t): {
                **{k: "Clear of the block." for k in eff},
                "objects": {"red_block": "Upright on the table."},
                "relations": ["The block is below the gripper."],
            }
            for t in frames
        },
        "actions": [
            {
                "name": "Reach forward",
                "description": "Move forward toward the red block.",
                "actors": [eff[0]],
                "motion": {k: "Moves forward." for k in eff},
                "transition_reasoning": "The gap narrows while the block stays supported.",
                "memory_update": ["The gripper is closer to the block."],
                "outcome": "in_progress",
                "changes": ["The gap has narrowed."],
            }
            for _ in range(count)
        ],
    }


def patches(p, units):
    return [
        UnitPatch(
            u.start_action,
            **response(p.profile.effectors, u.required_states, len(u.spans)),
        )
        for u in units
    ]


def draft(p, g):
    units, _ = plan_units(p, g)
    return merge_patches(p, units, patches(p, units))


@pytest.mark.parametrize(("s", "e", "last"), [(6, 9, 8), (6, 10, 9), (9, 10, 9)])
def test_half_open_clock(s, e, last):
    p = packet()
    g = plan((s, e), idles=[(0, s)] + ([(e, p.n)] if e < p.n else []))
    assert action_indices(p.n, s, e) == (last, 9, 9)
    (row,) = compile_episode_records(p, g, draft(p, g))
    params = row["action"]["effectors"][0]["parameters"]
    assert params["control_frame"] == last
    assert params["observed_end_frame"] == 9
    assert params["target_translation_delta_mm"][0] == 7 * last - 5 * s
    assert row["result"]["action_end_frame"] == 9
    assert row["action"]["end_frame_exclusive"] == e
    if s == 9:
        assert row["action"]["evidence"] == []


@pytest.mark.parametrize(
    "indices", [(10, 0, 0), (10, 9, 11), (10, 0, 4, 3), (10, 2, 9, 10), (10, True, 4)]
)
def test_invalid_clock(indices):
    with pytest.raises(ValueError):
        action_indices(*indices)


def test_reader_snapshot_and_missing_targets():
    record = {
        "source": "bridge",
        "episode_id": 1,
        "length": 10,
        "fps": 10,
        "states": np.zeros((10, 7)),
        "timestamps": np.arange(10) / 10,
        "events": [{"frame": 2, "sample_id": "touch"}],
    }
    p = load_episode_source(record)
    assert all(r["target"] is None and r["action"] is None for r in p.trajectory)
    record["action"] = np.ones((10, 7))
    with_control = load_episode_source(record)
    record["action"][:] = 0
    assert with_control.trajectory[0]["action"] == (1.0,) * 7
    assert with_control.trajectory[0]["target"] is None
    assert p.events[0]["sample_id"] == "touch"
    with pytest.raises(TypeError):
        p.profile.config["motion"]["turn_mm"] = 1
    with pytest.raises(TypeError):
        p.trajectory[0]["state"]["arm"]["position_mm"][0] = 5
    record["timestamps"][2] = 0
    with pytest.raises(ValueError):
        load_episode_source(record)


def test_idle_reopens_and_confirms_later():
    p = packet(actions_per_unit=1)
    g = plan((0, 4), (6, 10), idles=[(4, 6)])
    units, _ = plan_units(p, g)
    assert [u.required_states for u in units] == [(0, 4), (6, 9)]
    g = plan((0, 3), (3, 6), (6, 10))
    g["spans"][0]["confirm"] = 5
    candidate = thaw(draft(p, g))
    candidate["states"]["5"]["arm"] = "Now beside the block."
    candidate["actions"][1]["outcome"] = "uncertain"
    candidate["actions"][0]["rationale"] = "private"
    candidate["states"]["6"]["pending_actions"] = ["private"]
    rows = compile_episode_records(p, g, candidate)
    assert rows[0]["result"]["action_end_frame"] == 3
    assert (
        rows[0]["result"]["grippers"]["arm"]["description"] == "Now beside the block."
    )
    assert (
        rows[1]["state_before"]["grippers"]["arm"]["description"]
        != "Now beside the block."
    )
    assert rows[1]["state_before"]["prior_memory"] == []
    assert [m["confirmed_frame"] for m in rows[2]["state_before"]["prior_memory"]] == [
        5
    ]
    assert "private" not in json.dumps(rows)
    rows[1]["state_before"]["prior_memory"] = rows[2]["state_before"]["prior_memory"]
    with pytest.raises(ValueError, match="prior_memory"):
        validate_episode_records(p, rows)


def test_protected_reversals_and_overlap():
    values = [0, 83, 23, 112, 30, 125, 1, 72, 20, 101]
    p = packet(source="fineart")
    rows = thaw(p.trajectory)
    for i, x in enumerate(values):
        rows[i]["state"]["left"]["position_mm"] = [x, 0, 20 * (i % 2)]
    p = replace(p, trajectory=rows)
    summary = spans.segment(p, 0, p.n)
    assert [v[1] for v in summary["left"]["steps"]] == list(np.diff(values))
    # At frame 6 the six-frame excursion has returned to 1 mm from the origin.
    assert summary["both_active_trailing_200ms"] == [[1, 5], [7, 9]]
    assert spans.prefix(p, 4)["frames_inclusive"] == [0, 4]
    assert spans.confirmation(p, 5, 8)["frames_inclusive"] == [5, 8]
    assert spans.protected_knots([[0], [0], [0], [40]], [6], [8]) == [0, 2, 3]
    m = packet(source="robocasa_atomic")
    assert spans.segment(m, 0, 10)["mobile_base"]["net"] == [0, 90, 0, 0.09]
    (row,) = compile_episode_records(m, plan((0, 10)), draft(m, plan((0, 10))))
    assert [e["id"] for e in row["action"]["effectors"]] == ["arm", "mobile_base"]
    assert row["result"]["mobile_base"]["yaw_rad"] == 0.09
    assert "carriage_mm" not in json.dumps(row)
    assert "in_progress" not in str(build_action_cot_schema({}))
    assert "in_progress" in str(build_episode_action_schema(p.profile))
    g = plan((0, 10))
    (row,) = compile_episode_records(p, g, draft(p, g))
    assert row["state_before"]["grippers"]["left"]["aperture_grade"] == "partly_open"


def test_greedy_history_and_panels():
    p = packet(180)
    assert sampling.duration_frames(15, 12) == 6
    assert sampling.action_frames(p, 0, 10, {}) == [0, 2, 5, 10]
    assert sampling.action_frames(p, 0, 10, {4: ["grip"]}) == [0, 4, 7, 10]
    items = [
        {"span": [90, 100], "frames": [90, 95, 100]},
        {"span": [100, 110], "frames": [100, 105, 110]},
    ]
    routes = {t: {"risk": "low", "cues": []} for t in (90, 100, 110)}
    events = [
        {"frame": f, "risk": risk, "priority": [], "cues": []}
        for f, risk in [(96, "low"), (100, "high")]
    ]

    def sample(**overrides):
        return sampling.unit_frames(
            items,
            p.fps,
            routes,
            events,
            {**p.profile.config["evidence_sampling"], **overrides},
            drafting=True,
        )

    balanced, panels, hit = sample()
    full, _, _ = sample(profile="full")
    assert 30 in full and 30 not in balanced
    assert not hit and panels == [100] and balanced.count(100) == 1
    assert len(balanced) + len(panels) == len(set(balanced)) + 1
    routes[90]["cues"] = ["both.opposed_jaw_motion"]
    assert sample(protect_bimanual=True) == (full, panels, True)
    routes[90]["cues"] = ["both.proximity"]
    assert sample(protect_bimanual=True) == (full, panels, True)
    assert sample()[0] == balanced
    policy = p.profile.config["evidence_sampling"]
    assert sampling.boundary_frames(90, 15, "medium", policy, drafting=True) == {
        90,
        87,
        75,
        88,
        84,
    }
    assert sampling.boundary_frames(90, 30, "medium", policy, drafting=True) == {
        90,
        84,
        60,
        87,
        78,
    }
    assert sampling.boundary_frames(90, 30, "high", policy, drafting=True) == {
        90,
        84,
        75,
        60,
        30,
        89,
        87,
        78,
        45,
    }


def test_causal_routing_matches_seed_and_always_selects_high():
    p = packet(350, source="fineart")
    rows = thaw(p.trajectory)
    rows[10]["state"]["left"]["carriage_mm"] = 0
    p = replace(p, trajectory=rows)
    routes = sampling.state_routing(p, [*range(p.n), 10])
    assert len(routes) == p.n and routes[10]["reason"] == "priority"
    assert sampling.state_routing(p, [10], 0)[0]["reason"] == "priority"
    assert any(r["reason"] == "sample" for r in routes)
    for i, r in enumerate(routes):
        draw = (
            int.from_bytes(
                hashlib.sha256(
                    f"fineart-interactions-v1/{p.episode}/{i}".encode()
                ).digest()[:8],
                "big",
            )
            / 2**64
        )
        assert r["reason"] == (
            "priority"
            if r["risk"] == "high"
            else "sample"
            if draw < 0.03
            else "regular"
        )
    assert (
        sampling.state_routing(replace(p, trajectory=rows[:10]), range(10))
        == routes[:10]
    )


def views(p, t=0, size=(84, 48)):
    return {
        k: np.full((size[1], size[0], 3), 100 + i + t % 3, dtype=np.uint8)
        for i, k in enumerate(p.profile.cameras)
    }


def test_native_panel_layout_and_causal_review():
    p = packet(source="fineart")
    images = {f: views(p, f, (640, 360)) for f in (0, 3, 5, 6)}
    images[6][p.profile.cameras[0]][:40, :40] = 255
    panels = vision.detail_panels(images, 6, p.profile, p.fps, review=True)
    assert [r["frame"] for r in panels] == [3, 5, 6]
    panel = panels[-1]
    assert panel["image"].size == (896, 520)
    assert list(panel["boxes"].values()) == [
        (0, 0, 320, 240),
        (160, 60, 480, 300),
        (96, 80, 544, 360),
        (96, 80, 544, 360),
    ]
    assert panel["image"].getpixel((64, 0)) == (255, 255, 255)
    assert panel["image"].getpixel((0, 240)) == (102, 102, 102)
    for source in ("bridge", "robocasa_atomic"):
        p = packet(source=source)
        image = views(p)
        image[p.profile.cameras[0]] = np.zeros((72, 120, 3), dtype=np.uint8)
        (item,) = vision.detail_panels({0: image}, 0, p.profile, p.fps)
        assert len(item["boxes"]) == len(p.profile.cameras)
        assert item["static_reference"] == (source == "bridge")
        assert next(iter(item["boxes"].values())) == (30, 12, 90, 60)
    assert vision.interaction_events(p, lambda t: pytest.fail("mobile camera")) == []


def test_quiet_jaw_visual_event():
    p = packet(25)

    def read(t):
        images = views(p, size=(160, 90))
        if t == 24:
            images[p.profile.cameras[0]][30:60, 40:80] = 245
        return images

    (item,) = [e for e in vision.interaction_events(p, read) if "fixed_pair" in e]
    assert item["fixed_pair"] == [18, 24] and item["risk"] == "medium"
    assert item["fixed_region"][0] <= 40
    rows = thaw(p.trajectory)
    rows[-1]["state"]["arm"]["relative_opening"] = 0
    assert all(
        "fixed_pair" not in e
        for e in vision.interaction_events(replace(p, trajectory=rows), read)
    )


def test_shift_and_background_screen():
    rng = np.random.default_rng(7)
    a = rng.integers(0, 256, (180, 300), dtype=np.uint8)
    b = a.copy()
    b[50:122, 107:179] = a[50:122, 100:172]
    roi = (108, 60, 161, 110)
    refs = [(20, 40, 60, 80), (230, 40, 272, 80)]
    result = vision.relative_shift(a, b, roi, refs)
    assert result["status"] == "displacement" and result["relative_px"] == [7, 0]
    assert vision.screen(a, b, (75, 35, 192, 145))["status"] == "candidates"
    assert (
        vision.relative_shift(
            a, b, roi, refs, profile=packet(source="robocasa_atomic").profile
        )["status"]
        == "uncertain"
    )
    b[30:90, 225:290] = a[30:90, 220:285]
    assert vision.relative_shift(a, b, roi, refs)["reason"] == "reference_disagreement"
    b[:] = 0
    assert vision.relative_shift(a, b, roi, refs)["status"] == "uncertain"
    assert vision.relative_shift(b, b, roi, refs)["status"] == "uncertain"
    assert vision.screen(b, b, roi)["status"] == "uncertain"


def test_complete_overview_and_seams():
    frames = select_episode_overview_frames(
        np.arange(6000) / 30, [], fps=30, max_overview_frames=0
    )
    assert frames == [*range(0, 6000, 30), 5999]
    a = plan((0, 5))
    b = plan((5, 10), oid="block")
    a["seam"] = {"frame": 0, "aliases": [], "continuation": False}
    b["inventory"][0]["first_visible_frame"] = 5
    b["seam"] = {
        "frame": 5,
        "aliases": [{"local_id": "block", "canonical_id": "red_block"}],
        "continuation": True,
    }
    merged = stitch_episode_windows(10, [(0, 5, a), (5, 10, b)])
    assert len(merged["inventory"]) == 1 and len(merged["spans"]) == 1
    assert merged["spans"][0]["end"] == 10
    with pytest.raises(TypeError):
        merged["inventory"][0]["id"] = "another"
    b["seam"]["frame"] = 4
    with pytest.raises(ValueError, match="seam"):
        stitch_episode_windows(10, [(0, 5, a), (5, 10, b)])
    b["seam"]["frame"] = 5
    b["seam"]["aliases"][0]["canonical_id"] = "another"
    with pytest.raises(ValueError, match="remapping"):
        stitch_episode_windows(10, [(0, 5, a), (5, 10, b)])


def test_single_writer_and_unauthorized_edits():
    p = packet()
    g = plan(*[(i, i + 2) for i in range(0, 10, 2)])
    units, _ = plan_units(p, g)
    assert [u.required_states for u in units] == [(0, 2, 4, 6, 8), (9,)]
    a, b = patches(p, units)
    assert merge_patches(p, units, [a, b]) == merge_patches(p, units, [b, a])
    with pytest.raises(TypeError):
        b.actions[0]["name"] = "forbidden"
    for edited in (
        replace(b, states={**b.states, "8": b.states["9"]}),
        replace(b, states={"9": {**b.states["9"], "position_mm": [0, 0, 0]}}),
        replace(b, actions=[{**b.actions[0], "start": 2}]),
        replace(b, actions=[{**b.actions[0], "unknown": False}]),
        a,
    ):
        with pytest.raises(ValueError):
            merge_patches(p, units, [a, edited])
    with pytest.raises(ValueError):
        merge_patches(p, units, [a])
    # Reserve a later unit's end before assigning a delayed confirmation there.
    g["spans"][0]["confirm"] = 9
    assert [u.required_states for u in plan_units(p, g)[0]] == [(0, 2, 4, 6, 8), (9,)]


def test_coverage_lineage_actors_and_passive_motion():
    for g in (
        plan((0, 4), (5, 10)),
        plan((0, 6), (5, 10)),
        plan((0, 9)),
        plan((0, 10), oid="obj_1"),
    ):
        with pytest.raises(ValueError):
            validate_plan(g, 10)
    p = packet()
    g = plan((0, 4), (6, 10), idles=[(4, 6)])
    d = thaw(draft(p, g))
    assert len(scan_episode(p, g, d)["lineage"]["red_block"]) == 4
    d["states"]["6"]["objects"]["red_block"] = "Now lying on the table."
    with pytest.raises(ValueError, match="idle gap"):
        scan_episode(p, g, d)
    g["other_ranges"][0]["reason"] = "The block rolls away."
    with pytest.raises(ValueError, match="passive"):
        scan_episode(p, g, draft(p, g))
    g = plan((0, 10))
    for target, key, text in (
        ("state", "arm", "The hand will move."),
        ("action", "name", "Failed reach"),
        ("state", "position_mm", []),
        ("action", "description", "Try to lift the block."),
    ):
        d = thaw(draft(p, g))
        (d["states"]["0"] if target == "state" else d["actions"][0])[key] = text
        with pytest.raises(ValueError):
            scan_episode(p, g, d)
    d = thaw(draft(p, g))
    d["states"]["0"]["objects"]["green_box"] = "Standing on the table."
    with pytest.raises(ValueError, match="Unknown"):
        scan_episode(p, g, d)
    g["inventory"].append(
        {
            "id": "metal_tray",
            "role": "support",
            "appearance": "Metal tray",
            "first_visible_frame": 0,
        }
    )
    d = thaw(draft(p, g))
    for v in d["states"].values():
        v["objects"]["metal_tray"] = "Resting flat on the work surface."
    scan = scan_episode(
        p, g, d, visual_changes=[{"start": 0, "end": 9, "structural": True}]
    )
    assert scan["findings"][0]["code"] == "unrecorded_support_or_collateral_shift"
    d["states"]["0"]["objects"]["red_block"] = "Standing on the metal tray."
    with pytest.raises(ValueError, match="regression"):
        scan_episode(p, g, d)
    p = packet(source="fineart")
    g = plan((0, 10))
    d = thaw(draft(p, g))
    assert (
        scan_episode(p, g, d)["findings"][0]["code"] == "active_non_principal_effector"
    )
    d["actions"][0]["motion"]["right"] = "Remains stationary."
    with pytest.raises(ValueError, match="contradicts"):
        scan_episode(p, g, d)


class SyntheticInvoker:
    mode = "single_call"
    backend = "synthetic"

    def __init__(self, reverse=False):
        self.calls = []
        self.reverse = reverse
        self.last = threading.Event()

    def usage_upper_bound(self, request):
        return (100, 100)

    def invoke(self, request):
        assert request.messages[0]["role"] == "system" and request.frames
        payload = json.loads(request.messages[1]["content"])
        assert payload["images"] == [f.camera for f in request.frames]
        if request.schema_name == "episode_plan":
            data = plan(*[(i, i + 2) for i in range(0, 10, 2)])
            data["seam"] = {"frame": 0, "continuation": False, "aliases": []}
            self.calls.append("plan")
        else:
            j = payload["start_action"]
            if self.reverse and j == 0:
                assert self.last.wait(timeout=10)
            data = response(
                payload["effectors"], payload["required_states"], len(payload["spans"])
            )
            if payload["task"] == "conflict":
                data["actions"][0]["name"] = "Failed reach"
            self.calls.append(j)
            if j:
                self.last.set()
        return InvokeResult(
            text="",
            data=data,
            usage=TokenUsage(input_tokens=10, output_tokens=5, total_tokens=15),
        )


def test_order_replay_budget_drift_and_immutable_seal(tmp_path):
    p = packet()
    fake = SyntheticInvoker(reverse=True)
    tracker = TokenBudgetTracker(None, max_weighted_credits=5000)
    batch = EpisodeBatch(tmp_path / "batch", fake, "model", tracker=tracker)
    sealed = batch.run(p, lambda t: views(p, t), workers=2)
    assert fake.calls == ["plan", 4, 0]
    assert tracker.live_weighted_credits == 105
    assert verify_seal(sealed.directory) == sealed
    assert sealed.action_count == 5
    other = EpisodeBatch(tmp_path / "serial", SyntheticInvoker(), "model").run(
        p, lambda t: views(p, t)
    )
    assert sealed.digest == other.digest
    assert sealed == batch.run(p, lambda t: views(p, t))
    assert tracker.replayed_calls == 0 and tracker.live_weighted_credits == 105
    assert fake.calls == ["plan", 4, 0]
    with pytest.raises(SnapshotConflict):
        batch.run(packet(evidence_sampling={"profile": "full"}), lambda t: views(p, t))
    with pytest.raises(SnapshotConflict):
        batch.run(replace(p, task="different"), lambda t: views(p, t))
    with pytest.raises(SnapshotConflict):
        batch.run(p, lambda t: views(p, t + 1))
    with pytest.raises(SnapshotConflict):
        EpisodeBatch(tmp_path / "batch", fake, "different").run(
            p, lambda t: views(p, t)
        )
    actions = sealed.directory / "actions.jsonl"
    actions.chmod(0o644)
    with actions.open("ab") as out:
        out.write(b" ")
    with pytest.raises(ValueError, match="mismatch"):
        verify_seal(sealed.directory)
    with pytest.raises(ValueError, match="mismatch"):
        batch.run(p, lambda t: views(p, t))


def test_conflict_isolation(tmp_path):
    p = packet()
    bad = replace(p, episode=1, task="conflict")
    batch = EpisodeBatch(tmp_path, SyntheticInvoker(), "model")
    results = batch.run_batch(
        [(x, lambda t: views(p, t), plan((0, 10))) for x in (bad, p)]
    )
    assert [r["status"] for r in results] == ["quarantined", "sealed"]
    assert "spoiler" in results[0]["detail"]
    assert not (tmp_path / "bridge-1" / "sealed").exists()


def test_interrupted_replay_seal_and_lock(tmp_path):
    import fcntl

    class Interrupted(SyntheticInvoker):
        def invoke(self, request):
            if len(self.calls) == 2:
                raise RuntimeError("interrupted")
            return super().invoke(request)

    p = packet()
    fake = Interrupted()
    with pytest.raises(RuntimeError, match="interrupted"):
        EpisodeBatch(tmp_path, fake, "model").run(p, lambda t: views(p, t))
    assert fake.calls == ["plan", 0]
    resumed = SyntheticInvoker()
    tracker = TokenBudgetTracker(None, max_weighted_credits=5000)
    run = EpisodeBatch(tmp_path, resumed, "model", tracker=tracker)
    with (tmp_path / ".lock").open("r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(BlockingIOError):
            run.run(p, lambda t: views(p, t))
    bundle = run.run(p, lambda t: views(p, t))
    assert resumed.calls == [4] and tracker.replayed_calls == 2
    assert tracker.live_weighted_credits == 35
    # An already sealed episode is independent of the response cache.
    (tmp_path / "bridge-0" / "responses").rename(tmp_path / "offline")
    assert run.run(p, lambda t: views(p, t)) == bundle
    assert resumed.calls == [4]
    other = run.run(replace(p, table="second"), lambda t: views(p, t))
    assert (
        other.digest != bundle.digest
        and other.directory.parent != bundle.directory.parent
    )


def test_generic_native_camera_sets():
    from wmllm.dataset.cot.ingest.profiles import source_profiles

    for fixed, wrist in ((1, 0), (2, 0), (3, 1), (4, 2)):
        cfg = {
            **source_profiles()["bridge"],
            "fixed_cameras": [f"fixed_{i}" for i in range(fixed)],
            "wrist_cameras": [f"wrist_{i}" for i in range(wrist)],
        }
        profile = episode_profile("bridge", source_cfg=cfg)
        p = replace(packet(), profile=profile)
        seen = []

        def read(t, p=p, seen=seen):
            seen.append(t)
            return {
                key: np.full((60 + 8 * i, 100 + 10 * i, 3), 11 + i, dtype=np.uint8)
                for i, key in enumerate(p.profile.cameras)
            }

        panels = vision.review_panels(p, 8, read)
        assert seen == [2, 5, 7, 8]
        assert [i["frame"] for i in panels] == [5, 7, 8]
        assert tuple(panels[0]["boxes"]) == profile.cameras
        colors = set(np.unique(np.asarray(panels[0]["image"])))
        assert colors - {0} == set(range(11, 11 + fixed + wrist))


def test_parquet_telemetry_projection_and_event_boundaries(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    rows = [
        dict(
            episode_index=1,
            frame_index=i,
            timestamp=i / 10,
            action=[i] * 7,
            events=[],
            **{"observation.state": [0] * 7},
        )
        for i in range(4)
    ]
    rows[2]["events"] = [
        {
            "decision": {
                "start_reasons": ["right_grip_close"],
                "end_reasons": ["left_grip_open"],
            }
        }
    ]
    rows[3]["action"] = None
    monkeypatch.setattr(
        pq, "read_schema", lambda path: SimpleNamespace(names=tuple(rows[0]))
    )
    paths = []

    def read(path, columns, filters):
        paths.append(path.name)
        assert filters == [("episode_index", "=", 1)]
        assert set(columns) == rows[0].keys()
        offset = 0 if len(paths) == 1 else 2
        return SimpleNamespace(to_pylist=lambda: rows[offset : offset + 2])

    monkeypatch.setattr(pq, "read_table", read)
    record = {
        "source": "bridge",
        "episode_id": 1,
        "length": 4,
        "fps": 10,
        "shard": {"file_index": 1},
    }
    p = load_episode_source(record, data_dir=tmp_path)
    assert paths == ["file-001.parquet", "file-000.parquet"]
    assert p.trajectory[3]["action"] is None and p.trajectory[2]["action"] == (2,) * 7
    assert sampling.candidate_cues(p) == {2: ["right_grip_close"]}
    record["shard"]["file_index"] = 0
    assert p.locator["shard"]["file_index"] == 1
    paths.clear()
    rows[2]["frame_index"] = 3
    with pytest.raises(ValueError, match="source rows"):
        load_episode_source(record, data_dir=tmp_path)


def test_legacy_parquet_and_joint_only(monkeypatch, tmp_path):
    import pyarrow.parquet as pq

    rows = [
        dict(
            episode_index=1,
            frame_index=i,
            timestamp=i / 10,
            **{"observation.state": [0] * 7 + [i] * 7},
        )
        for i in range(3)
    ]
    monkeypatch.setattr(
        pq, "read_schema", lambda path: SimpleNamespace(names=tuple(rows[0]))
    )

    def read(path, columns, filters):
        assert path.name == "episode_000001.parquet" and "action" not in columns
        return SimpleNamespace(to_pylist=lambda: rows)

    monkeypatch.setattr(pq, "read_table", read)
    record = {
        "source": "vifailback_right",
        "dataset": "synthetic",
        "episode_id": 1,
        "length": 3,
        "fps": 10,
    }
    p = load_episode_source(record, data_dir=tmp_path)
    assert p.profile.effectors == ("right",)
    g = plan((0, 3))
    (row,) = compile_episode_records(p, g, draft(p, g))
    assert (
        row["action"]["effectors"][0]["parameters"]["observed_joint_delta_rad"]
        == [2] * 6
    )
    assert "position_mm" not in json.dumps(row)
    rows[1]["observation.state"][0] = 1
    with pytest.raises(ValueError, match="omitted arm"):
        load_episode_source(record, data_dir=tmp_path)


def test_lance_fragments(monkeypatch, tmp_path):
    rows = [
        {
            "episode_index": 0,
            "frame_index": i,
            "timestamp": i / 10,
            "observation_state": [0, 0, 0, 0, 0, 0, 1, 45] * 2,
            "action": [i] * 16,
        }
        for i in range(4)
    ]

    def fragment(part):
        def take(indices, columns):
            return SimpleNamespace(
                to_pylist=lambda: [rows[part * 2 + i] for i in indices]
            )

        return SimpleNamespace(take=take)

    ds = SimpleNamespace(
        schema=SimpleNamespace(names=tuple(rows[0])), get_fragment=fragment
    )
    monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=lambda path: ds))
    parts = [
        {
            "fragment_id": i,
            "frame_start": i * 2,
            "frame_end": i * 2 + 1,
            "phys_row_start": 0,
            "phys_row_end": 2,
        }
        for i in (1, 0)
    ]
    record = {
        "source": "hy_umi",
        "episode_id": 0,
        "table": "test",
        "length": 4,
        "fps": 10,
        "lance_fragments": parts,
    }
    p = load_episode_source(record, data_dir=tmp_path)
    assert (
        p.table == "test"
        and p.trajectory[2]["state"]["left"]["relative_opening"] == 0.5
    )
    assert p.trajectory[3]["action"] == (3,) * 16
    parts[0]["fragment_id"] = 0
    with pytest.raises(ValueError, match="fragment rows"):
        load_episode_source(record, data_dir=tmp_path)


def test_measured_row_tampering_and_future_references():
    p = packet()
    g = plan((0, 4), (4, 10))
    d = thaw(draft(p, g))
    rows = compile_episode_records(p, g, d)
    rows[1]["state_before"]["relations"] = ["The hand is inside the box."]
    with pytest.raises(ValueError, match="Divergent shared state"):
        validate_episode_records(p, rows)
    rows = compile_episode_records(p, g, d)
    rows[0]["action"]["effectors"][0]["parameters"]["control_frame"] = 4
    with pytest.raises(ValueError, match="Altered measured"):
        validate_episode_records(p, rows)
    rows = compile_episode_records(p, g, d)
    rows[0]["state_before"]["grippers"]["arm"]["relative_opening"] = 1
    with pytest.raises(ValueError, match="Altered measured"):
        validate_episode_records(p, rows)
    g["inventory"].append(
        {
            "id": "blue_cube",
            "appearance": "Blue wooden cube",
            "first_visible_frame": 4,
            "role": "object",
        }
    )
    d["states"]["0"]["relations"] = ["The red_block touches the blue_cube."]
    with pytest.raises(ValueError, match="Future object"):
        scan_episode(p, g, d)
    a = thaw(draft(p, g))
    a["actions"][0]["motion"]["arm"] = "Pauses to plan a grasp."
    with pytest.raises(ValueError, match="intent"):
        scan_episode(p, g, a)
    a["actions"][0]["motion"]["arm"] = "Pauses briefly before reaching forward."
    scan_episode(p, g, a)


def test_review_policy_cannot_override_measured_layout():
    for delta in (
        {"blind_review": {"sample_rate": -1}},
        {"actions_per_unit": 5},
        {"tiered_repair": "yes"},
        {"embodiment": {"calibrated_aperture": True}},
        {"vision": {"reference_cameras": ["missing"]}},
        {"motion": {"turn_mm": 0}},
        {"evidence_sampling": {"history_s": {"low": [1, 0.2]}}},
    ):
        with pytest.raises(ValueError):
            episode_profile("bridge", overrides=delta)
