"""Whole-episode entry points with generated media, telemetry and deterministic local replies."""

import io
import json
import math
from dataclasses import asdict

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image
from test_cot_episode_m1_m2 import plan, response
from test_cot_episode_m3_m4 import GOOD, Model, read, spatial_reply

from apps.console.production import Production
from tools.data import native_pipeline
from wmllm.dataset.cot import episode
from wmllm.dataset.cot.audit import projection, release, spatial
from wmllm.dataset.cot.core.contracts import (
    BudgetExceededError,
    ReplayError,
    UnitPlanSnapshot,
    thaw,
)
from wmllm.dataset.cot.ingest import discrete, readers, vision
from wmllm.dataset.cot.ingest.profiles import EPISODE_CONFIG, source_profiles
from wmllm.dataset.cot.lerobot_v21 import (
    ROBOTS,
    load_trajectory,
    source_config,
    work_items,
)
from wmllm.dataset.cot.validation.episode_records import validate_episode_records

PRIVATE = {
    "vifailback_flags": {"future": True},
    "object_box": [9],
    "affordance_box": [9],
    "placement_proposal": [9],
    "contact_frame": 9,
}


def _write(path, value):
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.suffix == ".parquet":
        pq.write_table(pa.Table.from_pylist(value), path)
    else:
        path.write_text(json.dumps(value) + "\n")
    return path


def _video(path, length, fps):
    path.parent.mkdir(exist_ok=True, parents=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width, stream.height, stream.pix_fmt = 64, 48, "yuv420p"
        for i in range(length):
            data = np.full((48, 64, 3), 60 + i * 6, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(data, format="rgb24")
            frame.pts = i
            container.mux(stream.encode(frame))
        container.mux(stream.encode())


def _row(source, t, length):
    x = 0.005 * t
    if source == "fineart":
        state = [x, 0, 0, 0, 0, 0, 0.01] * 2
        return {
            "observation.state": state,
            "action": [0.01 + x, *state[1:]],
            "events": [{"decision": {"start_reasons": ["left_grip_close"]}}]
            if t == 1
            else [],
        }
    if source.startswith("robocasa"):
        return {
            "observation.state": [
                x,
                0,
                0,
                0,
                0,
                math.sin(x * 2),
                math.cos(x * 2),
                x,
                0,
                0,
                0,
                0,
                0,
                1,
                0.01,
                -0.01,
            ]
        }
    if source.startswith("droid"):
        return {
            "observation.state.cartesian_position": [x, 0, 0, 0, 0, 0],
            "observation.state.gripper_position": 0.2,
        }
    if source.startswith("vifailback"):
        left = [0] * 7 if source.endswith("right") else [0.01] * 7
        state = [*left, x, 0, 0, 0, 0, 0, 0.01]
        return {
            "observation.state": state,
            "observation.velocity": state,
            "action": state,
        }
    if source.startswith("ri_"):
        return {
            "state": [x, 0, 0, 0, 0, 0, 1],
            "other_information.observation_gripper_open_state": 1,
            "other_information.observation_gripper_position": 0.2,
            "annotation.time_clip": json.dumps([[0, length - 1]]),
        }
    return {
        "observation.state": [
            x,
            0,
            [0, 0.02, 0.018, 0.019, 0.02][min(t, 4)],
            0,
            0,
            0,
            0.5,
        ]
    }


def dataset(data, source, length=8):
    legacy = source in ROBOTS
    cfg = source_config(source, ".") if legacy else source_profiles()[source]
    root = data / cfg["dataset"]
    cameras = cfg["fixed_cameras"] + cfg["wrist_cameras"]
    fps = 10
    index = 0
    metadata = {"episode_index": index, "length": length, "tasks": ["Move the block"]}
    info = {"fps": fps, "features": {c: {"dtype": "video"} for c in cameras}}
    if legacy:
        path = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        video = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
    else:
        path = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
        video = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
        metadata.update({"data/chunk_index": 0, "data/file_index": 0})
    info.update(video_path=video, data_path=path)
    _write(root / "meta/info.json", info)
    coords = {
        "chunk_index": 0,
        "file_index": 0,
        "episode_chunk": 0,
        "episode_index": index,
    }
    rows = [
        dict(
            episode_index=index,
            frame_index=t,
            timestamp=t / fps,
            **PRIVATE,
            **_row(source, t, length),
        )
        for t in range(length)
    ]
    _write(root / path.format(**coords), rows)
    for cam in cameras:
        offset = int(not legacy)
        _video(root / video.format(video_key=cam, **coords), length + offset, fps)
        metadata.update(
            {
                f"videos/{cam}/{k}": v
                for k, v in {
                    "chunk_index": 0,
                    "file_index": 0,
                    "from_timestamp": offset / fps,
                    "to_timestamp": (offset + length) / fps,
                }.items()
            }
        )
    _write(
        root
        / (
            "meta/episodes.jsonl"
            if legacy
            else "meta/episodes/chunk-000/file-000.parquet"
        ),
        metadata if legacy else [metadata],
    )
    return {
        "source": source,
        "episode_id": index,
        "fps": fps,
        "length": length,
        "task": metadata["tasks"][0],
    }


def _plan(q):
    return dict(
        plan(*[(s, min(s + 4, q["hi"])) for s in range(0, q["hi"], 4)]),
        seam={"frame": 0, "aliases": [], "continuation": False},
    )


def _draft(q):
    draft = response(q["effectors"], q["required_states"], len(q["spans"]))
    if "bridge_raw" == q["spans"][0]["segment"].get("opening_unit"):
        draft["actions"][0]["motion"]["arm"] = (
            "Moves left and rises with a slight dip then shifts right."
        )
    if "mobile_base" in q["effectors"]:
        for action in draft["actions"]:
            action["actors"] = ["arm", "mobile_base"]
    if "right" in q["effectors"]:
        draft["states"]["0"]["right"] = "The right hand is nearly closed."
    return draft


def _review(q):
    reply = spatial_reply(q)
    reply["states"]["4"] = {"arm": "The hand is hovering."}
    reply["actions"]["0"] = {"memory_update": ["The hand approaches the block."]}
    return reply


@pytest.fixture
def model(monkeypatch):
    mock = Model(
        episode_plan=_plan,
        episode_unit=_draft,
        episode_low_repair=lambda q: {"motion": GOOD},
    )
    mock.options = []

    def factory(spec, **options):
        mock.options.append((spec, options))
        return mock

    monkeypatch.setattr(episode, "create_invoker", factory)
    return mock


def _run(out, **options):
    recipe = {"steps": [dict(id="job", op="episode", **options)]}
    report = native_pipeline.run(recipe, out, allow_models=bool(options.get("model")))
    assert report == read(out / "run.json")
    (step,) = report["steps"]
    summary = read(out / "job/summary.json")
    assert step["status"] == report["status"] == "completed"
    assert (
        step["episode_status"] == summary["status"]
        and step["published"] == summary["published"]
    )
    return summary


def test_lifecycle(tmp_path, model, monkeypatch, capsys):
    record = dataset(tmp_path, "bridge", length=16)
    index = _write(tmp_path / "episodes.jsonl", record)
    model.answers["spatial"] = _review
    policy = read(EPISODE_CONFIG)
    policy["physical_review"]["non_high_sample_rate"] = 1
    job = {
        "episodes_jsonl": str(index),
        "data_dir": str(tmp_path),
        "model": "local:mock",
        "author": "writer",
        "reviewer": "reader",
        "policy": str(_write(tmp_path / "policy.json", policy)),
        "tiered_repair": True,
        "compact_self_check": False,
        "protect_bimanual": False,
        "sampling_profile": "full",
        "blind_sample_rate": 1,
        "blind_all_changes": True,
        "workers": 2,
        "api_base": "http://localhost",
        "api_key": "test-secret",
        "effort": "high",
        "server_max_calls": 0,
        "allow_transport_reconnects": True,
        "max_total_tokens": 1000000,
        "max_weighted_credits": 100000,
    }
    spec = {"steps": [dict(job, id="job", op="episode")]}
    path = _write(tmp_path / "recipe.json", spec)
    audit = tmp_path / "run"
    native_pipeline.main(["--recipe", str(path), "--preview", "--out", str(audit)])
    assert "episode audit 调用模型" in capsys.readouterr().out
    with pytest.raises(ValueError, match="allow-models"):
        native_pipeline.run(spec, audit)
    assert not audit.exists() and not model.options
    # Build a pre-upgrade seal. Replay and adoption must recover its validation
    # policy from the seal even after the running code has changed.
    with monkeypatch.context() as legacy:
        legacy.setattr(episode, "VALIDATION_VERSION", 1)
        summary = _run(audit, **job)
    assert summary["status"] == "awaiting_verdict", summary
    assert not summary["published"] and len(model.options) == 1
    assert model.options[0][1]["api_key"] == "test-secret"
    assert "test-secret" not in (audit / "run.json").read_text()
    assert (
        len(model.calls("episode_plan")) == len(model.calls("episode_low_repair")) == 1
    )
    assert len(model.calls("episode_unit")[0]["spans"]) == 4
    assert len(model.calls("observe")) == len(model.calls("compare")) > 0
    assert len(model.calls("spatial")) == len(model.calls("episode_unit")) == 1
    assert {r.effort for r in model.requests} == {"high", "low"}
    batch = audit / "job"
    root = batch / summary["episodes"][0]["directory"]
    assert read(root / "handoff.json")["state"] == "awaiting_verdict"
    assert not (root / "receipt.json").exists() and not list(
        audit.rglob("cot_actions.jsonl")
    )
    votes = read(root / "review/blind.json")["actions"][0]["parts"]["action"]["votes"]
    assert votes[0]["mapping"]["A"] == votes[1]["mapping"]["B"]
    assert "test-secret" not in (batch / "batch.json").read_text()
    before = len(model.requests)
    monkeypatch.setattr(
        episode, "create_invoker", lambda *a, **kw: pytest.fail("offline model")
    )
    stats = _run(
        tmp_path / "replay", stage="replay", resume_from=batch, episodes_jsonl=index
    )
    assert (
        stats["budget"]["live_calls"] == stats["budget"]["live_weighted_credits"] == 0
    )
    assert stats["budget"]["replayed_calls"] == before
    assert not list((tmp_path / "replay").rglob("handoff.json"))
    low = next(
        p for p in (root / "responses").glob("*.json") if "motion" in read(p)["data"]
    )
    cached = low.read_bytes()
    low.unlink()
    with pytest.raises(ReplayError, match="episode_low_repair"):
        _run(tmp_path / "missing", stage="replay", resume_from=batch)
    assert read(tmp_path / "missing/run.json")["status"] == "failed"
    low.write_bytes(cached)
    audit_response = next((root / "review/responses").glob("*.json"))
    cached = audit_response.read_bytes()
    audit_response.unlink()
    with pytest.raises(ValueError, match="Audit digest"):
        _run(tmp_path / "missing-review", stage="replay", resume_from=batch)
    audit_response.write_bytes(cached)

    patches = [
        {
            "field": ["grippers", "arm", "description"],
            "frame": 4,
            "original": "The hand is hovering.",
            "replacement": "The hand hovers above the block.",
        },
        {
            "field": ["memory_update", 0],
            "frame": 4,
            "original": "The hand approaches the block.",
            "replacement": "The hand moved toward the block.",
        },
    ]
    verdict = {
        "stage": "verdict",
        "resume_from": batch,
        "reviewer": "reader",
        "verdict": "approved",
        "adopt": "proposal",
        "patches": _write(tmp_path / "patches.json", patches),
    }
    with pytest.raises(ValueError, match="note"):
        _run(tmp_path / "empty", **verdict)
    assert not (root / "receipt.json").exists()
    signed = _run(tmp_path / "decision", **verdict, note="Reviewed all flagged frames.")
    receipt = release.load_receipt(root)
    assert not signed["published"] and receipt.version_digest != receipt.sealed_digest
    assert signed["episodes"][0]["receipt_digest"] == receipt.digest
    exported = _run(
        tmp_path / "training", stage="export", resume_from=tmp_path / "decision/job"
    )
    assert exported["published"] and len(model.requests) == before
    rows = [
        json.loads(line)
        for line in (tmp_path / "training/job/cot_actions.jsonl")
        .read_text()
        .splitlines()
    ]
    assert len(rows) == 4
    packet = readers.load_episode_source(record, data_dir=tmp_path)
    validate_episode_records(packet, rows)
    release.check_history(rows)
    assert rows[0]["result"]["grippers"] == rows[1]["state_before"]["grippers"]
    assert (
        rows[1]["state_before"]["grippers"]["arm"]["description"]
        == patches[0]["replacement"]
    )
    assert rows[1]["state_before"]["prior_memory"][0]["memory"] == [
        patches[1]["replacement"]
    ]
    prefix = projection.project_forward(rows[1], 4)
    rows[1]["result"] = {"outcome": "future"}
    rows[1]["state_before"]["prior_memory"] = ["changed"]
    assert (
        projection.project_forward(rows[1], 4).request_bytes() == prefix.request_bytes()
    )


@pytest.mark.parametrize(
    "source",
    [
        "fineart",
        "bridge",
        "droid_success",
        "droid_failure",
        "robocasa_atomic",
        "robocasa_composite",
        *ROBOTS,
    ],
)
def test_native_sources(tmp_path, model, source):
    record = dataset(tmp_path, source)
    result = _run(
        tmp_path / "run",
        source=source,
        data_dir=tmp_path,
        limit=1,
        model="local:mock",
        author="author",
        reviewer="reviewer",
    )
    assert result["status"] == "awaiting_verdict", result["episodes"]
    root = tmp_path / "run/job" / result["episodes"][0]["directory"]
    bundle, _, _ = release.verify_handoff(root / "handoff.json")
    packet = readers.load_episode_source(record, data_dir=tmp_path)
    images = readers.episode_view_reader(record, packet, tmp_path)
    if source in ROBOTS:
        cfg = source_config(source, ".")
        (item,) = work_items(source, cfg, tmp_path, None, 1)
        measured = load_trajectory(item["episode"], cfg, tmp_path)
        assert np.allclose(
            measured["states"], [r["observation"] for r in packet.trajectory]
        )
    views = vision.native_views(images(0), packet.profile)
    assert len(views) == len(packet.profile.cameras)
    assert all(
        abs(np.asarray(im).mean() - (60 if source in ROBOTS else 66)) < 4
        for im in views.values()
    )
    rows = [
        json.loads(line)
        for line in (bundle.directory / "actions.jsonl").read_text().splitlines()
    ]
    validate_episode_records(packet, rows)
    opened = []

    def fetch(t):
        opened.append(t)
        return images(t)

    forward = projection.project_packet(packet, fetch, 2, frames=[0, 2, 6])
    assert opened == [0, 2]
    raw = json.dumps(
        [asdict(r) for r in model.requests]
        + [asdict(projection.forward_request(forward, "test"))]
    )
    for label in (
        *PRIVATE,
        "annotation.time_clip",
        "success/",
        "failure/",
        "droid_success",
        "droid_failure",
    ):
        assert label not in raw and label not in (root / "packet.json").read_text()
    parameters = rows[0]["action"]["effectors"][0]["parameters"]
    if source == "fineart":
        assert parameters["target_translation_delta_mm"] and "left_grip_close" in raw
        assert (
            rows[0]["state_before"]["grippers"]["right"]["aperture_grade"]
            == "partly_open"
        )
        assert rows[0]["state_before"]["grippers"]["right"]["description"].endswith(
            "partly open."
        )
    else:
        assert (
            "carriage_mm" not in raw
            and "observed_carriage_start_end_mm" not in parameters
        )
    if source == "bridge":
        (panel,) = vision.detail_panels({0: views}, 0, packet.profile, packet.fps)
        assert (
            set(panel["boxes"])
            == set(packet.profile.embodiment["fixed_cameras"])
            == set(views)
        )
        assert len(panel["boxes"]) == 4 and parameters["opening_unit"] == "bridge_raw"
    if source.startswith("robocasa"):
        base = rows[0]["action"]["effectors"][1]["parameters"]
        assert base["observed_translation_delta_mm"] == [20, 0, 0]
        assert base["observed_yaw_delta_rad"] == pytest.approx(0.08)
        assert model.calls("episode_plan")[0]["measured"]["mobile_base"]["net"][-1] > 0
        assert all(
            not json.loads(r.messages[-1]["content"])["static_reference"]
            for r in model.requests
        )
        assert (
            vision.scan_changes(packet, {}, lambda t: pytest.fail("mobile reference"))
            == []
        )
        assert not packet.profile.config["vision"]["reference_cameras"]
        unit = UnitPlanSnapshot(**read(bundle.directory / "evidence.json")["units"][0])
        bad = {
            "object": "red_block",
            "part": "edge",
            "reference": "table",
            "camera": next(iter(views)),
            "frames": [0, 1],
            "finding": "moved",
            "confidence": "observed",
        }
        with pytest.raises(ValueError, match="static"):
            spatial.validate_spatial(packet.profile, unit, [], {"0": [bad], "1": []})
        base["observed_yaw_delta_rad"] += 1
        with pytest.raises(ValueError, match="measured action"):
            validate_episode_records(packet, rows)
    if source.startswith(("ri_", "droid")):
        expected = 1 if source == "ri_rh20t" else 0.8
        assert packet.trajectory[0]["state"]["arm"][
            "relative_opening"
        ] == pytest.approx(expected)
    if source.startswith("vifailback"):
        assert parameters["opening_unit"] == "raw_qpos" and "position_mm" not in raw
        assert rows[0]["state_before"]["grippers"]["right"]["description"].endswith(
            "nearly closed."
        )


def test_annotate_resume_and_console(tmp_path, model):
    record = dataset(tmp_path, "bridge")
    opts = {
        "model": "mock",
        "source": "bridge",
        "data_dir": tmp_path,
        "episodes": [record["episode_id"]],
        "author": "writer",
    }
    stats = _run(tmp_path / "first", stage="annotate", **opts)
    assert stats["status"] == "sealed" and not model.calls("spatial")
    before = len(model.requests)
    stats = _run(
        tmp_path / "second",
        resume_from=tmp_path / "first/job",
        reviewer="reader",
        **opts,
    )
    assert (
        stats["status"] == "awaiting_verdict"
        and stats["budget"]["replayed_calls"] == before
    )
    console = Production(tmp_path, {}, {"bank": {"items": []}})
    assert console.timeline("batches") == {"batches": []}
    batch = tmp_path / "second/job"
    plan = {
        "steps": [
            {
                "op": "episode",
                "id": "review",
                "stage": "verdict",
                "verdict": "needs_revision",
                "resume_from": batch,
                "reviewer": "reader",
                "note": "Unclear hand position.",
            }
        ]
    }
    console._work(plan, tmp_path / "console", False)
    assert (
        console.read()["status"] == "completed" and "未导出" in console.read()["reason"]
    )
    assert console.read()["steps"][0]["episode_status"] == "needs_revision"
    with pytest.raises(ValueError, match="Approved receipt"):
        _run(tmp_path / "unapproved", stage="export", resume_from=batch)
    assert not list(tmp_path.rglob("cot_actions.jsonl"))


def test_preview_and_quarantine(tmp_path, model, capsys):
    recipe = {
        "steps": [
            {"id": "motion", "op": "motion", "sources": ["bridge"]},
            {
                "id": "write",
                "op": "episode",
                "episodes_jsonl": "@motion/bridge/episodes.jsonl",
                "model": "mock",
                "author": "writer",
                "reviewer": "reader",
            },
            *[
                dict(
                    id=stage,
                    op="episode",
                    stage=stage,
                    resume_from="prior",
                    **(
                        {"verdict": "approved", "reviewer": "reader"}
                        if stage == "verdict"
                        else {}
                    ),
                )
                for stage in ("replay", "verdict", "export")
            ],
        ]
    }
    native_pipeline.main(
        ["--recipe", str(_write(tmp_path / "spec.json", recipe)), "--preview"]
    )
    assert capsys.readouterr().out.count("本地") == 4 and not model.options
    for option in (
        {"invocation_mode": "auto"},
        {"invocation_mode": "harness"},
        {"workers": 0},
        {"allow_models": True},
        {"tiered_repair": "false"},
        {"reviewer": "writer"},
    ):
        with pytest.raises(ValueError):
            _run(
                tmp_path / "bad",
                source="bridge",
                model="mock",
                author="writer",
                **{"reviewer": "reader", **option},
            )
        assert not (tmp_path / "bad").exists()
    record = dataset(tmp_path, "bridge")
    index = _write(tmp_path / "index.jsonl", dict(record, fps=3))
    stats = _run(
        tmp_path / "isolated",
        episodes_jsonl=index,
        data_dir=tmp_path,
        author="writer",
        reviewer="reviewer",
        model="mock",
    )
    assert (
        stats["status"] == "quarantined"
        and not stats["published"]
        and not model.requests
    )


def test_lance_physical_rows(tmp_path, model, monkeypatch):
    """Use Arrow for fragment take, with a different leading physical offset per fragment."""
    import sys
    from types import SimpleNamespace

    source = "hy_umi"
    cfg = source_profiles()[source]
    name = cfg["tables"][0]
    table = tmp_path / cfg["dataset"] / name
    (table / f"{name}.lance").mkdir(parents=True)
    _write(table / "meta/tasks.parquet", [{"task_index": 0, "task": "Move the block"}])
    _write(table / "meta/info.json", {"fps": 10})
    _write(table / "meta/episodes/index.parquet", [{"episode_index": 0, "length": 8}])
    cams = cfg["fixed_cameras"] + cfg["wrist_cameras"]
    fragments, addresses = {}, []
    for part in range(2):
        rows = []
        for i in range(4):
            t = part * 4 + i
            image = io.BytesIO()
            Image.new("RGB", (48, 32), (100 + t, 80, 30)).save(image, "PNG")
            rows.append(
                dict(
                    episode_index=0,
                    frame_index=t,
                    task_index=0,
                    timestamp=t / 10,
                    observation_state=[t * 0.005, 0, 0, 0, 0, 0, 1, 45] * 2,
                    **{
                        c.replace(
                            "observation.images.", "observation_images_"
                        ): image.getvalue()
                        for c in cams
                    },
                )
            )
            addresses.append(
                {"frame_index": t, "task_index": 0, "_rowaddr": (part << 32) + i + part}
            )
        fragments[part] = pa.Table.from_pylist(
            [dict(rows[0], episode_index=1)] * part + rows
        )

    def fragment(part):
        return SimpleNamespace(
            take=lambda indices, columns: fragments[part].select(columns).take(indices)
        )

    ds = SimpleNamespace(
        schema=fragments[0].schema,
        get_fragment=fragment,
        to_table=lambda **kw: pa.Table.from_pylist(addresses),
    )
    monkeypatch.setitem(sys.modules, "lance", SimpleNamespace(dataset=lambda path: ds))
    result = _run(
        tmp_path / "audit",
        source=source,
        data_dir=tmp_path,
        episodes=[0],
        author="writer",
        reviewer="reader",
        model="mock",
    )
    assert result["status"] == "awaiting_verdict", result
    root = tmp_path / "audit/job" / result["episodes"][0]["directory"]
    packet = read(root / "packet.json")
    assert packet["locator"]["lance_fragments"][1]["phys_row_start"] == 1
    assert packet["trajectory"][4]["state"]["left"]["relative_opening"] == 0.5
    request = model.calls("episode_plan")[0]
    assert request["measured"]["opening_unit"] == "normalized_opening_0_1"
    assert len(request["cameras"]) == 3 and len(request["effectors"]) == 2
    assert (
        _run(tmp_path / "check", stage="replay", resume_from=tmp_path / "audit/job")[
            "budget"
        ]["live_calls"]
        == 0
    )


def test_discrete_causality():
    observation = {
        "frame": 1,
        "images": ["before.png"],
        "text": "Object beside the hand.",
        "state": {"arm": {"position_mm": [1, 2, 3], **PRIVATE}},
        **PRIVATE,
    }
    after = {"step": 3, "images": ["after.png"], "verified": True}
    steps = [
        {"step": 1, "observation": observation},
        {
            "step": 2,
            "groups": [
                {
                    "tool_calls": [
                        {
                            "id": "a",
                            "command": {"kind": "move"},
                            "receipt": {"executed": True},
                            "after": after,
                        },
                        {
                            "id": "b",
                            "command": {"kind": "grasp"},
                            "after": dict(after, call_id="b"),
                        },
                    ]
                },
                {
                    "observations": [
                        observation,
                        {"frame": 3, "images": ["future.png"]},
                    ],
                    "action": "lift",
                    "after": dict(after, verified=False),
                },
            ],
        },
        {"step": 3, "before": after, "action": "release", "after": dict(after, step=4)},
    ]
    turns = list(discrete.iter_discrete_turns(steps))
    assert [(t["step"], t["group"], t["index"]) for t in turns] == [
        (2, 0, 0),
        (2, 0, 1),
        (2, 1, 0),
        (3, 0, 0),
    ]
    assert turns[0]["after"] is turns[2]["after"] is None
    assert turns[1]["after"]["images"] == turns[3]["after"]["images"] == ("after.png",)
    observation["images"].clear()
    assert (
        turns[0]["observations"] == turns[1]["observations"] == turns[2]["observations"]
    )
    pre = projection.project_discrete(turns[0])
    with_future = thaw(turns[0])
    with_future["observations"].insert(
        0, {"frame": 3, "text": "unseen", "images": [object()]}
    )
    assert projection.project_discrete(with_future) == pre
    assert (
        pre.images == ("before.png",)
        and pre.payload["observations"][0]["text"] == observation["text"]
    )
    assert pre.request_bytes() == projection.project_discrete(turns[1]).request_bytes()
    assert b"grasp" in projection.project_discrete(turns[1], "predict").request_bytes()
    for key in (*PRIVATE, "executed", "move", "grasp", "after.png", "future.png"):
        assert key.encode() not in pre.request_bytes()
    assert not any(k in json.dumps(thaw(turns)) for k in PRIVATE)
    with pytest.raises(ValueError, match="receipt"):
        discrete.bind_discrete_turn(
            [], {"call_id": "a", "command": "push", "receipt": {"call_id": "b"}}, step=1
        )
    with pytest.raises(ValueError, match="increasing"):
        list(discrete.iter_discrete_turns(steps[::-1]))


@pytest.mark.parametrize(
    ("receipt", "expected"),
    [
        ({"executed": True}, (True, None, None)),
        ({"executed": True, "local_recovery": False}, (True, False, None)),
        (
            {"executed": True, "local_recovery": True, "task_completed": False},
            (True, True, False),
        ),
        (
            {"local_recovery": True, "task_completed": True, "reset": True},
            (None, None, None),
        ),
        ({"task_completed": True, "external_intervention": True}, (None, None, None)),
        ({"ticks": 10, "outcome": "success"}, (None, None, None)),
        (
            {"executed": True, "local_recovery": True, "task_completed": True},
            (True, True, True),
        ),
    ],
)
def test_recovery_tiers(receipt, expected):
    turns = list(
        discrete.iter_discrete_turns(
            [{"step": 1, "command": "move", "receipt": receipt}]
        )
    )
    result = discrete.evaluate_recovery_tiers(turns)
    assert (
        tuple(result[k] for k in ("call_executed", "local_recovery", "task_completed"))
        == expected
    )
    assert result["reset"] is receipt.get("reset", False)
    assert result["external_intervention"] is receipt.get(
        "external_intervention", False
    )
    if "executed" in receipt:
        assert result["evidence"]["call_executed"]["step"] == 1


def test_motion_reference_and_single_step_cli(tmp_path, model, capsys):
    record = dataset(tmp_path, "bridge", length=24)
    motion = {
        "id": "motion",
        "op": "motion",
        "sources": ["bridge"],
        "data_dir": tmp_path,
        "workers": 1,
        "episodes": [record["episode_id"]],
        "media_sample_per_source": 0,
    }
    job = {
        "id": "check",
        "op": "episode",
        "episodes_jsonl": "@motion/bridge/episodes.jsonl",
        "model": "mock",
        "author": "author",
        "reviewer": "reviewer",
    }
    audit = tmp_path / "run"
    report = native_pipeline.run({"steps": [motion, job]}, audit, allow_models=True)
    assert report["steps"][-1]["episode_status"] == "awaiting_verdict"
    assert len(model.calls("episode_unit")) == len(model.calls("spatial")) == 2
    capsys.readouterr()
    batch = audit / "check"
    (handoff,) = batch.glob("*/handoff.json")
    episode.main(
        [
            "--stage",
            "verdict",
            "--resume-from",
            str(handoff),
            "--reviewer",
            "reviewer",
            "--verdict",
            "approved",
            "--adopt",
            "sealed",
            "--note",
            "Verified physical evidence.",
            "--out",
            str(tmp_path / "decision"),
        ]
    )
    assert json.loads(capsys.readouterr().out)["status"] == "approved"
    receipt = release.load_receipt(handoff.parent)
    assert receipt.sealed_digest == receipt.version_digest
    episode.main(
        [
            "--stage",
            "export",
            "--resume-from",
            str(handoff.parent / "receipt.json"),
            "--out",
            str(tmp_path / "published"),
        ]
    )
    assert len((tmp_path / "published/cot_actions.jsonl").read_text().splitlines()) == 6
    assert len(model.options) == 1


def test_denied_budget_and_replay_drift(tmp_path, model):
    record = dataset(tmp_path, "bridge")
    index = _write(tmp_path / "index.jsonl", record)
    args = [
        "--episodes-jsonl",
        str(index),
        "--data-dir",
        str(tmp_path),
        "--model",
        "mock",
        "--stage",
        "annotate",
        "--author",
        "writer",
    ]
    with pytest.raises(SystemExit, match="allow-models"):
        episode.main([*args, "--out", str(tmp_path / "denied")])
    assert not model.options and not (tmp_path / "denied").exists()
    with pytest.raises(BudgetExceededError):
        episode.main(
            [
                *args,
                "--allow-models",
                "--max-weighted-credits",
                "1",
                "--out",
                str(tmp_path / "tiny"),
            ]
        )
    assert not model.requests
    batch = tmp_path / "first"
    episode.main([*args, "--allow-models", "--out", str(batch)])
    assert read(batch / "summary.json")["status"] == "sealed"
    options = {"stage": "replay", "resume_from": batch, "episodes_jsonl": index}
    before = len(model.requests)
    assert _run(tmp_path / "ok", **options)["budget"]["replayed_calls"] == before
    with pytest.raises(ValueError, match="replay policy"):
        _run(tmp_path / "policy", **options, tiered_repair=False)
    _write(index, dict(record, task="Changed task"))
    with pytest.raises(ValueError, match="telemetry"):
        _run(tmp_path / "drift", **options)
    assert len(model.requests) == before


def test_discrete_multiple_turns_and_barriers():
    steps = [
        {
            "step": 0,
            "before": {"text": "Block visible."},
            "groups": [{"command": "reach", "executed": True}],
        },
        {"step": 1, "command": "align", "local_recovery": True},
        {"step": 2, "command": "release", "task_completed": False},
    ]
    result = discrete.evaluate_recovery_tiers(discrete.iter_discrete_turns(steps))
    assert (
        result["call_executed"]
        and result["local_recovery"]
        and result["task_completed"] is False
    )
    assert [
        result["evidence"][k]["step"]
        for k in ("call_executed", "local_recovery", "task_completed")
    ] == [0, 1, 2]
    steps.extend(
        [
            {"step": 3, "reset": True},
            {"step": 4, "command": "push", "task_completed": True},
        ]
    )
    result = discrete.evaluate_recovery_tiers(discrete.iter_discrete_turns(steps))
    assert (
        result["reset"] and result["local_recovery"] is result["task_completed"] is None
    )
