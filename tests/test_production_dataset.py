from dataclasses import replace

import pytest

from wmllm.api.forks import ForkSegment
from wmllm.api.types import ArmState
from wmllm.dataset.cot.forks import validate_fork_segments
from wmllm.dataset.production.contract import DataError, coverage, digest, encode, inside, loads, record, validate
from wmllm.dataset.production.store import Ledger, SplitGroups, atomic_json, seal, verify


def entity(key, mapped=True, role="manipulated"):
    return {"entity_id": key, "name": key, "role": role, "sim_entity_ids": [key] if mapped else [],
            "mapping_status": "verified" if mapped else "missing", "appearance": "pass", "geometry": "pass", "pose": "pass"}


def sample():
    source = {"dataset_id": "test", "revision": "v1", "format": "test", "source_unit_type": "episode",
              "source_unit_id": "1", "source_split": "train", "raw_refs": [], "parent_unit_ids": []}
    robot = {"robot_profile_id": "fineart_trossen_v1", "state_frame_id": "world", "eef_reference": "ee_gripper_link",
             "source_state_representation": "ArmState", "gripper_semantics": "single_carriage_mm_delta"}
    frame = {"view_id": "cam", "asset_ref": "a.jpg", "domain": "real", "frame_index": 0, "time_s": 0., "video_pts_s": 0.}
    return record("test:1", source=source, kind="compare", domain="real", task="inspect", robot=robot,
                  before=[frame], after=[dict(frame, frame_index=1, time_s=1., video_pts_s=1.)])


def test_five_objects_three_models_block_whole_task_and_missing_target():
    entities = [entity(str(i), i < 3) for i in range(5)] + [entity("bin", role="target_container")]
    cov, decision = coverage(entities, [str(i) for i in range(5)] + ["bin"], scope="episode", gates=dict.fromkeys(("identity_mapping", "context_coverage", "nominal_replay", "clock_sync", "physical_model"), "pass"), episode_complete=True)
    assert decision["counterfactual"] == "blocked"
    assert cov["required_missing_entity_ids"] == ["3", "4"]
    assert cov["whole_episode_equivalence"] != "verified"
    assert coverage(entities, ["4", "bin"])[1]["counterfactual"] == "blocked"


def test_modeled_target_without_context_or_geometry_is_not_enough():
    e = entity("cube")
    assert coverage([e], ["cube", "obstacle"])[1]["counterfactual"] == "blocked"
    e["pose"] = "unknown"
    assert coverage([e], ["cube"])[0]["required_unknown_entity_ids"] == ["cube"]
    assert coverage([entity("cube")], ["cube"])[1]["counterfactual"] == "blocked"


def test_local_scope_does_not_claim_episode_completion():
    entities = [entity(str(i), i < 3) for i in range(5)]
    gates = dict.fromkeys(("identity_mapping", "context_coverage", "nominal_replay", "clock_sync", "physical_model"), "pass")
    cov, decision = coverage(entities, ["0"], gates=gates)
    assert decision["counterfactual"] == "allowed"
    assert cov["whole_episode_equivalence"] == "not_claimed"


@pytest.mark.parametrize("text", ['{"a":1,"a":2}', '{"x":NaN}', '{"x":Infinity}', '{"x":1e400}'])
def test_json_ambiguities_rejected(text):
    with pytest.raises(DataError):
        loads(text)


def test_path_escape_and_symlink_escape(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    outside = tmp_path.parent / (tmp_path.name + "-outside")
    outside.write_bytes(b"x")
    (tmp_path / "link.jpg").symlink_to(outside)
    for name in ("../escape", str(outside), "link.jpg", "missing.jpg", "a\\b.jpg"):
        with pytest.raises(DataError):
            inside(tmp_path, name)
    assert inside(tmp_path, "a.jpg").read_bytes() == b"x"


def test_domain_and_false_coverage_and_time_errors():
    row = sample()
    validate(row)
    row["entities"] = [entity("absent", False)]
    row["coverage"]["required_entity_ids"] = ["absent"]
    with pytest.raises(DataError, match="false_entity_coverage"):
        validate(row)
    row = sample()
    row["observations"]["after"][0]["domain"] = "sim"
    with pytest.raises(DataError):
        validate(row)
    row = sample()
    row["observations"]["before"][0]["time_s"] = 5
    with pytest.raises(DataError, match="backward_observation_time"):
        validate(row)


def test_verified_ee_pairs_require_equal_state_and_no_observed_upgrade():
    f = ForkSegment(fork_group_id="G", comparison_id="C", parent_episode_id="E", branch_id="F", branch_role="failure",
                    stage_id="S", execution_source="ee_delta", verification_level="physical", state_hash_profile="trossen_snapshot_v1",
                    start_state_hash="0" * 64, end_state_hash="1" * 64)
    a = replace(f, branch_id="A", branch_role="nominal", end_state_hash="2" * 64)
    validate_fork_segments([a, f])
    with pytest.raises(ValueError):
        validate_fork_segments([a, replace(f, start_state_hash="3" * 64)])
    with pytest.raises(ValueError):
        validate_fork_segments([replace(a, verification_level="observed"), replace(f, verification_level="observed")])


def test_transitive_split_collision_and_reserved_geometry(tmp_path):
    groups = SplitGroups(tmp_path / "groups.sqlite3")
    groups.add(["real:1", "twin:A"], "train")
    groups.add(["real:2", "twin:B"], "validation")
    assert not groups.state("real:1")[1]
    groups.add(["twin:A", "twin:B"], "unassigned")
    assert groups.state("real:1")[1] and groups.state("real:2")[1]
    groups.add(["layout:reserved"], "reserved")
    groups.add(["layout:reserved", "scene:new_seed"], "sealed")
    assert groups.state("scene:new_seed")[1]
    groups.close()


def test_verified_resume_detects_truncation_and_keeps_old_artifact(tmp_path):
    root = tmp_path
    (root / "jobs").mkdir()
    ledger = Ledger(root, "same-inputs")
    key = ledger.add({"seed": 1})
    assert ledger.claim(2)[0] == key
    output = root / "jobs" / key
    output.mkdir()
    (output / "records.jsonl").write_text('{"record":1}\n')
    checksum = seal(output)
    ledger.set(key, "completed", manifest_hash=checksum)
    ledger.close()
    ledger = Ledger(root, "same-inputs")
    ledger.recover_completed()
    assert ledger.summary() == {"completed": 1}
    (output / "records.jsonl").write_text("")
    ledger.recover_completed()
    assert ledger.summary() == {"pending": 1}
    assert list((root / "quarantine").iterdir())
    ledger.close()
    with pytest.raises(DataError, match="changed"):
        Ledger(root, "different-inputs")


def test_interrupted_claim_and_retry_budget(tmp_path):
    ledger = Ledger(tmp_path, "input")
    key = ledger.add({"seed": 1})
    assert ledger.claim(1)[0] == key
    ledger.close()
    ledger = Ledger(tmp_path, "input")
    assert ledger.claim(1) is None
    assert ledger.summary() == {"failed": 1}
    ledger.close()


def test_rounded_motion_codec_checks_path_and_carriage():
    from wmllm.dataset.production.adapters import encode_motion

    states = []
    for i in range(16):
        states.append({s: ArmState((float(i), 0., 100.), (0., 0., 0., 1.), float(30 - i)) for s in ("left", "right")})
    payload, ticks, evidence = encode_motion(states)
    assert sum(ticks) == 15 and len(payload["steps"]) <= 4
    assert max(evidence["max_endpoint_error_mm_deg_mm"]) < .1
    states[3]["left"] = replace(states[3]["left"], carriage_mm=-1)
    with pytest.raises(DataError, match="carriage"):
        encode_motion(states)


def test_projection_never_reads_after_or_privileged_diagnostics():
    from wmllm.dataset.production.publish import projection

    row = sample()
    row["sample_type"] = "counterfactual_predict"
    row["action"] = {"representation": "eef_primitives", "payload": {"steps": [{"left": ["wait"], "right": ["wait"]}]}}
    row["observations"]["proprio"] = {}
    row["observations"]["after"][0]["asset_ref"] = "FUTURE_SECRET.jpg"
    row["extensions"] = {"horizon": "until_complete", "measured_after_state": {"object": "FUTURE_LABEL"},
                         "task_success": False, "legacy_skill_label": "FAILURE_CODE_SECRET"}
    view = projection(row)
    prompt = view["messages"][1]["content"]
    assert "FUTURE" not in prompt and "SECRET" not in prompt
    assert view["images"] == ["a.jpg"]
    assert "FUTURE_LABEL" in view["messages"][-1]["content"]


def test_review_digests_bind_exact_records():
    row = sample()
    old = digest(row)
    row["task"]["episode_goal"] = "changed"
    assert digest(row) != old


def test_atomic_manifest_integrity(tmp_path):
    atomic_json(tmp_path / "x.json", {"a": 1})
    (tmp_path / "records.jsonl").write_text("{}\n")
    seal(tmp_path)
    verify(tmp_path)
    (tmp_path / "x.json").write_text("{}")
    with pytest.raises(DataError):
        verify(tmp_path)


def test_video_pts_is_decoded_and_not_assumed(tmp_path):
    import av
    import numpy as np
    from wmllm.dataset.production.adapters import decode_frame

    path = tmp_path / "clip.mp4"
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=30)
        stream.width, stream.height, stream.pix_fmt = 32, 32, "yuv420p"
        for i in range(8):
            frame = av.VideoFrame.from_ndarray(np.full((32, 32, 3), i * 20, dtype=np.uint8), format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)
    name, pts, error = decode_frame(path, 4 / 30, .51 / 30, tmp_path, expected_size=[32, 32])
    assert error < 1e-6 and pts == pytest.approx(4 / 30) and (tmp_path / name).is_file()
    with pytest.raises(DataError):
        decode_frame(path, 2., .51 / 30, tmp_path)


def test_publisher_separates_holdouts_and_binds_reviews(tmp_path, monkeypatch):
    import io
    from PIL import Image
    from wmllm.dataset.production.publish import publish
    import os

    original_replace = os.replace
    def shared_volume_replace(source, target):
        if __import__('pathlib').Path(source).is_dir():
            raise PermissionError("shared filesystem forbids nonempty directory rename")
        return original_replace(source, target)
    monkeypatch.setattr(os, "replace", shared_volume_replace)

    root = tmp_path
    for name in ("jobs", "releases"):
        (root / name).mkdir()
    ledger = Ledger(root, "publication-test")
    image = io.BytesIO()
    Image.new("RGB", (32, 32), (30, 90, 150)).save(image, format="JPEG")
    originals = []
    for i, split in enumerate(("train", "sealed")):
        row = sample()
        row["record_id"] = f"test:{i}"
        row["source"]["source_unit_id"] = str(i)
        row["split"].update(name=split, group_id=f"source:{i}")
        row["observations"]["proprio"] = {}
        row["extensions"]["target_state"] = {"measured": i}
        originals.append(row)
        key = ledger.add({"source": i})
        folder = root / "jobs" / key
        folder.mkdir()
        (folder / "a.jpg").write_bytes(image.getvalue())
        (folder / "records.jsonl").write_text(encode(row) + "\n")
        checksum = seal(folder)
        ledger.set(key, "completed", manifest_hash=checksum)
    report = publish(root, ledger)
    release = root / report["relative_path"]
    assert report["counts"]["records"] == 2
    assert report["counts"]["training_candidates"] == 1
    assert report["counts"]["training_released"] == 0
    assert "test:1" not in (release / "review.html").read_text()
    assert len(list((release / "assets").glob("*.jpg"))) == 1
    reviews = root / "reviewed.jsonl"
    reviews.write_text(encode({"record_id": "test:0", "record_digest": digest(originals[0]), "reviewer_id": "independent-reviewer",
                              "verdict": "approved", "evidence_refs": ["checked-source-video"]}) + "\n")
    reviewed = publish(root, ledger, reviews=[reviews])
    assert reviewed["counts"]["training_released"] == 1
    assert publish(root, ledger, reviews=[reviews]) == reviewed
    # A changed target cannot borrow an old approval.
    bad = loads(reviews.read_text())
    bad["record_digest"] = "0" * 64
    reviews.write_text(encode(bad) + "\n")
    with pytest.raises(DataError, match="stale"):
        publish(root, ledger, reviews=[reviews])
    ledger.close()


def test_two_pass_publication_removes_both_sides_of_split_conflict(tmp_path):
    import io
    from PIL import Image
    from wmllm.dataset.production.publish import publish

    for name in ("jobs", "releases"):
        (tmp_path / name).mkdir()
    ledger = Ledger(tmp_path, "conflict-test")
    image = io.BytesIO()
    Image.new("RGB", (32, 32)).save(image, format="JPEG")
    for i, split in enumerate(("train", "validation")):
        row = sample()
        row["record_id"] = str(i)
        row["split"]["name"] = split  # same source group is deliberately retained
        key = ledger.add({"id": i})
        folder = tmp_path / "jobs" / key
        folder.mkdir()
        (folder / "a.jpg").write_bytes(image.getvalue())
        (folder / "records.jsonl").write_text(encode(row) + "\n")
        ledger.set(key, "completed", manifest_hash=seal(folder))
    result = publish(tmp_path, ledger)
    assert result["counts"]["records"] == 0
    assert result["counts"]["quarantined_records"] == 2
    ledger.close()


def test_frozen_run_resumes_original_code_while_workspace_changes(tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    from wmllm.dataset.production import pipeline

    workspace = tmp_path / "workspace"
    source = workspace / "wmllm/example.py"
    source.parent.mkdir(parents=True)
    source.write_text("VALUE = 1\n")
    monkeypatch.setattr(pipeline, "ROOT", workspace)
    monkeypatch.setattr(pipeline, "code_files", lambda: [source])
    captured = []
    def child(*args, **kwargs):
        captured.append(kwargs["env"]["WM_PRODUCTION_SNAPSHOT"])
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(pipeline.subprocess, "run", child)
    config = tmp_path / "config.json"
    config.write_text(encode({"version": 1, "worker_python": sys.executable, "sources": [{"type": "simulated"}]}))
    batch = tmp_path / "batch"
    assert pipeline.frozen_run(config, batch) == 0
    frozen = __import__('pathlib').Path(captured[0])
    atomic_json(batch / "run.json", {"config": pipeline.configuration(config), "code_snapshot": str(frozen)})
    source.write_text("VALUE = 2\n")
    assert pipeline.frozen_run(config, batch) == 0
    assert captured[0] == captured[1]
    assert (frozen / "wmllm/example.py").read_text() == "VALUE = 1\n"


def test_malformed_candidate_does_not_stop_other_valid_windows(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from wmllm.dataset.production.pipeline import plan

    root = tmp_path / "data"
    (root / "meta/episodes").mkdir(parents=True)
    (root / "data").mkdir()
    (root / "data/source.parquet").write_bytes(b"metadata-only-plan-fixture")
    info = {"fps": 30, "features": {}, "data_path": "data/source.parquet"}
    (root / "meta/info.json").write_text(encode(info))
    pq.write_table(pa.Table.from_pylist([{"episode_index": 1, "length": 100, "tasks": ["task"], "data/chunk_index": 0, "data/file_index": 0}]),
                   root / "meta/episodes/file.parquet")
    candidates = tmp_path / "candidates.jsonl"
    candidates.write_text('{broken\n' + encode({"episode_id": 1, "frame": -2, "end_frame": 30}) + '\n' + encode({"episode_id": 1, "frame": 0, "end_frame": 30}) + '\n')
    cfg = {"sources": [{"type": "robot_window", "dataset_id": "test", "profile_source": "fineart", "root": str(root),
                        "candidates": str(candidates), "limit": 1, "window_frames": 15, "split_counts": {"train": 1}}]}
    jobs = list(plan(cfg, "code"))
    assert [j["type"] for j in jobs] == ["invalid_input", "invalid_input", "robot_window"]


def test_png_payload_keeps_correct_extension(tmp_path):
    import io
    from PIL import Image
    from wmllm.dataset.production.adapters import _image

    data = io.BytesIO()
    Image.new("RGB", (32, 32)).save(data, format="PNG")
    name = _image(tmp_path, data.getvalue())
    assert name.endswith('.png') and (tmp_path / name).read_bytes() == data.getvalue()


def test_cli_partial_batch_is_nonzero(monkeypatch, tmp_path, capsys):
    from wmllm.dataset.production import pipeline

    monkeypatch.setenv("WM_PRODUCTION_SNAPSHOT", str(pipeline.ROOT))
    monkeypatch.setattr(pipeline, "run", lambda *a, **k: {"status": "completed_with_quarantine", "jobs": {"completed": 1, "failed": 1}})
    assert pipeline.main(["--config", str(tmp_path / "config.yaml"), "--out", str(tmp_path / "out")]) == 3
    assert '"failed":1' in capsys.readouterr().out

