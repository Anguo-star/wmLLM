import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pytest

from tools.data.audit_spar_packs import check_labels, check_next_pose
from tools.data.build_spar_fast import (
    Reject,
    convert_step,
    discontinuity,
    extract,
    normalized,
)
from wmllm.dataset.spar import SparSource, read_image, sample, windows


@pytest.fixture
def parser(monkeypatch):
    sibling = Path(__file__).resolve().parents[2] / "nanoAstra"
    if sibling.is_dir():
        monkeypatch.syspath_prepend(str(sibling))
    pytest.importorskip("nanoastra.steps")


def state(width=8):
    return {
        "left_arm": {"x": 1, "y": 2, "z": 3, "roll": 0, "pitch": 0, "yaw": np.pi / 2},
        "right_arm": {"x": 1, "y": 2, "z": 3, "roll": 0, "pitch": 0, "yaw": 0},
        "left_gripper": {"width": width},
        "right_gripper": {"width": 8},
    }


def action(change=0):
    return {k: dict.fromkeys(v, 0) for k, v in state().items()} | {"left_gripper": {"width": change}}


def test_reparse_fixed_axes_and_grip(parser):
    delta = action(-7.9)
    delta["left_arm"].update(roll=np.deg2rad(10).item(), z=-1.3)
    step, errors = convert_step(normalized(state(7.9), 8), delta, 8)
    assert step == {"left": ["rotate pitch +10.0", "move z -1.3", "gripper close"], "right": ["wait"]}
    assert errors["deg"] < 1e-6
    delta["left_gripper"]["width"] = 0
    step, _ = convert_step(normalized(state(6.8), 8), delta, 8)
    assert not any(cmd.startswith("gripper") for cmd in step["left"])
    for change, target in [(1.2, "open"), (-2.8, "0.500")]:
        step, _ = convert_step(normalized(state(6.8), 8), action(change), 8)
        assert step["left"] == [f"gripper {target}"]


def test_block_invalid_or_empty(parser):
    with pytest.raises(Reject, match="empty_step"):
        convert_step(normalized(state(), 8), action(), 8)
    with pytest.raises(Reject, match="command_width"):
        convert_step(normalized(state(), 8), action(1), 8)
    d = action()
    d["right_arm"]["pitch"] = np.pi / 2
    with pytest.raises(Reject, match="singularity"):
        convert_step(normalized(state(), 8), d, 8)
    d["right_arm"]["pitch"] = float("nan")
    with pytest.raises(Reject, match="invalid_number"):
        convert_step(normalized(state(), 8), d, 8)


def document():
    turns = []
    for i, w in enumerate([7.9, 6.8, 0.1, 0]):
        step = {"left": ["gripper close"] if i == 0 else [f"move x +{i}.0"], "right": ["wait"]}
        turns.append({"index": i, "state": normalized(state(w), 8), "delta": action(-7.9 if not i else 0),
                          "frames": [3 * i + j for j in range(3)], "names": ["head", "left_wrist", "right_wrist"],
                          "step": step, "supervise": True})
    cameras = "- head: +x up in image\n- left_wrist: left view\n- right_wrist: right view"
    return {"turns": turns, "kind": "control", "embodiment": "dualarm3cam_agibot", "cameras": cameras,
                "width_cm": 8, "task": "Pick"}


def test_audit_compares_one_intact_segment_and_separates_grip_targets(tmp_path):
    raw, compiled, restored = [tmp_path / name / "chunk_test" for name in ("raw", "compiled", "restored")]
    for directory in (raw, compiled, restored):
        directory.mkdir(parents=True)
        (directory / "summary.json").write_text(json.dumps({"shard": raw.name, "input": {"rows": 1}}))
    images = b"abcdefghijkl"
    (raw / "part-0000_frames.bin").write_bytes(images)
    doc = document()
    for turn in doc["turns"]:
        turn["frames"] = [[i, 1, hashlib.sha256(images[i:i+1]).hexdigest()] for i in turn["frames"]]
    plan = {"task_type": "multistep_waypoints",
            "images": [{"offset": i, "length": 1, "bin_path": "part-0000_frames.bin"} for i in range(3)],
            "messages": [{"content": "## TASK\nPick"}, {"content": json.dumps(state(7.9))},
                         {"content": "```json\n" + json.dumps([t["delta"] for t in doc["turns"]]) + "\n```"}]}
    (restored / "dialogues.jsonl").write_text(json.dumps(plan))
    (compiled / "rotation.jsonl").touch()

    def audit(*docs):
        (compiled / "control.jsonl").write_text("\n".join(map(json.dumps, docs)))
        return check_labels(raw, compiled, restored)

    counts = audit(doc)
    assert counts["unique_task"] == counts["unique_motion"] == 1
    assert counts["commands"] == counts["endpoint_targets"] == counts["over_5mm"] == 1
    assert counts["no_command_over_5mm"] == counts["later_within_5mm"] == 1
    assert audit(doc, doc)["ambiguous_task"] == 1
    assert not audit(dict(doc, task="Other"))["unique_task"]
    first, second = (dict(doc, turns=doc["turns"][i:i+2]) for i in (0, 2))
    assert not audit(first, second)["unique_motion"]
    doc["turns"][1]["supervise"] = False
    assert not audit(doc)["unique_task"]
    doc["turns"][1]["delta"] = action(1.2)
    assert not audit(doc)["later_within_5mm"]
    doc["turns"][1]["index"] = 3
    with pytest.raises(ValueError, match="Non-adjacent"):
        audit(doc)


def test_view_alignment_and_no_future_images():
    doc = document()
    control, refs = sample(doc, "control", doc["turns"])
    assert refs == list(range(12))
    assert "0.85" not in control[1]["content"]
    assert "0.85" in control[3]["content"]
    for view, size in [("future_action", 3), ("next_state", 2)]:
        chunk = next(windows(doc, view, 4, 3))
        assert len(chunk) == size
        messages, frames = sample(doc, view, chunk)
        assert frames == [0, 1, 2]
        assert "0.85" not in messages[1]["content"]
        result = json.loads(messages[-1]["content"])
        if view == "next_state":
            assert result == doc["turns"][1]["state"]
            assert "gripper close" in messages[1]["content"]
        else:
            assert "gripper close" not in messages[1]["content"]
            assert result["steps"] == [t["step"] for t in doc["turns"][:3]]
    assert len(list(windows(doc, "next_state", 4, 3))) == 3
    assert len(list(windows(doc, "future_action", 4, 3))) == 2
    assert [len(w) for w in windows(doc, "control", 3, 3)] == [3, 1]


def test_mask_and_discontinuity():
    doc = document()
    turns = doc["turns"]
    turns[1]["supervise"] = False
    messages, _ = sample(doc, "control", turns)
    assert messages[4]["loss"] is False
    assert list(windows(doc, "future_action", 4, 3)) == []
    assert list(windows(doc, "next_state", 4, 3)) == [turns[:2], turns[2:]]
    turns[-1]["supervise"] = False
    assert list(windows(doc, "control", 4, 3)) == [turns[:3]]
    assert not discontinuity(*turns[:2])
    turns[1]["state"]["left"]["position_cm"][0] += 51
    assert discontinuity(*turns[:2])


def test_inverse_and_forward_read_the_same_transition():
    doc = document()
    pair = next(windows(doc, "transition_idm", 4, 3))
    messages, refs = sample(doc, "transition_idm", pair)
    assert refs == list(range(6))
    user = messages[1]["content"]
    assert user.startswith("[before:head]<image>[before:left_wrist]<image>[before:right_wrist]<image>"
                           "[after:head]<image>[after:left_wrist]<image>[after:right_wrist]<image>")
    assert "0.85" not in user and "gripper close" not in user and "Pick" not in user
    assert json.loads(messages[-1]["content"])["steps"] == [pair[0]["step"]]
    forward, frames = sample(doc, "next_state", pair)
    assert frames == [0, 1, 2] and "gripper close" in forward[1]["content"]
    assert json.loads(forward[-1]["content"])["left"]["measured_opening"] == 0.85
    pair[1]["index"] = 2
    for view in ("next_state", "transition_idm"):
        with pytest.raises(ValueError, match="Mismatched"):
            sample(doc, view, pair)


def test_next_pose_audit_uses_actual_steps_and_observed_endpoint(tmp_path, parser):
    doc = document()
    first, second = doc["turns"][:2]
    first["delta"]["left_arm"]["roll"] = np.deg2rad(10).item()
    first["step"], _ = convert_step(first["state"], first["delta"], 8)
    second["state"]["left"]["rpy_deg"][0] = 10
    (tmp_path / "control.jsonl").write_text(json.dumps(doc))
    (tmp_path / "rotation.jsonl").write_text("")
    report = check_next_pose(tmp_path)
    assert report["n"] == 1
    assert report["fast"]["max_deg"] < 1e-6
    assert report["source"]["max_deg"] < 1e-6
    assert report["naive"]["over_5deg"] == 1


def test_source_supervision():
    class Decoder:
        def token_to_id(self, name):
            return 1

        def decode(self, ids, skip_special_tokens):
            return "".join({2: "{", 3: "}\n```"}[i] for i in ids)

    text = ("<|im_start|>system\ns<|im_end|>\n<|im_start|>user\nu<|im_end|>\n"
            "<|im_start|>assistant\n```json\n{}\n```")
    ids = np.array([1, 1, 1, 2, 3, -1])
    mask = np.array([31, 31, 31, 32, 32, 32])
    assert extract(text, ids, mask, Decoder())[1] == [("u", "{}", True)]
    with pytest.raises(Reject, match="missing_document_end"):
        extract(text, ids[:-1], mask[:-1], Decoder())
    with pytest.raises(Reject, match="bad_action_block"):
        extract(text.replace("```json", ""), ids, mask, Decoder())
    mask[3] = 31
    with pytest.raises(Reject, match="partial"):
        extract(text, ids, mask, Decoder())
    mask[:] = 31
    assert extract(text, ids, mask, Decoder())[1] == [("u", "{}", False)]


def test_only_completed_manifests_and_checked_bytes(tmp_path):
    d = tmp_path / "chunk"
    d.mkdir()
    s = SparSource(tmp_path, shards_root=tmp_path)
    with pytest.raises(ValueError, match="No completed"):
        s.validate()
    with pytest.raises(ValueError, match="episode"):
        SparSource(tmp_path, shards_root=tmp_path, split="validation").validate()
    doc = document()
    contents = b"abcdef"
    ref = [1, 3, hashlib.sha256(contents[1:4]).hexdigest()]
    for turn in doc["turns"]:
        turn["frames"] = [ref] * 3
    (d / "control.jsonl").write_text(json.dumps(doc))
    (d / "part-0000_frames.bin").write_bytes(contents)
    manifest = {"shard": "chunk", "format": "spar-fast-v1", "segments": {"control": 1}, "stats": {"rows": 1}, "total_rows": 2}
    (d / "summary.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Sampled"):
        s.validate()
    manifest["total_rows"] = 1
    (d / "summary.json").write_text(json.dumps(manifest))
    s.validate()
    record = next(s.iter_records())
    assert len(record["images"]) == 12
    assert record["images"][0]["bytes"] == b"bcd"
    assert set(record) == {"messages", "images"}
    with pytest.raises(ValueError, match="JPEG mismatch"):
        read_image(io.BytesIO(b"xyz"), ref)


def test_prompt_and_camera_payload_must_agree():
    doc = document()
    doc["turns"][0]["names"].reverse()
    with pytest.raises(ValueError, match="Image order"):
        sample(doc, "control", doc["turns"])


def test_frozen_round_robin_shards(tmp_path):
    def write_shard(name, count):
        folder = tmp_path / name
        folder.mkdir()
        manifest = {"shard": name, "format": "spar-fast-v1", "segments": {"control": count},
                        "stats": {"rows": count}, "total_rows": count}
        payload = name.encode()
        frame = [0, len(payload), hashlib.sha256(payload).hexdigest()]
        doc = document()
        for turn in doc["turns"]:
            turn["frames"] = [frame] * 3
        (folder / "control.jsonl").write_text((json.dumps(doc) + "\n") * count)
        (folder / "part-0000_frames.bin").write_bytes(payload)
        (folder / "summary.json").write_text(json.dumps(manifest))

    write_shard("chunk_0000", 2)
    write_shard("chunk_0001", 1)
    write_shard("chunk_new", 3)
    names = ["chunk_0001", "chunk_0000"]
    source = SparSource(tmp_path, shards_root=tmp_path, interleave_shards=names)
    assert [row["images"][0]["bytes"] for row in source.iter_records()] == [
        b"chunk_0001", b"chunk_0000", b"chunk_0000"
    ]
    assert len(list(source.iter_records(limit=2))) == 2
    for invalid in ([], names * 2, ["../chunk_0001"]):
        with pytest.raises(ValueError, match="distinct"):
            SparSource(tmp_path, shards_root=tmp_path, interleave_shards=invalid).validate()
    with pytest.raises(FileNotFoundError):
        SparSource(tmp_path, shards_root=tmp_path, interleave_shards=["chunk_missing"]).validate()
