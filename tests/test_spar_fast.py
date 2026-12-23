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


def single(values):
    return {"arm": values["left_arm"], "gripper": values["left_gripper"]}


def test_single_arm_conversion_units_and_audit(tmp_path, monkeypatch):
    from collections import Counter
    from dataclasses import replace

    from tools.data import build_spar_fast as compiler
    from tools.data.audit_spar_packs import _check_opening

    start = normalized(single(state()), 8)
    delta = single(action(-8))
    delta["arm"].update(x=2.4, roll=np.deg2rad(10).item())
    step, errors = convert_step(start, delta, 8)
    assert step == {"arm": ["rotate pitch +10.0", "move x +2.4", "gripper close"]}
    assert errors["mm"] < 1e-8
    with pytest.raises(Reject, match="empty_step"):
        convert_step(start, single(action()), 8)
    with pytest.raises(Reject, match="unsupported_parts"):
        convert_step(start, dict(delta, right={}), 8)
    with pytest.raises(Reject, match="unsupported_parts"):
        normalized(single(state()), 8, ("left", "right"))
    end = normalized(single(state(0)), 8)
    end["arm"]["rpy_deg"][0] = 10
    end["arm"]["position_cm"][0] += 2.4
    before = {"state": start, "step": step, "delta": delta, "index": 0, "supervise": True,
              "frames": [1], "names": ["head"]}
    after = dict(before, state=end, index=1, frames=[2])
    assert not discontinuity(before, after)
    doc = {"turns": [before, after], "embodiment": "robomind_franka_1rgb", "width_cm": 8,
           "cameras": "- head: top", "task": "Pick"}
    msgs, refs = sample(doc, "next_state", doc["turns"])
    assert refs == [1] and json.loads(msgs[-1]["content"]) == end
    assert json.loads(sample(doc, "control", [before])[0][-1]["content"])["progress"] == "Rotate and move and close."
    (tmp_path / "control.jsonl").write_text(json.dumps(doc))
    (tmp_path / "rotation.jsonl").touch()
    assert check_next_pose(tmp_path)["fast"]["max_deg"] < 1e-6
    counts = Counter()
    _check_opening(doc["turns"], 0, 8, counts)
    assert counts["endpoint_targets"] == 1 and not counts["over_5mm"]

    parse = compiler.parse_step

    def wrong_units(step, arms):
        parsed = parse(step, arms)
        return {"arm": tuple(replace(c, value=c.value / 10) if c.kind == "move" else c for c in parsed["arm"])}

    monkeypatch.setattr(compiler, "parse_step", wrong_units)
    with pytest.raises(Reject, match="roundtrip_tolerance"):
        convert_step(start, delta, 8)


def compile_fixture(tmp_path, monkeypatch, source, tag, docs, *, chunk=0):
    """A tiny one-row pack with real JPEG bytes and decoded, mask-aligned message spans."""
    from PIL import Image

    from tools.data import build_spar_fast as compiler

    buf = io.BytesIO()
    Image.new("RGB", (2, 2)).save(buf, "JPEG")
    data = buf.getvalue()
    frame = {"bin_path": "part-0000_frames.bin", "offset": 0, "length": len(data),
             "is_video": False, "width": 2, "height": 2}
    shard = tmp_path / f"chunk_{chunk:04d}_{source}__{tag}"
    shard.mkdir()
    (shard / "part-0000_frames.bin").write_bytes(data)
    for name in ("tokens", "token_types"):
        np.save(shard / f"part-0000_{name}.data.npy", np.array([[1]]))
    (shard / "part-0000_metas.data").write_text(json.dumps({"source": source, "embodiment_tag": tag}))
    spans = ["", ""]

    class Decoder:
        def token_to_id(self, token):
            assert token == "<|im_start|>"
            return 1

        def decode(self, ids, skip_special_tokens):
            return "".join(spans[i] for i in ids)

    def documents(*_):
        for task, system, turns in docs:
            text = f"<|im_start|>system\n{system}"
            ids, mask = [1], [31]
            for user, answer in turns:
                text += f"<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
                block = "```json\n" + answer + "\n```"
                text += block
                ids += [1, 1, len(spans)]
                mask += [31, 31, 32]
                spans.append(block)
            yield (task, text, [frame] * text.count("<|image_pad|>"), np.array(ids + [-1]), np.array(mask + [32]))

    monkeypatch.setattr(compiler, "documents", documents)
    report = compiler.build(shard, Decoder(), tmp_path / "out", 0)
    return tmp_path / "out" / shard.name, report


MEDIA = "<|vision_start|><|image_pad|><|vision_end|>"
GRIP = ("- Gripper width is in cm (0 closed, 8.0 open); a positive width change opens the gripper "
        "and a negative width change closes it.\n\nCameras:\n")
GROUND = "grounding_2d3d"


def grounding(camera="ext1", point=None):
    system = ("normalized to [0, 1000] in [x, y] image coordinates\n## ENVIRONMENT\nRobot and frame:\n"
              "- Single-arm robot in its base frame (lengths in cm, angles in rad), with +z pointing upward.\n"
              + GRIP + "- ext1: original A\n- ext2: original B\n- wrist: moving\n\n## TASK\nPick")
    user = (f"Current state:\n{json.dumps(single(state()))}\n[{camera}]{MEDIA}"
            "Output JSON with keys current_point_2d, target_point_2d, and action.")
    raw = json.dumps({"current_point_2d": [0, 1000] if point is None else point,
                      "target_point_2d": [837, 519], "action": single(action(-8))})
    return GROUND, system, [(user, raw)]


def test_grounding_compiler_render_and_ledger(tmp_path, monkeypatch):
    task, system, turns = grounding()
    user, raw = turns[0]
    bad = [grounding(point=p) for p in ([True, 1], [0.0, 1], [-1, 2], [1, 1001], [1], [1, 2, 3])]
    bad += [grounding("wrist"), (task, system, turns * 2),
            (task, system.replace("1000", "999"), turns),
            (task, system.replace("- wrist: moving", ""), turns),
            (task, system, [(user.replace("Current", "Initial"), raw)]),
            (task, system, [(user, '{"target_point_2d":[5,6],' + raw[1:])]),
            (task, system, [(user, raw.replace("[837, 519]", "[false, 0]"))])]
    folder, report = compile_fixture(tmp_path, monkeypatch, "droid", "oxe_droid",
                                     [grounding(), grounding("ext2"), *bad])
    path = folder / f"{GROUND}.jsonl"
    assert report["sha256"][path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["source"] == "droid" and report["embodiment"] == "oxe_droid" and report["conversion"]
    assert report["segments"] == {GROUND: 2} and report["views_at_4_turns_horizon_3"] == {f"{GROUND}/{GROUND}": 2}
    assert sum(report["rejected"].values()) == len(bad)
    for i, line in enumerate(path.read_text().splitlines()):
        doc = json.loads(line)
        msgs, frames = sample(doc, GROUND, doc["turns"])
        prompt, question, reply = [m["content"] for m in msgs]
        assert len(frames) == 1 and question.startswith(f"[ext{i + 1}]<image>")
        assert f"- ext{i + 1}: original {'AB'[i]}" in prompt and "[0, 1000]" in prompt
        assert "wrist" not in prompt and f"ext{2 - i}" not in prompt
        assert all(word not in prompt + question for word in ("837", "519", "gripper close", "AFTER"))
        assert json.loads(reply) == {"current_point_2d": [0, 1000], "target_point_2d": [837, 519],
                                     "action": {"steps": [{"arm": ["gripper close"]}]}}
        with pytest.raises(ValueError):
            sample(dict(doc, source="robocoin"), GROUND, doc["turns"])
        with pytest.raises(ValueError):
            list(windows(doc, "unknown", 4, 3))


def dual_doc(degrees, distance):
    system = ("## ENVIRONMENT\nRobot and frame:\n- Dual-arm robot sharing one base frame "
              "(lengths in cm, angles in rad). left_arm and right_arm share the same frame, with +z pointing upward.\n"
              + GRIP + document()["cameras"] + "\n\n## TASK\nPick")
    user = json.dumps(state()) + "\n" + "".join(f"[{n}]{MEDIA}" for n in ("head", "left_wrist", "right_wrist"))
    last = action()
    last["right_arm"].update(yaw=np.deg2rad(degrees).item(), x=distance)
    # A pose break before the suspect step would expose an earlier segment without a preflight.
    shifted = state()
    shifted["left_arm"]["x"] = 20
    second = user.replace(json.dumps(state()), json.dumps(shifted))
    return "subtask_multiturn", system, [(user, json.dumps(action(-1))), (second, json.dumps(action(-1))),
                                         (user, json.dumps(last))]


@pytest.mark.parametrize("source", ["robocoin", "agibotworld-beta"])
def test_rotation_policy_is_document_wide_and_source_specific(tmp_path, monkeypatch, source):
    docs = [dual_doc(76, 3), dual_doc(30, 2), dual_doc(75, 2.1), dual_doc(29.9, 0.2)]
    folder, report = compile_fixture(tmp_path, monkeypatch, source, "dualarm3cam_agibot", docs)
    assert not (folder / f"{GROUND}.jsonl").exists()
    rows = [json.loads(line) for line in (folder / "control.jsonl").read_text().splitlines()]
    ledger = [json.loads(line) for line in (folder / "rejected.jsonl").read_text().splitlines()]
    if source == "robocoin":
        assert {d["doc"] for d in rows} == {2, 3}
        assert report["stats"]["accepted_turns"] == 6
        assert len(ledger) == 2
        for i, item in enumerate(ledger):
            assert (item["row"], item["doc"], item["turn"], item["arm"]) == (0, i, 2, "right")
            assert item["scope"] == "document" and item["shard"] == folder.name
            assert item["rotation_deg"] == [76, 30][i] and item["translation_cm"] == [3, 2][i]
    else:
        assert not ledger and {d["doc"] for d in rows} == set(range(4))


def test_audited_documents_exact_coordinates():
    from tools.data.build_spar_fast import _quality_failure

    for index, row, doc in ((28, 1061, 1), (155, 1321, 0), (175, 1609, 1), (177, 751, 0), (185, 877, 3)):
        source, tag = ("agibotworld-beta", "dualarm3cam_agibot") if index == 28 else ("droid", "oxe_droid")
        key = {"shard": f"chunk_{index:04d}_{source}__{tag}", "source": source, "embodiment": tag,
               "row": row, "doc": doc}
        arms = ("left", "right") if index == 28 else ("arm",)
        turns = [(json.dumps(state()), json.dumps(action()), False)] if index == 28 else [
            (json.dumps(single(state())), json.dumps(single(action())), False)]
        reason = _quality_failure(key, turns, arms)
        assert reason["reason"] == "audited_rotation_artifact" and reason["turn"] == 0
        assert _quality_failure(dict(key, doc=doc+1), turns, arms) is None


@pytest.fixture
def indexed(tmp_path):
    from wmllm.dataset.spar import fast_files
    from wmllm.protocols.robot_profile import conversion_signature

    root = tmp_path / "raw/shards"
    compiled = tmp_path / "compiled"
    entries = []
    for i, tag in enumerate(["dualarm3cam_agibot"] * 4 + ["robocoin_piper"]):
        name = f"chunk_{i:04d}_robocoin__{tag}"
        values = list(range(i * 10, i * 10 + 7))
        payload = bytes(values)
        entries.append({"chunk_id": name, "source": "robocoin", "embodiment_tag": tag,
                        "rows": 7, "bin_bytes": len(payload)})
        raw, out = root / name, compiled / name
        raw.mkdir(parents=True)
        out.mkdir(parents=True)
        (raw / "part-0000_frames.bin").write_bytes(payload)
        docs = []
        for j, value in enumerate(values):
            ref = [j, 1, hashlib.sha256(payload[j:j+1]).hexdigest()]
            doc = dict(document(), source="robocoin", embodiment=tag, shard=name, task="取" * (value + 1))
            for turn in doc["turns"]:
                turn["frames"] = [ref] * 3
            docs.append(json.dumps(doc, ensure_ascii=False))
        hashes = {}
        for file in fast_files("robocoin", tag):
            content = "\n".join(docs).encode() if file == "control.jsonl" else b""
            (out / file).write_bytes(content)
            hashes[file] = hashlib.sha256(content).hexdigest()
        info = {"shard": name, "format": "spar-fast-v1", "source": "robocoin", "embodiment": tag,
                "total_rows": 7, "stats": {"rows": 7}, "segments": {"control": 7},
                "conversion": conversion_signature("robocoin", tag, name), "sha256": hashes,
                "views_at_4_turns_horizon_3": {"control/control": 7}}
        (out / "summary.json").write_text(json.dumps(info))
    (root.parent / "all_full").mkdir()
    (root.parent / "all_full/row_sources.json").write_text(json.dumps({"total_chunks": 5, "shards": entries}))
    return SparSource(compiled, shards_root=root, source="robocoin", seed=42)


def test_indexed_rollover_pool_and_global_limit(indexed, monkeypatch):
    from wmllm.dataset import spar

    pool = spar._FilePool(max_open=2)
    monkeypatch.setattr(spar, "_POOL", pool)

    def ids(limit=None):
        return [r["images"][0]["bytes"][0] for r in indexed.iter_records(limit)]

    assert indexed.window_count() == 35
    assert isinstance(indexed.generator_and_kwargs()[1]["shards"], tuple)
    seq = ids()
    assert sorted(seq) == [10 * i + j for i in range(5) for j in range(7)]
    assert seq == ids() and seq[:8] == ids(8)
    assert not pool.files
    assert sorted(n // 10 for n in seq[:5]) == list(range(5))
    assert any(n % 10 for n in seq[:5])
    indexed.seed += 1
    assert seq != ids()
    indexed.embodiment = "dualarm3cam_agibot"
    assert sorted(ids()) == sorted(seq)[:-7]
    stream = indexed.iter_records()
    next(stream)
    evicted = list(pool.files.values())
    next(stream)
    assert len(pool.files) == 2 and all(f.closed for f in evicted)
    live = list(pool.files.values())
    stream.close()
    assert not pool.files and all(f.closed for f in live)
    for path in indexed.root.glob("*/part-0000_frames.bin"):
        path.write_bytes(b"x" * 7)
    with pytest.raises(ValueError, match="JPEG mismatch"):
        ids()
    assert not pool.files


def test_indexed_source_fails_closed(indexed):
    with pytest.raises(ValueError, match="mutually exclusive"):
        SparSource(indexed.path, shards_root=indexed.root, source="droid", interleave_shards=["chunk_1"])
    with pytest.raises(ValueError, match="requires source"):
        SparSource(indexed.path, shards_root=indexed.root, embodiment="oxe_droid")
    with pytest.raises(ValueError, match="Unsupported SPAR view"):
        SparSource(indexed.path, shards_root=indexed.root, source="robocoin", view=GROUND).validate()
    marker = next(indexed.path.glob("*piper/summary.json"))
    info = json.loads(marker.read_bytes())
    indexed.allow_sample = True
    for patch in [{"stats": {"rows": 1}}, {"source": "droid"}, {"embodiment": "oxe_droid"},
                  {"conversion": "wrong"}, {"total_rows": 8}, {"sha256": {}},
                  {"views_at_4_turns_horizon_3": {"control/control": 0}}]:
        marker.write_text(json.dumps(info | patch))
        with pytest.raises(ValueError):
            indexed.validate()
    marker.write_text(json.dumps(info))
    (marker.parent / "idm.jsonl").unlink()
    with pytest.raises(FileNotFoundError):
        indexed.validate()
    marker.unlink()
    with pytest.raises(FileNotFoundError):
        indexed.validate()
    indexed.embodiment = "dualarm3cam_agibot"
    indexed.validate()
    path = next(indexed.path.glob("*agibot/control.jsonl"))
    path.write_text(path.read_text().replace('"source": "robocoin"', '"source": "other"'))
    with pytest.raises(ValueError, match="document source"):
        list(indexed.iter_records())


def test_cross_parser_error_aborts_shard(tmp_path, monkeypatch):
    from tools.data import build_spar_fast as compiler

    def broken(*_):
        raise RuntimeError("Fast parsers disagree")

    monkeypatch.setattr(compiler, "cross_check_dual", broken)
    with pytest.raises(RuntimeError, match="parsers disagree"):
        compile_fixture(tmp_path, monkeypatch, "agibotworld-beta", "dualarm3cam_agibot", [dual_doc(1, 1)])
    assert not list((tmp_path / "out").glob("*/summary.json"))


def test_unfiltered_reader_rejects_linked_summaries(tmp_path):
    target = tmp_path / "external"
    target.write_text("{}")
    folder = tmp_path / "chunk_test"
    folder.mkdir()
    (folder / "summary.json").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        SparSource(tmp_path, shards_root=tmp_path).validate()


@pytest.mark.parametrize("view", ["control", "next_state", "future_action", "transition_idm"])
def test_bad_command_never_reaches_training(view):
    doc = document()
    doc["turns"][0]["step"]["left"] = ["move x +10.0mm"]
    with pytest.raises(ValueError):
        sample(doc, view, next(windows(doc, view, 4, 3)))


def test_index_requires_complete_consistent_chunk_ids(indexed):
    path = indexed.root.parent / "all_full/row_sources.json"
    contents = json.loads(path.read_bytes())
    first = contents["shards"][0]
    first["chunk_index"] = 0
    path.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="chunk identity"):
        indexed.validate()
    first.pop("chunk_index")
    first["chunk_id"] = first["chunk_id"].replace("0000", "9999")
    path.write_text(json.dumps(contents))
    with pytest.raises(ValueError, match="chunk indices"):
        indexed.validate()


def test_registered_reader_and_single_view(indexed):
    from wmllm.dataset import SparSource as Registered
    from wmllm.dataset import get_dataset_class

    assert get_dataset_class("spar") is get_dataset_class("wmllm.dataset.spar:SparSource") is Registered
    stream, = indexed.substreams()
    assert stream.probability == 1 and stream.reader is indexed
    assert stream.reader.window_count() == 35


def test_mixed_first_exhausted_and_pickle(indexed, monkeypatch):
    import pickle
    from itertools import islice

    from wmllm.dataset import spar

    pool = spar._FilePool(max_open=2)
    monkeypatch.setattr(spar, "_POOL", pool)
    mix = SparSource(indexed.path, shards_root=indexed.root, tasks={"control": 1},
                     sources={"robocoin": {"dualarm3cam_agibot": 1, "robocoin_piper": 1}})
    streams = mix.substreams()
    assert [s.id for s in streams] == ["robocoin/dualarm3cam_agibot/control", "robocoin/robocoin_piper/control"]
    assert mix.window_count() == 35
    fn, kwargs = pickle.loads(pickle.dumps(mix.generator_and_kwargs()))
    assert isinstance(kwargs["streams"], tuple)
    assert not any(isinstance(v, list) for v in kwargs.values())
    indices = list(islice(spar.sample_indices(kwargs["probabilities"], mix.seed), 35))
    stop = [i for i, group in enumerate(indices) if group == 1][6]
    assert indices[stop + 1] == 0  # A draw from the still-live stream must not be returned.
    rows = list(fn(**kwargs))
    assert [int(r["images"][0]["bytes"][0] >= 40) for r in rows] == indices[:stop + 1]
    assert not pool.files
    assert rows == list(mix.iter_records())
    assert list(mix.iter_records(4)) == rows[:4]
    assert not pool.files
    stream = mix.iter_records()
    next(stream)
    opened = list(pool.files.values())
    stream.close()
    assert opened and not pool.files and all(f.closed for f in opened)
    mix.seed += 1
    assert list(mix.iter_records(4)) != rows[:4]
    monkeypatch.setattr("wmllm.protocols.robot_system_prompt.prompt_revision", lambda: "stale")
    with pytest.raises(ValueError, match="prompt configuration"):
        next(fn(**kwargs))


def test_indexed_future_action_offsets_are_independent_and_repeatable(indexed):
    # Every four-turn document has one control window and two three-step predictions.
    for report in indexed.path.glob("*/summary.json"):
        info = json.loads(report.read_bytes())
        info["views_at_4_turns_horizon_3"]["control/future_action"] = 14
        report.write_text(json.dumps(info))
    future = SparSource(indexed.path, shards_root=indexed.root, source="robocoin",
                        view="future_action", seed=indexed.seed)

    def ids(reader):
        return [row["images"][0]["bytes"][0] for row in reader.iter_records()]

    controls, predictions = ids(indexed), ids(future)
    assert predictions == ids(future)
    assert sorted(predictions) == sorted(controls * 2)
    assert predictions[:5] != controls[:5]


def test_interleave_tasks_and_unmeasured_window(indexed):
    names = sorted(p.name for p in indexed.path.glob("*agibot"))[:2]
    mix = SparSource(indexed.path, shards_root=indexed.root, interleave_shards=names,
                     tasks={"control": 1, "future_action": 2}, horizon=2)
    control, future = mix.substreams()
    assert (control.id, future.id) == ("interleave/control", "interleave/future_action")
    assert control.probability == pytest.approx(1 / 3)
    assert mix.window_count() is None
    first = list(mix.iter_records(6))
    assert first == list(mix.iter_records(6))
    assert [len(row["images"]) for row in first] == [3, 12, 12, 12, 3, 3]
    assert [row["images"][0]["bytes"][0] for row in first] == [0, 0, 10, 1, 10, 0]
    mix = SparSource(indexed.path, shards_root=indexed.root, interleave_shards=names,
                     tasks={"control": 1, "grounding_2d3d": 1})
    with pytest.raises(ValueError, match="Unsupported"):
        mix.validate()


@pytest.mark.parametrize("bad", [
    {"tasks": None}, {"sources": None}, {"view": "idm"}, {"rotation": True}, {"source": "droid"},
    {"embodiment": "oxe_droid"}, {"interleave_shards": ["chunk_0001"]}, {"seed": True},
    {"tasks": {}}, {"tasks": []}, {"tasks": {42: 1}}, {"tasks": {"unknown": 1}},
    {"tasks": {"grounding_2d3d": 1}}, {"sources": {}}, {"sources": []}, {"sources": {1: {"a": 1}}},
    {"sources": {"robocoin": {}}}, {"sources": {"robocoin": {True: 1}}},
    {"sources": {"other": {"oxe_droid": 1}}}, {"sources": {"robocoin": {"oxe_droid": 1}}},
])
def test_reject_invalid_composition(tmp_path, bad):
    options = {"tasks": {"control": 1}, "sources": {"robocoin": {"robocoin_piper": 1}}}
    with pytest.raises(ValueError):
        SparSource(tmp_path, shards_root=tmp_path, **(options | bad)).validate()


@pytest.mark.parametrize("weight", [True, False, None, 0, -1, float("nan"), float("inf"), "1"])
def test_mixture_weights(tmp_path, weight):
    for task, source in [(1, weight), (weight, 1)]:
        with pytest.raises(ValueError, match="positive"):
            SparSource(tmp_path, shards_root=tmp_path, tasks={"idm": task},
                       sources={"droid": {"oxe_droid": source}}).substreams()


def test_large_relative_weights(tmp_path):
    mix = SparSource(tmp_path, shards_root=tmp_path, tasks={"control": 1e308, "idm": 1e308},
                     sources={"robocoin": {"dualarm3cam_agibot": 10**500, "robocoin_piper": 10**500}})
    assert [s.probability for s in mix.substreams()] == [0.25] * 4


def test_global_task_targets_preserve_group_shares(tmp_path):
    mix = SparSource(tmp_path, shards_root=tmp_path, tasks={"rotation": 90, "grounding_2d3d": 10},
                     sources={"droid": {"oxe_droid": 1}, "robocoin": {"robocoin_piper": 3}})
    streams = mix.substreams()
    assert [s.probability for s in streams] == pytest.approx([0.15, 0.10, 0.75])
    assert [s.reader.view for s in streams] == ["control", "grounding_2d3d", "control"]
    assert [s.reader.rotation for s in streams] == [True, False, True]


def test_grounding_can_fill_eligible_group_exactly(tmp_path):
    mix = SparSource(tmp_path, shards_root=tmp_path, tasks={"grounding_2d3d": 20.1, "control": 79.9},
                     sources={"droid": {"oxe_droid": 20.1}, "robocoin": {"robocoin_piper": 79.9}})
    assert {s.id: s.probability for s in mix.substreams()} == pytest.approx({
        "droid/oxe_droid/grounding_2d3d": 0.201, "robocoin/robocoin_piper/control": 0.799,
    })


@pytest.mark.parametrize("droid", [0, 1])
def test_reject_unreachable_task_target(tmp_path, droid):
    sources = {"robocoin": {"robocoin_piper": 99}}
    if droid:
        sources["droid"] = {"oxe_droid": droid}
    mix = SparSource(tmp_path, shards_root=tmp_path, tasks={"grounding_2d3d": 2, "control": 98}, sources=sources)
    with pytest.raises(ValueError, match="grounding_2d3d.*2.00%.*eligible"):
        mix.substreams()


def test_spar_registration_keeps_launcher_dependency_free():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-S", "-c", "import wmllm.trainer.sft"],
                   cwd=Path(__file__).resolve().parents[1], check=True)


def test_mixed_hf_stream_resume(indexed):
    from itertools import islice

    pytest.importorskip("datasets")
    from wmllm.dataset import DatasetSpec
    from wmllm.dataset.materialize import materialize

    spec = DatasetSpec(name="spar", path=str(indexed.path), read_workers=2, options={
        "shards_root": str(indexed.root), "tasks": {"control": 1},
        "sources": {"robocoin": {"dualarm3cam_agibot": 1, "robocoin_piper": 1}},
    })
    original = materialize(spec, streaming=True)
    assert original.num_shards == 1
    rows = iter(original)
    list(islice(rows, 5))
    cursor = original.state_dict()
    expected = list(rows)
    resumed = materialize(spec, streaming=True)
    resumed.load_state_dict(cursor)
    assert len(expected) == 11 and list(resumed) == expected
