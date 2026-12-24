"""SPAR V3 supervision checks without model weights or training."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest
import yaml

from tools.data.build_spar_v3 import annotate, process
from tools.data.check_spar_mix import sampling
from wmllm._yaml import UniqueKeyLoader
from wmllm.dataset import create_dataset_source
from wmllm.dataset.spar import SparSource, sample, windows
from wmllm.protocols.robot_profile import conversion_signature

ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/training/sft/spar/v3_qwen3_8_27b_fsdp2_bf16_spar_honey_vqa.yaml"
NAME = "chunk_0000_droid__oxe_droid"
SOURCE = "droid"
TAG = "oxe_droid"


def test_v3_recipe_isolated_from_v2(monkeypatch, tmp_path):
    from wmllm.trainer import sft

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    v2 = RECIPE.with_name(RECIPE.name.replace("v3_", "v2_"))
    expected = yaml.load(v2.read_bytes(), Loader=UniqueKeyLoader)
    expected["output_dir"] = "${RUNTIME_DIR}/outputs/" + RECIPE.stem
    expected["swanlab_exp_name"] = expected["run_name"] = RECIPE.stem
    expected["datasets"]["train"][0]["options"]["v3_root"] = "${DATA_DIR}/SPAR-SFT-RoboDesk/v3"
    actual = yaml.load(RECIPE.read_bytes(), Loader=UniqueKeyLoader)
    assert actual == expected
    assert actual["enable_thinking"] is False and actual["add_non_thinking_prefix"] is True
    (robot, honey), weights = sampling(actual)
    assert weights == pytest.approx([0.9, 0.1])
    assert honey.reader == "honey_vqa"
    streams = create_dataset_source(robot, validate=False).substreams()
    assert len(streams) == 53
    for stream in streams:
        assert stream.reader.v3_root == tmp_path / "SPAR-SFT-RoboDesk/v3"
        assert stream.reader._v3 == (stream.id.split("/")[-1] in {"control", "rotation", "future_action"})
    env = {"TRAIN_CONFIG": str(RECIPE), "NPROC_PER_NODE": "8"}
    sft.read_recipe(env, ROOT)
    assert len(json.loads(env["WM_TRAIN_BENCHMARKS"])["after_train"]["tasks"]) == 8


def pair(kind="control"):
    key = {"shard": NAME, "row": 0, "doc": int(kind == "rotation"), "source": SOURCE, "embodiment": TAG,
               "task_type": "rot_multiturn" if kind == "rotation" else "subtask_multiturn"}
    task = "Unlock the door."
    raw = dict(key, messages=[{"role": "system", "content": "## TASK\n" + task}], images=[])
    doc = dict(key, task=task, kind=kind, width_cm=8.0, turns=[],
               cameras="- ext1: left\n- ext2: right\n- wrist: gripper")
    for i, opening in enumerate([1, 0.95, 0.5, 0.5, 0.5, 0.95]):
        stage = {0: "Subtask: Turn the key.. ", 2: "Subtask: Release the key.. ",
                 5: "Subtask: Withdraw.. "}.get(i, "")
        text = f"<think>\nPrivate scene. {stage}Action plan: never copy me.\n</think>\n"
        raw["messages"].extend([{"role": "user", "content": "observation"},
                                {"role": "assistant", "content": text, "supervised_from": 8}])
        frames = []
        for j in range(3):
            index = 3 * i + j
            raw["images"].append({"offset": index, "length": 1})
            frames.append([index, 1, hashlib.sha256(bytes([index])).hexdigest()])
        state = {"arm": {"position_cm": [0, 0, [0, 0.4, 0.9, 0.9, 0, 0][i]],
                         "rpy_deg": [0, 0, 180 if not i else -180], "measured_opening": opening}}
        doc["turns"].append({"index": i, "state": state, "supervise": True, "frames": frames,
                                 "names": ["ext1", "ext2", "wrist"], "step": {"arm": ["gripper open"]}})
    return doc, raw


def test_control_no_future_or_hidden_context():
    doc = next(annotate(*pair(), Counter()))
    a, b = windows(doc, "control", 4, 3)
    messages, refs = sample(doc, "control", a, v3=True)
    assert len(refs) == 12
    assert "array of length 1" in messages[0]["content"]
    assert all(value not in str(messages) for value in ("Private scene", "Action plan", "<think>", "Withdraw"))
    assert all(value not in str(messages) for value in ("subgoal", "stage changed", "stage continuing"))
    assert all("Turn the key" not in m["content"] and "Release the key" not in m["content"]
               for m in messages if m["role"] != "assistant")
    answers = [json.loads(m["content"]) for m in messages[2::2]]
    assert all(list(answer) == ["progress", "expected_change", "steps"] for answer in answers)
    assert [x["progress"] for x in answers] == ["Turn the key"] * 2 + ["Release the key"] * 2
    assert [x["expected_change"] for x in answers] == [
        "arm closing", "arm +z closing", "arm steady", "arm -z"
    ]
    following, _ = sample(doc, "control", b, v3=True)
    assert json.loads(following[2]["content"])["progress"] == "Release the key"
    assert json.loads(following[-1]["content"])["expected_change"] is None
    legacy, old_refs = sample(doc, "control", a)
    assert old_refs == refs and "subgoal" not in str(legacy)
    assert [m for m in messages if m["role"] == "user"] == [m for m in legacy if m["role"] == "user"]


def test_progress_is_current_source_text_even_without_history():
    doc = next(annotate(*pair(), Counter()))
    turns = doc["turns"]
    turns[1]["subgoal"] = "TURN the key!"
    turns[1]["state"]["arm"]["measured_opening"] = 0.91
    messages, _ = sample(doc, "control", turns[:3], v3=True)
    before, now, after = (json.loads(m["content"]) for m in messages[2::2])
    assert before["expected_change"] == "arm closing"
    assert now["progress"] == "TURN the key!"
    assert after["progress"] == "Release the key"
    reset, _ = sample(doc, "control", turns[2:3], v3=True)
    assert json.loads(reset[2]["content"]) == after
    with pytest.raises(ValueError, match="Non-adjacent"):
        sample(doc, "control", [turns[0], turns[2]], v3=True)
    turns[2]["subgoal"] = doc["task"]
    with pytest.raises(ValueError, match="Invalid SPAR subgoal"):
        sample(doc, "control", turns[2:3], v3=True)


def test_future_action_predicts_only_first_transition_and_current_stage():
    doc = next(annotate(*pair(), Counter()))
    chunk = list(windows(doc, "future_action", 4, 3))[1]
    messages, refs = sample(doc, "future_action", chunk, v3=True)
    assert refs == doc["turns"][1]["frames"]
    assert "array of length 3" in messages[0]["content"]
    assert "Release the key" not in str(messages)
    assert json.loads(messages[2]["content"]) == {
        "progress": "Turn the key", "expected_change": "arm +z closing",
        "steps": [turn["step"] for turn in chunk],
    }
    chunk[2]["state"]["arm"]["position_cm"][1] = 9
    chunk[2]["subgoal"] = "secret"
    assert sample(doc, "future_action", chunk, v3=True) == (messages, refs)
    chunk[1]["state"]["arm"]["rpy_deg"][1] = 10
    modified, _ = sample(doc, "future_action", chunk, v3=True)
    assert modified[:2] == messages[:2]
    assert json.loads(modified[2]["content"])["expected_change"] == "arm +z rotating closing"


def test_action_json_is_local_to_v3_and_honey_preserves_the_requested_format(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    (_, honey), _ = sampling(yaml.load(RECIPE.read_bytes(), Loader=UniqueKeyLoader))
    folder = Path(honey.path) / "train"
    folder.mkdir(parents=True)
    prompts = [
        [{"role": "system", "content": "Use full sentences."},
         {"role": "user", "content": "<image>What is the robot doing?"},
         {"role": "assistant", "content": "The robot is turning the key."}],
        [{"role": "user", "content": "<image>Is the door open? A. Yes B. No. Reply with the letter."},
         {"role": "assistant", "content": "B"}],
        [{"role": "user", "content": "<image>Open door 1. Respond in JSON with thoughts and action."},
         {"role": "assistant", "content": '<think>\n\n</think>\n\n{"thoughts": "", "action": "open door 1"}'}],
    ]
    rows = [{"images": [{"bytes": b"scene"}], "data": [{"messages": m} for m in prompts]}]
    pq.write_table(pa.Table.from_pylist(rows), folder / "train.parquet")
    doc = next(annotate(*pair(), Counter()))
    control = next(windows(doc, "control", 4, 3))
    v2 = sample(doc, "control", control)
    v3 = sample(doc, "control", control, v3=True)
    assert "one JSON object" in v3[0][0]["content"]
    assert "without a prefix" in v3[0][0]["content"]
    assert all(list(json.loads(m["content"])) == ["progress", "steps"] for m in v2[0][2::2])
    assert "expected_change" not in str(v2)
    actual = list(create_dataset_source(honey).iter_records())
    assert len(actual) == len(prompts)
    assert all(row["images"] == [{"bytes": b"scene", "path": None}] for row in actual)
    for messages in prompts:
        assert any(row["messages"] == messages for row in actual)
    assert sample(doc, "control", control) == v2
    assert sample(doc, "control", control, v3=True) == v3


def test_vqa_eval_prompts_remain_open_or_multiple_choice_after_v3():
    from wmllm.eval.benchmarks.adapters import erqa, vqa_common

    doc = next(annotate(*pair(), Counter()))
    sample(doc, "future_action", doc["turns"][:3], v3=True)
    question = "Which arm holds the key?"
    row = {"question": question, "images": [], "visual_indices": []}
    assert erqa.prompt(row, "official") == [{"type": "text", "text": question}]
    assert vqa_common.prompt(dict(row, question_type="open")) == [
        {"type": "text", "text": question + "\nGive a short answer."}
    ]
    assert vqa_common.prompt(dict(row, question_type="multiple-choice", options=["Left", "Right"])) == [
        {"type": "text", "text": question + "\n(A) Left\n(B) Right\nReturn only the option letter."}
    ]


def test_mask_and_segment_boundaries():
    doc, raw = pair()
    doc["turns"][1]["supervise"] = False
    raw["messages"][4]["supervised_from"] = None
    doc = next(annotate(doc, raw, Counter()))
    chunk = next(windows(doc, "control", 4, 3))
    messages, _ = sample(doc, "control", chunk, v3=True)
    assert messages[4]["loss"] is False
    assert next(windows(doc, "future_action", 4, 3))[0]["index"] == 2
    doc["turns"] = doc["turns"][:2]
    # A masked successor is still a measurement. A real segment end has no measurement.
    chunk = next(windows(doc, "control", 4, 3))
    assert len(chunk) == 1
    assert json.loads(sample(doc, "control", chunk, v3=True)[0][-1]["content"])["expected_change"] == "arm closing"
    doc["turns"].pop()
    assert json.loads(sample(doc, "control", chunk, v3=True)[0][-1]["content"])["expected_change"] is None


@pytest.mark.parametrize("label", ["UNLOCK   THE door!", "unlock_the_door", " ", "x" * 201, "<image>", "a\nb",
                                   "<think>", "<|im_end|>", "Subtask: again"])
def test_exclude_equal_or_unsafe_stages(label):
    doc, raw = pair()
    first = raw["messages"][2]
    first["content"] = first["content"].replace("Turn the key", label)
    assert not list(annotate(doc, raw, Counter()))


def test_stage_never_backfills_or_crosses_gaps():
    doc, raw = pair()
    first = raw["messages"][2]
    original = first["content"]
    first["content"] = original.replace("Subtask:", "Unlabeled:")
    assert not list(annotate(doc, raw, Counter()))
    first["content"] = original
    first["supervised_from"] = original.index("Action plan")
    assert not list(annotate(doc, raw, Counter()))
    first["supervised_from"] = 8
    doc["turns"] = doc["turns"][1:]
    result = next(annotate(doc, raw, Counter()))
    assert result["turns"][0]["index"] == 2
    assert result["turns"][0]["subgoal"] == "Release the key"
    doc["turns"][1]["index"] += 1
    with pytest.raises(ValueError, match="Non-adjacent"):
        list(annotate(doc, raw, Counter()))


def test_masked_stage_cannot_propagate_but_preserves_the_measurement():
    doc, raw = pair()
    doc["turns"][2]["supervise"] = False
    raw["messages"][6]["supervised_from"] = None
    before, after = annotate(doc, raw, Counter())
    assert after["turns"][0]["index"] == 5
    assert after["turns"][0]["subgoal"] == "Withdraw"
    chunk = next(windows(before, "control", 4, 3))
    messages, refs = sample(before, "control", chunk, v3=True)
    assert len(refs) == 6 and "Release the key" not in str(messages)
    assert json.loads(messages[-1]["content"])["expected_change"] == "arm +z closing"


@pytest.mark.parametrize("field", ["shard", "row", "doc", "source", "task_type", "embodiment", "mask", "frame"])
def test_identity_mismatch_is_not_silently_repaired(field):
    doc, raw = pair()
    if field == "mask":
        doc["turns"][3]["supervise"] = False
    elif field == "frame":
        raw["images"][4]["offset"] += 1
    else:
        raw[field] = "different"
    with pytest.raises(ValueError, match="Mismatched"):
        list(annotate(doc, raw, Counter()))


@pytest.fixture
def shard(tmp_path):
    doc, raw = pair()
    rot, extra = pair("rotation")
    common = {"shard": NAME, "total_rows": 1, "stats": {"rows": 1}, "input": {"rows": 1},
              "source_documents": {"subtask_multiturn": 1, "rot_multiturn": 1}}
    for root, records in (("shards", {"control": [doc], "rotation": [rot]}),
                          ("dialogues", {"dialogues": [raw, extra]})):
        folder = tmp_path / root / NAME
        folder.mkdir(parents=True)
        hashes = {}
        for kind, lines in records.items():
            path = folder / f"{kind}.jsonl"
            path.write_text("".join(json.dumps(line) + "\n" for line in lines))
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        info = dict(common, format="spar-dialogues-v1", sha256=hashes)
        if root == "shards":
            info.update(format="spar-fast-v1", source=SOURCE, embodiment=TAG,
                        segments={"control": 1, "rotation": 1}, conversion=conversion_signature(SOURCE, TAG, NAME))
        (folder / "summary.json").write_text(json.dumps(info))
    raw_bin = tmp_path / "raw/shards" / NAME
    raw_bin.mkdir(parents=True)
    (raw_bin / "part-0000_frames.bin").write_bytes(bytes(range(18)))
    index = tmp_path / "raw/all_full"
    index.mkdir()
    entry = {"chunk_id": NAME, "source": SOURCE, "embodiment_tag": TAG, "rows": 1, "bin_bytes": 18}
    (index / "row_sources.json").write_text(json.dumps({"total_chunks": 1, "shards": [entry]}))
    return tmp_path / "shards" / NAME / "summary.json"


def test_offline_compile_and_stream(shard, tmp_path):
    plan = process(shard, stats_only=True)
    root = tmp_path / "v3"
    assert not root.exists()
    assert plan["views_at_4_turns_horizon_3"] == {
        "control/control": 2, "rotation/control": 2, "control/future_action": 4, "rotation/future_action": 4
    }
    source = SparSource(tmp_path / "shards", shards_root=tmp_path / "raw/shards", v3_root=root,
                        tasks={"control": 2, "rotation": 1, "future_action": 1}, sources={SOURCE: {TAG: 1}})
    with pytest.raises(FileNotFoundError):
        source.validate()
    original = shard.read_bytes()
    result = process(shard)
    assert shard.read_bytes() == original
    assert result["segments"] == plan["segments"] == {"control": 1, "rotation": 1}
    assert process(shard)["reused"]
    assert source.window_count() == 8
    for child in source.substreams():
        records = list(child.reader.iter_records())
        assert len(records) == child.reader.window_count()
        for row in records:
            for message in row["messages"][2::2]:
                text = message["content"]
                assert text.startswith("{") and text.endswith("}")
                answer = json.loads(text)
                assert list(answer) == ["progress", "expected_change", "steps"]
                assert answer["progress"] in ("Turn the key", "Release the key", "Withdraw")
        assert all("<think>" not in str(row["messages"]) for row in records)
    path = root / NAME / "rotation.jsonl"
    path.write_bytes(b"partial")
    assert process(shard) == result
    path.with_name("summary.json").write_text('{"invalid":')
    assert process(shard) == result
    raw = tmp_path / "dialogues" / NAME / "summary.json"
    raw.write_bytes(raw.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Stale.*dialogues"):
        source.validate()
    process(shard)
    source.validate()
    shard.write_bytes(original + b"\n")
    with pytest.raises(ValueError, match="Stale.*shards"):
        source.validate()


def test_incomplete_inputs_do_not_publish_or_fall_back(shard, tmp_path):
    root = tmp_path / "v3"
    with pytest.raises(ValueError, match=str(root)):
        SparSource(tmp_path / "shards", shards_root=tmp_path / "raw/shards", v3_root=root).validate()
    report = json.loads(shard.read_bytes())
    report["source_documents"]["rot_multiturn"] += 1
    shard.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="Mismatched SPAR inputs"):
        process(shard)
    assert not root.exists()


def test_digests_and_unsafe_paths(shard, tmp_path):
    (tmp_path / "v3").symlink_to(tmp_path / "shards")
    with pytest.raises(ValueError, match="symlink"):
        process(shard)
    source = shard.with_name("rotation.jsonl")
    source.write_bytes(source.read_bytes().replace(b"gripper open", b"gripper close"))
    with pytest.raises(ValueError, match="digest"):
        process(shard, stats_only=True)
