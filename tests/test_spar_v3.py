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
from wmllm.api.action_response import parse_action_response
from wmllm.dataset import create_dataset_source
from wmllm.dataset.spar import (
    V3_TASK_TAGS,
    SparSource,
    render_spar_prompt,
    sample,
    windows,
)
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
    expected["datasets"]["train"][0]["options"]["horizon"] = None
    expected["datasets"]["train"][0]["options"]["max_passes"] = 2
    expected["datasets"]["train"][0]["options"]["tasks"].update(idm=24.1, transition_idm=5)
    for task in expected["evaluation"]["tasks"]:
        if task["task"] in {"robotwin", "libero"}:
            assert task["model_protocol"] == "spar_steps_v1"
            task["model_protocol"] = "spar_actions_v3"
    actual = yaml.load(RECIPE.read_bytes(), Loader=UniqueKeyLoader)
    assert actual == expected
    assert actual["enable_thinking"] is False and actual["add_non_thinking_prefix"] is True
    (robot, honey), weights = sampling(actual)
    assert weights == pytest.approx([0.9, 0.1])
    assert honey.reader == "honey_vqa"
    streams = create_dataset_source(robot, validate=False).substreams()
    assert len(streams) == 66
    weights_by_task = Counter()
    for stream in streams:
        weights_by_task[stream.id.split("/")[-1]] += stream.probability * 100
    assert dict(weights_by_task) == pytest.approx(robot.options["tasks"])
    for stream in streams:
        assert stream.reader.v3_root == tmp_path / "SPAR-SFT-RoboDesk/v3"
        assert stream.reader._uses_v3_index == (stream.id.split("/")[-1] in {"control", "rotation", "future_action"})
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


@pytest.mark.parametrize("view,tag", [
    ("control", "[ROBOT_CONTROL]"), ("rotation", "[ROBOT_CONTROL]"),
    ("future_action", "[FUTURE_ACTION]"),
    ("idm", "[INVERSE_DYNAMICS]"), ("transition_idm", "[INVERSE_DYNAMICS]"),
    ("grounding_2d3d", "[GROUNDING]"),
])
def test_online_task_tag_only_in_system(view, tag):
    doc, raw = pair("rotation" if view == "rotation" else "control")
    action = view in ("control", "rotation", "future_action")
    if action:
        doc = next(annotate(doc, raw, Counter()))
    turns = doc["turns"]
    if view == "idm":
        names = [f"{p}:{n}" for p in ("before", "after") for n in turns[0]["names"]]
        doc["turns"] = [dict(turns[0], names=names, frames=turns[0]["frames"] + turns[1]["frames"])]
    if view == "grounding_2d3d":
        doc["turns"] = [dict(turns[0], names=["ext1"], frames=turns[0]["frames"][:1],
                             current_point_2d=[10, 20], target_point_2d=[30, 40])]
    stream_view = "control" if view == "rotation" else view
    chunk = next(windows(doc, stream_view, 4, None if stream_view == "control" else 3))
    messages, refs = sample(doc, stream_view, chunk, v3=True)
    legacy, old_refs = sample(doc, stream_view, chunk)
    public = {k: doc[k] for k in ("source", "embodiment", "width_cm", "cameras")}
    system = render_spar_prompt(public, view, horizon=3 if view == "future_action" else None,
                                camera="ext1" if view == "grounding_2d3d" else None, v3=True)
    assert messages[0] == {"role": "system", "content": system}
    assert system.startswith(tag + "\n## ROBOT\n")
    assert str(messages).count(tag) == 1 and tag not in str(legacy)
    assert refs == old_refs
    if view == "future_action":
        assert messages[1]["content"].split("\nPredict ")[0] == legacy[1]["content"].split("\nPredict ")[0]
        assert "Predict " not in messages[1]["content"]
    else:
        assert messages[1::2] == legacy[1::2]
    if not action:
        assert system == tag + "\n" + legacy[0]["content"]
        assert messages[2::2] == legacy[2::2]


def test_control_and_continuation_partition_the_observations():
    doc = next(annotate(*pair(), Counter()))
    turns = doc["turns"]
    chunk, = windows(doc, "control", 4, None)
    assert [t["index"] for t in chunk] == [0, 2, 5]
    messages, refs = sample(doc, "control", chunk, v3=True)
    assert refs == [ref for i in (0, 2, 5) for ref in turns[i]["frames"]]
    assert [m["role"] for m in messages] == ["system"] + ["user", "assistant"] * 3
    assert all(m.get("loss", True) for m in messages[2::2])
    assert "Private scene" not in str(messages) and "never copy me" not in str(messages)
    for i, (start, end) in enumerate(((0, 2), (2, 5), (5, 6))):
        assert json.loads(messages[2*i+2]["content"]) == {
            "subtask": turns[start]["subgoal"], "actions": [t["step"] for t in turns[start:end]]}
        assert turns[start]["subgoal"] not in messages[2*i+1]["content"]
    suffixes = list(windows(doc, "future_action", 4, None))
    assert [[t["index"] for t in row] for row in suffixes] == [[1], [3], [4]]
    for row, end in zip(suffixes, (2, 5, 5), strict=True):
        forecast, imgs = sample(doc, "future_action", row, v3=True)
        assert len(forecast) == 3 and imgs == row[0]["frames"]
        assert json.loads(forecast[2]["content"])["actions"] == [
            t["step"] for t in turns[row[0]["index"]:end]]
    assert [[t["index"] for t in w] for w in windows(doc, "control", 2, None)] == [[0, 2], [5]]
    with pytest.raises(ValueError, match="Non-adjacent"):
        sample(doc, "control", [turns[0], turns[5]], v3=True)


def test_one_stage_is_not_cut_on_gripper_or_history_limit():
    doc = next(annotate(*pair(), Counter()))
    for i, t in enumerate(doc["turns"]):
        t["subgoal"] = "Turn the KEY!" if i % 2 else "Turn the key"
    start, = windows(doc, "control", 1, None)
    messages, refs = sample(doc, "control", start, v3=True)
    assert len(refs) == 3 and len(messages) == 3
    assert len(parse_action_response(messages[2]["content"], arms=("arm",)).actions) == 6
    assert len(list(windows(doc, "future_action", 4, None))) == 5
    doc["turns"][1]["state"]["arm"]["position_cm"][2] += 1
    assert sample(doc, "control", start, v3=True) == (messages, refs)
    doc["turns"][2]["index"] += 1
    with pytest.raises(ValueError, match="Non-adjacent"):
        list(windows(doc, "control", 1, None))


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
    control = next(windows(doc, "control", 4, None))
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
    doc = next(annotate(*pair(), Counter()))
    doc["turns"][1]["supervise"] = False
    a, b = windows(doc, "control", 4, None)
    assert [t["index"] for t in a] == [0]
    assert [t["index"] for t in b] == [2, 5]
    assert len(json.loads(sample(doc, "control", a, v3=True)[0][2]["content"])["actions"]) == 1
    assert [w[0]["index"] for w in windows(doc, "future_action", 4, None)] == [3, 4]


@pytest.mark.parametrize("label", ["UNLOCK   THE door!", "unlock_the_door", " ", "Done", "x" * 201, "<image>", "a\nb",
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
    chunk = next(windows(before, "control", 4, None))
    messages, refs = sample(before, "control", chunk, v3=True)
    assert len(refs) == 3 and "Release the key" not in str(messages)
    assert len(json.loads(messages[-1]["content"])["actions"]) == 2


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


def test_auxiliary_stream_tags_original_shards_online(shard, tmp_path, monkeypatch):
    source = SparSource(tmp_path / "shards", shards_root=tmp_path / "raw/shards",
                        view="transition_idm", v3_root=tmp_path / "v3")
    generate, kwargs = source.generator_and_kwargs(limit=1)
    row = next(iter(generate(**kwargs)))
    assert row["messages"][0]["content"].startswith("[INVERSE_DYNAMICS]\n")
    assert not (tmp_path / "v3").exists()
    monkeypatch.setitem(V3_TASK_TAGS, "idm", "[CHANGED]")
    with pytest.raises(ValueError, match="prompt configuration changed"):
        list(generate(**kwargs))


def test_v3_excludes_proxy_targets_and_can_repeat_a_short_stream(shard, tmp_path):
    params = {"path": tmp_path / "shards", "shards_root": tmp_path / "raw/shards"}
    assert "next_state" not in V3_TASK_TAGS
    assert len(list(SparSource(**params, view="next_state").iter_records())) == 5
    params.update(v3_root=tmp_path / "v3")
    for kwargs in ({"view": "next_state"}, {"tasks": {"next_state": 1}, "sources": {SOURCE: {TAG: 1}}}):
        with pytest.raises(ValueError, match="Unsupported V3"):
            SparSource(**params, **kwargs)
    with pytest.raises(ValueError, match="max_passes"):
        SparSource(**params, max_passes=0)
    process(shard)
    reader = SparSource(**params, max_passes=2, source=SOURCE, embodiment=TAG)
    records = list(reader.iter_records())
    assert len(records) == 2 and records[0] == records[1]
    assert list(reader.iter_records()) == records


def test_offline_compile_and_stream(shard, tmp_path):
    plan = process(shard, stats_only=True)
    root = tmp_path / "v3"
    assert not root.exists()
    assert plan["decision_points"] == {"control": 6, "rotation": 6}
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
    assert result["decision_points"] == plan["decision_points"]
    assert result["segments"] == plan["segments"] == {"control": 1, "rotation": 1}
    assert process(shard)["reused"]
    assert source.window_count() == 5
    assert source.window_count(lower_bound=True) == 5
    for child in source.substreams():
        records = list(child.reader.iter_records())
        assert len(records) == (3 if child.reader.view == "future_action" else 1)
        assert sum(len(r["messages"][2::2]) for r in records) == 3
        assert all(m.get("loss", True) for r in records for m in r["messages"][2::2])
        for row in records:
            for message in row["messages"][2::2]:
                text = message["content"]
                assert text.startswith("{") and text.endswith("}")
                answer = json.loads(text)
                assert list(answer) == ["subtask", "actions"]
                parsed = parse_action_response(text, arms=("arm",), view=child.reader.view)
                assert len(parsed.to_action_batch().steps) == 1
                assert answer["subtask"] in ("Turn the key", "Release the key", "Withdraw")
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


def test_upgrade_legacy_counts_without_rewriting_index(shard, tmp_path):
    info = process(shard)
    folder = tmp_path / "v3" / NAME
    marker = folder / "summary.json"
    old = {k: v for k, v in info.items() if k not in ("decision_points", "dialogues_at_4_stages", "interior_starts")}
    marker.write_text(json.dumps(old))
    before = [p.stat().st_mtime_ns for p in sorted(folder.glob("*.jsonl"))]
    reader = SparSource(tmp_path / "shards", shards_root=tmp_path / "raw/shards",
                        v3_root=folder.parent, view="future_action")
    control = SparSource(tmp_path / "shards", shards_root=tmp_path / "raw/shards", v3_root=folder.parent)
    assert control.window_count() is None and control.window_count(lower_bound=True) == 1
    assert reader.window_count(lower_bound=True) is None
    assert process(shard) == dict(info, reused=True)
    assert reader.window_count() == 3 and json.loads(marker.read_text()) == info
    assert control.window_count() == 1
    control.max_turns = 2
    assert control.window_count() is None and control.window_count(lower_bound=True) == 1
    updated = marker.stat().st_mtime_ns
    assert process(shard)["reused"] and marker.stat().st_mtime_ns == updated
    assert [p.stat().st_mtime_ns for p in sorted(folder.glob("*.jsonl"))] == before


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
