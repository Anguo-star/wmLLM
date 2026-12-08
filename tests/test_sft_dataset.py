import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from wmllm.dataset import FineARTFastDataset
from wmllm.dataset.fineart_fast import render_fast_system

FAST_EXAMPLES = Path(__file__).resolve().parents[1] / "examples/fineart/fast"
V2_SAMPLE = FAST_EXAMPLES / "ee_gripper_candidate_v2.jsonl"
V3_SAMPLE = FAST_EXAMPLES / "ee_delta_training_row_v3.jsonl"


def archived_prompt(path):
    with path.open(encoding="utf-8") as source:
        return json.loads(next(source))["messages"][0]["content"]


@pytest.fixture
def records():
    system = archived_prompt(V3_SAMPLE)
    arm = {
        "position_mm": [0, 0, 0],
        "quaternion_xyzw": [0, 0, 0, 1],
        "carriage_mm": 0,
    }
    payload = {"task": "Put the can on the shelf", "state": {"left": arm, "right": arm}}
    cameras = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
    user = "\n".join([*(f"{camera}: <image>" for camera in cameras), json.dumps(payload)])
    return [
        {
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": json.dumps({"progress": progress, "steps": []})},
            ],
            "images": [f"{camera}.jpg" for camera in cameras],
        }
        for progress in (None, "Grasp the can", " \t", "Move the can to the shelf")
    ]


def assert_labeled_subset(dataset, full):
    assert len(full) == 4
    assert json.loads(full[0]["messages"][-1]["content"])["progress"] is None
    assert len(dataset) == 2
    for selected, original in zip(dataset, (full[1], full[3])):
        assert selected["messages"][1:] == original["messages"][1:]
        assert selected["images"] == original["images"]
    assert dataset.inference_input(0)["messages"] == dataset[0]["messages"][:-1]

    prompt = dataset[0]["messages"][0]["content"]
    assert "ROBOT\nA dual-arm robot" in prompt and "COORDINATE FRAME\n" in prompt
    assert "IMAGES\n" in prompt and "GRIPPER\n" in prompt
    assert "ACTIONS\n" in prompt and "RESPONSE FORMAT\n" in prompt
    assert "Protocol:" not in prompt and "Robot profile:" not in prompt
    assert "reference_frame" not in prompt and "Action encoding:" not in prompt
    assert "translation in mm" in prompt and "increments of 0.1 mm" in prompt
    assert "control.step_ticks" in prompt
    assert 'Set "progress" to a short description of the current subtask.' in prompt
    assert "Use null" not in prompt
    assert "Use null" in full[1]["messages"][0]["content"]


def test_require_progress_for_in_memory_records(records):
    assert_labeled_subset(
        FineARTFastDataset(records, require_progress=True), FineARTFastDataset(records)
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_require_progress_for_prepared_files(tmp_path, records, indexed):
    pytest.importorskip("datasets")
    shard = tmp_path / "candidates.jsonl"
    if indexed:
        prompt = records[0]["messages"][0]["content"]
        shard.with_name("system_prompt.txt").write_text(prompt, encoding="utf-8")
        records = [{**row, "messages": row["messages"][1:]} for row in records]
        index = tmp_path / "index.json"
        entry = {"jsonl": shard.name, "status": "data_path_verified", "rows": len(records)}
        index.write_text(json.dumps({"files": {"file.parquet": entry}}), encoding="utf-8")
        load, path = FineARTFastDataset.from_indexes, index
    else:
        load, path = FineARTFastDataset.from_jsonl, shard

    shard.write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    options = {"cache_dir": tmp_path / "cache"}
    assert_labeled_subset(
        load(path, require_progress=True, **options), load(path, **options)
    )


def test_older_prompt_keeps_its_original_distance_units():
    prompt = render_fast_system(archived_prompt(V2_SAMPLE), require_progress=True)
    assert " cm" in prompt
    assert '"progress":"<current subtask>"' in prompt


@pytest.mark.parametrize("indexed", [False, True])
def test_reads_centimeters_with_consistent_prompt_state_and_labels(tmp_path, indexed):
    source = json.loads(V3_SAMPLE.read_text(encoding="utf-8"))
    if indexed:
        pytest.importorskip("datasets")
        shard = tmp_path / "candidates.jsonl"
        shard.write_text(json.dumps({**source, "messages": source["messages"][1:]}) + "\n")
        shard.with_name("system_prompt.txt").write_text(source["messages"][0]["content"])
        index = tmp_path / "index.json"
        entry = {"jsonl": shard.name, "status": "data_path_verified", "rows": 1}
        index.write_text(json.dumps({"files": {"file.parquet": entry}}))
        dataset = FineARTFastDataset.from_indexes(index, position_unit="cm")
    else:
        dataset = FineARTFastDataset([source], position_unit="cm")

    row = dataset[0]
    system, user, assistant = [message["content"] for message in row["messages"]]
    assert "Arm bases in cm" in system and "[0.0, 91.5, 0.0]" in system
    assert "translation in cm" in system and "move (increments of 0.01 cm, 2 digits" in system
    assert "grip (increments of 0.01 mm" in system
    original_state = json.loads(source["messages"][1]["content"].split("\n", 4)[-1])["state"]
    for arm, state in original_state.items():
        position = [float(Decimal(str(value)) / 10) for value in state["position_mm"]]
        assert f"{arm.title()} end-effector position {position} cm" in user
        assert f"gripper carriage {state['carriage_mm']} mm" in user

    original = json.loads(source["messages"][-1]["content"])
    converted = json.loads(assistant)
    assert original["progress"] == converted["progress"]
    for before, after in zip(original["steps"], converted["steps"], strict=True):
        for arm, commands in before.items():
            for command, result in zip(commands, after[arm], strict=True):
                if command.startswith("move "):
                    axis, amount = command.rsplit(" ", 1)
                    assert result == f"{axis} {Decimal(amount) / 10:+.2f}"
                else:
                    assert result == command
    assert row["images"] == source["images"]
    assert dataset.inference_input(0)["messages"] == row["messages"][:-1]
    assert FineARTFastDataset([source])[0]["messages"][-1] == source["messages"][-1]


def test_swift_sample_limit_applies_across_all_shards(tmp_path, monkeypatch, records):
    datasets = pytest.importorskip("datasets")
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift import dataset_fineart as swift_fineart

    shards = []
    for number in range(3):
        directory = tmp_path / str(number)
        directory.mkdir()
        path = directory / "candidates.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        path.with_name("system_prompt.txt").write_text(records[0]["messages"][0]["content"])
        shards.append((str(path), 0, 0))
    monkeypatch.setattr(swift_fineart, "read_shards", lambda *args: shards)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    for key, value in {
        "WM_DATA_ROOT": str(tmp_path), "FINEART_GROUPS_DIR": str(tmp_path),
        "FINEART_TRAIN_SAMPLES": "2", "FINEART_POSITION_UNIT": "cm",
        "FINEART_REQUIRE_PROGRESS": "false",
    }.items():
        monkeypatch.setenv(key, value)

    meta = SimpleNamespace(dataset_name="fineart_train")
    assert len(swift_fineart.FineARTLoader(num_proc=1).load(None, meta)) == 2


def test_swift_blends_fineart_honey_and_jsonl(tmp_path, monkeypatch, records):
    datasets = pytest.importorskip("datasets")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift import dataset_fineart as swift_fineart, dataset_honeydata as swift_honeydata  # noqa: F401
    from swift.dataset import load_dataset

    fineart = tmp_path / "fineart.jsonl"
    fineart.write_text("".join(json.dumps(row) + "\n" for row in records))
    fineart.with_name("system_prompt.txt").write_text(records[0]["messages"][0]["content"])
    monkeypatch.setattr(swift_fineart, "read_shards", lambda *args: [(str(fineart), 0, 0)])
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")
    for key, value in {
        "WM_DATA_ROOT": str(tmp_path), "FINEART_GROUPS_DIR": str(tmp_path),
        "FINEART_TRAIN_SAMPLES": "0", "FINEART_POSITION_UNIT": "cm",
        "FINEART_REQUIRE_PROGRESS": "false", "HONEY_DATA_ROOT": str(tmp_path / "honey"),
    }.items():
        monkeypatch.setenv(key, value)

    honey = tmp_path / "honey/train-00000.parquet"
    honey.parent.mkdir()
    parquet.write_table(arrow.Table.from_pylist([{
        "images": [{"bytes": b"image", "path": "image.jpg"}],
        "data": [{"messages": [
            {"from": "human", "value": "<image>What color is it?"},
            {"from": "gpt", "value": "Blue."},
        ]}],
    }]), honey)
    extra = tmp_path / "extra.jsonl"
    extra.write_text(json.dumps({"messages": [
        {"role": "user", "content": "Say hello."}, {"role": "assistant", "content": "Hello."},
    ]}) + "\n")
    monkeypatch.setenv("WM_SWIFT_PREPARED_FILES", json.dumps([str(extra)]))
    from wmllm.trainer.backends.swift import dataset_prepared as swift_prepared  # noqa: F401

    dataset, _ = load_dataset(["fineart_train#1", "honey_vqa#1", str(extra)],
                              shuffle=False, num_proc=1, load_from_cache_file=False)
    assert len(dataset) == 3
    assert dataset[0]["images"][0] == {"path": records[0]["images"][0], "bytes": None}
    assert dataset[1]["images"] == [{"bytes": b"image", "path": None}]
    assert dataset[1]["messages"][-1] == {"role": "assistant", "content": "Blue."}
    assert not dataset[2].get("images")
