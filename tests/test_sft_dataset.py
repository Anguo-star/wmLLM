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


def test_allow_null_progress_filter_for_in_memory_records(records):
    assert_labeled_subset(
        FineARTFastDataset(records, allow_null_progress=False), FineARTFastDataset(records)
    )


@pytest.mark.parametrize("indexed", [False, True])
def test_allow_null_progress_filter_for_prepared_files(tmp_path, records, indexed):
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
        load(path, allow_null_progress=False, **options), load(path, **options)
    )


def test_older_prompt_keeps_its_original_distance_units():
    prompt = render_fast_system(archived_prompt(V2_SAMPLE), allow_null_progress=False)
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
    from wmllm.dataset import DatasetSpec
    from wmllm.dataset import fineart_fast as fineart_mod
    from wmllm.trainer.backends.swift import dataset_bridge

    shards = []
    for number in range(3):
        directory = tmp_path / str(number)
        directory.mkdir()
        path = directory / "candidates.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        path.with_name("system_prompt.txt").write_text(records[0]["messages"][0]["content"])
        shards.append((str(path), 0, 0))
    (tmp_path / "groups.json").write_text("{}")
    monkeypatch.setattr(fineart_mod, "read_fineart_shards", lambda *args, **kwargs: shards)
    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")

    spec = DatasetSpec(
        name="fineart_fast",
        path=str(tmp_path),
        split="train",
        samples=2,
        options={"position_unit": "cm", "allow_null_progress": True},
        swift_id="fineart_fast_train",
    )
    dataset_bridge.register_swift_dataset_specs([spec])
    meta = SimpleNamespace(dataset_name="fineart_fast_train")
    assert len(dataset_bridge.WmSwiftDatasetLoader(num_proc=1).load(None, meta)) == 2


def test_swift_bridge_blends_fineart_honey_and_multiple_chat_files(tmp_path, monkeypatch, records):
    datasets = pytest.importorskip("datasets")
    arrow = pytest.importorskip("pyarrow")
    parquet = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("swift")
    from swift.dataset import load_dataset
    from wmllm.dataset import parse_datasets_config
    from wmllm.trainer.backends.swift import dataset_bridge

    monkeypatch.setattr(datasets.config, "HF_DATASETS_CACHE", tmp_path / "cache")

    fineart = tmp_path / "fineart.jsonl"
    fineart.write_text("".join(json.dumps({**row, "messages": row["messages"][1:]}) + "\n" for row in records))
    fineart.with_name("system_prompt.txt").write_text(records[0]["messages"][0]["content"])

    honey = tmp_path / "honey/train-00000.parquet"
    honey.parent.mkdir()
    parquet.write_table(
        arrow.Table.from_pylist(
            [
                {
                    "images": [{"bytes": b"image", "path": "image.jpg"}],
                    "data": [
                        {
                            "messages": [
                                {"from": "human", "value": "<image>What color is it?"},
                                {"from": "gpt", "value": "Blue."},
                            ]
                        }
                    ],
                }
            ]
        ),
        honey,
    )
    extra_a = tmp_path / "extra_a.jsonl"
    extra_a.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Say hello."},
                    {"role": "assistant", "content": "Hello."},
                ]
            }
        )
        + "\n"
    )
    extra_b = tmp_path / "extra_b.jsonl"
    extra_b.write_text(
        json.dumps(
            {
                "messages": [
                    {"role": "user", "content": "Say bye."},
                    {"role": "assistant", "content": "Bye."},
                ]
            }
        )
        + "\n"
    )

    train_specs, _, weights = parse_datasets_config(
        {
            "train": [
                {
                    "name": "fineart_fast",
                    "path": str(fineart),
                    "samples": 1,
                    "weight": 0.5,
                    "options": {"position_unit": "cm"},
                },
                {"name": "honey_vqa", "path": str(honey.parent), "samples": 1, "weight": 0.3},
                {"name": "chat_files", "path": str(extra_a), "weight": 0.1},
                {"name": "chat_files", "path": str(extra_b), "weight": 0.1},
            ]
        },
        {},
    )
    assert [s.swift_id for s in train_specs] == [
        "fineart_fast",
        "honey_vqa",
        "chat_files_train_0",
        "chat_files_train_1",
    ]
    assert weights == [0.5, 0.3, 0.1, 0.1]
    ids = dataset_bridge.register_swift_dataset_specs(train_specs)
    dataset, _ = load_dataset(ids, shuffle=False, num_proc=1, load_from_cache_file=False)
    assert len(dataset) == 4
    assert dataset[0]["images"][0] == {"path": records[0]["images"][0], "bytes": None}
    assert dataset[1]["images"] == [{"bytes": b"image", "path": None}]
    assert dataset[1]["messages"][-1] == {"role": "assistant", "content": "Blue."}
    assert not dataset[2].get("images")
    assert dataset[3]["messages"][-1] == {"role": "assistant", "content": "Bye."}


def test_fineart_relocated_directory_resolves_without_path_map(tmp_path, records):
    from wmllm.dataset import FineARTFastSource

    groups_dir = tmp_path / "relocated_anywhere"
    fast_dir = groups_dir / "runs/group-0/fast/chunk-000/file-001"
    img_dir = groups_dir / "runs/group-0/events/images/ep0001"
    fast_dir.mkdir(parents=True)
    img_dir.mkdir(parents=True)
    val_dir = groups_dir / "runs/group-1/fast"
    val_dir.mkdir(parents=True)

    cams = ("cam_high", "cam_low", "cam_left_wrist", "cam_right_wrist")
    old_prefix = "/unmounted/old_cloud_disk/wm_share/data/processed/fineart_old"
    old_imgs = []
    for cam in cams:
        (img_dir / f"{cam}.jpg").write_bytes(b"jpg")
        old_imgs.append(f"{old_prefix}/runs/group-0/events/images/ep0001/{cam}.jpg")

    row = {
        "messages": records[1]["messages"][1:],
        "images": old_imgs,
    }
    shard = fast_dir / "candidates.jsonl"
    shard.write_text(json.dumps(row) + "\n", encoding="utf-8")
    (fast_dir / "system_prompt.txt").write_text(records[1]["messages"][0]["content"], encoding="utf-8")

    (groups_dir / "runs/group-0/fast/index.json").write_text(
        json.dumps(
            {
                "unfinished": [],
                "files": {
                    "f0": {
                        "jsonl": f"{old_prefix}/runs/group-0/fast/chunk-000/file-001/candidates.jsonl",
                        "status": "data_path_verified",
                        "rows": 1,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    (val_dir / "index.json").write_text(json.dumps({"unfinished": [], "files": {}}), encoding="utf-8")
    (groups_dir / "groups.json").write_text(
        json.dumps({"groups": [{"group": 0, "files": 1}, {"group": 1, "files": 0}]}),
        encoding="utf-8",
    )

    source = FineARTFastSource(groups_dir, split="train", position_unit="cm")
    source.validate()
    loaded = list(source.iter_records())
    assert len(loaded) == 1
    assert loaded[0]["images"] == [str(img_dir / f"{cam}.jpg") for cam in cams]


@pytest.mark.parametrize("name,suffix", [("fineart_fast", ".jsonl"), ("chat_files", ".jsonl"), ("honey_vqa", ".parquet")])
def test_local_dataset_split_layouts(tmp_path, name, suffix):
    from wmllm.dataset.registry import get_dataset_class

    def paths(root, split="train"):
        return {Path(s[0]) for s in get_dataset_class(name)(root, split=split)._discover_shards()}

    def make(relative):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
        return path

    train = make("named/train/part" + suffix)
    test = make("named/test/part" + suffix)
    assert paths(tmp_path / "named") == {train}
    assert paths(tmp_path / "named", "test") == {test}
    assert paths(test.parent) == {test}
    assert paths(test) == {test}
    with pytest.raises(ValueError, match="Available"):
        paths(tmp_path / "named", "validation")
    flat = make("unsplit/part" + suffix)
    assert paths(flat.parent, "test") == {flat}
    make("shards/data/train-00000" + suffix)
    named_test = make("shards/data/test-00000" + suffix)
    assert paths(tmp_path / "shards", "test") == {named_test}
