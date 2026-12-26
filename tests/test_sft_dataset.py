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


def chat_messages(row):
    # Arrow structs fill omitted fields with null. Native JSON leaves them absent.
    return [{k: v for k, v in message.items() if v is not None} for message in row["messages"]]


@pytest.mark.parametrize("streaming", [True, False])
def test_chat_files_preserve_history_loss_mask(tmp_path, streaming):
    pytest.importorskip("datasets")
    from wmllm.dataset import DatasetSpec
    from wmllm.dataset.materialize import materialize

    messages = [
        {"role": "user", "content": "Previous state"},
        {"role": "assistant", "content": "Previous action", "loss": False},
        {"role": "user", "content": "Current state"},
        {"role": "assistant", "content": "Next action"},
    ]
    path = tmp_path / "history.jsonl"
    path.write_text(json.dumps({"messages": messages}) + "\n")
    dataset = materialize(DatasetSpec(name="chat_files", path=str(path)), streaming=streaming)
    assert chat_messages(next(iter(dataset))) == messages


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
    assert chat_messages(dataset[1])[-1] == {"role": "assistant", "content": "Blue."}
    assert not dataset[2].get("images")
    assert chat_messages(dataset[3])[-1] == {"role": "assistant", "content": "Bye."}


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


def test_global_shuffle_preserves_population_and_camera_alignment(tmp_path, monkeypatch, records):
    from wmllm.dataset.fineart_fast import (
        CAMERAS,
        FineARTFastSource,
        iter_fineart_fast_records,
    )

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    shards = []
    for shard in range(3):
        path = tmp_path / f"{shard}.jsonl"
        rows = []
        for index in range(24):
            row = dict(records[0], images=[f"{shard}-{index}/{name}.jpg" for name, _ in CAMERAS])
            rows.append(json.dumps(row))
        path.write_text("\n".join(rows))
        shards.append((str(path), 0, 0))

    def read(seed, dropout, limit=None):
        return list(iter_fineart_fast_records(shards, True, "cm", limit, True, dropout, seed))

    all_rows = read(42, 0.5)
    masks, ids = set(), []
    for row in all_rows:
        images = [Path(p) for p in row["images"]]
        ids.append(images[0].parent.name)
        mask = tuple(p.stem for p in images)
        masks.add(mask)
        assert mask[-2:] == tuple(key for key, _ in CAMERAS[2:])
        system, user, _ = row["messages"]
        assert user["content"].count("<image>") == len(images)
        for key, name in CAMERAS:
            assert (name in system["content"]) == (key in mask)
    assert len(masks) == 4
    assert sorted(ids) == sorted(f"{s}-{i}" for s in range(3) for i in range(24))
    assert read(42, 0.5, 12) == all_rows[:12]
    assert read(43, 0.5, 12) != all_rows[:12]
    assert all(len(row["images"]) == 4 for row in read(42, 0, 12))
    with pytest.raises(ValueError, match="only enabled for training"):
        FineARTFastSource(tmp_path, split="test", external_view_dropout=0.5)


def test_image_paths_defer_symlink_traversal_until_read(tmp_path):
    from wmllm.dataset.honey_vqa import _resolve_images

    base = tmp_path / "train"
    base.mkdir()
    folder = tmp_path / "images"
    (folder / "nested").mkdir(parents=True)
    (base / "link").symlink_to(folder / "nested", target_is_directory=True)
    image = folder / "camera.jpg"
    image.write_bytes(b"camera")
    relative = "link/../camera.jpg"
    paths = [relative, {"path": relative}, str(image), {"path": str(image)}]
    rows = _resolve_images(paths, base)
    assert [row["path"] for row in rows] == [str(base / relative)] * 2 + [str(image)] * 2
    assert all(Path(row["path"]).read_bytes() == b"camera" for row in rows)


def test_honey_global_shuffle_visits_each_dialogue(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq

    from wmllm.dataset.honey_vqa import iter_shuffled_honey_records

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    shards, expected = [], []
    for shard in range(3):
        rows = []
        for row in range(5):
            dialogues = []
            for dialogue in range(row + 1):
                label = f"{shard}-{row}-{dialogue}"
                expected.append(label)
                dialogues.append({"messages": [{"role": "assistant", "content": label}]})
            dialogues.append({"messages": []})
            rows.append({"images": [{"bytes": f"{shard}-{row}".encode()}], "data": dialogues})
        path = tmp_path / f"{shard}.parquet"
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
        shards.append((str(path), 0))
    def labels(seed, limit=None, workers=4):
        labels = []
        for row in iter_shuffled_honey_records(shards, limit, seed, workers):
            label = row["messages"][-1]["content"]
            assert row["images"][0]["bytes"].decode() == label.rsplit("-", 1)[0]
            labels.append(label)
        return labels
    ordered = labels(42)
    assert sorted(ordered) == sorted(expected)
    assert labels(42, workers=1) == ordered
    assert labels(42, 12) == ordered[:12]
    assert labels(43) != ordered

    from wmllm.dataset import DatasetSpec
    from wmllm.dataset.materialize import materialize

    spec = DatasetSpec("honey_vqa", str(tmp_path), options={"global_shuffle": True})
    stream = materialize(spec, streaming=True, limit=35)
    prefix = iter(stream)
    for _ in range(20):
        next(prefix)
    state = stream.state_dict()
    prefix.close()
    from unittest.mock import patch

    from wmllm.dataset.honey_vqa import shuffled_locations

    stream.load_state_dict(state)
    with patch("wmllm.dataset.honey_vqa.shuffled_locations", wraps=shuffled_locations) as locations:
        assert [chat_messages(row)[-1]["content"] for row in stream] == ordered[20:35]
        assert locations.call_args.kwargs["start"] > 20  # Invalid dialogues also advance the index.


def test_task_stratified_split_and_shuffle(tmp_path, monkeypatch, records):
    from collections import Counter

    from wmllm.dataset.fineart_fast import FineARTFastSource

    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    root = tmp_path / "fineart"
    (root / "train").mkdir(parents=True)
    for shard in range(2):
        # Each episode spans both shards. A singleton task must stay in train.
        with (root / "train" / f"{shard}.jsonl").open("w") as out:
            for episode, task in enumerate(["common"] * 5 + ["rare"] * 2 + ["singleton"]):
                for frame in range(4):
                    row = json.loads(json.dumps(records[0]))
                    cameras, payload = row["messages"][1]["content"].rsplit("\n", 1)
                    row["messages"][1]["content"] = cameras + "\n" + json.dumps({**json.loads(payload), "task": task})
                    row["images"] = [f"images/ep{episode}/{shard}-{frame}-{cam}" for cam in row["images"]]
                    out.write(json.dumps(row) + "\n")

    def draw(split, seed, limit=None, **options):
        source = FineARTFastSource(root, split=split, seed=seed, task_stratified=True, **options)
        return [(row["messages"][1]["content"].split("TASK\n")[1].split("\n")[0], Path(row["images"][0]))
                for row in source.iter_records(limit)]

    train, val = draw("train", 42), draw("validation", 42)
    assert len(set(train + val)) == len(train) + len(val) == 64
    assert {p.parent for _, p in train}.isdisjoint(p.parent for _, p in val)
    assert {task for task, _ in train} == {"common", "rare", "singleton"}
    assert Counter(task for task, _ in val[:6]) == {"common": 3, "rare": 3}
    assert draw("validation", 99, 7) == val[:7]
    assert draw("train", 42, 10) == train[:10] != draw("train", 99, 10)
    assert all({task for task, _ in train[i:i + 9]} == {"common", "rare", "singleton"}
               for i in range(len(train) - 8))


def test_fixed_validation_is_separate_from_indexed_test_split(tmp_path, records):
    from wmllm.dataset.fineart_fast import FineARTFastSource

    test = tmp_path / "test"
    test.mkdir()
    legacy = test / "holdout.jsonl"
    panel = test / "validation.jsonl"
    legacy.write_text(json.dumps(records[0]) + "\n")
    panel.write_text(json.dumps(records[1]) + "\n")
    (test / "index.json").write_text(json.dumps({"files": {"holdout": {
        "status": "data_path_verified", "jsonl": legacy.name, "rows": 1
    }}}))
    for path in (tmp_path, test):
        assert [Path(s[0]) for s in FineARTFastSource(path, split="test")._discover_shards()] == [legacy]
    rows = list(FineARTFastSource(panel, split="validation").iter_records(1))
    assert len(rows) == 1
    assert json.loads(rows[0]["messages"][-1]["content"])["progress"] == "Grasp the can"


def test_swift_omits_null_loss_and_keeps_explicit_masks():
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift.dataset_bridge import _CoveragePreprocessor

    encoder = _CoveragePreprocessor(SimpleNamespace(encode=lambda row, **_: row["messages"]))
    messages = [{"role": role, "loss": loss} for role, loss in [
        ("system", None), ("user", None), ("assistant", False), ("assistant", True), ("assistant", None)
    ]]
    assert encoder.preprocess({"messages": messages}) == [
        {"role": "system"}, {"role": "user"}, {"role": "assistant", "loss": False},
        {"role": "assistant", "loss": True}, {"role": "assistant"},
    ]


def test_strict_encoding_only_skips_overlength_honey(monkeypatch):
    pytest.importorskip("swift")
    from swift.pipelines.train import sft
    from swift.template import MaxLengthError

    from wmllm.dataset import DatasetSpec
    from wmllm.trainer.backends.swift import dataset_bridge

    monkeypatch.setattr(dataset_bridge, "_REGISTERED_SPECS", {})
    monkeypatch.setattr(dataset_bridge, "register_dataset", lambda *a, **kw: None)
    monkeypatch.setattr(sft, "EncodePreprocessor", None)
    task, vqa = dataset_bridge.register_swift_dataset_specs([
        DatasetSpec(name="fineart", type="chat_files", path="train"),
        DatasetSpec(name="honey", type="honey_vqa", path="vqa"),
    ])

    def encode(row, **_):
        if row.get("broken"):
            raise ValueError("invalid sample")
        raise MaxLengthError("too many tokens")

    encoder = sft.EncodePreprocessor(SimpleNamespace(encode=encode))
    assert encoder.preprocess({"dataset": vqa}) is None
    with pytest.raises(ValueError, match="invalid sample"):
        encoder.preprocess({"dataset": vqa, "broken": True})
    with pytest.raises(MaxLengthError):
        encoder.preprocess({"dataset": task})
    with pytest.raises(MaxLengthError):
        encoder.preprocess({"dataset": "fineart_fast_train"})
    with pytest.raises(MaxLengthError):
        encoder.preprocess({"dataset": "fineart_fast_val"})


@pytest.mark.parametrize("rank,workers,explicit,accumulation,expected", [
    (0, 1, None, 1, (1, 8)), (0, 1, None, 6, (1, 24)), (1, 1, None, 6, (0, None)),
    (0, 1, 3, 6, (1, 12)), (0, 1, 2, 6, (1, 8)), (0, 0, None, 6, (0, None)),
])
def test_swift_dispatcher_prefetch(monkeypatch, rank, workers, explicit, accumulation, expected):
    pytest.importorskip("swift")
    from swift.dataloader import DataLoaderDispatcher
    from swift.trainers.mixin import DataLoaderMixin
    from torch.utils.data import DataLoader

    from wmllm.trainer.backends.swift.dataset_bridge import _configure_stream_prefetch

    reader = DataLoader(range(16), num_workers=workers, prefetch_factor=explicit * 4 if explicit else None)
    loader = DataLoaderDispatcher(reader)
    monkeypatch.setattr(DataLoaderDispatcher, "world_size", 4)
    monkeypatch.setattr(DataLoaderDispatcher, "rank", rank)
    monkeypatch.setattr("sys.argv", ["sft"] if explicit is None else ["sft", f"--dataloader-prefetch-factor={explicit}"])
    monkeypatch.setenv("WM_STEP_TIMING", "0")
    monkeypatch.setattr(DataLoaderMixin, "get_train_dataloader", lambda self: loader)
    _configure_stream_prefetch()
    _configure_stream_prefetch()
    trainer = SimpleNamespace(args=SimpleNamespace(dataloader_prefetch_factor=explicit or 2, gradient_accumulation_steps=accumulation))
    assert DataLoaderMixin.get_train_dataloader(trainer) is loader
    assert (reader.num_workers, reader.prefetch_factor) == expected


def test_fixed_validation_shards_before_encoding(tmp_path, monkeypatch):
    pytest.importorskip("swift")
    from accelerate.data_loader import prepare_data_loader
    from torch.utils.data import DataLoader

    from wmllm.dataset import DatasetSpec
    from wmllm.trainer.backends.swift import dataset_bridge as bridge

    path = tmp_path / "validation.jsonl"
    rows = [{"messages": [{"role": "user", "content": str(i)}], "images": [f"{i}.jpg"]} for i in range(9)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    spec = DatasetSpec(name="fineart", type="chat_files", path=str(path), split="validation", samples=8, read_workers=4)
    monkeypatch.setenv("TRAIN_BACKEND", "swift")
    monkeypatch.setattr(bridge, "_REGISTERED_SPECS", {"val": spec})
    source = bridge.WmSwiftDatasetLoader(streaming=True, strict=True).load(None, SimpleNamespace(dataset_name="val"))
    source = source.add_column("dataset", ["val"] * len(source))  # Swift routing tag
    encoded = []

    def encode(row, **kwargs):
        assert row["images"][0]["bytes"] is None
        assert "loss" not in row["messages"][0]
        index = int(row["messages"][0]["content"])
        encoded.append(index)
        return index

    dataset = bridge._CoveragePreprocessor(SimpleNamespace(encode=encode))(source, strict=True)
    assert len(dataset) == 8 and not encoded
    for rank in range(4):
        reader = DataLoader(dataset, batch_size=1)
        loader = prepare_data_loader(reader, num_processes=4, process_index=rank, dispatch_batches=False)
        encoded.clear()
        assert [batch.item() for batch in loader] == encoded == [rank, rank + 4]


def test_dataset_names_share_reader_without_sharing_overrides(tmp_path):
    from wmllm.dataset import (
        create_dataset_source,
        deserialize_dataset_specs,
        parse_datasets_config,
        serialize_dataset_specs,
    )

    def entry(name):
        path = tmp_path / f"{name}.jsonl"
        path.write_text(json.dumps({"messages": [{"role": "user", "content": name}]}) + "\n")
        return {"name": name, "type": "chat_files", "path": str(path)}

    fineart, hy = entry("fineart"), entry("hy_umi")
    train, val, _ = parse_datasets_config(
        {"train": [fineart, hy], "validation": [fineart]}, {},
        sample_overrides={"train.hy_umi": 2, "validation.fineart": 1},
    )
    specs = deserialize_dataset_specs(serialize_dataset_specs(train + val))
    assert [s.swift_id for s in specs] == ["fineart_train", "hy_umi", "fineart_val"]
    assert [s.samples for s in specs] == [None, 2, 1]
    for spec in specs:
        row = next(create_dataset_source(spec).iter_records())
        assert row["messages"][0]["content"] == spec.name

    Path(hy["path"]).unlink()
    with pytest.raises(FileNotFoundError, match=r"DATASET_PATH\.train\.hy_umi"):
        create_dataset_source(specs[1])

    legacy = deserialize_dataset_specs('[{"name":"chat_files","path":"old"}]')[0]
    assert legacy.reader == "chat_files"
    for wrong in (" ", None, 3):
        with pytest.raises(ValueError, match="type"):
            parse_datasets_config({"train": [dict(hy, type=wrong)]}, {})


def test_stream_prefetch_keeps_input_order_images_and_resume(tmp_path):
    pytest.importorskip("datasets")
    from wmllm.dataset import (
        deserialize_dataset_specs,
        parse_datasets_config,
        serialize_dataset_specs,
    )
    from wmllm.dataset.materialize import materialize

    image = tmp_path / "camera.jpg"
    image.write_bytes(b"original image")
    path = tmp_path / "samples.jsonl"
    rows = [{"messages": [{"role": "user", "content": f"sample {i}"},
                          {"role": "assistant", "content": "ok"}], "images": [str(image)]}
            for i in range(12)]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    entry = {"name": "chat_files", "path": str(path)}
    train, val, _ = parse_datasets_config({"read_workers": 4, "train": [entry], "validation": [entry]}, {})
    specs = deserialize_dataset_specs(serialize_dataset_specs(train + val))
    for spec in specs:
        assert spec.read_workers == 4
        dataset = materialize(spec, streaming=True)
        full = list(dataset)
        assert [chat_messages(row) for row in full] == [row["messages"] for row in rows]
        assert all(row["images"] == [{"bytes": image.read_bytes(), "path": str(image)}] for row in full)
        prefix = iter(dataset)
        for _ in range(3):
            next(prefix)
        checkpoint = dataset.state_dict()
        prefix.close()
        dataset.load_state_dict(checkpoint)
        assert list(dataset) == full[3:]
    with pytest.raises(ValueError, match="positive integer"):
        parse_datasets_config({"read_workers": 0, "train": [entry]}, {})


def test_stream_checkpoint_tracks_consumed_batches(tmp_path):
    pytest.importorskip("swift")
    from itertools import islice

    from datasets import interleave_datasets
    from swift.dataloader import DataLoaderDispatcher
    from torch.utils.data import DataLoader
    from transformers import TrainerState

    from wmllm.dataset import DatasetSpec
    from wmllm.dataset.materialize import materialize
    from wmllm.trainer.backends.swift.stream_resume import checkpoint_stream

    sources = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}.jsonl"
        rows = [{"messages": [{"role": "user", "content": f"{name}-{i}"}]} for i in range(80)]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        sources.append(materialize(DatasetSpec("chat_files", str(path)), streaming=True))

    def encode(batch):
        labels = [row[0]["content"] for row in batch["messages"]]
        return {"label": [s for s in labels if not s.endswith("3")]}

    def build(state, seed=42):
        mixed = interleave_datasets(sources, probabilities=[0.6, 0.4], seed=seed)
        data = mixed.map(encode, batched=True, batch_size=8, remove_columns=mixed.column_names)
        if not state.global_step:
            next(iter(data))  # Swift previews a sample on the main rank.
        reader = DataLoader(data, batch_size=2, num_workers=1, prefetch_factor=8)
        callbacks = []
        trainer = SimpleNamespace(state=state, callback_handler=SimpleNamespace(callbacks=callbacks),
                                  add_callback=callbacks.append, template=SimpleNamespace(max_length=8192),
                                  args=SimpleNamespace(gradient_accumulation_steps=4))
        loader = checkpoint_stream(trainer, DataLoaderDispatcher(reader, skip_batches=state.global_step * 4))
        return loader, callbacks[0]

    loader, cursor = build(TrainerState())
    batches = iter(loader)
    list(islice(batches, 12))
    saved = json.loads(json.dumps(cursor.state()))
    expected = list(islice(batches, 12))
    batches.close()
    state = TrainerState(global_step=3, stateful_callbacks={"StreamCursor": saved})
    resumed, _ = build(state)
    assert resumed.skip_batches == 0
    assert list(islice(resumed, 12)) == expected
    assert build(state, seed=43)[0].skip_batches == 12
    assert build(TrainerState(global_step=3))[0].skip_batches == 12


def test_node_dispatch_selection(monkeypatch):
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift.node_dispatch import node_size

    monkeypatch.setenv("TRAIN_BACKEND", "swift")
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "8")
    monkeypatch.setenv("WORLD_SIZE", "8")
    monkeypatch.delenv("WM_NODE_DISPATCH", raising=False)
    assert node_size() is None
    monkeypatch.setenv("WORLD_SIZE", "48")
    assert node_size() == 8
    monkeypatch.setenv("WM_NODE_DISPATCH", "false")
    assert node_size() is None
    monkeypatch.setenv("WM_NODE_DISPATCH", "1")
    monkeypatch.setenv("TRAIN_BACKEND", "megatron")
    assert node_size() is None


def _check_node_dispatch(rank, rendezvous):
    import io
    import os
    from contextlib import redirect_stdout
    from datetime import timedelta

    import torch.distributed as dist
    from swift.dataloader import DataLoaderDispatcher

    from wmllm.trainer.backends.swift.node_dispatch import NodeDispatcher, node_size

    os.environ["LOCAL_WORLD_SIZE"] = "2"
    dist.init_process_group("gloo", rank=rank, world_size=4, init_method=rendezvous, timeout=timedelta(seconds=60))
    try:
        assert node_size() == 2
        excluded = {0, 5, 6, 8, 18, 24}
        expected = [i for i in range(33) if i not in excluded]

        def rows():
            assert rank == 0  # Only one global sampler.
            for i in range(33):
                yield {"i": i, "images": []}

        def encode(row):
            return None if row["i"] in excluded else {"image": row["i"]}

        def collate(samples):
            return [sample.pop("image") for sample in samples]  # Swift consumes these fields.

        for batch, skip in ((1, 0), (2, 0), (2, 1)):
            dataset = SimpleNamespace(_wm_stream=(rows(), encode, 2))
            reader = SimpleNamespace(dataset=dataset, batch_size=batch, collate_fn=collate)
            loader = NodeDispatcher(DataLoaderDispatcher(reader, skip_batches=skip), 2, 2)
            width = batch * 4
            start = rank * batch
            assert list(loader) == [
                expected[i + start:i + start + batch] for i in range(skip * width, len(expected) - width + 1, width)
            ]

            assert loader.batch_times["encode_s"] > 0
            assert (loader.batch_times["dispatch_s"] > 0) == (rank == 0)

        from datasets import Dataset

        from wmllm.trainer.backends.swift.stream_resume import StreamCursor

        raw = Dataset.from_dict({"i": list(range(33))}).to_iterable_dataset()
        dataset._wm_stream = raw, encode, 2
        loader = NodeDispatcher(DataLoaderDispatcher(reader), 2, 2)
        cursor = StreamCursor()
        cursor.loader = loader
        cursor.key = "test"
        batches = iter(loader)
        next(batches)
        saved = SimpleNamespace(global_step=1, stateful_callbacks={"StreamCursor": cursor.state()})
        remaining = list(batches)
        loader.skip_batches = 1
        cursor.restore(SimpleNamespace(state=saved, args=SimpleNamespace(gradient_accumulation_steps=1)), raw)
        assert loader.skip_batches == 0
        assert list(loader) == remaining == [expected[i + start:i + start + 2] for i in (8, 16)]

        # Filter first, then sort within a fixed 16-sample update, including a partial final update.
        def tokens(i):
            return i * 17 % 37 + 1

        def encoded(row):
            sample = encode(row)
            if sample is not None:
                sample["input_ids"] = [1] * tokens(row["i"])
            return sample

        from wmllm.trainer.backends.swift.node_dispatch import _batch_order

        for width, padding_free in ((1, False), (2, False), (4, False), (2, True), (4, True)):
            raw = Dataset.from_dict({"i": list(range(33))}).to_iterable_dataset()
            dataset._wm_stream = raw, encoded, 2
            reader.batch_size = width
            loader = NodeDispatcher(DataLoaderDispatcher(reader), 2, 3, group_steps=4 // width,
                                    padding_free=padding_free)
            cursor.loader = loader
            batches = iter(loader)

            def ordered(ids, padding_free=padding_free, width=width):
                if not padding_free:
                    return sorted(ids, key=tokens, reverse=True)
                order = _batch_order([(tokens(i), i) for i in ids], width, True)
                assert sorted(i for _, i in order) == sorted(ids)
                return [i for _, i in order]

            first = ordered(expected[:16])
            for i in range(rank * width, 16, width * 4):
                assert next(batches) == first[i:i + width]
            saved = SimpleNamespace(global_step=1, stateful_callbacks={"StreamCursor": cursor.state()})
            tail = ordered(expected[16:len(expected) // (4 * width) * (4 * width)])
            remaining = [tail[i:i + width] for i in range(rank * width, len(tail), width * 4)]
            assert list(batches) == remaining
            loader.skip_batches = 4 // width
            cursor.restore(SimpleNamespace(state=saved, args=SimpleNamespace(gradient_accumulation_steps=4 // width)), raw)
            assert loader.skip_batches == 0
            assert list(loader) == remaining

        from wmllm.trainer.backends.swift.step_timing import _rank_metrics

        result = _rank_metrics([rank, 4 - rank], "cpu")
        assert result == (([3, 4], [3, 0]) if rank == 0 else None)

        with redirect_stdout(io.StringIO()) as out:
            measured = _rank_metrics([rank, 4 - rank], "cpu", step=17, columns=["step_time_s", "input_slots"])
        assert measured == result
        if rank % 2 == 0:
            row = json.loads(out.getvalue().removeprefix("[wm-step] "))
            assert row["step"] == 17 and "columns" not in row
            assert len(out.getvalue().splitlines()) == 9
            for r in (rank, rank + 1):
                metrics = row["ranks"][str(r)]
                assert metrics == {"step_time_s": r, "input_slots": 4 - r}
                assert type(metrics["step_time_s"]) is float
                assert type(metrics["input_slots"]) is int
        else:
            assert not out.getvalue()

        def broken(row):
            if row["i"] == 2:
                raise ValueError("bad annotation")
            return {"image": row["i"]}

        dataset._wm_stream = rows(), broken, 2
        with pytest.raises(RuntimeError, match="bad annotation"):
            list(NodeDispatcher(DataLoaderDispatcher(reader), 2, 2))
    finally:
        dist.destroy_process_group()


def test_padding_free_balances_token_sums_without_changing_sample_count():
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift.node_dispatch import _batch_order

    rows = [(size, i) for i, size in enumerate((2, 8, 1, 7, 8, 1, 2, 7))]
    padded = _batch_order(rows, 2, False)
    assert [s for s, _ in padded] == [8, 8, 7, 7, 2, 2, 1, 1]
    merged = _batch_order(rows, 2, True)
    assert sorted(merged) == sorted(rows)
    assert [a[0] + b[0] for a, b in zip(merged[::2], merged[1::2], strict=True)] == [9] * 4
    assert _batch_order(rows, 1, True) == padded


def test_node_dispatch_preserves_filtered_global_order_and_resume(tmp_path, monkeypatch):
    pytest.importorskip("swift")
    import torch.multiprocessing as mp

    monkeypatch.setenv("GLOO_SOCKET_IFNAME", "lo")
    monkeypatch.setenv("TRAIN_BACKEND", "swift")
    monkeypatch.delenv("WM_NODE_DISPATCH", raising=False)
    mp.start_processes(_check_node_dispatch, args=((tmp_path / "group").as_uri(),), nprocs=4, start_method="fork")


def test_step_log_json_layout_and_units():
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift.step_timing import _step_json

    counts = ["input_slots", "max_length", "image_patches", "major_faults", "input_blocks",
              "allocated_mib", "reserved_mib", "alloc_retries", "ooms"]
    names = ["step_time_s", "data_wait_s", *counts]
    rows = [[30.607801, 0.155748, *([3.9] * len(counts))] for _ in range(8)]
    block = "[wm-step] " + _step_json(2992, 0.38, 8, names, rows)
    data = json.loads(block.removeprefix("[wm-step] "))
    assert list(data) == ["utc", "step", "stats_gather_ms", "ranks"]
    assert data["stats_gather_ms"] == 0.38 and data["step"] == 2992
    assert list(data["ranks"]) == list(map(str, range(8, 16)))
    for i, values in enumerate(data["ranks"].values()):
        assert block.splitlines()[5 + i].startswith(f'    "{8 + i}": ' + json.dumps(values))
        assert values["step_time_s"] == 30.6078 and values["data_wait_s"] == 0.15575
        assert all(type(values[key]) is int and values[key] == 4 for key in counts)


@pytest.mark.parametrize("nodes,mode", [(2, "1"), (1, "detail")])
def test_step_details_stay_out_of_trainer_metrics(monkeypatch, nodes, mode):
    pytest.importorskip("swift")
    from collections import Counter

    import torch

    from wmllm.trainer.backends.swift import step_timing

    monkeypatch.setenv("NNODES", "2")
    batch = [{"input_ids": torch.zeros(2, 7), "pixel_values": torch.zeros(18, 4)},
             {"input_ids": torch.zeros(1, 5)}]
    args = SimpleNamespace(device=torch.device("cpu"))
    trainer = SimpleNamespace(args=args, get_batch_samples=lambda: (batch, 3))
    timer = step_timing.StepTiming(trainer)
    timer.background = Counter()
    trainer.get_batch_samples()
    timer.on_step_begin(args, None, None)
    timer.on_pre_optimizer_step(args, None, None)
    timer.on_optimizer_step(args, None, None)

    def collect(values, device, *, step, columns):
        details = dict(zip(columns, values))
        assert step == 17 and details["input_slots"] == 19 and details["max_length"] == 7
        assert details["image_patches"] == 18 and details["major_faults"] >= 0
        return values, list(range(len(columns)))

    monkeypatch.setattr(step_timing, "_rank_metrics", collect)
    logs = {"loss": 1}
    timer.on_log(args, SimpleNamespace(global_step=17), None, logs)
    assert logs["encode_rank"] == 6 and logs["data_wait_rank"] == 1
    assert not {"input_slots", "major_faults", "input_blocks"} & logs.keys()


def test_step_timing_tracks_consumed_rounds_and_rebuilt_loader(monkeypatch):
    pytest.importorskip("swift")
    from collections import Counter

    from wmllm.trainer.backends.swift import step_timing

    monkeypatch.delenv("WM_STEP_TIMING", raising=False)
    ticks = iter([0, 1, 1, 4, 6, 7, 100, 101, 101, 104, 106, 107])
    monkeypatch.setattr(step_timing, "perf_counter", lambda: next(ticks))
    args = SimpleNamespace(device=SimpleNamespace(type="cpu"))
    callbacks = []

    def fetch():
        for _ in range(2):
            loader.batch_times.update(encode_s=2, sample_wait_s=1, dispatch_s=0.5)
        return "samples"

    trainer = SimpleNamespace(args=args, get_batch_samples=fetch, callback_handler=SimpleNamespace(callbacks=callbacks))
    for _ in range(2):
        loader = SimpleNamespace(batch_times=Counter(encode_s=99))
        step_timing.attach_step_timing(trainer, loader)
        timer, = callbacks
        assert trainer.get_batch_samples() == "samples"
        timer.on_step_begin(args, None, None)
        timer.on_pre_optimizer_step(args, None, None)
        timer.on_optimizer_step(args, None, None)
        logs = {"loss": 1}
        timer.on_log(args, None, None, logs)
        assert logs == {"loss": 1, "step_time_s": 7, "data_wait_s": 1, "forward_backward_s": 3, "optimizer_s": 2,
                            "sample_wait_s": 2, "dispatch_s": 1, "encode_s": 4, "data_wait_rank": 0, "encode_rank": 0}
        validation = {"eval_loss": 1}
        timer.on_log(args, None, None, validation)
        assert validation == {"eval_loss": 1}


@pytest.mark.parametrize("with_denominator", [False, True])
def test_flash_ce_uses_only_causal_targets_and_global_token_count(with_denominator):
    pytest.importorskip("swift")
    torch = pytest.importorskip("torch")
    from wmllm.loss.flash_ce_sft import FlashCrossEntropy

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        pytest.importorskip("flash_attn")
    trainer = SimpleNamespace(template=SimpleNamespace(sequence_parallel_size=1))
    criterion = FlashCrossEntropy(SimpleNamespace(), trainer)
    logits = torch.randn(1, 10, 73, device=device, requires_grad=True)
    saved = logits.detach().clone()
    reference = saved.clone().requires_grad_(True)
    labels = torch.tensor([[-100, -100, 3, 5, -100, -100, 4, 72, 11, -100]], device=device)
    denominator = 23 if with_denominator else None
    result = criterion(SimpleNamespace(logits=logits), labels, num_items_in_batch=denominator)
    expected = torch.nn.functional.cross_entropy(
        reference[0, :-1], labels[0, 1:], reduction="sum",
    ) / (denominator or 5)
    result.backward()
    expected.backward()
    torch.testing.assert_close(logits, saved)
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(logits.grad, reference.grad)
