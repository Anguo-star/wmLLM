"""SPAR V4 index integrity, disjoint sampling, resume and the 48-rank curriculum."""

import hashlib
import json
from collections import Counter
from itertools import islice
from types import SimpleNamespace

import pytest

from tools.data.build_spar_v4 import build
from wmllm.dataset import honey_packs, spar_dialogue
from wmllm.dataset import spar_training as training


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    raw = tmp_path / "raw"
    data = tmp_path / "data"
    (raw / "all_full").mkdir(parents=True)
    (data / "honey").mkdir(parents=True)
    entries = []
    for i, count in enumerate((66, 129)):
        tag = f"arm{i}"
        name = f"chunk_{i:04d}_demo__{tag}"
        folder = data / "dialogues" / name
        images = raw / "shards" / name
        for path in (folder, images):
            path.mkdir(parents=True)
        blob, records = bytearray(), []
        for j in range(count):
            key = f"{i}/{j}"
            frames = []
            for camera in ("left", "right"):
                frame = b"\xff\xd8" + f"{key}/{camera}".encode()
                frames.append({"offset": len(blob), "length": len(frame), "is_video": False,
                               "bin_path": "part-0000_frames.bin"})
                blob.extend(frame)
            records.append(json.dumps({"id": key, "images": frames}) + "\n")
        (images / "part-0000_frames.bin").write_bytes(blob)
        file = folder / "dialogues.jsonl"
        file.write_text("".join(records), encoding="utf-8")
        stats = {"rows": count, "jpegs": count * 2, "supervised_tokens": count}
        entry = {"chunk_id": name, "source": "demo", "embodiment_tag": tag, "bin_bytes": len(blob), **stats}
        entries.append(entry)
        (folder / "summary.json").write_text(json.dumps({
            "format": "spar-dialogues-v1", "shard": name, "stats": stats, "total_rows": count,
            "source_documents": {"idm": count}, "sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest()},
        }))
    (raw / "all_full/row_sources.json").write_text(json.dumps({"total_chunks": 2, "shards": entries}))
    build(data, raw, workers=2)
    monkeypatch.setattr(spar_dialogue, "v4_sample", lambda doc: ([doc["id"]], doc["images"]))
    return training.SparTrainingSource(data / "v4", shards_root=raw / "shards", honey_root=data / "honey",
                                       robot_percent=35, anneal_after=1400, focus_embodiments=["arm1"],
                                       focus_percent=50)


def test_lightweight_index_keeps_raw_rows_images_and_partial_blocks(corpus):
    corpus.validate()
    shards = corpus.manifest()
    assert [len(s["offsets"]) - 1 for s in shards] == [2, 3]
    assert all(s["records"].endswith("/dialogues.jsonl") for s in shards)
    assert str(corpus.path.parent) not in (corpus.path / "index.json").read_text()
    rows = list(corpus.iter_records())
    assert [row["messages"][0] for row in rows] == [f"{i}/{j}" for i, n in enumerate((66, 129)) for j in range(n)]
    for row in rows:
        assert [f["bytes"][2:].decode() for f in row["images"]] == [
            f"{row['messages'][0]}/{side}" for side in ("left", "right")
        ]
    assert list(corpus.iter_records(limit=3)) == rows[:3]


def test_changed_source_does_not_replace_complete_index(corpus):
    index = corpus.path / "index.json"
    before = index.read_bytes()
    file = next((corpus.path.parent / "dialogues").glob("*/dialogues.jsonl"))
    file.write_bytes(file.read_bytes().replace(b'"id":', b'"ix":'))
    with pytest.raises(ValueError, match="stale"):
        build(corpus.path.parent, corpus.root.parent, workers=1)
    assert index.read_bytes() == before


def test_reader_rejects_stale_manifest_and_wrong_image_ranges(corpus):
    manifest = corpus.manifest()
    index = corpus.path / "index.json"
    metadata = json.loads(index.read_bytes())
    metadata["shards"][0]["offsets"][-1] += 1
    index.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="Invalid SPAR V4 manifest"):
        corpus.validate()
    with open(manifest[0]["records"], "rb") as stream:
        doc = json.loads(stream.readline())
    doc["images"][1]["offset"] -= 1
    with pytest.raises(ValueError, match="JPEG range"):
        training.read_record(doc, manifest[0]["images"])


def test_robot_blocks_are_disjoint_and_cursor_replays_pending_rows(corpus, monkeypatch):
    def encode(template, row):
        key = row["messages"][0]
        return {"id": key, "input_ids": range(template)}

    monkeypatch.setattr(spar_dialogue, "encoded_dialogue", encode)
    shards = corpus.manifest()
    readers = [training.robot_packs(shards, 16384, 42, rank, 5, {}) for rank in range(5)]
    starts = [next(reader)[0]["id"] for reader in readers]
    assert len(set(starts)) == 5
    cursor = {}
    it = training.robot_packs(shards, 5100, 42, 0, 1, cursor)
    before = list(islice(it, 53))
    snapshot = json.loads(json.dumps(cursor))
    assert snapshot["pending"]
    expected = list(islice(it, 30))
    assert len({r["id"] for pack in (before + expected)[:65] for r in pack}) == 195
    restored = training.robot_packs(shards, 5100, 42, 0, 1, snapshot)
    assert list(islice(restored, 30)) == expected


def test_robot_only_needs_no_honey_or_focus_and_resumes(corpus, monkeypatch):
    source = training.SparTrainingSource(corpus.path, shards_root=corpus.root, robot_percent=100)
    source.validate()
    shards = source.manifest()
    monkeypatch.setattr(honey_packs, "honey_packs", lambda *a, **kw: pytest.fail("unexpected Honey reader"))
    monkeypatch.setattr(spar_dialogue, "encoded_dialogue",
                        lambda _, row: {"input_ids": range(5000), "id": row["messages"][0]})

    def reader(cursor):
        return training.mixed_packs(source, shards, None, rank=0, world=1, worker=0, workers=1,
                                    accumulation=27, cursor=cursor)

    cursor = {}
    stream = reader(cursor)
    assert len(list(islice(stream, 27))) == 27
    assert set(cursor) == {"robot", "next_microstep"}
    saved = json.loads(json.dumps(cursor))
    assert list(islice(reader(saved), 12)) == list(islice(stream, 12))
    for invalid in (0, 35, 101):
        source.robot_percent = invalid
        with pytest.raises(ValueError, match="Invalid SPAR V4"):
            source.validate()


def test_full_cloud_schedule_balances_readers(corpus, monkeypatch):
    from itertools import repeat

    monkeypatch.setattr(honey_packs, "honey_packs", lambda *a, **kw: repeat("honey"))
    monkeypatch.setattr(training, "robot_packs", lambda shards, *_: repeat("focus" if len(shards) == 1 else "robot"))
    shards = corpus.manifest()
    steps = [Counter() for _ in range(2200)]
    readers = []
    for i in range(96):
        worker, rank = divmod(i, 48)
        it = training.mixed_packs(corpus, shards, None, rank=rank, world=48, worker=worker, workers=2,
                                  accumulation=27, cursor={})
        totals = Counter()
        for microstep in range(worker, 2200 * 27, 2):
            kind = next(it)
            steps[microstep // 27][kind] += 1
            totals[kind] += 1
        readers.append(totals)
    assert sum(steps[:1400], Counter()) == {"robot": 635040, "honey": 1179360}
    assert sum(steps[1400:], Counter()) == {"robot": 181440, "focus": 181440, "honey": 673920}
    assert all(sum(s.values()) == 1296 and s["honey"] in (842, 843) for s in steps)
    assert all(s["focus"] in (226, 227) for s in steps[1400:])
    assert all(s["focus"] == 1890 and abs(s["robot"] - 8505) <= 7 for s in readers)


@pytest.fixture
def retention_trainer(monkeypatch):
    pytest.importorskip("swift.pipelines.train.sft")
    from wmllm.trainer.backends.swift import fsdp2_accum_retention as plugin

    class Shard:
        def __init__(self):
            self.flags = []
            self.sharded = True

        def set_reshard_after_backward(self, value, *, recurse):
            assert recurse is False
            self.flags.append(value)

        def reshard(self):
            self.sharded = True

    layers = [Shard(), Shard()]
    model = SimpleNamespace(modules=lambda: [layers[0], object(), layers[1]])

    def step(model, batch, num_items_in_batch):
        for layer in layers:
            layer.sharded = False
        if batch == "interrupt":
            raise KeyboardInterrupt
        # Simulate a conditionally unused layer missing the last backward hook.
        layers[0].sharded = layers[0].flags[-1]
        return batch, num_items_in_batch

    trainer = SimpleNamespace(
        callback_handler=SimpleNamespace(callbacks=[object()]),
        get_batch_samples=lambda iterator, num_batches: (list(islice(iterator, num_batches)), 123),
        training_step=step,
    )
    monkeypatch.setattr(plugin, "FSDPModule", Shard)
    monkeypatch.setattr(plugin.SwiftSft, "train", lambda pipeline, trainer: pipeline(trainer))
    plugin.install()
    plugin.install()
    return trainer, model, layers, plugin.SwiftSft.train


def test_fsdp2_retains_only_until_actual_last_backward(retention_trainer):
    trainer, model, layers, train = retention_trainer

    def run(trainer):
        assert len(trainer.callback_handler.callbacks) == 2
        for requested, actual in ((27, 27), (27, 3), (27, 1), (1, 1)):
            batches, count = trainer.get_batch_samples(iter(range(actual)), num_batches=requested)
            for i, batch in enumerate(batches):
                assert trainer.training_step(model, batch, num_items_in_batch=count) == (i, 123)
                last = i == actual - 1
                assert all(layer.flags[-1] is last and layer.sharded is last for layer in layers)
            for layer in layers:
                assert layer.flags == [False] * (actual - 1) + [True]
                layer.flags.clear()

    train(run, trainer)


@pytest.mark.parametrize("event", ["on_pre_optimizer_step", "on_save", "on_evaluate", "interrupt", "between"])
def test_fsdp2_restores_all_shards_on_interrupt_or_callback(retention_trainer, event):
    trainer, model, layers, train = retention_trainer

    def run(trainer):
        trainer.get_batch_samples(iter(range(3)), 3)
        trainer.training_step(model, 0, 123)
        assert all(not layer.sharded for layer in layers)
        if event == "between":
            raise KeyboardInterrupt
        if event == "interrupt":
            with pytest.raises(KeyboardInterrupt):
                trainer.training_step(model, "interrupt", 123)
        else:
            callback = trainer.callback_handler.callbacks[0]
            getattr(callback, event)(None, None, None, model=model)
        assert all(layer.flags[-1] and layer.sharded for layer in layers)

    if event == "between":
        with pytest.raises(KeyboardInterrupt):
            train(run, trainer)
    else:
        train(run, trainer)
    assert all(layer.flags[-1] and layer.sharded for layer in layers)


def test_reader_key_covers_tokenizer_prompt_and_image_budget(tmp_path, monkeypatch):
    pytest.importorskip("swift")
    from wmllm.trainer.backends.swift import packed_stream

    monkeypatch.setattr(packed_stream, "ROOT", tmp_path)
    files = [tmp_path / path for path in (
        "robots/agibot.yaml", "robots/spar.yaml", "action/eef_delta_cm_rad_v1/prompt.yaml",
    )]
    for file in files:
        file.parent.mkdir(exist_ok=True, parents=True)
        file.write_text("original")
    tokenizer = SimpleNamespace(name_or_path="model", chat_template="old")
    stream = SimpleNamespace(world=48, accumulation=27, shards=[{"sha256": "source"}],
                             template=SimpleNamespace(tokenizer=tokenizer))
    monkeypatch.setenv("IMAGE_MAX_TOKEN_NUM", "512")
    original = packed_stream._reader_key(stream, 1)
    assert original == packed_stream._reader_key(stream, 1)
    assert original != packed_stream._reader_key(stream, 2)
    monkeypatch.setenv("IMAGE_MAX_TOKEN_NUM", "1024")
    assert original != packed_stream._reader_key(stream, 1)
    monkeypatch.setenv("IMAGE_MAX_TOKEN_NUM", "512")
    tokenizer.chat_template = "new"
    assert original != packed_stream._reader_key(stream, 1)
    tokenizer.chat_template = "old"
    files[-1].write_text("changed")
    assert original != packed_stream._reader_key(stream, 1)


def test_save_consumed_cursor_before_checkpoint(tmp_path):
    pytest.importorskip("swift")
    from transformers import TrainerControl, TrainerState
    from transformers.trainer_callback import DefaultFlowCallback
    from transformers.trainer_utils import SaveStrategy

    from wmllm.trainer.backends.swift.packed_stream import _SavePositions
    from wmllm.trainer.checkpoints import resolve_checkpoint

    args = SimpleNamespace(output_dir=str(tmp_path), save_strategy=SaveStrategy.STEPS,
                           logging_strategy="no", eval_strategy="no")
    state = TrainerState(global_step=199, save_steps=200, max_steps=2200)
    control = TrainerControl()
    flow = DefaultFlowCallback()
    callback = _SavePositions()
    callback.name = "spar-reader-47.json"
    callback.key = "reader"
    callback.stream = SimpleNamespace(positions={"0": {"next_microstep": 5400}})
    flow.on_step_end(args, state, control)
    callback.on_step_end(args, state, control)
    assert not (tmp_path / "checkpoint-199").exists()

    state.global_step = 200
    flow.on_step_end(args, state, control)
    callback.on_step_end(args, state, control)
    file = tmp_path / "checkpoint-200" / callback.name
    expected = {"key": "reader", "step": 200, "positions": {"0": {"next_microstep": 5400}}}
    assert json.loads(file.read_bytes()) == expected
    assert resolve_checkpoint("auto", tmp_path, "swift", tmp_path / "model") is None
    callback.stream.positions["0"]["next_microstep"] = 5401
    callback.on_save(args, state, control)
    assert json.loads(file.read_bytes()) == expected

    state.global_step = 400
    args.save_strategy = SaveStrategy.EPOCH
    callback.on_step_end(args, state, control)
    later = tmp_path / "checkpoint-400" / callback.name
    assert not later.exists()
    callback.on_save(args, state, control)
    assert json.loads(later.read_bytes())["step"] == 400
