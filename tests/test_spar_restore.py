import fcntl
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tools.data import restore_spar as restore


class TinyDecoder:
    """Two turns, each supervised only from its answer through the end marker."""

    def token_to_id(self, token):
        return {"<|im_start|>": 1, "<|im_end|>": 2, "<|endoftext|>": 0, "<|image_pad|>": 4}[token]

    def decode(self, ids, skip_special_tokens=False):
        text = ["", "<|im_start|>", "<|im_end|>", "\n", "<|image_pad|>", "system\nrobot",
                "user\n<|vision_start|>", "<|vision_end|>", "assistant\nprefix", "answer", "user\nagain"]
        return "".join(text[i] for i in ids)


@pytest.fixture
def shard(tmp_path, monkeypatch):
    name = "chunk_0001_test__unknown"
    source = tmp_path / "source"
    folder = source / "shards" / name
    folder.mkdir(parents=True)
    entry = {"chunk_id": name, "rows": 1, "source": "test", "embodiment_tag": "unknown",
             "jpegs": 1, "bin_bytes": 4, "supervised_tokens": 4}
    meta = {"source": "test", "embodiment_tag": "unknown", "task_types": ["multistep_waypoints"],
            "row_bin_span": [0, 4], "supervised_tokens": 4,
            "images_info": [[{"bin_path": "part-0000_frames.bin", "offset": 0, "length": 4, "is_video": False}]]}
    (folder / "part-0000_metas.data").write_text(json.dumps(meta) + "\n")
    (folder / "part-0000_frames.bin").write_bytes(b"data")
    ids = np.array([[1, 5, 2, 3, 1, 6, 4, 7, 2, 3, 1, 8, 9, 2, 3, 1, 10, 2, 3, 1, 8, 9, -1, 0]], dtype=np.int32)
    mask = np.full(ids.shape, 31, dtype=np.uint8)
    mask[0, [12, 13, 21, 22]] = 32
    np.save(folder / "part-0000_tokens.data.npy", ids)
    np.save(folder / "part-0000_token_types.data.npy", mask)
    np.save(folder / "part-0000_metas.data.offsets.npy", np.array([0], dtype=np.int64))
    monkeypatch.setattr(restore, "decoder", lambda _: TinyDecoder())
    args = SimpleNamespace(source=source, output=tmp_path / "out", mode="both", length=ids.size,
                           tokenizer=Path("dummy"), tokenizer_sha256="decoder-v1", plan=False)
    return args, entry, folder


def test_source_independent_restore_and_resume(shard):
    args, entry, folder = shard
    assert restore.process(args, entry) == {"dialogues": "written", "shards": "unsupported"}
    final = args.output / "dialogues" / folder.name
    path = final / "dialogues.jsonl"
    original = path.read_bytes()
    doc = json.loads(original)
    assert doc["task_type"] == "multistep_waypoints"
    assert doc["messages"][1]["content"] == "<image>"
    for reply in doc["messages"][2::2]:
        assert reply["supervise_end"] and reply["content"][reply["supervised_from"]:] == "answer"
    assert not {"input_ids", "labels", "token_ids"} & doc.keys()
    before = path.stat().st_mtime_ns
    assert restore.process(args, entry)["dialogues"] == "skipped"
    assert before == path.stat().st_mtime_ns
    path.write_bytes(b"x" * len(original))
    assert restore.process(args, entry)["dialogues"] == "written"
    assert path.read_bytes() == original
    (final / "summary.json").unlink()
    assert restore.process(args, entry)["dialogues"] == "written"
    args.tokenizer_sha256 = "decoder-v2"
    assert restore.process(args, entry)["dialogues"] == "written"


def test_incomplete_busy_and_plan(shard):
    args, entry, folder = shard
    args.plan = True
    assert restore.process(args, entry)["dialogues"] == "ready"
    assert not args.output.exists()
    (args.output / ".locks").mkdir(parents=True)
    with (args.output / ".locks" / (folder.name + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        assert restore.process(args, entry) == {"input": "busy"}
    (folder / "part-0000_frames.bin").write_bytes(b"da")
    assert restore.process(args, entry) == {"input": "pending"}


def test_bad_input_and_interrupted_publish_never_look_complete(shard, monkeypatch):
    args, entry, folder = shard
    with pytest.raises(ValueError, match="totals"):
        restore.process(args, dict(entry, jpegs=2))
    final = args.output / "dialogues" / folder.name
    assert not (final / "summary.json").exists()
    replace = Path.replace

    def interrupt(path, dest):
        if dest == final / "summary.json":
            raise InterruptedError("power cut")
        return replace(path, dest)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", interrupt)
        with pytest.raises(InterruptedError):
            restore.process(args, entry)
    assert (final / "dialogues.jsonl").is_file() and not (final / "summary.json").exists()
    assert restore.process(args, entry)["dialogues"] == "written"
    assert restore.process(args, entry)["dialogues"] == "skipped"


def test_reject_assistant_media_before_computing_text_offsets(monkeypatch):
    def unexpected_reply(*_):
        yield "assistant", restore.MEDIA, np.array([-1]), np.array([True])

    monkeypatch.setattr(restore, "source_messages", unexpected_reply)
    with pytest.raises(ValueError, match="image in assistant"):
        restore.restore_document({}, ("idm", "", [], None, None), TinyDecoder())


def test_plan_rejects_traversal_and_symlink_escape(shard, tmp_path):
    args, entry, folder = shard
    args.plan = True
    with pytest.raises(ValueError, match="Unsafe"):
        restore.process(args, dict(entry, chunk_id="../escape"))
    args.output.mkdir()
    locks = args.output / ".locks"
    locks.symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="symlink"):
        restore.process(args, entry)
    locks.unlink()
    locks.mkdir()
    (locks / (folder.name + ".lock")).symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symlink"):
        restore.process(args, entry)
    assert not (tmp_path / "outside").exists()
    images = folder / "part-0000_frames.bin"
    images.rename(tmp_path / "outside")
    images.symlink_to(tmp_path / "outside")
    with pytest.raises(ValueError, match="symlink"):
        restore.process(args, entry)


def test_legacy_completed_shards_and_conversion_signature(tmp_path):
    from wmllm.protocols.robot_profile import conversion_signature

    identity = {"rows": 1}
    entry = {"source": "agibotworld-beta", "embodiment_tag": "dualarm3cam_agibot"}
    skipped = []
    for i in range(91):
        name = f"chunk_{i:04d}_agibotworld-beta__dualarm3cam_agibot"
        folder = tmp_path / name
        folder.mkdir()
        hashes = {}
        for filename in restore.fast_files(entry["source"], entry["embodiment_tag"]):
            assert filename != "grounding_2d3d.jsonl"
            file = folder / filename
            file.write_bytes(b"payload")
            hashes[filename] = restore.digest(file)
        report = {"format": "spar-fast-v1", "shard": name, "total_rows": 1, "input": identity,
                  "stats": {"rows": 1}, "sha256": hashes}
        marker = folder / "summary.json"
        marker.write_text(json.dumps(report))
        if restore.complete(folder, "shards", identity, entry):
            skipped.append(i)
        if i == 28:
            report.update(source=entry["source"], embodiment=entry["embodiment_tag"])
            report["conversion"] = conversion_signature(report["source"], report["embodiment"], name)
            marker.write_text(json.dumps(report))
            assert restore.complete(folder, "shards", identity, entry)
            marker.write_text(json.dumps(dict(report, conversion="stale")))
            assert not restore.complete(folder, "shards", identity, entry)
    assert skipped == [i for i in range(90) if i != 28]
    assert "grounding_2d3d.jsonl" in restore.fast_files("droid", "oxe_droid")


def test_fast_plan_joint_admission(shard):
    args, entry, _ = shard
    args.plan = True
    args.mode = "fast"
    for source, status in (("droid", "ready"), ("robocoin", "unsupported")):
        assert restore.process(args, dict(entry, source=source, embodiment_tag="oxe_droid")) == {"shards": status}
    assert not args.output.exists()
