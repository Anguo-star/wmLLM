from pathlib import Path

import pytest
from datasets import Dataset

from tools.data.publish_prepared_arrow import publish
from wmllm.dataset import DatasetSpec, create_dataset_source
from wmllm.dataset.materialize import materialize


def examples():
    for text in ("first", "second"):
        yield {"messages": [{"role": "assistant", "content": text, "source": "published"}],
               "images": [{"bytes": b"embedded image", "path": "original.jpg"}]}


def test_publish_and_read_without_regeneration(tmp_path, monkeypatch):
    generated = Dataset.from_generator(examples, cache_dir=str(tmp_path / "cache"))
    source = Path(generated.cache_files[0]["filename"]).parent
    target = tmp_path / "processed" / "example"
    publish(source, target)
    publish(source, target)
    monkeypatch.setattr(Dataset, "from_generator", lambda *a, **kw: pytest.fail("Regenerated snapshot"))
    spec = DatasetSpec(name="prepared_arrow", path=str(target))
    prepared = create_dataset_source(spec)
    assert list(materialize(spec, limit=1, streaming=True)) == [generated[0]]
    assert list(prepared.open()) == list(generated)
    assert list(prepared.iter_records(limit=1)) == [generated[0]]
    assert Path(prepared.open().cache_files[0]["filename"]).samefile(generated.cache_files[0]["filename"])
    with pytest.raises(ValueError, match="in progress"):
        publish(source.with_suffix(".incomplete"), target)
    (source / "generator-train.arrow").unlink()
    with pytest.raises(ValueError, match="Missing"):
        publish(source, tmp_path / "incomplete_copy")
    assert not (tmp_path / "incomplete_copy").exists()


def test_automatic_reuse_and_forced_rebuild(tmp_path):
    from wmllm.dataset.prepared_arrow import reuse_or_build

    calls = []
    def build(cache_dir):
        calls.append(cache_dir)
        return Dataset.from_generator(examples, cache_dir=cache_dir)

    for key, rebuild in (("train", False), ("train", False), ("train", True),
                         ("train", False), ("val", False)):
        dataset = reuse_or_build(tmp_path, key, build, rebuild, namespace=("chat_files", key))
        assert len(dataset) == 2
        entry = tmp_path / "chat_files" / key / key
        assert entry.resolve() == Path(dataset.cache_files[0]["filename"]).parent.resolve()
    assert len(set(calls)) == len(calls) == 3
